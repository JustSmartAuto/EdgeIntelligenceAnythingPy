"""固定提示单图TensorRT推理，保存预测覆盖图与实例mask/框/分数。"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from tensorrt_runtime import EngineRunner


def decode_prompt(scores, boxes, masks, size, threshold):
    """把一个提示的原始输出阈值化并上采样到原图尺寸。"""
    keep = scores > threshold
    scores, boxes, masks = scores[keep], boxes[keep], masks[keep]
    boxes = torch.cat((boxes[:, :2]-boxes[:, 2:]/2,
                       boxes[:, :2]+boxes[:, 2:]/2), dim=-1)
    boxes *= boxes.new_tensor([size[0], size[1], size[0], size[1]])
    result = [torch.nn.functional.interpolate(mask[None, None].float(),
        (size[1], size[0]), mode='bilinear', align_corners=False)[0].gt(0).cpu().numpy()
        for mask in masks]
    return (np.stack(result) if result else
            np.zeros((0, 1, size[1], size[0]), dtype=bool)), scores, boxes


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    runner = EngineRunner(args.engine)
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    transform = v2.Compose([v2.ToDtype(torch.uint8, scale=True),
        v2.Resize((1008, 1008)), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5]*3, [0.5]*3)])
    tensor = transform(v2.functional.to_image(image).cuda()).unsqueeze(0)
    logits, presence, boxes, masks = runner(tensor)
    # 输出首维是提示数：单提示引擎为1，多提示引擎为导出时的提示数。
    scores = (logits.sigmoid() * presence.sigmoid().unsqueeze(1)).squeeze(-1)
    count = scores.shape[0] if scores.dim() > 1 else 1
    scores = scores.reshape(count, -1)
    boxes = boxes.reshape(count, boxes.shape[-2], 4)
    masks = masks.reshape(count, masks.shape[-3], masks.shape[-2], masks.shape[-1])
    size = (image.width, image.height)
    canvas = np.asarray(image).copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if count == 1:
        masks_array, kept_scores, kept_boxes = decode_prompt(
            scores[0], boxes[0], masks[0], size, args.threshold)
        canvas[masks_array.any(axis=(0, 1))] = (
            canvas[masks_array.any(axis=(0, 1))]*0.55+np.array([0, 220, 255])*0.45).astype(np.uint8)
        Image.fromarray(canvas).save(args.output)
        np.savez_compressed(args.output.with_suffix('.npz'), masks=masks_array,
                            scores=kept_scores.cpu().numpy(), boxes=kept_boxes.cpu().numpy())
        print(f'检测数={len(kept_scores)}，预测图={args.output}', flush=True)
        return
    # 多提示引擎：逐提示保存，覆盖图为所有提示的并集。
    labels = args.prompts.split(',') if args.prompts else [f'prompt_{i}' for i in range(count)]
    if len(labels) != count:
        raise ValueError(f'--prompts给出{len(labels)}个标签，引擎有{count}个提示')
    union = np.zeros((image.height, image.width), dtype=bool)
    counts = {}
    arrays = {'prompts': np.array(labels)}
    for index, label in enumerate(labels):
        masks_array, kept_scores, kept_boxes = decode_prompt(
            scores[index], boxes[index], masks[index], size, args.threshold)
        counts[label] = int(len(kept_scores))
        arrays[f'{index}_masks'] = masks_array
        arrays[f'{index}_scores'] = kept_scores.cpu().numpy()
        arrays[f'{index}_boxes'] = kept_boxes.cpu().numpy()
        if len(masks_array):
            union |= masks_array.any(axis=(0, 1))
    canvas[union] = (canvas[union]*0.55+np.array([0, 220, 255])*0.45).astype(np.uint8)
    Image.fromarray(canvas).save(args.output)
    np.savez_compressed(args.output.with_suffix('.npz'), **arrays)
    print(f'各提示检测数={counts}，预测图={args.output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--prompts', default=None,
                        help='多提示引擎的提示名，逗号分隔，仅用于标注NPZ；缺省用prompt_0、prompt_1…')
    main(parser.parse_args())
