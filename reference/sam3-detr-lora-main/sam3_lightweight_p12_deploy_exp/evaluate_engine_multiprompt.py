"""多提示引擎：对照PyTorch批量路径检查逐提示精度，并做端到端分项测速。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import v2

from deploy import EXP, PACKAGE, PROMPTS, Sam3Processor, load_package
from sam3.model.data_misc import FindStage, interpolate

from tensorrt_runtime import EngineRunner, NAMES


def timed(fn, warmup, repeats):
    """与benchmark_engine_stages.py相同的独立同步计时。"""
    for _ in range(warmup):
        fn()
    values = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1000)
    return {'mean_ms': float(np.mean(values)), 'p50_ms': float(np.percentile(values, 50)),
            'p95_ms': float(np.percentile(values, 95))}


def union_masks(logits, presence, masks, size, threshold=0.5):
    """按提示批维度返回每个提示的并集mask和检测数。"""
    probs = logits.sigmoid().squeeze(-1) * presence.sigmoid()
    result = []
    for index in range(probs.shape[0]):
        keep = probs[index] > threshold
        if not keep.any():
            result.append((torch.zeros(size, dtype=torch.bool, device=masks.device), 0))
            continue
        upsampled = interpolate(masks[index][keep].unsqueeze(1), size,
                                mode='bilinear', align_corners=False)[:, 0] > 0
        result.append((upsampled.any(0), int(keep.sum())))
    return result


@torch.inference_mode()
def reference_raw(model, proc, image):
    """PyTorch批量路径的原始输出，与benchmark_prompt_batch.py的batch_prompts一致。"""
    state = proc.set_image(image)
    count = len(PROMPTS)
    state['backbone_out'].update(model.backbone.forward_text(PROMPTS, device=proc.device))
    find = FindStage(img_ids=torch.zeros(count, dtype=torch.long, device=proc.device),
                     text_ids=torch.arange(count, device=proc.device),
                     input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                     input_points=None, input_points_mask=None)
    return model.forward_grounding(state['backbone_out'], find, None, model._get_dummy_prompt(count))


@torch.inference_mode()
def main(a):
    runner = EngineRunner(a.engine)
    model = load_package(a.package).float().cuda().eval()
    proc = Sam3Processor(model, device='cuda:0', confidence_threshold=0.5)
    paths = [Path(p) for p in json.loads(
        (EXP / 'tests/output/p12_query_set_best_first10_threshold_05/summary.json').read_text())['images'][:a.samples]]

    totals = np.zeros((2, len(PROMPTS), 3), dtype=np.int64)
    report = {'model': str(a.engine), 'prompts': PROMPTS, 'scope':
              '固定7提示共享图像编码；PyTorch批量路径为基准；IoU只在有真值的类上有效', 'images': []}
    for path in paths:
        with Image.open(path) as source:
            image = source.convert('RGB')
        tensor = proc.transform(v2.functional.to_image(image).cuda()).unsqueeze(0)
        reference = reference_raw(model, proc, image)
        actual = runner(tensor)
        errors = {}
        for name, out in zip(NAMES, actual):
            ref = reference[name]
            if ref.shape != out.shape or not torch.isfinite(out).all():
                raise RuntimeError(f'{name}: 形状不符或输出非有限值')
            delta = (ref.float() - out.float()).abs()
            errors[name] = {'max_abs': delta.max().item(), 'mean_abs': delta.mean().item()}
        truth = [Image.new('1', image.size) for _ in PROMPTS]
        for line in path.with_suffix('.txt').read_text().splitlines():
            fields = line.split()
            if len(fields) >= 7:
                class_id = int(fields[0])
                xy = list(map(float, fields[1:]))
                if 0 <= class_id < len(PROMPTS):
                    ImageDraw.Draw(truth[class_id]).polygon(
                        [(xy[i]*image.width, xy[i+1]*image.height) for i in range(0, len(xy), 2)], fill=1)
        row = {'path': str(path), 'errors': errors, 'prompts': []}
        reference_masks = union_masks(reference['pred_logits'].float(), reference['presence_logit_dec'].float(),
                                      reference['pred_masks'].float(), (image.height, image.width))
        actual_masks = union_masks(actual[0].float(), actual[1].float(), actual[3].float(),
                                   (image.height, image.width))
        for index, prompt in enumerate(PROMPTS):
            labelled = np.asarray(truth[index], dtype=bool)
            row['prompts'].append({'prompt': prompt, 'labelled': bool(labelled.any()),
                                   'detections': [reference_masks[index][1], actual_masks[index][1]]})
            if not labelled.any():
                continue
            for slot, (mask, _) in enumerate((reference_masks[index], actual_masks[index])):
                totals[slot, index] += [(mask & torch.from_numpy(labelled).to(mask.device)).sum().item(),
                                        mask.sum().item(), labelled.sum()]
        report['images'].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    report['metrics'] = {}
    for index, prompt in enumerate(PROMPTS):
        if totals[0, index, 2] == 0:
            continue
        report['metrics'][prompt] = {
            name: {'iou': float(t[0]/max(t[1]+t[2]-t[0], 1)), 'recall': float(t[0]/max(t[2], 1))}
            for name, t in zip(('pytorch_fp32', 'candidate'), totals[:, index])}

    path = paths[0]
    with Image.open(path) as source:
        image = source.convert('RGB')
    gpu_tensor = v2.functional.to_image(image).cuda()
    ready = proc.transform(gpu_tensor).unsqueeze(0)

    def pipeline():
        prepared = proc.transform(gpu_tensor).unsqueeze(0)
        logits, presence, _, masks = runner(prepared)
        return union_masks(logits.float(), presence.float(), masks.float(), (image.height, image.width))

    report['timing'] = {
        'preprocess_from_gpu_uint8_tensor': timed(lambda: proc.transform(gpu_tensor).unsqueeze(0), a.warmup, a.repeats),
        'engine_forward': timed(lambda: runner(ready), a.warmup, a.repeats),
        'pipeline_excluding_load_decode': timed(pipeline, a.warmup, a.repeats)}
    report['timing_scope'] = 'GPU归一化输入到GPU原始输出，含输入复制与输出clone，不含图片解码'
    report['gpu'] = torch.cuda.get_device_name()
    report['warmup'] = a.warmup
    report['repeats'] = a.repeats
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'images'}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--package', type=Path, default=PACKAGE)
    p.add_argument('--samples', type=int, default=10)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--output', type=Path,
                   default=Path(__file__).resolve().parent / 'tests/output/onnx_int8/evaluate_engine_multiprompt.json')
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    main(a)
