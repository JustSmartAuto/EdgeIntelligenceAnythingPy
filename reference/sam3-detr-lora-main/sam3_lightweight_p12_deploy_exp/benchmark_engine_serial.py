"""测量多个固定提示TensorRT引擎串行执行的总耗时，每个引擎对应一个提示。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from deploy import EXP, Sam3Processor
from sam3.model import box_ops
from sam3.model.data_misc import interpolate

from tensorrt_runtime import EngineRunner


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


@torch.inference_mode()
def main(a):
    engines = [EngineRunner(path) for path in a.engine]
    proc = Sam3Processor(None, device='cuda:0', confidence_threshold=0.5)
    path = Path(json.loads((EXP / 'tests/output/p12_query_set_best_first10_threshold_05/summary.json').read_text())['images'][0])
    image = Image.open(path).convert('RGB')
    gpu_tensor = v2.functional.to_image(image).cuda()
    ready = proc.transform(gpu_tensor).unsqueeze(0)
    scale = torch.tensor([image.width, image.height] * 2, device='cuda:0')

    def postprocess(outputs):
        logits, presence, raw_boxes, raw_masks = outputs
        probs = (logits.sigmoid() * presence.sigmoid().unsqueeze(1)).squeeze(-1)
        keep = probs > proc.confidence_threshold
        boxes = box_ops.box_cxcywh_to_xyxy(raw_boxes[keep]) * scale[None]
        masks = interpolate(raw_masks[keep].unsqueeze(1), (image.height, image.width),
                            mode='bilinear', align_corners=False).sigmoid() > .5
        return masks, boxes, probs[keep]

    def preprocess_gpu():
        return proc.transform(gpu_tensor).unsqueeze(0)

    def single_engine():
        return engines[0](ready)

    def serial_engines():
        # 预处理只做一次，各引擎共用同一份网络输入；每个提示的结果都保留，与
        # benchmark_prompt_batch.py的serial_prompts行为一致。
        return [postprocess(engine(ready)) for engine in engines]

    per_engine = [timed(lambda engine=engine: engine(ready), a.warmup, a.repeats) for engine in engines]
    report = {'engines': [str(p) for p in a.engine], 'count': len(engines),
              'gpu': torch.cuda.get_device_name(), 'image': str(path),
              'input_size': list(image.size), 'warmup': a.warmup, 'repeats': a.repeats,
              'timing': {'preprocess_from_gpu_uint8_tensor': timed(preprocess_gpu, a.warmup, a.repeats),
                         'single_engine_forward': timed(single_engine, a.warmup, a.repeats),
                         'serial_all_engines_with_postprocess': timed(serial_engines, a.warmup, a.repeats)},
              'per_engine_forward': per_engine,
              'note': '各引擎共用一次预处理；每提示结果保留，与PyTorch的serial_prompts一致。'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, action='append', required=True,
                   help='按提示顺序给出引擎，可重复')
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--output', type=Path,
                   default=Path(__file__).resolve().parent / 'tests/output/latency_stages/engine_serial_report.json')
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    main(a)
