# -*- coding: utf-8 -*-
import sys, os, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import yaml
from ultralytics.nn.tasks import DetectionModel

cfg = os.path.join(os.path.dirname(__file__), '..', 'configs', 'yolo26.yaml')
with open(cfg, 'r', encoding='utf-8') as f:
    d = yaml.safe_load(f)
d['scale'] = 'n'
m = DetectionModel(cfg=d, ch=3, nc=None, verbose=False)

def show(module, prefix=''):
    n = sum(p.numel() for p in module.parameters(recurse=False))
    total = sum(p.numel() for p in module.parameters())
    print(f"{prefix}{type(module).__name__:18s} own={n:8d} total={total:8d}")
    for name, child in module.named_children():
        show(child, prefix + f'  {name}.')

for i in [2, 6, 8, 22]:
    print(f'\n########## layer {i} ##########')
    show(m.model[i])
