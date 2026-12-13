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
m.eval()
print('==== scale n total params', sum(p.numel() for p in m.parameters()))
print('model len', len(m.model))
for i, layer in enumerate(m.model):
    n = sum(p.numel() for p in layer.parameters())
    print(i, type(layer).__name__, n)
print('strides', m.stride.tolist())
