"""Export random-weight ONNX variants to measure the capacity/window latency curve (Phase 4).

Run with PYTHONPATH=D:/tmp/onnx39 and the training venv (CPU-only torch export):
  PYTHONPATH="D:/tmp/onnx39" /d/tmp/gtsrun/venv/Scripts/python.exe \
    research/singtech/frame/make_bench_onnx.py --out-dir E:/project/GTSinger/models/v2_phase4/bench
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from model import FrameTechExport, FrameTechNet  # noqa: E402

CONFIGS = [
    ('h160_b7_t282', dict(hidden=160, dilations=(1, 1, 2, 4, 8, 16, 32)), 282, False),
    ('h160_b7_t282_dspv2', dict(hidden=160, dilations=(1, 1, 2, 4, 8, 16, 32)), 282, True),
    ('h160_b7_t376', dict(hidden=160, dilations=(1, 1, 2, 4, 8, 16, 32)), 376, False),
    ('h192_b7_t282', dict(hidden=192, dilations=(1, 1, 2, 4, 8, 16, 32)), 282, False),
    ('h224_b7_t282', dict(hidden=224, dilations=(1, 1, 2, 4, 8, 16, 32)), 282, False),
    ('h192_b7_t376', dict(hidden=192, dilations=(1, 1, 2, 4, 8, 16, 32)), 376, False),
    ('h224_b7_t376', dict(hidden=224, dilations=(1, 1, 2, 4, 8, 16, 32)), 376, False),
    ('h160_b8_t512', dict(hidden=160, dilations=(1, 1, 2, 4, 8, 16, 32, 64)), 512, False),
    ('h192_b8_t512', dict(hidden=192, dilations=(1, 1, 2, 4, 8, 16, 32, 64)), 512, False),
    ('h224_b8_t512', dict(hidden=224, dilations=(1, 1, 2, 4, 8, 16, 32, 64)), 512, False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='E:/project/GTSinger/models/v2_phase4/bench')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(0)
    rows = []
    for name, kw, T, dspv2 in CONFIGS:
        net = FrameTechNet(dropout=0.0, note_dim=6, use_dsp_feats=True,
                           use_dsp_v2=dspv2, **kw).eval()
        wrapper = FrameTechExport(net).eval()
        mel = torch.randn(1, T, 80) * 1.5 - 2.5
        f0 = torch.where(torch.rand(1, T) > 0.1, torch.rand(1, T) * 400 + 100,
                         torch.zeros(1, T))
        note = torch.rand(1, T, 6)
        inputs = (mel, f0, note)
        out_path = os.path.join(args.out_dir, name + '.onnx')
        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, *xs):
                return self.m(*xs)

        torch.onnx.export(Wrap(wrapper).eval(), inputs, out_path, input_names=['mel', 'f0_hz',
                          'note_feat'], output_names=['probs'], opset_version=17, dynamo=False)
        params = int(sum(p.numel() for p in net.parameters()))
        rows.append({'name': name, 'params': params, 'static_t': T,
                     'config': net.config, 'onnx': out_path,
                     'size': os.path.getsize(out_path)})
        print(f'{name}: params={params} T={T} size={os.path.getsize(out_path)}')
    with open(os.path.join(args.out_dir, 'variants.json'), 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2)


if __name__ == '__main__':
    main()
