"""Export the trained frame-level model to plugin-contract ONNX.

Contract (docs/TECH-MODEL.md):
  inputs : mel [1, T, 80] float32 (log10 mel), f0_hz [1, T] float32 (0 = unvoiced),
           optional note_feat [1, T, 3] float32 (note progress, remaining, in_note)
  output : probs [1, T, 6] float32, order [breathe, pharyngeal, vibrato, glissando, mix, falsetto]

Requires the `onnx` python package on PYTHONPATH for torch.onnx.export.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from model import FrameTechExport, FrameTechNet, TECH_NAMES  # noqa: E402
from evaluate import build_net_from_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='data/frame_model/best.pt')
    ap.add_argument('--out', default='data/frame_model/tech_recognition.onnx')
    ap.add_argument('--calibration', default='',
                    help='optional calibration.json (scale/bias) from calibrate.py')
    ap.add_argument('--static-t', type=int, default=0,
                    help='export with a fixed window T (e.g. 376); 0 = dynamic T')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    net = build_net_from_config(ckpt['config'])
    net.set_norm(ckpt['mel_mean'], ckpt['mel_std'])
    net.load_state_dict(ckpt['model'])
    net.eval()
    scale, bias, cal = None, None, None
    cal_path = args.calibration
    if not cal_path:
        default_cal = os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), 'calibration.json')
        if os.path.exists(default_cal):
            cal_path = default_cal
    if cal_path and os.path.exists(cal_path):
        with open(cal_path, encoding='utf-8') as f:
            cal = json.load(f)
        scale = cal.get('scale')
        bias = cal.get('bias')
        print('using calibration', cal_path)
    wrapper = FrameTechExport(net, scale=scale, bias=bias).eval()

    rng = np.random.default_rng(1234)
    test_t = args.static_t if args.static_t > 0 else 188
    mel_np = (rng.standard_normal((1, test_t, 80)) * 1.5 - 2.5).astype(np.float32)
    f0_np = np.where(rng.random((1, test_t)) > 0.1,
                     rng.uniform(100, 500, (1, test_t)), 0.0).astype(np.float32)
    note_dim = int(getattr(net, 'note_dim', 0))
    inputs = [torch.from_numpy(mel_np), torch.from_numpy(f0_np)]
    input_names = ['mel', 'f0_hz']
    dynamic_axes = {'mel': {1: 'T'}, 'f0_hz': {1: 'T'}, 'probs': {1: 'T'}}
    arrays = {'mel': mel_np, 'f0': f0_np}
    if note_dim > 0:
        note_np = rng.uniform(0.0, 1.0, (1, test_t, note_dim)).astype(np.float32)
        note_np[..., 2] = (rng.random((1, test_t)) > 0.2).astype(np.float32)
        inputs.append(torch.from_numpy(note_np))
        input_names.append('note_feat')
        dynamic_axes['note_feat'] = {1: 'T'}
        arrays['note_feat'] = note_np
    with torch.no_grad():
        ref = wrapper(*inputs).numpy()
    if args.static_t > 0:
        dynamic_axes = {}
    arrays['probs'] = ref
    np.savez(os.path.join(os.path.dirname(os.path.abspath(args.out)), 'onnx_ref_inputs.npz'),
             **arrays)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *xs):
            return self.m(*xs)

    w = Wrap(wrapper).eval()
    torch.onnx.export(
        w,
        tuple(inputs),
        args.out,
        input_names=input_names,
        output_names=['probs'],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )
    meta = {
        'classes': TECH_NAMES,
        'step': ckpt.get('step'),
        'val_metrics': ckpt.get('val_metrics'),
        'config': ckpt.get('config'),
        'model_params': int(sum(p.numel() for p in net.parameters())),
        'static_t': int(args.static_t),
        'calibration': cal,
        'lookahead_frames': int(getattr(net, 'lookahead', 0)),
        'output_delay_ms': round(float(getattr(net, 'lookahead', 0)) * 128.0 / 24000.0 * 1000.0, 2),
        'boundary_branch': bool(int(getattr(net, 'boundary_dim', 0)) > 0),
        'arch': str(net.config.get('arch', 'frame_tech') if hasattr(net, 'config') else 'frame_tech'),
    }
    with open(os.path.join(os.path.dirname(os.path.abspath(args.out)), 'model_meta.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print('exported', args.out, os.path.getsize(args.out), 'bytes', 'inputs', input_names,
          'static_t', args.static_t)
    print('torch probs sample', ref[0, -1].round(4).tolist())


if __name__ == '__main__':
    main()
