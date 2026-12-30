"""Warm-start expand a trained FrameTechNet checkpoint to a wider hidden size.

Copies old channel weights into the first C channels and zero-initialises the new
channels (approximate function preservation for net2net-style warm start).

Usage:
  /d/tmp/gtsrun/venv/Scripts/python.exe expand_hidden_ckpt.py \
    --src best.pt --dst expanded.pt --hidden 192
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from model import FrameTechNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--hidden', type=int, required=True)
    args = ap.parse_args()
    ck = torch.load(args.src, map_location='cpu', weights_only=True)
    cfg = dict(ck['config'])
    if cfg.get('use_dsp_v2') and 'use_dsp_v2' not in cfg:
        cfg['use_dsp_v2'] = False
    old_h = int(cfg['hidden'])
    old_sd = ck['model']
    cfg['hidden'] = args.hidden
    dst_net = FrameTechNet(**cfg)
    new_sd = dst_net.state_dict()
    h_new = args.hidden

    def copy_prefix(dst, src, dim, n_old):
        # copy along channel/sub-channel dimension
        sl = [slice(None)] * src.ndim
        sl[dim] = slice(0, n_old)
        dst[tuple(sl)] = src

    for k, nv in new_sd.items():
        if k not in old_sd:
            continue
        ov = old_sd[k]
        if nv.shape == ov.shape:
            new_sd[k] = ov.clone()
            continue
        if k.endswith('in_proj.weight'):
            new_sd[k][:old_h] = ov
        elif k.endswith('in_proj.bias'):
            new_sd[k][:old_h] = ov
        elif k.endswith('dw.weight'):
            new_sd[k][:old_h] = ov
        elif k.endswith('dw.bias'):
            new_sd[k][:old_h] = ov
        elif k.endswith('pw.weight'):
            # GLU: rows [0:H] gate, [H:2H] value
            new_sd[k][:old_h, :old_h] = ov[:old_h, :old_h]
            new_sd[k][h_new:h_new + old_h, :old_h] = ov[old_h:2 * old_h, :old_h]
        elif k.endswith('pw.bias'):
            new_sd[k][:old_h] = ov[:old_h]
            new_sd[k][h_new:h_new + old_h] = ov[old_h:2 * old_h]
        elif k.endswith('proj.weight'):
            new_sd[k][:old_h, :old_h] = ov
        elif k.endswith('proj.bias'):
            new_sd[k][:old_h] = ov
        elif k.endswith('norm.weight') or k.endswith('norm.bias'):
            new_sd[k][:old_h] = ov
            if k.endswith('norm.weight'):
                # compensate LayerNorm variance scaling from zero channels
                new_sd[k][:old_h] = ov * (old_h / h_new) ** 0.5
                new_sd[k][old_h:] = 0.0
            else:
                new_sd[k][old_h:] = 0.0
        elif k == 'head.weight':
            new_sd[k][:, :old_h] = ov
        elif k == 'head.bias':
            new_sd[k] = ov.clone()
        else:
            print('WARN unhandled', k, ov.shape, nv.shape)
    dst_net.load_state_dict(new_sd)
    out = {
        'model': dst_net.state_dict(),
        'config': dst_net.config,
        'mel_mean': ck['mel_mean'],
        'mel_std': ck['mel_std'],
        'step': ck.get('step'),
        'val_metrics': {},
        'label_rates': ck.get('label_rates'),
        'train_args': {'expanded_from': args.src, 'from_hidden': old_h},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(out, args.dst)
    print('wrote', args.dst, 'config', dst_net.config,
          'params', sum(p.numel() for p in dst_net.parameters()))


if __name__ == '__main__':
    main()
