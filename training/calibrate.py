"""Fit per-class scale + bias so the fixed 0.8 plugin threshold lands on the
validation-optimal F1 operating point.

Raw logits z are mapped with  p' = sigmoid(scale * z + bias):
  * `scale` is a temperature-scaling factor fit by minimizing validation NLL;
  * `bias` shifts the logit-optimal F1 threshold l* so that sigmoid(mapped) = 0.8.

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/calibrate.py \
    --ckpt data/frame_model/best.pt --out data/frame_model/calibration.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import Cache, TECH_NAMES, load_metadata, resolve_metadata_path, split_indices  # noqa: E402
from evaluate import (  # noqa: E402
    apply_calibration, collect_logits, evaluate_outputs, load_net, print_metrics,
)


def fit_class_transform(y, z, target_threshold=0.8):
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return 1.0, 0.0, 0.0, 0.0

    def nll(a):
        az = a * z
        return float(np.mean(np.logaddexp(0.0, az) - y * az))

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method='bounded',
                          options={'xatol': 1e-4})
    a = float(res.x)
    order = np.argsort(-z, kind='mergesort')
    zs = z[order]
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    fn = float(ys.sum()) - tp
    f1 = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1e-12)
    last = np.r_[zs[1:] != zs[:-1], True]
    idx = np.flatnonzero(last)
    j = idx[int(np.argmax(f1[idx]))]
    lstar = float(zs[j])
    best_f1 = float(f1[j])
    target_logit = float(np.log(target_threshold / (1.0 - target_threshold)))
    b = target_logit - a * lstar
    return a, b, lstar, best_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='data/frame_cache')
    ap.add_argument('--ckpt', default='data/frame_model/best.pt')
    ap.add_argument('--metadata', default='')
    ap.add_argument('--fit-split', default='val', choices=['val', 'train'])
    ap.add_argument('--threshold', type=float, default=0.8)
    ap.add_argument('--out', default='data/frame_model/calibration.json')
    ap.add_argument('--batch-items', type=int, default=16)
    ap.add_argument('--note-mode', default='cache', choices=['cache', 'zeros', 'phoneme', 'fallback'])
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    fit_idx = val_idx if args.fit_split == 'val' else train_idx
    meta_path = resolve_metadata_path(cache, args.metadata)
    meta = load_metadata(meta_path) if meta_path else {}
    net, ck = load_net(args.ckpt, device)
    outputs = collect_logits(net, cache, fit_idx, device, batch_items=args.batch_items,
                             note_mode=args.note_mode)

    # flatten valid frame logits/labels for fitting
    zs, ys = [], []
    for ii in fit_idx:
        e = cache.items[ii]
        o, t = e['offset'], e['frames']
        valid = cache.valid[o:o + t] > 0
        if valid.any():
            zs.append(outputs[ii][valid])
            ys.append(cache.labels[o:o + t][valid])
    z = np.concatenate(zs, axis=0).astype(np.float64)
    y = np.concatenate(ys, axis=0).astype(np.float64)

    scale, bias, raw_thr, raw_f1 = [], [], [], []
    for c, name in enumerate(TECH_NAMES):
        a, b, lstar, bf1 = fit_class_transform(y[:, c], z[:, c], args.threshold)
        scale.append(a)
        bias.append(b)
        raw_thr.append(float(1.0 / (1.0 + np.exp(-lstar))))
        raw_f1.append(bf1)
        print(f'[cal] {name:11s} scale={a:.4f} bias={b:+.4f} '
              f'raw_thr={raw_thr[-1]:.4f} val_best_f1={bf1:.4f}')

    cal = {
        'fit_split': args.fit_split,
        'fit_note_mode': args.note_mode,
        'threshold': args.threshold,
        'classes': TECH_NAMES,
        'scale': [round(a, 6) for a in scale],
        'bias': [round(b, 6) for b in bias],
        'raw_threshold_prob': [round(t, 6) for t in raw_thr],
        'raw_val_best_f1': [round(f, 6) for f in raw_f1],
        'ckpt_step': ck.get('step'),
    }
    before = evaluate_outputs(cache, outputs, fit_idx, meta,
                              threshold=args.threshold, cal=None, include_groups=False)
    after = evaluate_outputs(cache, outputs, fit_idx, meta,
                             threshold=args.threshold, cal=cal, include_groups=False)
    cal['fit_metrics_before'] = {
        'frame_macro_f1': before['frame'].get('macro_f1'),
        'phoneme_macro_f1': before['phoneme'].get('macro_f1'),
    }
    cal['fit_metrics_after'] = {
        'frame_macro_f1': after['frame'].get('macro_f1'),
        'phoneme_macro_f1': after['phoneme'].get('macro_f1'),
    }
    print(f"[cal] {args.fit_split} frame macro-F1: {before['frame'].get('macro_f1')} -> "
          f"{after['frame'].get('macro_f1')}; phoneme: {before['phoneme'].get('macro_f1')} -> "
          f"{after['phoneme'].get('macro_f1')}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(cal, f, indent=2)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
