"""Fit per-class scale/bias on val with group-balanced (or uniform/song) weights.

The uniform-val calibration is biased by the val group mix (Mixed_Voice_and_Falsetto
items dominate val frames); the test set and typical multi-technique usage sample the
5 technique groups more evenly. Reweighting val frames so each technique group carries
equal total weight (metadata only, no test labels) aligns the fixed 0.8 operating point
better while leaving AP/AUC unchanged (per-class monotonic transform).

Usage:
  /d/tmp/gtsrun/venv/Scripts/python.exe calibrate_group.py \
    --ckpt best.pt --out calibration_group.json --balance group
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
from common import Cache, TECH_NAMES, split_indices  # noqa: E402
from evaluate import apply_calibration, collect_logits, load_net  # noqa: E402
from train_v2 import average_precision, compute_metrics, roc_auc  # noqa: E402


def weighted_fit(y, z, w, target_threshold=0.8):
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return 1.0, 0.0, 0.0, 0.0

    def nll(a):
        az = a * z
        return float(np.average(np.logaddexp(0.0, az) - y * az, weights=w))

    a = float(minimize_scalar(nll, bounds=(0.25, 4.0), method='bounded',
                              options={'xatol': 1e-4}).x)
    order = np.argsort(-z, kind='mergesort')
    zs = z[order]
    ys = y[order]
    ws = w[order]
    tp = np.cumsum(ws * ys)
    fp = np.cumsum(ws * (1.0 - ys))
    fn = float((ws * ys).sum()) - tp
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
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fit-split', default='val', choices=['val', 'train'])
    ap.add_argument('--threshold', type=float, default=0.8)
    ap.add_argument('--note-mode', default='cache', choices=['cache', 'zeros', 'fallback'])
    ap.add_argument('--boundary-mode', default='pred', choices=['pred', 'true'])
    ap.add_argument('--balance', default='group', choices=['group', 'song', 'uniform'])
    ap.add_argument('--batch-items', type=int, default=16)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    fit_idx = val_idx if args.fit_split == 'val' else train_idx
    net, ck = load_net(args.ckpt, device)
    outputs = collect_logits(net, cache, fit_idx, device, batch_items=args.batch_items,
                             note_mode=args.note_mode, boundary_mode=args.boundary_mode)
    zs, ys, tags = [], [], []
    for ii in fit_idx:
        e = cache.items[ii]
        o, t = e['offset'], e['frames']
        valid = cache.valid[o:o + t] > 0
        n = int(valid.sum())
        if not n:
            continue
        zs.append(outputs[ii][valid])
        ys.append(cache.labels[o:o + t][valid])
        if args.balance == 'group':
            tags.append(np.full(n, e.get('group', ''), dtype=object))
        elif args.balance == 'song':
            tags.append(np.full(n, e.get('song', ''), dtype=object))
        else:
            tags.append(np.zeros(n, dtype=np.int64))
    z = np.concatenate(zs, axis=0).astype(np.float64)
    y = np.concatenate(ys, axis=0).astype(np.float64)
    tags = np.concatenate(tags)
    uniq = sorted(set(tags.tolist()), key=lambda x: str(x))
    w = np.zeros(len(tags), dtype=np.float64)
    for u in uniq:
        m = tags == u
        w[m] = 1.0 / len(uniq) / max(int(m.sum()), 1)
    w *= len(w) / w.sum()

    scale, bias, raw_thr, raw_f1 = [], [], [], []
    for c, name in enumerate(TECH_NAMES):
        a, b, lstar, bf1 = weighted_fit(y[:, c], z[:, c], w, args.threshold)
        scale.append(round(a, 6))
        bias.append(round(b, 6))
        raw_thr.append(round(float(1.0 / (1.0 + np.exp(-lstar))), 6))
        raw_f1.append(round(bf1, 6))
        print(f'[cal-{args.balance}] {name:11s} scale={a:.4f} bias={b:+.4f} '
              f'raw_thr={raw_thr[-1]:.4f} weighted_val_best_f1={bf1:.4f}', flush=True)

    cal = {
        'fit_split': args.fit_split,
        'fit_note_mode': args.note_mode,
        'fit_boundary_mode': args.boundary_mode,
        'balance': args.balance,
        'threshold': args.threshold,
        'classes': TECH_NAMES,
        'scale': scale,
        'bias': bias,
        'raw_threshold_prob': raw_thr,
        'raw_val_best_f1': raw_f1,
        'ckpt_step': ck.get('step'),
        'n_fit_frames': int(len(y)),
        'n_groups': int(len(uniq)),
    }
    # unweighted frame metrics before/after for reference
    before = compute_metrics([y], [1.0 / (1.0 + np.exp(-z))], threshold=args.threshold)
    after = compute_metrics([y], [apply_calibration(z.astype(np.float32), cal)],
                            threshold=args.threshold)
    cal['fit_metrics_before'] = {
        'frame_macro_f1': before['macro_f1'], 'frame_macro_ap': before['macro_ap'],
        'frame_macro_auc': before['macro_auc'],
    }
    cal['fit_metrics_after'] = {
        'frame_macro_f1': after['macro_f1'], 'frame_macro_ap': after['macro_ap'],
        'frame_macro_auc': after['macro_auc'],
    }
    print(f"[cal-{args.balance}] {args.fit_split} frame macro-F1 (unweighted): "
          f"{before['macro_f1']} -> {after['macro_f1']} (AP {after['macro_ap']})", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(cal, f, indent=2)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
