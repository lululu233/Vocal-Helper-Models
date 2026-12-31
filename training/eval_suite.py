"""One-shot calibrate + ON/OFF/fallback test evaluation for a student checkpoint.

Fits val per-class calibration (same recipe as calibrate.py) then evaluates the test
split in note_mode cache (ON) / zeros (OFF) / fallback, writing v1.0.0-compatible
metrics JSONs and a compact summary.

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/eval_suite.py \
    --ckpt .../best.pt --out-dir ... --tag p1_aug_ema
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import Cache, TECH_NAMES, load_metadata, resolve_metadata_path, split_indices  # noqa: E402
from calibrate import fit_class_transform  # noqa: E402
from evaluate import (  # noqa: E402
    collect_logits, evaluate_outputs, load_net, print_metrics,
)


def fit_calibration(net, cache, val_idx, device, threshold=0.8, note_mode='cache',
                    boundary_mode='pred'):
    outputs = collect_logits(net, cache, val_idx, device, batch_items=16,
                             note_mode=note_mode, boundary_mode=boundary_mode)
    zs, ys = [], []
    for ii in val_idx:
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
        a, b, lstar, bf1 = fit_class_transform(y[:, c], z[:, c], threshold)
        scale.append(round(a, 6))
        bias.append(round(b, 6))
        raw_thr.append(round(float(1.0 / (1.0 + np.exp(-lstar))), 6))
        raw_f1.append(round(bf1, 6))
    return {
        'fit_split': 'val', 'fit_note_mode': note_mode, 'threshold': threshold,
        'classes': TECH_NAMES, 'scale': scale, 'bias': bias,
        'raw_threshold_prob': raw_thr, 'raw_val_best_f1': raw_f1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--metadata', default='')
    ap.add_argument('--threshold', type=float, default=0.8)
    ap.add_argument('--modes', default='cache,zeros,fallback')
    ap.add_argument('--note-mode', default='cache',
                    choices=['cache', 'zeros', 'phoneme', 'fallback'])
    ap.add_argument('--boundary-mode', default='pred', choices=['pred', 'true'])
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--calibration-out', default='')
    ap.add_argument('--reuse-calibration', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    meta_path = resolve_metadata_path(cache, args.metadata)
    meta = load_metadata(meta_path) if meta_path else {}
    net, ck = load_net(args.ckpt, device)
    cal_path = args.calibration_out or os.path.join(args.out_dir, 'calibration.json')
    if args.reuse_calibration and os.path.exists(cal_path):
        with open(cal_path, encoding='utf-8') as f:
            cal = json.load(f)
    else:
        t1 = time.time()
        cal = fit_calibration(net, cache, val_idx, device, args.threshold, 'cache',
                              args.boundary_mode)
        cal['ckpt_step'] = ck.get('step')
        with open(cal_path, 'w', encoding='utf-8') as f:
            json.dump(cal, f, indent=2)
        print(f'[suite] calibration fit in {time.time() - t1:.1f}s -> {cal_path}', flush=True)

    idxs = test_idx if args.split == 'test' else val_idx
    mode_name = {'cache': 'on', 'zeros': 'off', 'fallback': 'fallback',
                 'phoneme': 'phoneme'}
    summary = {'ckpt': args.ckpt, 'step': ck.get('step'), 'threshold': args.threshold,
               'boundary_mode': args.boundary_mode, 'calibration': cal, 'modes': {}}
    for mode in [m.strip() for m in args.modes.split(',') if m.strip()]:
        t2 = time.time()
        outputs = collect_logits(net, cache, idxs, device, batch_items=16, note_mode=mode,
                                 boundary_mode=args.boundary_mode)
        metrics = evaluate_outputs(cache, outputs, idxs, meta,
                                   threshold=args.threshold, cal=cal)
        metrics['split'] = args.split
        metrics['note_mode'] = mode
        metrics['boundary_mode'] = args.boundary_mode
        metrics['cache_dir'] = args.cache_dir
        metrics['metadata_path'] = meta_path
        metrics['calibration'] = cal
        metrics['ckpt'] = args.ckpt
        metrics['ckpt_step'] = ck.get('step')
        out = os.path.join(args.out_dir, f'metrics_{args.split}_{mode_name[mode]}.json')
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        fm = metrics['frame']
        pm = metrics['phoneme']
        summary['modes'][mode_name[mode]] = {
            'frame_f1': fm['macro_f1'], 'frame_ap': fm['macro_ap'],
            'frame_auc': fm['macro_auc'],
            'phoneme_f1': pm['macro_f1'], 'phoneme_ap': pm['macro_ap'],
            'phoneme_auc': pm['macro_auc'],
            'class_f1': {n: fm[n]['f1'] for n in TECH_NAMES},
            'class_ap': {n: fm[n]['ap'] for n in TECH_NAMES},
            'elapsed_s': round(time.time() - t2, 1),
        }
        print(f'[suite] {mode_name[mode]}: frame F1={fm["macro_f1"]} AP={fm["macro_ap"]} '
              f'AUC={fm["macro_auc"]} | phon F1={pm["macro_f1"]} '
              f'({time.time() - t2:.0f}s)', flush=True)
    summary['total_s'] = round(time.time() - t0, 1)
    with open(os.path.join(args.out_dir, f'summary_{args.split}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('[suite] wrote', os.path.join(args.out_dir, f'summary_{args.split}.json'),
          f'({summary["total_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
