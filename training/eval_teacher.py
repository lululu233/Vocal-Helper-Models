"""Calibrate + evaluate the offline teacher with the unified protocol.

Runs teacher inference on val (fit per-class scale/bias so 0.8 lands on val-optimal F1)
and on test (frame/phoneme dual caliber + oracle boundary smoothing + groups), saving
metrics JSON. Used to quantify the offline/paper-caliber gap vs v1.0.0.

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/eval_teacher.py \
    --ckpt E:/project/GTSinger/models/teacher_v2/best.pt \
    --out-dir E:/project/GTSinger/models/teacher_v2 --split test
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
from evaluate import print_metrics  # noqa: E402
from eval_protocol import evaluate_protocol  # noqa: E402
import teacher_utils as tu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--split', default='test', choices=['val', 'test'])
    ap.add_argument('--threshold', type=float, default=0.8)
    ap.add_argument('--batch-items', type=int, default=8)
    ap.add_argument('--note-mode', default='cache', choices=['cache', 'zeros'])
    ap.add_argument('--refit-calibration', action='store_true')
    ap.add_argument('--reuse-val-probs', default='')
    ap.add_argument('--reuse-test-probs', default='')
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    meta_path = resolve_metadata_path(cache)
    meta = load_metadata(meta_path) if meta_path else {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net, ck = tu.load_teacher(args.ckpt, device)
    print(f'[eval-teacher] ckpt step={ck.get("step")} params='
          f'{sum(p.numel() for p in net.parameters())} note_mode={args.note_mode}', flush=True)

    cal_path = os.path.join(out_dir, 'calibration_teacher.json')
    if os.path.exists(cal_path) and not args.refit_calibration:
        with open(cal_path, encoding='utf-8') as f:
            cal = json.load(f)
        print(f'[eval-teacher] loaded existing calibration {cal_path}', flush=True)
    else:
        t1 = time.time()
        val_out = tu.collect_teacher_logits(net, cache, val_idx, device,
                                            batch_items=args.batch_items, note_mode=args.note_mode)
        zs, ys = [], []
        for ii in val_idx:
            e = cache.items[ii]
            o, t = e['offset'], e['frames']
            valid = cache.valid[o:o + t] > 0
            if valid.any():
                zs.append(val_out[ii][valid])
                ys.append(cache.labels[o:o + t][valid])
        z = np.concatenate(zs, axis=0).astype(np.float64)
        y = np.concatenate(ys, axis=0).astype(np.float64)
        scale, bias, raw_thr, raw_f1 = [], [], [], []
        for c, name in enumerate(TECH_NAMES):
            a, b, lstar, bf1 = fit_class_transform(y[:, c], z[:, c], args.threshold)
            scale.append(round(a, 6))
            bias.append(round(b, 6))
            raw_thr.append(round(float(1.0 / (1.0 + np.exp(-lstar))), 6))
            raw_f1.append(round(bf1, 6))
            print(f'[cal] {name:11s} scale={a:.4f} bias={b:+.4f} raw_thr={raw_thr[-1]:.4f} '
                  f'val_best_f1={bf1:.4f}', flush=True)
        cal = {
            'fit_split': 'val', 'fit_note_mode': args.note_mode, 'threshold': args.threshold,
            'classes': TECH_NAMES, 'scale': scale, 'bias': bias,
            'raw_threshold_prob': raw_thr, 'raw_val_best_f1': raw_f1,
            'ckpt_step': ck.get('step'), 'arch': 'offline_teacher',
        }
        with open(cal_path, 'w', encoding='utf-8') as f:
            json.dump(cal, f, indent=2)
        print(f'[eval-teacher] calibration fit in {time.time() - t1:.1f}s -> {cal_path}',
              flush=True)

    idxs = test_idx if args.split == 'test' else val_idx
    t2 = time.time()
    outputs = tu.collect_teacher_logits(net, cache, idxs, device,
                                        batch_items=args.batch_items, note_mode=args.note_mode)
    print(f'[eval-teacher] collected {len(outputs)} items in {time.time() - t2:.1f}s', flush=True)
    metrics = evaluate_protocol(cache, outputs, idxs, meta, threshold=args.threshold, cal=cal)
    metrics['split'] = args.split
    metrics['note_mode'] = args.note_mode
    metrics['calibration'] = cal
    metrics['ckpt'] = args.ckpt
    metrics['ckpt_step'] = ck.get('step')
    metrics['teacher_params'] = int(sum(p.numel() for p in net.parameters()))
    metrics['teacher_config'] = ck.get('config')
    metrics['elapsed_s'] = round(time.time() - t0, 1)
    print_metrics(metrics, title=f'teacher {args.note_mode}')
    o = metrics['frame_oracle_phon_smooth']
    print(f"-- oracle phoneme-boundary smoothed frame: macro-F1={o['macro_f1']:.3f} "
          f"AP={o['macro_ap']:.3f} AUC={o['macro_auc']:.3f} --")
    out = os.path.join(out_dir, f'metrics_{args.split}_teacher_{args.note_mode}.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print('wrote', out, f'({metrics["elapsed_s"]}s)')


if __name__ == '__main__':
    main()
