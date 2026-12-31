"""Precompute phoneme-boundary supervision targets from cache.ph (Plan B).

Writes `boundary_targets.f16` [total_frames, 6] float16 in the same global item
layout as the frame cache (same memmap alignment as teacher logits), channels:
  [is_boundary, progress, remaining, in_phoneme, edge_distance, log_duration]
`is_boundary` = ph[t] != ph[t-1] (outside = 65535, item start has prev outside);
progress/remaining/in_phoneme/edge_distance/log_duration are computed over the
true phoneme run lengths (same definition as teacher_utils.ph_boundary_feats).

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/make_boundary_targets.py \
    --cache-dir E:/project/GTSinger/data/frame_cache
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import Cache  # noqa: E402

BOUNDARY_NAMES = [
    'is_boundary', 'progress', 'remaining', 'in_phoneme', 'edge_distance', 'log_duration',
]


def boundary_targets_full(ph):
    """ph: uint16/int array [T] with 65535 or -1 outside -> float32 [T, 6]."""
    ph = np.asarray(ph, dtype=np.int32).copy()
    ph[ph == 65535] = -1
    ph[ph < 0] = -1
    T = len(ph)
    out = np.zeros((T, 6), dtype=np.float32)
    if T == 0:
        return out
    prev = np.empty(T, dtype=np.int32)
    prev[0] = -1
    prev[1:] = ph[:-1]
    out[:, 0] = (ph != prev).astype(np.float32)
    change = np.r_[True, ph[1:] != ph[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], T]
    for s, e in zip(starts, ends):
        if ph[s] < 0:
            continue
        n = int(e - s)
        prog = (np.arange(n, dtype=np.float32) + 0.5) / n
        out[s:e, 1] = prog
        out[s:e, 2] = 1.0 - prog
        out[s:e, 3] = 1.0
        out[s:e, 4] = np.minimum(prog, 1.0 - prog)
        out[s:e, 5] = float(np.clip(np.log(max(n, 1) / 20.0) / 2.0, -1.0, 1.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--out', default='')
    ap.add_argument('--max-items', type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    cache = Cache(args.cache_dir)
    total = int(cache.index['total_frames'])
    out_path = args.out or os.path.join(args.cache_dir, 'boundary_targets.f16')
    buf = np.memmap(out_path, dtype=np.float16, mode='w+', shape=(total, 6))
    buf[:] = 0
    items = cache.items[:args.max_items] if args.max_items else cache.items
    split_stats = {}
    for k, e in enumerate(items):
        o, T = int(e['offset']), int(e['frames'])
        ph = cache.ph[o:o + T]
        tgt = boundary_targets_full(ph)
        buf[o:o + T] = tgt.astype(np.float16)
        sp = e.get('split', 'unknown')
        st = split_stats.setdefault(sp, {'items': 0, 'frames': 0, 'sum': np.zeros(7, np.float64)})
        st['items'] += 1
        st['frames'] += T
        st['sum'][:6] += tgt.sum(axis=0)
        st['sum'][6] += float((tgt[:, 3] > 0).sum())
        if (k + 1) % 5000 == 0:
            print(f'[boundary-targets] {k + 1}/{len(items)} elapsed={time.time() - t0:.0f}s',
                  flush=True)
    buf.flush()
    del buf
    meta = {
        'path': os.path.abspath(out_path),
        'total_frames': total,
        'names': BOUNDARY_NAMES,
        'definition': {
            'is_boundary': 'ph[t] != ph[t-1], outside=65535, item start prev=outside',
            'progress': '(pos+0.5)/run_len within true phoneme run',
            'remaining': '1 - progress',
            'in_phoneme': '1.0 inside a phoneme run else 0',
            'edge_distance': 'min(progress, remaining)',
            'log_duration': 'clip(log(max(run_len,1)/20)/2, -1, 1)',
        },
        'split_stats': {},
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
    }
    for sp, st in split_stats.items():
        nf = max(st['frames'], 1)
        s = st['sum']
        meta['split_stats'][sp] = {
            'items': st['items'], 'frames': st['frames'],
            'boundary_rate': round(float(s[0] / nf), 5),
            'in_phoneme_rate': round(float(s[3] / nf), 5),
            'mean_progress_in_ph': round(float(s[1] / nf), 4),
            'mean_edge_in_ph': round(float(s[4] / nf), 4),
        }
    with open(os.path.join(os.path.dirname(os.path.abspath(out_path)),
                           'boundary_targets_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'[boundary-targets] wrote {out_path} ({os.path.getsize(out_path)} B) '
          f'in {time.time() - t0:.0f}s', flush=True)
    print(json.dumps(meta['split_stats'], indent=2), flush=True)


if __name__ == '__main__':
    main()
