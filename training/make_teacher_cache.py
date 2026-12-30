"""Generate teacher soft-label logit cache for the training split (Phase 2).

Outputs (aligned with frame_cache layout, [total_frames, 6] float16 logits):
  teacher_logits.f16         raw frame logits
  teacher_logits_phpool.f16  optional: logits averaged within true phoneme spans
  teacher_meta.json          checkpoint SHA-256, config, split, counts

Run from Tech-Recognition/:
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/make_teacher_cache.py \
    --ckpt E:/project/GTSinger/models/teacher_v2/best.pt \
    --out-dir E:/project/GTSinger/data/teacher_cache
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import Cache, MEL_PAD, split_indices  # noqa: E402
import teacher_utils as tu  # noqa: E402
import train_v2 as tv2  # noqa: E402


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def pool_by_phoneme(logits_item, ph_item):
    """Average logits within each phoneme run, expanded back to frames."""
    out = logits_item.copy()
    idx = np.flatnonzero(ph_item >= 0)
    if len(idx) == 0:
        return out
    vals = ph_item[idx]
    starts = np.r_[0, np.flatnonzero((vals[1:] != vals[:-1]) | (np.diff(idx) != 1)) + 1]
    ends = np.r_[starts[1:], len(idx)]
    for s, e in zip(starts, ends):
        pos = idx[s:e]
        mean_l = logits_item[pos].mean(axis=0, keepdims=True)
        out[pos] = mean_l
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--ckpt', default='E:/project/GTSinger/models/teacher_v2/best.pt')
    ap.add_argument('--out-dir', default='E:/project/GTSinger/data/teacher_cache')
    ap.add_argument('--split', default='train', choices=['train', 'val', 'test'])
    ap.add_argument('--batch-items', type=int, default=8)
    ap.add_argument('--note-mode', default='cache', choices=['cache', 'zeros'])
    ap.add_argument('--ph-mode', default='true', choices=['true', 'zeros'])
    ap.add_argument('--pool-phoneme', action='store_true')
    ap.add_argument('--ram-cache', action='store_true')
    ap.add_argument('--max-items', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    cache0 = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache0)
    idxs = {'train': train_idx, 'val': val_idx, 'test': test_idx}[args.split]
    if args.max_items:
        idxs = idxs[:args.max_items]
    total_frames = int(cache0.index['total_frames'])
    if args.ram_cache:
        cache = tv2.RamCacheView(cache0, idxs)
        # keep original global offsets from cache0 items
        orig_off = np.asarray([e['offset'] for e in cache0.items], dtype=np.int64)
        for i, e in enumerate(cache.items):
            e['_orig_offset'] = int(orig_off[i])
    else:
        cache = cache0
        for e in cache.items:
            e['_orig_offset'] = int(e['offset'])

    net, ck = tu.load_teacher(args.ckpt, device)
    print(f'[teacher-cache] loaded {args.ckpt} step={ck.get("step")} params='
          f'{sum(p.numel() for p in net.parameters())}', flush=True)

    path = os.path.join(args.out_dir, 'teacher_logits.f16')
    buf = np.memmap(path, dtype=np.float16, mode='w+', shape=(total_frames, 6))
    buf[:] = 0
    pbuf = None
    ppath = os.path.join(args.out_dir, 'teacher_logits_phpool.f16')
    if args.pool_phoneme:
        pbuf = np.memmap(ppath, dtype=np.float16, mode='w+', shape=(total_frames, 6))
        pbuf[:] = 0

    order = sorted(idxs, key=lambda i: cache.items[i]['frames'])

    def flush(batch):
        if not batch:
            return
        max_t = max(cache.items[i]['frames'] for i in batch)
        n = len(batch)
        mel = np.full((n, max_t, 80), MEL_PAD, dtype=np.float32)
        f0 = np.zeros((n, max_t), dtype=np.float32)
        phf = np.zeros((n, max_t, 5), dtype=np.float32)
        note = np.zeros((n, max_t, 3), dtype=np.float32)
        phs = []
        for b, ii in enumerate(batch):
            e = cache.items[ii]
            o, t = e['offset'], e['frames']
            mel[b, :t] = cache.mel[o:o + t]
            f0[b, :t] = cache.f0[o:o + t]
            ph = np.asarray(cache.ph[o:o + t], dtype=np.int32)
            ph[ph == 65535] = -1
            phs.append(ph)
            if args.ph_mode == 'true':
                phf[b, :t] = tu.ph_boundary_feats(ph)
            if args.note_mode != 'zeros' and cache.note is not None:
                note[b, :t] = cache.note[o:o + t]
        z = net(torch.from_numpy(mel).to(device), torch.from_numpy(f0).to(device),
                torch.from_numpy(phf).to(device), torch.from_numpy(note).to(device))
        z = z.float().cpu().numpy()
        for b, ii in enumerate(batch):
            e = cache.items[ii]
            t = e['frames']
            oo = e['_orig_offset']
            zi = z[b, :t].astype(np.float16)
            buf[oo:oo + t] = zi
            if pbuf is not None:
                pooled = pool_by_phoneme(z[b, :t].astype(np.float32), phs[b])
                pbuf[oo:oo + t] = pooled.astype(np.float16)

    batch = []
    done = 0
    for ii in order:
        batch.append(ii)
        if len(batch) >= args.batch_items:
            flush(batch)
            done += len(batch)
            batch = []
            if done % 2000 < args.batch_items:
                print(f'[teacher-cache] {done}/{len(order)} items elapsed={time.time() - t0:.0f}s',
                      flush=True)
    flush(batch)
    buf.flush()
    if pbuf is not None:
        pbuf.flush()
    meta = {
        'teacher_ckpt': os.path.abspath(args.ckpt),
        'teacher_ckpt_sha256': sha256_file(args.ckpt),
        'teacher_step': ck.get('step'),
        'teacher_config': ck.get('config'),
        'split': args.split,
        'n_items': len(idxs),
        'total_frames': total_frames,
        'note_mode': args.note_mode,
        'ph_mode': args.ph_mode,
        'phoneme_pooled': bool(args.pool_phoneme),
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, 'teacher_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'[teacher-cache] wrote {path} and meta in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
