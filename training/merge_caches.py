"""Merge partial/language feature caches into one cache with global train/val/test splits.

Each input cache was written by prepare_cache.py (mel/f0/labels/valid/ph/note +
index.json). Entries are compacted (stride gaps removed) and global splits are
assigned with the same deterministic rule as prepare_cache.py.

Run from Tech-Recognition/:
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/merge_caches.py \
    --cache-dirs E:/project/GTSinger/data/cache_part6,E:/project/GTSinger/data/cache_part3 \
    --metadata E:/project/GTSinger/raw/meta/metadata_all.json \
    --out-dir E:/project/GTSinger/data/frame_cache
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
from prepare_cache import HOP, N_MELS, SR, TECH_KEYS, assign_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dirs', required=True)
    ap.add_argument('--metadata', default='E:/project/GTSinger/raw/meta/metadata_all.json')
    ap.add_argument('--raw-root', default='E:/project/GTSinger/processed/gtsinger')
    ap.add_argument('--out-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--test-per-singer', type=int, default=5)
    ap.add_argument('--val-frac', type=float, default=0.08)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dirs = [d.strip() for d in args.cache_dirs.split(',') if d.strip()]
    t0 = time.time()

    entries = []
    seen = set()
    for d in dirs:
        with open(os.path.join(d, 'index.json'), encoding='utf-8') as f:
            idx = json.load(f)
        for e in idx['items']:
            if e.get('frames', 0) <= 0:
                continue
            if e['name'] in seen:
                print('duplicate item skipped:', e['name'], flush=True)
                continue
            seen.add(e['name'])
            row = {k: e[k] for k in ('name', 'song', 'singer', 'group', 'subgroup',
                                     'language', 'wav_rel', 'frames') if k in e}
            row['src_cache'] = d
            row['src_offset'] = int(e['offset'])
            row['split'] = 'train'
            entries.append(row)
    print(f'[merge] entries={len(entries)} from {len(dirs)} caches', flush=True)

    with open(args.metadata, encoding='utf-8') as f:
        meta = json.load(f)
    meta_names = {x['item_name'] for x in meta}
    missing = sorted(meta_names - seen)
    print(f'[merge] metadata items={len(meta_names)} missing={len(missing)}', flush=True)
    if missing:
        print('[merge] missing sample:', missing[:5], flush=True)

    rng = np.random.default_rng(args.seed)
    test_songs, val_songs = assign_splits(entries, rng, args.test_per_singer, args.val_frac)

    offset = 0
    for e in entries:
        e['offset'] = offset
        offset += e['frames']
    total = offset
    print(f'[merge] total_frames={total} ({total * HOP / SR / 3600:.2f} h)', flush=True)

    shapes = {
        'mel': (total, N_MELS),
        'f0': (total,),
        'labels': (total, 6),
        'valid': (total,),
        'ph': (total,),
        'note': (total, 3),
    }
    files = (
        ('mel.f16', np.float16, shapes['mel']),
        ('f0.f32', np.float32, shapes['f0']),
        ('labels.u8', np.uint8, shapes['labels']),
        ('valid.u8', np.uint8, shapes['valid']),
        ('ph.u16', np.uint16, shapes['ph']),
        ('note.f16', np.float16, shapes['note']),
    )
    dst = {}
    for fname, dtype, shape in files:
        path = os.path.join(args.out_dir, fname)
        mm = np.memmap(path, dtype=dtype, mode='w+', shape=shape)
        dst[fname] = mm
    srcs = {}
    for d in dirs:
        with open(os.path.join(d, 'index.json'), encoding='utf-8') as f:
            idx = json.load(f)
        n_total = idx['total_frames']
        srcs[d] = {
            'mel.f16': np.memmap(os.path.join(d, 'mel.f16'), dtype=np.float16, mode='r', shape=(n_total, N_MELS)),
            'f0.f32': np.memmap(os.path.join(d, 'f0.f32'), dtype=np.float32, mode='r', shape=(n_total,)),
            'labels.u8': np.memmap(os.path.join(d, 'labels.u8'), dtype=np.uint8, mode='r', shape=(n_total, 6)),
            'valid.u8': np.memmap(os.path.join(d, 'valid.u8'), dtype=np.uint8, mode='r', shape=(n_total,)),
            'ph.u16': np.memmap(os.path.join(d, 'ph.u16'), dtype=np.uint16, mode='r', shape=(n_total,)),
            'note.f16': np.memmap(os.path.join(d, 'note.f16'), dtype=np.float16, mode='r', shape=(n_total, 3)),
        }

    label_sum = np.zeros(6, dtype=np.float64)
    valid_total = 0.0
    t1 = time.time()
    for k, e in enumerate(entries):
        d = e['src_cache']
        so = e['src_offset']
        do = e['offset']
        T = e['frames']
        for fname, _, _ in files:
            dst[fname][do:do + T] = srcs[d][fname][so:so + T]
        lab = np.asarray(dst['labels.u8'][do:do + T])
        val = np.asarray(dst['valid.u8'][do:do + T]) > 0
        if val.any():
            label_sum += lab[val].astype(np.float64).sum(axis=0)
            valid_total += float(val.sum())
        if (k + 1) % 3000 == 0:
            print(f'[merge] copied {k + 1}/{len(entries)} ({time.time() - t1:.0f}s)', flush=True)
    for mm in dst.values():
        mm.flush()
    for src in srcs.values():
        for mm in src.values():
            del mm
    print(f'[merge] copy done in {time.time() - t1:.1f}s; valid={valid_total:.0f}', flush=True)
    rates = (label_sum / max(valid_total, 1)).tolist()
    print('[merge] positive frame rates:', np.round(rates, 5).tolist(), flush=True)

    # mel norm over sampled training valid frames
    mel_mm = dst['mel.f16']
    valid_mm = dst['valid.u8']
    sample_idx = []
    for e in entries:
        if e['split'] != 'train':
            continue
        step = max(1, e['frames'] // 8)
        sample_idx.extend(range(e['offset'], e['offset'] + e['frames'], step))
    sample_idx = np.asarray(sample_idx, dtype=np.int64)
    if len(sample_idx) > 200000:
        sel = rng.choice(len(sample_idx), size=200000, replace=False)
        sample_idx = sample_idx[sel]
    sample_idx = sample_idx[valid_mm[sample_idx] > 0]
    vals = np.asarray(mel_mm[sample_idx]).astype(np.float32)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0) + 1e-4
    print('[merge] mel mean/std bin0:', float(mean[0]), float(std[0]), flush=True)
    with open(os.path.join(args.out_dir, 'norm.json'), 'w', encoding='utf-8') as f:
        json.dump({'mel_mean': mean.tolist(), 'mel_std': std.tolist(), 'label_rates': rates}, f)

    split_counts = {}
    for sp in ('train', 'val', 'test'):
        es = [e for e in entries if e['split'] == sp]
        split_counts[sp] = {
            'items': len(es),
            'songs': len({e['song'] for e in es}),
            'hours': round(sum(e['frames'] for e in es) * HOP / SR / 3600, 2),
        }
    saved_items = [{k: v for k, v in e.items()
                    if k not in ('src_cache', 'src_offset')} for e in entries]
    with open(os.path.join(args.out_dir, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'items': saved_items,
            'val_songs': sorted(val_songs),
            'test_songs': sorted(test_songs),
            'total_frames': total,
            'used_frames': total,
            'tech_keys': TECH_KEYS,
            'metadata_path': os.path.abspath(args.metadata),
            'raw_root': os.path.abspath(args.raw_root),
            'split_summary': split_counts,
            'has_note': True,
            'merged_from': dirs,
            'missing_items': len(missing),
        }, f, ensure_ascii=False)
    print(f'[merge] split summary: {split_counts}', flush=True)
    print(f'[merge] saved index/norm to {args.out_dir} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
