"""Build phoneme-boundary features (`phon.f16 [frames, 3]`) matching the plugin's
rule-based lyric -> phoneme split (see `lyrics_phonemes.rs` in vst-abc-plug).

For every score-note span (same spans as `prepare_cache.note_segments`):
  - look up the note's lyric token in the GTSinger-derived Chinese/English phoneme
    dictionary (`lyric_phonemes.json`, built by `build_lyric_phonemes.py`);
  - split the note frame span into `n` equal phoneme slots:
    progress = u * n - floor(u * n), remaining = 1 - progress, in_phoneme = 1;
  - if the token has no mapping, fall back to note-level features
    `[note_progress, note_remaining, 1]` (same as plugin fallback).

Outputs `phon.f16` + `phon_meta.json` in the cache directory.

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/prepare_phon_feat.py \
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
from common import HOP, SR  # noqa: E402
from prepare_cache import note_segments  # noqa: E402


def is_cjk(c):
    o = ord(c)
    return (0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
            or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F)


def phoneme_count(token, zh, en):
    t = (token or '').strip()
    if not t or t.startswith('<'):
        return 0
    if all(is_cjk(c) for c in t):
        total = 0
        for ch in t:
            ph = zh.get(ch)
            if not ph:
                return 0
            total += len(ph)
        return total
    key = t.lower()
    ph = en.get(key)
    if ph:
        return len(ph)
    # strip surrounding punctuation (keep inner apostrophes)
    stripped = key.strip('.,!?;:"()[]{}')
    ph = en.get(stripped)
    return len(ph) if ph else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--metadata', default='')
    ap.add_argument('--dict-json', default='')
    args = ap.parse_args()
    t0 = time.time()
    cache_dir = args.cache_dir
    with open(os.path.join(cache_dir, 'index.json'), encoding='utf-8') as f:
        idx = json.load(f)
    meta_path = args.metadata or idx.get('metadata_path') or \
        'E:/project/GTSinger/raw/meta/metadata_all.json'
    with open(meta_path, encoding='utf-8') as f:
        meta = {x['item_name']: x for x in json.load(f)}
    dict_path = args.dict_json or os.path.join(cache_dir, 'lyric_phonemes.json')
    with open(dict_path, encoding='utf-8') as f:
        d = json.load(f)
    zh, en = d['zh'], d['en']
    total = int(idx['total_frames'])
    out = np.memmap(os.path.join(cache_dir, 'phon.f16'), dtype=np.float16, mode='w+',
                    shape=(total, 3))
    mapped = 0
    fallback = 0
    zero = 0
    items = idx['items']
    for k, e in enumerate(items):
        o, T = int(e['offset']), int(e['frames'])
        it = meta.get(e['name'])
        if it is None or T <= 0:
            zero += T
            continue
        ph_durs = it.get('ph_durs') or []
        txt = it.get('txt') or []
        p2w = it.get('ph2words') or []
        segs = note_segments(it)
        item = np.zeros((T, 3), dtype=np.float32)
        for s_ph, e_ph in segs:
            t_a = float(sum(ph_durs[:s_ph]))
            t_b = float(sum(ph_durs[:e_ph + 1]))
            sf = int(t_a * SR / HOP + 0.5)
            ef = int(t_b * SR / HOP + 0.5)
            s = max(0, sf)
            en_frame = min(T, ef)
            if en_frame <= s:
                continue
            prog = ((np.arange(s, en_frame, dtype=np.float32) - s + 0.5)
                    / max(en_frame - s, 1)).clip(0.0, 1.0)
            wi = p2w[s_ph] if s_ph < len(p2w) else None
            token = txt[wi] if (wi is not None and 0 <= wi < len(txt)) else ''
            n = phoneme_count(token, zh, en)
            if n > 0:
                x = prog * float(n)
                kk = np.minimum(np.floor(x).astype(np.int32), n - 1)
                pp = np.clip(x - kk.astype(np.float32), 0.0, 1.0)
                item[s:en_frame, 0] = pp
                item[s:en_frame, 1] = 1.0 - pp
                item[s:en_frame, 2] = 1.0
                mapped += en_frame - s
            else:
                item[s:en_frame, 0] = prog
                item[s:en_frame, 1] = 1.0 - prog
                item[s:en_frame, 2] = 1.0
                fallback += en_frame - s
        in_note = item[:, 2] > 0
        zero += int((~in_note).sum())
        out[o:o + T] = item.astype(np.float16)
        if (k + 1) % 5000 == 0:
            print(f'[phon] {k + 1}/{len(items)} ({time.time() - t0:.1f}s)', flush=True)
    out.flush()
    print(f'[phon] mapped_frames={mapped} fallback_frames={fallback} zero_frames={zero} '
          f'total_frames={total} ({time.time() - t0:.1f}s)', flush=True)
    with open(os.path.join(cache_dir, 'phon_meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'dict_json': os.path.abspath(dict_path), 'mapped_frames': mapped,
                   'fallback_frames': fallback, 'zero_frames': zero,
                   'total_frames': total}, f)
    print('[phon] saved phon.f16 + phon_meta.json in', cache_dir)


if __name__ == '__main__':
    main()
