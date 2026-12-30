"""Build a frame-level feature/label cache directly from raw GTSinger wavs.

Unlike the old binary-dataset pipeline, this reads `metadata.json` + wav files,
resamples with the same `librosa.load(..., sr=24000)` call used by the training
binarizer, and writes plugin-identical log10 mel + pyworld harvest f0.

Outputs to --out-dir:
  mel.f16      [alloc_frames, 80] float16   log10 mel (plugin-identical preprocessing)
  f0.f32       [alloc_frames] float32       pyworld harvest f0 in Hz (0 = unvoiced)
  labels.u8    [alloc_frames, 6] uint8      [breathe, pharyngeal, vibrato, glissando, mix, falsetto]
  valid.u8     [alloc_frames] uint8         frame has a phoneme label
  ph.u16       [alloc_frames] uint16        phoneme index (0-based) or 65535
  note.f16     [alloc_frames, 3] float16    [note progress 0..1, remaining ratio, in_note 0/1]
  index.json   item table + train/val/test split by song
  norm.json    mel mean/std over training valid frames + label rates

Run from Tech-Recognition/:
  PYTHONUTF8=1 /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/prepare_cache.py
"""
import argparse
import json
import os
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SR = 24000
HOP = 128
N_FFT = 512
WIN = 512
N_MELS = 80
FMIN = 30.0
FMAX = 12000.0
INVALID_PH = 65535
TECH_KEYS = [
    'breathy_tech',
    'pharyngeal_tech',
    'vibrato_tech',
    'glissando_tech',
    'mix_tech',
    'falsetto_tech',
]

_W = None


def song_key(name: str) -> str:
    p = name.split('#')
    return '#'.join(p[1:4])


def _align_bounds(ph_durs, n_frames):
    """Yield (ph_idx, start_frame, end_frame) matching TechExtractionBinarizer.process_align."""
    start = 0.0
    for p, d in enumerate(ph_durs):
        sf = int(start * SR / HOP + 0.5)
        ef = int((start + float(d)) * SR / HOP + 0.5)
        start += float(d)
        if sf >= n_frames:
            break
        s = max(0, sf)
        e = min(n_frames, ef)
        if e > s:
            yield p, s, e


def note_segments(it):
    """Derive score-note spans (start_ph, end_ph inclusive) from GTSinger ep_* metadata.

    Notes break on rest phonemes, word changes, pitch changes or nominal note-duration
    changes (melisma/multiple notes in one word).
    """
    ph_durs = it.get('ph_durs') or []
    P = len(ph_durs)
    if P == 0:
        return []
    pitches = it.get('ep_pitches') or [0] * P
    types = it.get('ep_types') or [2] * P
    notedurs = it.get('ep_notedurs') or [0.0] * P
    ph2words = it.get('ph2words') or list(range(P))
    segs = []
    cur = None  # [start, end, key]
    for i in range(P):
        rest = (types[i] == 1) or (pitches[i] == 0) or (float(ph_durs[i]) <= 0.0)
        if rest:
            if cur is not None:
                segs.append((cur[0], cur[1]))
                cur = None
            continue
        key = (int(ph2words[i]), int(pitches[i]), round(float(notedurs[i]), 5))
        if cur is None or cur[2] != key:
            if cur is not None:
                segs.append((cur[0], cur[1]))
            cur = [i, i, key]
        else:
            cur[1] = i
    if cur is not None:
        segs.append((cur[0], cur[1]))
    return segs


def _init_worker(out_dir, shapes):
    global _W
    import librosa
    import pyworld as pw
    _W = {
        'librosa': librosa,
        'pw': pw,
        'mel_basis': librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX),
        'mel': np.memmap(os.path.join(out_dir, 'mel.f16'), dtype=np.float16, mode='r+', shape=shapes['mel']),
        'f0': np.memmap(os.path.join(out_dir, 'f0.f32'), dtype=np.float32, mode='r+', shape=shapes['f0']),
        'labels': np.memmap(os.path.join(out_dir, 'labels.u8'), dtype=np.uint8, mode='r+', shape=shapes['labels']),
        'valid': np.memmap(os.path.join(out_dir, 'valid.u8'), dtype=np.uint8, mode='r+', shape=shapes['valid']),
        'ph': np.memmap(os.path.join(out_dir, 'ph.u16'), dtype=np.uint16, mode='r+', shape=shapes['ph']),
        'note': np.memmap(os.path.join(out_dir, 'note.f16'), dtype=np.float16, mode='r+', shape=shapes['note']),
    }


def _process_task(task):
    ii, wav_path, ph_durs, tech_labels, segs, offset, stride = task
    lb = _W['librosa']
    try:
        wav, _ = lb.load(wav_path, sr=SR)
    except Exception as e:  # noqa: BLE001
        return (ii, offset, 0, None, str(e))
    S = np.abs(lb.stft(wav, n_fft=N_FFT, hop_length=HOP, win_length=WIN,
                       window='hann', pad_mode='constant'))
    mel = np.log10(np.maximum(1e-6, _W['mel_basis'] @ S)).T.astype(np.float16)
    T = mel.shape[0]
    if T > stride:
        return (ii, offset, 0, None, f'frames {T} > stride {stride}')
    f0, _ = _W['pw'].harvest(wav.astype(np.double), SR, frame_period=HOP * 1000.0 / SR)
    f0_t = np.zeros(T, dtype=np.float32)
    n = min(T, len(f0))
    if n > 0:
        f0_t[:n] = f0[:n].astype(np.float32)
    f0_t[~np.isfinite(f0_t)] = 0.0
    pos = f0_t > 0
    f0_t[pos] = np.clip(f0_t[pos], 40.0, 1000.0)

    P = len(ph_durs)
    ph = np.zeros(T, dtype=np.int32)
    valid = np.zeros(T, dtype=np.uint8)
    if P > 0:
        for p, s, e in _align_bounds(ph_durs, T):
            ph[s:e] = p + 1
            valid[s:e] = 1
    lab = np.zeros((T, 6), dtype=np.uint8)
    vmask = valid > 0
    if vmask.any():
        ph_v = ph[vmask] - 1
        if tech_labels.shape[0] > 0:
            lab[vmask] = tech_labels[np.clip(ph_v, 0, tech_labels.shape[0] - 1)]
    ph_idx = np.where(vmask, ph - 1, INVALID_PH).astype(np.uint16)
    note_feat = np.zeros((T, 3), dtype=np.float16)
    for s_ph, e_ph in segs:
        t0 = float(sum(ph_durs[:s_ph]))
        t1 = float(sum(ph_durs[:e_ph + 1]))
        sf = int(t0 * SR / HOP + 0.5)
        ef = int(t1 * SR / HOP + 0.5)
        s = max(0, sf)
        e = min(T, ef)
        if e > s:
            prog = ((np.arange(s, e, dtype=np.float32) - s + 0.5) / max(e - s, 1)).clip(0.0, 1.0)
            note_feat[s:e, 0] = prog.astype(np.float16)
            note_feat[s:e, 1] = (1.0 - prog).astype(np.float16)
            note_feat[s:e, 2] = 1.0

    _W['mel'][offset:offset + T] = mel
    _W['f0'][offset:offset + T] = f0_t
    _W['labels'][offset:offset + T] = lab
    _W['valid'][offset:offset + T] = valid
    _W['ph'][offset:offset + T] = ph_idx
    _W['note'][offset:offset + T] = note_feat
    lv = lab[valid > 0].astype(np.float64)
    stats = (lv.sum(axis=0), float(valid.sum()), float((note_feat[:, 2] > 0).sum()))
    return (ii, offset, T, stats, '')


def assign_splits(entries, rng, test_per_singer=5, val_frac=0.08):
    """Split by song key: per-singer test songs (round-robin over technique groups),
    then val fraction per (singer, group) stratum from remaining songs."""
    test_songs = set()
    if test_per_singer > 0:
        by_singer = {}
        for e in entries:
            if e['split'] != 'train':
                continue
            by_singer.setdefault(e['singer'], {}).setdefault(e['group'], set()).add(e['song'])
        for singer in sorted(by_singer):
            groups = by_singer[singer]
            group_names = sorted(groups)
            for g in group_names:
                lst = sorted(groups[g])
                rng.shuffle(lst)
                groups[g] = lst
            # shuffle which group goes first
            order = list(group_names)
            rng.shuffle(order)
            picked = []
            gi = {g: 0 for g in group_names}
            while len(picked) < test_per_singer:
                progressed = False
                for g in order:
                    if len(picked) >= test_per_singer:
                        break
                    if gi[g] < len(groups[g]):
                        picked.append(groups[g][gi[g]])
                        gi[g] += 1
                        progressed = True
                if not progressed:
                    break
            test_songs.update(picked)
    val_songs = set()
    remaining = [e for e in entries if e['split'] == 'train' and e['song'] not in test_songs]
    strata = {}
    for e in remaining:
        strata.setdefault((e['singer'], e['group']), set()).add(e['song'])
    for key in sorted(strata):
        songs = sorted(strata[key])
        n_val = max(1, int(round(len(songs) * val_frac))) if val_frac > 0 else 0
        n_val = min(n_val, len(songs))
        if n_val > 0:
            pick = rng.choice(len(songs), size=n_val, replace=False)
            for ix in pick:
                val_songs.add(songs[int(ix)])
    for e in entries:
        if e['split'] != 'train':
            continue
        if e['song'] in test_songs:
            e['split'] = 'test'
        elif e['song'] in val_songs:
            e['split'] = 'val'
    return test_songs, val_songs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metadata', default='E:/project/GTSinger/raw/meta/metadata_all.json')
    ap.add_argument('--raw-root', default='E:/project/GTSinger/processed/gtsinger')
    ap.add_argument('--out-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--languages', default='', help='optional comma list filter (smoke tests)')
    ap.add_argument('--max-items', type=int, default=0)
    ap.add_argument('--test-per-singer', type=int, default=5)
    ap.add_argument('--val-frac', type=float, default=0.08)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    with open(args.metadata, encoding='utf-8') as f:
        raw = json.load(f)
    if args.languages:
        keep = set(x.strip() for x in args.languages.split(',') if x.strip())
        raw = [x for x in raw if x.get('language') in keep]
    if args.max_items > 0:
        raw = raw[:args.max_items]

    entries = []
    tasks_meta = []
    missing = 0
    for r in raw:
        name = r['item_name']
        p = name.split('#')
        rel = r['wav_fn']
        wav_path = os.path.join(args.raw_root, *rel.split('/'))
        if not os.path.isfile(wav_path):
            missing += 1
            continue
        ph_durs = [float(x) for x in r.get('ph_durs', [])]
        P = len(ph_durs)
        labels = np.zeros((P, 6), dtype=np.uint8)
        for c, k in enumerate(TECH_KEYS):
            v = r.get(k)
            if v is not None and len(v):
                labels[:min(P, len(v)), c] = np.asarray(v[:P], dtype=np.uint8)
        segs = note_segments(r)
        entries.append({
            'name': name,
            'split': 'train',
            'song': song_key(name),
            'singer': p[1] if len(p) > 1 else '',
            'group': p[2] if len(p) > 2 else '',
            'subgroup': rel.split('/')[4] if len(rel.split('/')) > 4 else '',
            'language': r.get('language', ''),
            'wav_rel': rel,
            'frames': 0,
            'offset': 0,
        })
        tasks_meta.append((wav_path, ph_durs, labels, segs))
    print(f'[cache] metadata items={len(raw)} usable={len(entries)} missing={missing} '
          f'({time.time() - t0:.1f}s)', flush=True)

    rng = np.random.default_rng(args.seed)
    test_songs, val_songs = assign_splits(entries, rng, args.test_per_singer, args.val_frac)

    # Pass 1: header-only frame count estimate for allocation.
    import soundfile as sf
    t1 = time.time()
    offset = 0
    for e in entries:
        info = sf.info(os.path.join(args.raw_root, *e['wav_rel'].split('/')))
        est = 1 + int(info.frames * SR / info.samplerate) // HOP
        e['stride'] = est + 16
        e['offset'] = offset
        offset += e['stride']
    total_alloc = offset
    print(f'[cache] header scan done in {time.time() - t1:.1f}s; '
          f'alloc_frames={total_alloc} (~{total_alloc * HOP / SR / 3600:.2f} h)', flush=True)

    shapes = {
        'mel': (total_alloc, N_MELS),
        'f0': (total_alloc,),
        'labels': (total_alloc, 6),
        'valid': (total_alloc,),
        'ph': (total_alloc,),
        'note': (total_alloc, 3),
    }
    for fname, dtype, shape in (
        ('mel.f16', np.float16, shapes['mel']),
        ('f0.f32', np.float32, shapes['f0']),
        ('labels.u8', np.uint8, shapes['labels']),
        ('valid.u8', np.uint8, shapes['valid']),
        ('ph.u16', np.uint16, shapes['ph']),
        ('note.f16', np.float16, shapes['note']),
    ):
        mm = np.memmap(os.path.join(args.out_dir, fname), dtype=dtype, mode='w+', shape=shape)
        del mm

    tasks = []
    for ii, e in enumerate(entries):
        wav_path, ph_durs, labels, segs = tasks_meta[ii]
        tasks.append((ii, wav_path, ph_durs, labels, segs, e['offset'], e['stride']))

    t2 = time.time()
    label_sum = np.zeros(6, dtype=np.float64)
    valid_total = 0.0
    note_total = 0.0
    errors = []
    done = 0
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
                             initializer=_init_worker,
                             initargs=(args.out_dir, shapes)) as ex:
        for ii, off, T, stats, err in ex.map(_process_task, tasks, chunksize=4):
            done += 1
            if err:
                errors.append((entries[ii]['name'], err))
                continue
            entries[ii]['frames'] = int(T)
            if stats is not None:
                label_sum += stats[0]
                valid_total += stats[1]
                note_total += stats[2]
            if done % 500 == 0:
                el = time.time() - t2
                print(f'[cache] {done}/{len(tasks)} ({el:.0f}s, {done / max(el, 1e-9):.1f}/s)', flush=True)
    print(f'[cache] features done in {time.time() - t2:.1f}s; errors={len(errors)}', flush=True)
    for name, err in errors[:10]:
        print('[cache] ERROR', name, err, flush=True)
    used = sum(e['frames'] for e in entries)
    print(f'[cache] used frames={used} ({used * HOP / SR / 3600:.2f} h); '
          f'valid={valid_total:.0f}; note_frames={note_total:.0f}', flush=True)
    rates = (label_sum / max(valid_total, 1)).tolist()
    print('[cache] positive frame rates:', np.round(rates, 5).tolist(), flush=True)

    # Mel mean/std over training valid frames (sampled for speed).
    mel_mm = np.memmap(os.path.join(args.out_dir, 'mel.f16'), dtype=np.float16,
                       mode='r', shape=shapes['mel'])
    valid_mm = np.memmap(os.path.join(args.out_dir, 'valid.u8'), dtype=np.uint8,
                         mode='r', shape=shapes['valid'])
    sample_idx = []
    for e in entries:
        if e['split'] != 'train' or e['frames'] <= 0:
            continue
        step = max(1, e['frames'] // 8)
        sample_idx.extend(range(e['offset'], e['offset'] + e['frames'], step))
    sample_idx = np.asarray(sample_idx, dtype=np.int64)
    if len(sample_idx) > 200000:
        sel = rng.choice(len(sample_idx), size=200000, replace=False)
        sample_idx = sample_idx[sel]
    sample_idx = sample_idx[valid_mm[sample_idx] > 0]
    vals = mel_mm[sample_idx].astype(np.float32)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0) + 1e-4
    print('[cache] mel mean/std (bin0):', float(mean[0]), float(std[0]), flush=True)

    norms = {'mel_mean': mean.tolist(), 'mel_std': std.tolist(), 'label_rates': rates}
    with open(os.path.join(args.out_dir, 'norm.json'), 'w', encoding='utf-8') as f:
        json.dump(norms, f)
    split_counts = {}
    for sp in ('train', 'val', 'test'):
        es = [e for e in entries if e['split'] == sp]
        split_counts[sp] = {
            'items': len(es),
            'songs': len({e['song'] for e in es}),
            'hours': round(sum(e['frames'] for e in es) * HOP / SR / 3600, 2),
        }
    # strip internal stride from saved entries
    saved_items = [{k: v for k, v in e.items() if k != 'stride'} for e in entries]
    with open(os.path.join(args.out_dir, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'items': saved_items,
            'val_songs': sorted(val_songs),
            'test_songs': sorted(test_songs),
            'total_frames': total_alloc,
            'used_frames': used,
            'tech_keys': TECH_KEYS,
            'metadata_path': os.path.abspath(args.metadata),
            'raw_root': os.path.abspath(args.raw_root),
            'split_summary': split_counts,
            'has_note': True,
            'errors': errors,
        }, f, ensure_ascii=False)
    print(f'[cache] split summary: {split_counts}', flush=True)
    print(f'[cache] saved index/norm to {args.out_dir} in {time.time() - t0:.1f}s total', flush=True)


if __name__ == '__main__':
    main()
