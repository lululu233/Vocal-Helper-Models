"""Unified evaluation protocol (Phase 0) for frame technique models.

Reproduces the v1.0.0 metric definition (frame + phoneme dual caliber, calibrated
0.8 threshold) and adds:

  - per-class P/R/F1/AUC/AP for frame and phoneme scopes,
  - grouped frame/phoneme metrics by language / singer / song,
  - worst-10 songs,
  - error composition for frame scope (FP/FN by co-occurring technique, clean
    background false alarms, phoneme-boundary proximity),
  - oracle-boundary smoothing caliber: average frame probs within true phoneme
    spans (true forced-alignment boundaries) to isolate the "boundary-aware
    phoneme output" caliber gap from the recall/ranking caliber gap.

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/eval_protocol.py \
    --ckpt E:/project/GTSinger/models/phase3b_phoneme/best.pt \
    --calibration E:/project/GTSinger/models/phase3b_phoneme/calibration.json \
    --split test --note-mode cache --out .../protocol_test_on.json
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
from common import (  # noqa: E402
    Cache, TECH_NAMES, align_phonemes, load_metadata, resolve_metadata_path,
    split_indices,
)
from evaluate import (  # noqa: E402
    apply_calibration, collect_logits, evaluate_outputs, load_calibration,
    load_net, print_metrics, threshold_sweep, best_f1_threshold,
)


def _group_metrics_from_frames(y, pred, tags):
    """tags: dict label -> list/array of group tags [N]. Returns mean/std/min."""
    out = {}
    for label, arr in tags.items():
        arr = np.asarray(arr)
        rows = []
        for v in sorted(set(arr.tolist())):
            m = arr == v
            if not m.any():
                continue
            f1s = []
            for c in range(6):
                yc = y[m, c]
                pc = pred[m, c]
                tp = int((pc & (yc == 1)).sum())
                fp = int((pc & (yc == 0)).sum())
                fn = int((~pc & (yc == 1)).sum())
                denom = 2 * tp + fp + fn
                f1s.append(2 * tp / denom if denom else 0.0)
            rows.append({'name': str(v), 'n_frames': int(m.sum()),
                         'macro_f1': round(float(np.mean(f1s)), 4)})
        if rows:
            fv = np.asarray([r['macro_f1'] for r in rows], dtype=np.float64)
            out[label] = {
                'mean': round(float(np.mean(fv)), 4),
                'std': round(float(np.std(fv)), 4),
                'min': round(float(np.min(fv)), 4),
                'groups': rows,
            }
    return out


def _prf(pred, y):
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return p, r, f1, tp, fp, fn


def evaluate_protocol(cache, outputs, indices, meta, threshold=0.8, cal=None,
                      diagnostics=True):
    """Frame/phoneme protocol + error analysis from per-item raw logits."""
    result = evaluate_outputs(cache, outputs, indices, meta, threshold=threshold,
                              cal=cal, include_groups=True)
    result['threshold'] = threshold
    result['classes'] = TECH_NAMES

    # frame-level per-song / group + error composition
    y_all, p_all, pred_all = [], [], []
    lang_tags, singer_tags, song_tags = [], [], []
    for ii in indices:
        e = cache.items[ii]
        o, t = e['offset'], e['frames']
        probs = apply_calibration(outputs[ii], cal)
        valid = cache.valid[o:o + t] > 0
        if not valid.any():
            continue
        lab = cache.labels[o:o + t][valid].astype(np.uint8)
        pr = probs[valid]
        y_all.append(lab)
        p_all.append(pr)
        pred_all.append(pr >= threshold)
        n = int(lab.shape[0])
        lang_tags.append(np.full(n, e.get('language', ''), dtype=object))
        singer_tags.append(np.full(n, e.get('singer', ''), dtype=object))
        song_tags.append(np.full(n, e.get('song', ''), dtype=object))

    if not y_all:
        return result
    y = np.concatenate(y_all, axis=0)
    pred = np.concatenate(pred_all, axis=0)
    tags = {
        'language': np.concatenate(lang_tags),
        'singer': np.concatenate(singer_tags),
        'song': np.concatenate(song_tags),
    }
    result['frame_by_group'] = _group_metrics_from_frames(y, pred, tags)
    songs = tags['song']
    song_rows = result['frame_by_group'].get('song', {}).get('groups', [])
    result['frame_worst10_songs'] = sorted(song_rows, key=lambda r: r['macro_f1'])[:10]
    result['frame_best10_songs'] = sorted(song_rows, key=lambda r: -r['macro_f1'])[:10]

    if diagnostics:
        # error composition on frame scope
        err = {}
        for c, name in enumerate(TECH_NAMES):
            yc = y[:, c].astype(bool)
            pc = pred[:, c]
            fp = pc & ~yc
            fn = ~pc & yc
            tp = pc & yc
            other = np.delete(y, c, axis=1).sum(axis=1) > 0
            err[name] = {
                'tp': int(tp.sum()), 'fp': int(fp.sum()), 'fn': int(fn.sum()),
                'fp_with_other_gt': int((fp & other).sum()),
                'fp_clean_background': int((fp & ~other).sum()),
                'fn_with_other_gt': int((fn & other).sum()),
                'fn_isolated': int((fn & ~other).sum()),
                'fp_share_other': round(float((fp & other).sum() / max(int(fp.sum()), 1)), 4),
            }
        result['frame_error_composition'] = err

        # confusion matrix at frame level: GT class -> predicted classes
        conf = np.zeros((6, 6), dtype=np.int64)
        for c in range(6):
            m = y[:, c] > 0
            for d in range(6):
                conf[c, d] = int((pred[m, d]).sum())
        result['frame_confusion_gt_to_pred'] = {
            TECH_NAMES[c]: {TECH_NAMES[d]: int(conf[c, d]) for d in range(6)}
            for c in range(6)
        }

        # phoneme-boundary proximity of FN/FP (uses true phoneme alignment)
        fn_pos_hist = {name: {'first20': 0, 'mid': 0, 'last20': 0, 'other': 0}
                       for name in TECH_NAMES}
        fp_pos_hist = {name: {'first20': 0, 'mid': 0, 'last20': 0, 'other': 0}
                       for name in TECH_NAMES}
        for ii in indices:
            e = cache.items[ii]
            o, t = e['offset'], e['frames']
            item_meta = meta.get(e['name'])
            if item_meta is None:
                continue
            n_ph = len(item_meta['ph_durs'])
            if n_ph == 0:
                continue
            ph = align_phonemes(item_meta['ph_durs'], t)
            valid = cache.valid[o:o + t] > 0
            probs = apply_calibration(outputs[ii], cal)
            lab = cache.labels[o:o + t]
            prd = probs >= threshold
            # per-frame position inside its phoneme (0..1) via run lengths
            frame_pos = np.full(t, -1.0, dtype=np.float32)
            ph_sel = ph >= 1
            if ph_sel.any():
                # boundaries where phoneme index changes
                idx = np.flatnonzero(ph_sel)
                phv = ph[idx]
                change = np.r_[True, phv[1:] != phv[:-1]]
                starts = np.flatnonzero(change)
                ends = np.r_[starts[1:], len(idx)]
                for s, en in zip(starts, ends):
                    seg = idx[s:en]
                    pos = (np.arange(len(seg), dtype=np.float32) + 0.5) / len(seg)
                    frame_pos[seg] = pos
            for c, name in enumerate(TECH_NAMES):
                yc = (lab[:, c] > 0) & valid
                pc = prd[:, c] & valid
                fn_m = yc & ~pc
                fp_m = ~yc & pc & (ph >= 1)
                for mask, hist in ((fn_m, fn_pos_hist[name]), (fp_m, fp_pos_hist[name])):
                    if not mask.any():
                        continue
                    pv = frame_pos[mask]
                    hist['first20'] += int((pv <= 0.2).sum())
                    hist['last20'] += int((pv >= 0.8).sum())
                    hist['mid'] += int(((pv > 0.2) & (pv < 0.8)).sum())
                    hist['other'] += int((pv < 0).sum())
        result['frame_fn_phoneme_pos'] = fn_pos_hist
        result['frame_fp_phoneme_pos'] = fp_pos_hist

    # oracle boundary smoothing caliber: mean frame prob within true phoneme span
    ys_s, ps_s = [], []
    for ii in indices:
        e = cache.items[ii]
        o, t = e['offset'], e['frames']
        item_meta = meta.get(e['name'])
        if item_meta is None:
            continue
        n_ph = len(item_meta['ph_durs'])
        if n_ph == 0:
            continue
        props = apply_calibration(outputs[ii], cal)
        ph = align_phonemes(item_meta['ph_durs'], t)
        valid = cache.valid[o:o + t] > 0
        lab = cache.labels[o:o + t]
        # phoneme mean probs
        sel = valid & (ph >= 1) & (ph <= n_ph)
        if not sel.any():
            continue
        pid = ph[sel] - 1
        counts = np.bincount(pid, minlength=n_ph).astype(np.float64)
        smooth = props.copy()
        for c in range(6):
            ssum = np.bincount(pid, weights=props[sel, c].astype(np.float64),
                               minlength=n_ph)
            mean_p = ssum / np.maximum(counts, 1.0)
            smooth[sel, c] = mean_p[pid].astype(np.float32)
        ys_s.append(lab[valid].astype(np.uint8))
        ps_s.append(smooth[valid])
    if ys_s:
        yf = np.concatenate(ys_s, axis=0)
        pf = np.concatenate(ps_s, axis=0)
        from evaluate import class_metrics  # local import
        result['frame_oracle_phon_smooth'] = class_metrics(yf, pf, threshold)
        result['n_frames_oracle_smooth'] = int(yf.shape[0])

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--metadata', default='')
    ap.add_argument('--calibration', default='')
    ap.add_argument('--threshold', type=float, default=0.8)
    ap.add_argument('--batch-items', type=int, default=16)
    ap.add_argument('--note-mode', default='cache',
                    choices=['cache', 'zeros', 'phoneme', 'fallback'])
    ap.add_argument('--boundary-mode', default='pred', choices=['pred', 'true'])
    ap.add_argument('--probs-in', default='',
                    help='optional npz with per-item raw logits keyed by item index')
    ap.add_argument('--save-probs', default='',
                    help='optional npz path to save per-item raw logits')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--out', default='')
    ap.add_argument('--silent', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    cache = Cache(args.cache_dir)
    split_map = dict(zip(('train', 'val', 'test'), split_indices(cache)))
    idxs = split_map[args.split]
    meta_path = resolve_metadata_path(cache, args.metadata)
    meta = load_metadata(meta_path) if meta_path else {}
    if args.probs_in and os.path.exists(args.probs_in):
        import torch as _t
        data = np.load(args.probs_in, allow_pickle=True)
        outputs = {int(k): data[k].astype(np.float32) for k in data.files}
        cal = load_calibration(args.calibration)
        ckpt_step = None
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net, ck = load_net(args.ckpt, device)
        outputs = collect_logits(net, cache, idxs, device, batch_items=args.batch_items,
                                 note_mode=args.note_mode,
                                 boundary_mode=args.boundary_mode)
        cal = load_calibration(args.calibration)
        ckpt_step = ck.get('step')
    if args.save_probs:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_probs)), exist_ok=True)
        np.savez_compressed(args.save_probs, **{str(k): v for k, v in outputs.items()})

    metrics = evaluate_protocol(cache, outputs, idxs, meta,
                                threshold=args.threshold, cal=cal)
    metrics['split'] = args.split
    metrics['note_mode'] = args.note_mode
    metrics['boundary_mode'] = args.boundary_mode
    metrics['cache_dir'] = args.cache_dir
    metrics['metadata_path'] = meta_path
    metrics['calibration'] = cal
    metrics['ckpt'] = args.ckpt
    metrics['ckpt_step'] = ckpt_step
    metrics['eval_protocol'] = 'v2'

    if args.sweep:
        ys, ps = [], []
        for ii in idxs:
            e = cache.items[ii]
            o, t = e['offset'], e['frames']
            valid = cache.valid[o:o + t] > 0
            if valid.any():
                ys.append(cache.labels[o:o + t][valid])
                ps.append(apply_calibration(outputs[ii], cal)[valid])
        if ys:
            yf = np.concatenate(ys, axis=0).astype(np.int64)
            pf = np.concatenate(ps, axis=0)
            metrics['sweep'] = threshold_sweep(yf, pf)
            per_class = {}
            for c, name in enumerate(TECH_NAMES):
                bt, bf = best_f1_threshold(yf[:, c], pf[:, c])
                per_class[name] = {'threshold': round(bt, 4), 'f1': round(bf, 4)}
            metrics['per_class_best'] = per_class

    metrics['elapsed_s'] = round(time.time() - t0, 1)
    if not args.silent:
        print_metrics(metrics, title=f'protocol {args.note_mode}')
        if 'frame_oracle_phon_smooth' in metrics:
            o = metrics['frame_oracle_phon_smooth']
            print(f"-- oracle phoneme-boundary smoothed frame: macro-F1={o['macro_f1']:.3f} "
                  f"AP={o['macro_ap']:.3f} AUC={o['macro_auc']:.3f} --")
        if 'frame_error_composition' in metrics:
            print('-- frame error composition --')
            for name in TECH_NAMES:
                e = metrics['frame_error_composition'][name]
                print(f"{name:11s} tp={e['tp']:7d} fp={e['fp']:7d} fn={e['fn']:7d} "
                      f"fp_clean={e['fp_clean_background']:7d} fp_other={e['fp_with_other_gt']:7d}")
        if 'frame_worst10_songs' in metrics:
            print('-- worst 10 songs (frame macro-F1) --')
            for r in metrics['frame_worst10_songs']:
                print(f"  {r['macro_f1']:.3f} n={r['n_frames']:6d} {r['name']}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print('wrote', args.out, f'({metrics["elapsed_s"]}s)')


if __name__ == '__main__':
    main()
