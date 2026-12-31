"""Dual-caliber (frame + phoneme) evaluation for the frame technique model.

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/evaluate.py \
    --ckpt data/frame_model/best.pt --split test --out metrics_test.json
  ... --calibration data/frame_model/calibration.json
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
    Cache, MEL_PAD, TECH_NAMES, align_phonemes, load_metadata,
    resolve_metadata_path, split_indices,
)
from model import FrameTechNet  # noqa: E402


def build_net_from_config(cfg):
    cfg = dict(cfg)
    arch = cfg.get('arch', 'frame_tech')
    if arch == 'tech_boundary':
        from boundary_model import FrameTechBoundaryNet
        return FrameTechBoundaryNet.from_config(cfg)
    cfg.pop('arch', None)
    return FrameTechNet(**cfg)


def load_net(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    net = build_net_from_config(ckpt['config'])
    net.set_norm(ckpt['mel_mean'], ckpt['mel_std'])
    net.load_state_dict(ckpt['model'])
    net.to(device).eval()
    return net, ckpt


def load_calibration(path_or_obj):
    if not path_or_obj:
        return None
    if isinstance(path_or_obj, dict):
        return path_or_obj
    with open(path_or_obj, encoding='utf-8') as f:
        cal = json.load(f)
    return cal


def calibration_arrays(cal):
    if not cal:
        return None, None
    scale = np.asarray(cal['scale'], dtype=np.float32)
    bias = np.asarray(cal['bias'], dtype=np.float32)
    return scale, bias


def apply_calibration(logits, cal):
    scale, bias = calibration_arrays(cal)
    z = logits.astype(np.float64)
    if scale is not None:
        z = z * scale.astype(np.float64) + bias.astype(np.float64)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _phoneme_note_feat(cache, o, t, note_dim):
    out = np.zeros((t, note_dim), dtype=np.float32)
    if note_dim < 3 or cache.ph is None:
        return out
    ph = cache.ph[o:o + t]
    valid = ph != 65535
    for pid in np.unique(ph[valid]):
        idx = np.flatnonzero(ph == pid)
        n = len(idx)
        if n <= 0:
            continue
        prog = (np.arange(n, dtype=np.float32) + 0.5) / n
        out[idx, 0] = prog
        out[idx, 1] = 1.0 - prog
        out[idx, 2] = 1.0
    return out


def _get_note_feat(cache, o, t, note_dim, note_mode):
    out = np.zeros((t, note_dim), dtype=np.float32)
    if note_dim <= 0 or note_mode == 'zeros':
        return out
    if note_dim == 3 and note_mode == 'phoneme':
        return _phoneme_note_feat(cache, o, t, note_dim)
    k3 = min(3, note_dim)
    if cache.note is not None:
        out[:, :k3] = cache.note[o:o + t, :k3]
    if note_dim > 3:
        kp = min(3, note_dim - 3)
        if note_mode == 'fallback':
            out[:, 3:3 + kp] = out[:, :kp]
        elif note_mode == 'phoneme':
            out[:, 3:3 + kp] = _phoneme_note_feat(cache, o, t, kp)
        elif cache.phon is not None:
            out[:, 3:3 + kp] = cache.phon[o:o + t, :kp]
        else:
            out[:, 3:3 + kp] = out[:, :kp]
    return out


def _load_boundary_targets(path):
    meta_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                             'boundary_targets_meta.json')
    total = None
    if os.path.exists(meta_path):
        import json as _json
        with open(meta_path, encoding='utf-8') as f:
            total = int(_json.load(f)['total_frames'])
    if total is None:
        raise SystemExit('boundary_targets_meta.json missing for oracle boundary mode')
    return np.memmap(path, dtype=np.float16, mode='r', shape=(total, 6))


@torch.no_grad()
def collect_logits(model, cache, indices, device, batch_items=16, note_mode='cache',
                   boundary_mode='pred', boundary_targets=None, orig_off=None):
    """Full-length per-item raw logits `{item_idx: float32[T, 6]}`.

    note_mode (for note-conditioned models): 'cache' = score-note/phoneme features
    from the cache, 'zeros' = no score / assist OFF, 'fallback' = note channels with
    phoneme channels duplicated from note channels, 'phoneme' = oracle phoneme
    boundary features.
    boundary_mode (for boundary-conditioned models): 'pred' = in-graph predicted
    boundary features, 'true' = oracle true boundary features from cache.ph targets.
    """
    model.eval()
    order = sorted(indices, key=lambda i: cache.items[i]['frames'])
    note_dim = int(getattr(model, 'note_dim', 0))
    lookahead = int(getattr(model, 'lookahead', 0))
    boundary_dim = int(getattr(model, 'boundary_dim', 0))
    use_true_boundary = boundary_dim > 0 and boundary_mode == 'true'
    if use_true_boundary and boundary_targets is None:
        cdir = getattr(cache, 'cache_dir', '')
        boundary_targets = _load_boundary_targets(
            os.path.join(cdir, 'boundary_targets.f16'))
    out = {}

    def flush(batch):
        if not batch:
            return
        max_t = max(cache.items[i]['frames'] for i in batch)
        t_eff = max_t + lookahead
        mel = np.full((len(batch), t_eff, 80), MEL_PAD, dtype=np.float32)
        f0 = np.zeros((len(batch), t_eff), dtype=np.float32)
        note = (np.zeros((len(batch), t_eff, note_dim), dtype=np.float32)
                if note_dim > 0 else None)
        bfeat = (np.zeros((len(batch), t_eff, boundary_dim), dtype=np.float32)
                 if use_true_boundary else None)
        for b, ii in enumerate(batch):
            e = cache.items[ii]
            o, t = e['offset'], e['frames']
            mel[b, :t] = cache.mel[o:o + t]
            f0[b, :t] = cache.f0[o:o + t]
            if lookahead > 0:
                # replicate each item's own last frame into its future tail so the
                # lookahead window never reads another item's frames (matches the
                # model's internal edge clamp on the final L frames).
                mel[b, t:t + lookahead] = cache.mel[o + t - 1]
                f0[b, t:t + lookahead] = cache.f0[o + t - 1]
            if note is not None:
                note[b, :t] = _get_note_feat(cache, o, t, note_dim, note_mode)
                if lookahead > 0:
                    note[b, t:t + lookahead] = note[b, t - 1]
            if bfeat is not None:
                oo = int(orig_off[ii]) if orig_off is not None else int(e['offset'])
                bfeat[b, :t] = boundary_targets[oo:oo + t]
                if lookahead > 0:
                    bfeat[b, t:t + lookahead] = bfeat[b, t - 1]
        mel_t = torch.from_numpy(mel).to(device)
        f0_t = torch.from_numpy(f0).to(device)
        if boundary_dim > 0:
            note_t = torch.from_numpy(note).to(device) if note is not None else None
            if use_true_boundary:
                logits = model(mel_t, f0_t, note_t,
                               boundary_feat=torch.from_numpy(bfeat).to(device))
            else:
                logits = model(mel_t, f0_t, note_t)
        elif note_dim > 0:
            logits = model(mel_t, f0_t, torch.from_numpy(note).to(device))
        else:
            logits = model(mel_t, f0_t)
        logits = logits.float().cpu().numpy()
        for b, ii in enumerate(batch):
            t = cache.items[ii]['frames']
            out[ii] = logits[b, :t].astype(np.float32)

    batch = []
    for ii in order:
        batch.append(ii)
        if len(batch) >= batch_items:
            flush(batch)
            batch = []
    flush(batch)
    return out


def roc_auc(y, s):
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    y_sorted = y[order]
    _, inv, counts = np.unique(s_sorted, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts + 1
    avg_ranks = starts + (counts - 1) / 2.0
    ranks = avg_ranks[inv]
    return float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y, s):
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float('nan')
    order = np.argsort(-s, kind='mergesort')
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(prec[y_sorted == 1].sum() / n_pos)


def prf_acc(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else 0.0
    return prec, rec, f1, acc


def binary_metrics_from_pred(y, pred):
    """y/pred: [N, 6] arrays -> per-class metrics dict."""
    res = {}
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=bool)
    f1s = []
    for c, name in enumerate(TECH_NAMES):
        yc = y[:, c]
        pc = pred[:, c]
        tp = int((pc & (yc == 1)).sum())
        fp = int((pc & (yc == 0)).sum())
        fn = int((~pc & (yc == 1)).sum())
        tn = int((~pc & (yc == 0)).sum())
        prec, rec, f1, acc = prf_acc(tp, fp, fn, tn)
        res[name] = {
            'precision': round(prec, 4), 'recall': round(rec, 4),
            'f1': round(f1, 4), 'acc': round(acc, 4), 'support': int(yc.sum()),
        }
        f1s.append(f1)
    res['macro_f1'] = round(float(np.mean(f1s)), 4)
    return res


def class_metrics(y, score, threshold):
    """Per-class AUC/AP + binary metrics at threshold (score is probability)."""
    res = {}
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float32)
    pred = score >= threshold
    aps, aucs, f1s, accs = [], [], [], []
    for c, name in enumerate(TECH_NAMES):
        yc = y[:, c]
        sc = score[:, c]
        auc = roc_auc(yc, sc)
        ap = average_precision(yc, sc)
        pc = pred[:, c]
        tp = int((pc & (yc == 1)).sum())
        fp = int((pc & (yc == 0)).sum())
        fn = int((~pc & (yc == 1)).sum())
        tn = int((~pc & (yc == 0)).sum())
        prec, rec, f1, acc = prf_acc(tp, fp, fn, tn)
        res[name] = {
            'auc': round(auc, 4), 'ap': round(ap, 4),
            'precision': round(prec, 4), 'recall': round(rec, 4),
            'f1': round(f1, 4), 'acc': round(acc, 4), 'support': int(yc.sum()),
        }
        aps.append(ap)
        aucs.append(auc)
        f1s.append(f1)
        accs.append(acc)
    res['macro_ap'] = round(float(np.nanmean(aps)), 4)
    res['macro_auc'] = round(float(np.nanmean(aucs)), 4)
    res['macro_f1'] = round(float(np.nanmean(f1s)), 4)
    res['macro_acc'] = round(float(np.nanmean(accs)), 4)
    return res


def _strip_internal(d):
    for v in d.values():
        if isinstance(v, dict):
            v.pop('_f1', None)


def evaluate_outputs(cache, outputs, indices, meta, threshold=0.8, cal=None,
                     include_groups=True):
    """Frame-level and phoneme-level metrics from per-item raw logits."""
    ys_frame, ps_frame = [], []
    ph_y, ph_score, ph_pred, ph_song, ph_lang, ph_singer = [], [], [], [], [], []
    missing_meta = 0
    for ii in indices:
        e = cache.items[ii]
        o, t = e['offset'], e['frames']
        probs = apply_calibration(outputs[ii], cal)
        lab = cache.labels[o:o + t]
        valid = cache.valid[o:o + t] > 0
        if valid.any():
            ys_frame.append(lab[valid].astype(np.uint8))
            ps_frame.append(probs[valid])
        item_meta = meta.get(e['name'])
        if item_meta is None:
            missing_meta += 1
            continue
        ph_durs = item_meta['ph_durs']
        n_ph = len(ph_durs)
        if n_ph == 0:
            continue
        ph = align_phonemes(ph_durs, t)
        pred_frames = probs >= threshold
        # vectorized grouping over valid frames
        frames_idx = np.arange(t)
        sel = valid & (ph >= 1) & (ph <= n_ph)
        if not sel.any():
            continue
        fidx = frames_idx[sel]
        pid = ph[sel] - 1
        counts = np.bincount(pid, minlength=n_ph).astype(np.float64)
        hit = np.zeros((n_ph, 6), dtype=np.float64)
        score_sum = np.zeros((n_ph, 6), dtype=np.float64)
        for c in range(6):
            hit[:, c] = np.bincount(pid, weights=pred_frames[fidx, c].astype(np.float64),
                                    minlength=n_ph)
            score_sum[:, c] = np.bincount(pid, weights=probs[fidx, c].astype(np.float64),
                                          minlength=n_ph)
        present = counts > 0
        if not present.any():
            continue
        pred_ph = (hit / np.maximum(counts[:, None], 1.0)) >= 0.5
        score_ph = score_sum / np.maximum(counts[:, None], 1.0)
        gt = item_meta['labels']
        m = min(n_ph, gt.shape[0])
        present[m:] = False
        if not present.any():
            continue
        gt_pad = np.zeros((n_ph, 6), dtype=np.uint8)
        gt_pad[:m] = gt[:m]
        ph_y.append(gt_pad[present])
        ph_score.append(score_ph[present].astype(np.float32))
        ph_pred.append(pred_ph[present].astype(np.uint8))
        n_pres = int(present.sum())
        ph_song.extend([e.get('song', '')] * n_pres)
        ph_lang.extend([e.get('language', item_meta.get('language', ''))] * n_pres)
        ph_singer.extend([e.get('singer', item_meta.get('singer', ''))] * n_pres)

    result = {
        'threshold': threshold,
        'n_items': len(indices),
        'missing_meta': missing_meta,
    }
    if ys_frame:
        yf = np.concatenate(ys_frame, axis=0)
        pf = np.concatenate(ps_frame, axis=0)
        result['n_frames'] = int(yf.shape[0])
        result['frame'] = class_metrics(yf, pf, threshold)
    else:
        result['n_frames'] = 0
        result['frame'] = {}

    if ph_y:
        yph = np.concatenate(ph_y, axis=0)
        sph = np.concatenate(ph_score, axis=0)
        pph = np.concatenate(ph_pred, axis=0)
        phm = class_metrics(yph, sph, threshold)
        # replace P/R/F1/Acc with majority-vote binary predictions
        bm = binary_metrics_from_pred(yph, pph)
        _strip_internal(bm)
        for c, name in enumerate(TECH_NAMES):
            for k in ('precision', 'recall', 'f1', 'acc'):
                phm[name][k] = bm[name][k]
        f1s = [bm[name]['f1'] for name in TECH_NAMES]
        phm['macro_f1'] = round(float(np.mean(f1s)), 4)
        phm['n_phonemes'] = int(yph.shape[0])
        result['phoneme'] = phm
        result['n_phonemes'] = int(yph.shape[0])

        if include_groups:
            songs = sorted(set(ph_song))
            song_idx = {s: i for i, s in enumerate(songs)}
            sid = np.asarray([song_idx[s] for s in ph_song], dtype=np.int32)
            song_rows = []
            for s in songs:
                mask = sid == song_idx[s]
                bms = binary_metrics_from_pred(yph[mask], pph[mask])
                _strip_internal(bms)
                song_rows.append({
                    'song': s,
                    'n_phonemes': int(mask.sum()),
                    'macro_f1': bms['macro_f1'],
                    'f1': {name: bms[name]['f1'] for name in TECH_NAMES},
                })
            f1_vals = np.asarray([r['macro_f1'] for r in song_rows], dtype=np.float64)
            worst = sorted(song_rows, key=lambda r: r['macro_f1'])[:5]
            result['by_song'] = {
                'n_songs': len(song_rows),
                'macro_f1_mean': round(float(np.mean(f1_vals)), 4),
                'macro_f1_std': round(float(np.std(f1_vals)), 4),
                'macro_f1_min': round(float(np.min(f1_vals)), 4),
                'macro_f1_max': round(float(np.max(f1_vals)), 4),
                'worst': worst,
                'songs': song_rows,
            }
            group_stats = {}
            for label, arr in (('language', ph_lang), ('singer', ph_singer)):
                vals = sorted(set(arr))
                rows = []
                for v in vals:
                    mask = np.asarray([x == v for x in arr], dtype=bool)
                    if not mask.any():
                        continue
                    bms = binary_metrics_from_pred(yph[mask], pph[mask])
                    _strip_internal(bms)
                    rows.append({'name': v, 'n_phonemes': int(mask.sum()),
                                 'macro_f1': bms['macro_f1']})
                if rows:
                    fv = np.asarray([r['macro_f1'] for r in rows], dtype=np.float64)
                    group_stats[label] = {
                        'mean': round(float(np.mean(fv)), 4),
                        'std': round(float(np.std(fv)), 4),
                        'min': round(float(np.min(fv)), 4),
                        'groups': rows,
                    }
            if group_stats:
                result['by_group'] = group_stats
    else:
        result['n_phonemes'] = 0
        result['phoneme'] = {}
    return result


def best_f1_threshold(y, score):
    """Exact threshold maximizing binary F1 for one class (score descending)."""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float('nan'), 0.0
    order = np.argsort(-score, kind='mergesort')
    ys = y[order]
    ss = score[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    fn = n_pos - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    last = np.r_[ss[1:] != ss[:-1], True]
    idx = np.flatnonzero(last)
    j = idx[int(np.argmax(f1[idx]))]
    return float(ss[j]), float(f1[j])


def threshold_sweep(y, score, grid=None):
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = []
    for t in grid:
        pred = score >= t
        f1s = []
        for c in range(6):
            yc = y[:, c]
            pc = pred[:, c]
            tp = int((pc & (yc == 1)).sum())
            fp = int((pc & (yc == 0)).sum())
            fn = int((~pc & (yc == 1)).sum())
            if 2 * tp + fp + fn == 0:
                f1s.append(0.0)
            else:
                f1s.append(2 * tp / (2 * tp + fp + fn))
        rows.append({'threshold': float(t), 'macro_f1': round(float(np.mean(f1s)), 4)})
    return rows


def run_eval(cache_dir, ckpt_path, split='test', metadata='', calibration='',
             threshold=0.8, device=None, batch_items=16, sweep=False, note_mode='cache'):
    t0 = time.time()
    cache = Cache(cache_dir)
    split_map = dict(zip(('train', 'val', 'test'), split_indices(cache)))
    idxs = split_map[split]
    meta_path = resolve_metadata_path(cache, metadata)
    meta = load_metadata(meta_path) if meta_path else {}
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net, ck = load_net(ckpt_path, device)
    cal = load_calibration(calibration)
    outputs = collect_logits(net, cache, idxs, device, batch_items=batch_items,
                             note_mode=note_mode)
    metrics = evaluate_outputs(cache, outputs, idxs, meta, threshold=threshold, cal=cal)
    metrics['split'] = split
    metrics['cache_dir'] = cache_dir
    metrics['metadata_path'] = meta_path
    metrics['calibration'] = cal
    if sweep and outputs:
        # diagnostics only: sweep on the same split's frame grid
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
    return metrics


def print_metrics(m, title=''):
    if title:
        print(f'=== {title} (split={m.get("split")}, thr={m["threshold"]}, '
              f'frames={m.get("n_frames")}, phonemes={m.get("n_phonemes")}) ===')
    for scope in ('frame', 'phoneme'):
        if not m.get(scope):
            continue
        print(f'-- {scope} --')
        print(f"{'tech':11s} {'AUC':>6s} {'AP':>6s} {'P':>6s} {'R':>6s} {'F1':>6s} {'Acc':>6s}")
        for name in TECH_NAMES:
            r = m[scope][name]
            print(f"{name:11s} {r['auc']:6.3f} {r['ap']:6.3f} {r['precision']:6.3f} "
                  f"{r['recall']:6.3f} {r['f1']:6.3f} {r['acc']:6.3f}")
        print(f"macro       AUC={m[scope]['macro_auc']:.3f} AP={m[scope]['macro_ap']:.3f} "
              f"F1={m[scope]['macro_f1']:.3f} Acc={m[scope]['macro_acc']:.3f}")
    if 'by_song' in m:
        bs = m['by_song']
        print(f"-- by song ({bs['n_songs']}): macro-F1 mean={bs['macro_f1_mean']:.3f} "
              f"std={bs['macro_f1_std']:.3f} min={bs['macro_f1_min']:.3f} --")
    if 'sweep' in m:
        best = max(m['sweep'], key=lambda r: r['macro_f1'])
        print(f"-- sweep best: macro_f1={best['macro_f1']:.3f} @ thr={best['threshold']:.2f} --")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='data/frame_cache')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--metadata', default='')
    ap.add_argument('--calibration', default='')
    ap.add_argument('--threshold', type=float, default=0.8)
    ap.add_argument('--batch-items', type=int, default=16)
    ap.add_argument('--note-mode', default='cache', choices=['cache', 'zeros', 'phoneme', 'fallback'])
    ap.add_argument('--out', default='')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--silent', action='store_true')
    args = ap.parse_args()
    m = run_eval(args.cache_dir, args.ckpt, split=args.split, metadata=args.metadata,
                 calibration=args.calibration, threshold=args.threshold,
                 batch_items=args.batch_items, sweep=args.sweep, note_mode=args.note_mode)
    m['note_mode'] = args.note_mode
    if not args.silent:
        print_metrics(m)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(m, f, indent=2, ensure_ascii=False)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
