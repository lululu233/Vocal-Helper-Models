"""Train the frame-level causal technique model on the prepared feature cache.

Run from Tech-Recognition/:
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/train.py --steps 30000
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import Cache, CROP_LEN, MEL_PAD, TECH_KEYS, TECH_NAMES, split_indices  # noqa: E402
from model import DEFAULT_DILATIONS, FrameTechNet  # noqa: E402


class PosIndex:
    """Per-class positive frame positions (item index + local frame) on the train split."""

    def __init__(self, cache, train_idx):
        lists = {c: ([], []) for c in range(6)}
        for ii in train_idx:
            e = cache.items[ii]
            o, T = e['offset'], e['frames']
            lab = cache.labels[o:o + T]
            valid = cache.valid[o:o + T] > 0
            for c in range(6):
                fr = np.flatnonzero((lab[:, c] > 0) & valid)
                if len(fr):
                    lists[c][0].append(np.full(len(fr), ii, dtype=np.int32))
                    lists[c][1].append(fr.astype(np.int32))
        self.items = []
        self.frames = []
        for c in range(6):
            if lists[c][0]:
                self.items.append(np.concatenate(lists[c][0]))
                self.frames.append(np.concatenate(lists[c][1]))
            else:
                self.items.append(np.zeros(0, np.int32))
                self.frames.append(np.zeros(0, np.int32))


def _add_noise_mel(mel_crop, noise_seg, snr_db):
    """Mix a noise log10-mel segment into a signal log10-mel crop in amplitude domain."""
    sa = np.power(10.0, mel_crop.astype(np.float32)).astype(np.float32)
    na = np.power(10.0, noise_seg.astype(np.float32)).astype(np.float32)
    sig_p = float(np.mean(np.square(sa))) + 1e-12
    noi_p = float(np.mean(np.square(na))) + 1e-12
    scale = sig_p / (noi_p * (10.0 ** (snr_db / 10.0)))
    mixed = np.sqrt(np.square(sa) + scale * np.square(na))
    return np.log10(np.maximum(1e-6, mixed)).astype(np.float32)


def sample_batch(cache, train_idx, cum_frames, total_frames, pos_index, rng, batch_size,
                 uniform_ratio=0.5, strong_aug=False, crop_len=CROP_LEN,
                 use_note=False, note_dropout=0.3, noise_prob=0.0,
                 noise_snr=(6.0, 20.0), note_dim=3, phon_fallback_dropout=0.0):
    n_uniform = int(batch_size * uniform_ratio)
    n_target = batch_size - n_uniform
    specs = []
    picks = np.searchsorted(cum_frames, rng.integers(0, total_frames, size=n_uniform), side='right')
    for ii in picks:
        e = cache.items[train_idx[int(ii)]]
        T = e['frames']
        start = 0 if T <= crop_len else int(rng.integers(0, T - crop_len + 1))
        specs.append((train_idx[int(ii)], start))
    classes = np.arange(6)
    rng.shuffle(classes)
    for j in range(n_target):
        c = int(classes[j % 6])
        if len(pos_index.items[c]) == 0:
            continue
        k = int(rng.integers(0, len(pos_index.items[c])))
        ii = int(pos_index.items[c][k])
        fr = int(pos_index.frames[c][k])
        dst = int(rng.integers(crop_len * 3 // 4, crop_len))
        start = fr - dst
        specs.append((ii, start))
    B = len(specs)
    mel = np.full((B, crop_len, 80), MEL_PAD, dtype=np.float32)
    f0 = np.zeros((B, crop_len), dtype=np.float32)
    y = np.zeros((B, crop_len, 6), dtype=np.float32)
    mask = np.zeros((B, crop_len), dtype=np.float32)
    note = np.zeros((B, crop_len, note_dim), dtype=np.float32) if use_note else None
    for b, (ii, start) in enumerate(specs):
        e = cache.items[ii]
        o, T = e['offset'], e['frames']
        s0 = max(0, start)
        s1 = min(T, start + crop_len)
        if s1 <= s0:
            continue
        d0 = s0 - start
        d1 = d0 + (s1 - s0)
        mel[b, d0:d1] = cache.mel[o + s0:o + s1]
        f0[b, d0:d1] = cache.f0[o + s0:o + s1]
        y[b, d0:d1] = cache.labels[o + s0:o + s1]
        mask[b, d0:d1] = cache.valid[o + s0:o + s1]
        if note is not None:
            if cache.note is not None:
                k3 = min(3, note_dim)
                note[b, d0:d1, :k3] = cache.note[o + s0:o + s1, :k3]
            if note_dim > 3:
                kp = min(3, note_dim - 3)
                if cache.phon is not None:
                    note[b, d0:d1, 3:3 + kp] = cache.phon[o + s0:o + s1, :kp]
                else:
                    note[b, d0:d1, 3:3 + kp] = note[b, d0:d1, :kp]

    # noise mixing (amplitude-domain additive noise at target SNR)
    if noise_prob > 0 and cache.noise is not None and len(cache.noise_clips) > 0:
        sel = np.flatnonzero(rng.random(B) < noise_prob)
        n_clips = len(cache.noise_clips)
        for b in sel:
            off, length = cache.noise_clips[int(rng.integers(0, n_clips))]
            if length < crop_len:
                continue
            s = int(rng.integers(0, length - crop_len + 1))
            seg = cache.noise[off + s:off + s + crop_len].astype(np.float32)
            snr = float(rng.uniform(noise_snr[0], noise_snr[1]))
            mel[b] = _add_noise_mel(mel[b], seg, snr)

    if strong_aug:
        gain_db = rng.uniform(-8.0, 8.0, size=(B, 1, 1)).astype(np.float32)
        mel += gain_db / 20.0
        tilt = rng.uniform(-0.15, 0.15, size=(B, 1, 1)).astype(np.float32)
        axis = ((np.arange(80, dtype=np.float32) - 40.0) / 40.0).reshape(1, 1, 80)
        mel += tilt * axis
        if rng.random() < 0.5:
            n_noisy = max(1, B // 4)
            idx = rng.choice(B, size=n_noisy, replace=False)
            sigma = float(rng.uniform(0.01, 0.04))
            mel[idx] += rng.normal(0.0, sigma, size=(n_noisy, crop_len, 80)).astype(np.float32)
        pos = f0 > 0
        npos = int(pos.sum())
        if npos > 0:
            vals = f0[pos]
            vals *= (2.0 ** (rng.normal(0.0, 0.18, size=npos).astype(np.float32) / 12.0))
            vals[rng.random(npos) < 0.05] = 0.0
            f0[pos] = vals
    else:
        gain_db = rng.uniform(-6.0, 6.0, size=(B, 1, 1)).astype(np.float32)
        mel += gain_db / 20.0
        if rng.random() < 0.6:
            n_noisy = max(1, B // 4)
            idx = rng.choice(B, size=n_noisy, replace=False)
            sigma = float(rng.uniform(0.01, 0.04))
            mel[idx] += rng.normal(0.0, sigma, size=(n_noisy, crop_len, 80)).astype(np.float32)
        pos = f0 > 0
        npos = int(pos.sum())
        if npos > 0:
            vals = f0[pos]
            vals *= (2.0 ** (rng.normal(0.0, 0.12, size=npos).astype(np.float32) / 12.0))
            vals[rng.random(npos) < 0.03] = 0.0
            f0[pos] = vals
    if note is not None and note_dropout > 0:
        drop = rng.random(B) < note_dropout
        note[drop] = 0.0
    if note is not None and note_dim >= 6 and phon_fallback_dropout > 0:
        fb = rng.random(B) < phon_fallback_dropout
        note[fb, :, 3:6] = note[fb, :, :3]
    return (torch.from_numpy(mel), torch.from_numpy(f0), torch.from_numpy(y),
            torch.from_numpy(mask),
            None if note is None else torch.from_numpy(note))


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


def compute_metrics(ys, ps, threshold=0.8):
    y = np.concatenate(ys, axis=0)
    p = np.concatenate(ps, axis=0)
    res = {}
    aps, aucs, f1s = [], [], []
    for c, name in enumerate(TECH_NAMES):
        yc = y[:, c].astype(np.int64)
        pc = p[:, c].astype(np.float64)
        auc = roc_auc(yc, pc)
        ap = average_precision(yc, pc)
        pred = pc >= threshold
        tp = int((pred & (yc == 1)).sum())
        fp = int((pred & (yc == 0)).sum())
        fn = int((~pred & (yc == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        res[name] = {
            'auc': round(auc, 4), 'ap': round(ap, 4), 'precision': round(prec, 4),
            'recall': round(rec, 4), 'f1': round(f1, 4), 'support': int(yc.sum()),
        }
        aps.append(ap)
        aucs.append(auc)
        f1s.append(f1)
    res['macro_ap'] = round(float(np.nanmean(aps)), 4)
    res['macro_auc'] = round(float(np.nanmean(aucs)), 4)
    res['macro_f1'] = round(float(np.nanmean(f1s)), 4)
    res['threshold'] = threshold
    return res


@torch.no_grad()
def collect_probs(model, cache, item_indices, device, batch_items=16):
    model.eval()
    order = sorted(item_indices, key=lambda i: cache.items[i]['frames'])
    note_dim = int(getattr(model, 'note_dim', 0))
    ys, ps = [], []

    def flush(batch):
        if not batch:
            return
        max_t = max(cache.items[i]['frames'] for i in batch)
        mel = np.full((len(batch), max_t, 80), MEL_PAD, dtype=np.float32)
        f0 = np.zeros((len(batch), max_t), dtype=np.float32)
        note = (np.zeros((len(batch), max_t, note_dim), dtype=np.float32)
                if note_dim > 0 else None)
        for b, ii in enumerate(batch):
            e = cache.items[ii]
            o, T = e['offset'], e['frames']
            mel[b, :T] = cache.mel[o:o + T]
            f0[b, :T] = cache.f0[o:o + T]
            if note is not None:
                k3 = min(3, note_dim)
                if cache.note is not None:
                    note[b, :T, :k3] = cache.note[o:o + T, :k3]
                if note_dim > 3:
                    kp = min(3, note_dim - 3)
                    if cache.phon is not None:
                        note[b, :T, 3:3 + kp] = cache.phon[o:o + T, :kp]
                    else:
                        note[b, :T, 3:3 + kp] = note[b, :T, :kp]
        mel_t = torch.from_numpy(mel).to(device)
        f0_t = torch.from_numpy(f0).to(device)
        if note_dim > 0:
            logits = model(mel_t, f0_t, torch.from_numpy(note).to(device))
        else:
            logits = model(mel_t, f0_t)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        for b, ii in enumerate(batch):
            e = cache.items[ii]
            o, T = e['offset'], e['frames']
            lab = cache.labels[o:o + T]
            valid = cache.valid[o:o + T] > 0
            ys.append(lab[valid].astype(np.uint8))
            ps.append(probs[b, :T][valid].astype(np.float32))

    batch = []
    for ii in order:
        batch.append(ii)
        if len(batch) >= batch_items:
            flush(batch)
            batch = []
    flush(batch)
    return ys, ps


def evaluate(model, cache, indices, device, threshold=0.8):
    ys, ps = collect_probs(model, cache, indices, device)
    return compute_metrics(ys, ps, threshold=threshold), ys, ps


def _load_init_weights(model, path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    sd = ck['model']
    cur = model.state_dict()
    loaded, skipped = 0, []
    for k, v in sd.items():
        if k in cur and cur[k].shape == v.shape:
            cur[k] = v.clone()
            loaded += 1
        elif (k == 'in_proj.weight' and k in cur and v.ndim == 2 and cur[k].ndim == 2
              and v.shape[0] == cur[k].shape[0] and v.shape[1] < cur[k].shape[1]):
            # Preserve learned columns when extending note features (e.g. 3 -> 6 dims).
            cur[k][:, :v.shape[1]] = v
            loaded += 1
        else:
            skipped.append(k)
    model.load_state_dict(cur)
    return loaded, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='data/frame_cache')
    ap.add_argument('--out-dir', default='data/frame_model')
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--dilations', default='1,1,2,4,8,16')
    ap.add_argument('--note-dim', type=int, default=0)
    ap.add_argument('--use-dsp-feats', action='store_true',
                    help='append causal pitch-dynamics + spectral summary features inside the model')
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--crop-len', type=int, default=CROP_LEN)
    ap.add_argument('--aug', choices=['classic', 'strong'], default='classic')
    ap.add_argument('--noise-prob', type=float, default=0.0)
    ap.add_argument('--noise-snr-min', type=float, default=6.0)
    ap.add_argument('--noise-snr-max', type=float, default=20.0)
    ap.add_argument('--note-dropout', type=float, default=0.3)
    ap.add_argument('--phon-fallback-dropout', type=float, default=0.15,
                    help='for 6-dim note_feat, drop phoneme channels to note channels')
    ap.add_argument('--focal-gamma', type=float, default=0.0)
    ap.add_argument('--init-ckpt', default='')
    ap.add_argument('--include-val', action='store_true',
                    help='also train on the val split (for the final train+val run)')
    ap.add_argument('--val-every', type=int, default=1000)
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--pos-weight', type=str, default='auto',
                    help="'auto' or comma list of 6 weights")
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--eval-split', default='test')
    ap.add_argument('--metadata', default='')
    ap.add_argument('--calibration', default='')
    ap.add_argument('--threshold', type=float, default=0.8)
    ap.add_argument('--sliding-check', action='store_true',
                    help='verify sliding-window last-frame equals full-length on first items')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[train] device={device}', flush=True)

    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    print(f'[train] items train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} '
          f'noise_bank={"yes" if cache.noise is not None else "no"} '
          f'note={"yes" if cache.note is not None else "no"}', flush=True)

    dilations = tuple(int(x) for x in args.dilations.split(',') if x.strip())

    if args.eval_only:
        from common import load_metadata, resolve_metadata_path
        from evaluate import (
            apply_calibration, collect_logits, evaluate_outputs, load_calibration,
            print_metrics,
        )
        ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=True)
        model = FrameTechNet(**ckpt['config'])
        model.set_norm(ckpt['mel_mean'], ckpt['mel_std'])
        model.load_state_dict(ckpt['model'])
        model.to(device).eval()
        split_map = {'train': train_idx, 'val': val_idx, 'test': test_idx}
        idxs = split_map[args.eval_split]
        t0 = time.time()
        meta_path = resolve_metadata_path(cache, args.metadata)
        meta = load_metadata(meta_path) if meta_path else {}
        cal = load_calibration(args.calibration)
        outputs = collect_logits(model, cache, idxs, device)
        metrics = evaluate_outputs(cache, outputs, idxs, meta,
                                   threshold=args.threshold, cal=cal)
        metrics['split'] = args.eval_split
        metrics['cache_dir'] = args.cache_dir
        metrics['metadata_path'] = meta_path
        metrics['calibration'] = cal
        print_metrics(metrics, title='eval')
        with open(os.path.join(args.out_dir, f'metrics_{args.eval_split}.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print('wrote', os.path.join(args.out_dir, f'metrics_{args.eval_split}.json'), flush=True)
        if args.sliding_check:
            crop_len = args.crop_len
            ii = idxs[0]
            e = cache.items[ii]
            o, T = e['offset'], e['frames']
            note_dim = int(getattr(model, 'note_dim', 0))
            note_full = None
            if note_dim > 0:
                nn = np.zeros((1, T, note_dim), dtype=np.float32)
                if cache.note is not None:
                    nn[0] = cache.note[o:o + T]
                note_full = torch.from_numpy(nn).to(device)
            mel_full = torch.from_numpy(cache.mel[o:o + T].astype(np.float32)).unsqueeze(0).to(device)
            f0_full = torch.from_numpy(cache.f0[o:o + T]).unsqueeze(0).to(device)
            with torch.no_grad():
                z = (model(mel_full, f0_full, note_full) if note_dim > 0
                     else model(mel_full, f0_full))
                full = apply_calibration(z[0].cpu().numpy(), cal)
                diffs = []
                for t in range(crop_len - 1, T, 4):
                    mel_w = cache.mel[o + t - crop_len + 1:o + t + 1].astype(np.float32)
                    f0_w = cache.f0[o + t - crop_len + 1:o + t + 1]
                    if note_dim > 0:
                        nw = np.zeros((1, crop_len, note_dim), dtype=np.float32)
                        if cache.note is not None:
                            nw[0] = cache.note[o + t - crop_len + 1:o + t + 1]
                        zw = model(torch.from_numpy(mel_w).unsqueeze(0).to(device),
                                   torch.from_numpy(f0_w).unsqueeze(0).to(device),
                                   torch.from_numpy(nw).to(device))
                    else:
                        zw = model(torch.from_numpy(mel_w).unsqueeze(0).to(device),
                                   torch.from_numpy(f0_w).unsqueeze(0).to(device))
                    out = apply_calibration(zw[0, -1].cpu().numpy(), cal)
                    diffs.append(float(np.abs(out - full[t]).max()))
                print(f'[train] sliding-vs-full max diff={max(diffs):.2e} '
                      f'(frames {crop_len - 1}..{T}, T={T})', flush=True)
        print(f'[train] eval done in {time.time() - t0:.1f}s', flush=True)
        return

    rates = np.asarray(cache.norm['label_rates'], dtype=np.float64)
    if args.pos_weight == 'auto':
        w = np.clip(np.sqrt((1.0 - rates) / np.maximum(rates, 1e-4)) * 0.6, 1.0, 5.0)
    else:
        w = np.asarray([float(x) for x in args.pos_weight.split(',')], dtype=np.float64)
    pos_weight = torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, 6)
    print(f'[train] label rates={rates.round(4).tolist()} pos_weight={w.round(3).tolist()}', flush=True)

    if args.include_val:
        train_idx = train_idx + val_idx
    model = FrameTechNet(hidden=args.hidden, dropout=args.dropout, dilations=dilations,
                         note_dim=args.note_dim, use_dsp_feats=args.use_dsp_feats).to(device)
    model.set_norm(cache.norm['mel_mean'], cache.norm['mel_std'])
    if args.init_ckpt:
        loaded, skipped = _load_init_weights(model, args.init_ckpt)
        print(f'[train] init from {args.init_ckpt}: loaded {loaded} tensors, skipped {skipped}', flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[train] model params={n_params} config={model.config} crop_len={args.crop_len} '
          f'aug={args.aug} noise_prob={args.noise_prob} focal={args.focal_gamma}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = min(500, max(1, args.steps // 10))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 1e-5 + (args.lr - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))

    train_frames = np.asarray([cache.items[i]['frames'] for i in train_idx], dtype=np.int64)
    cum_frames = np.cumsum(train_frames)
    total_train_frames = int(cum_frames[-1])
    t0 = time.time()
    pos_index = PosIndex(cache, train_idx)
    print(f'[train] pos index built in {time.time() - t0:.1f}s: '
          f'{[len(x) for x in pos_index.items]}', flush=True)
    rng = np.random.default_rng(args.seed)

    best_ap = -1.0
    best_step = -1
    log_path = os.path.join(args.out_dir, 'train.log')
    best_path = os.path.join(args.out_dir, 'best.pt')
    t_start = time.time()
    running_loss = 0.0
    for step in range(args.steps):
        for pg in opt.param_groups:
            pg['lr'] = lr_at(step)
        model.train()
        mel, f0, y, mask, note = sample_batch(
            cache, train_idx, cum_frames, total_train_frames, pos_index, rng,
            args.batch_size, strong_aug=(args.aug == 'strong'),
            crop_len=args.crop_len, use_note=(args.note_dim > 0),
            note_dropout=args.note_dropout, noise_prob=args.noise_prob,
            noise_snr=(args.noise_snr_min, args.noise_snr_max),
            note_dim=args.note_dim, phon_fallback_dropout=args.phon_fallback_dropout)
        mel = mel.to(device)
        f0 = f0.to(device)
        y = y.to(device)
        mask = mask.to(device)
        if args.note_dim > 0:
            note = note.to(device)
            logits = model(mel, f0, note)
        else:
            logits = model(mel, f0)
        loss_elem = F.binary_cross_entropy_with_logits(logits, y, reduction='none',
                                                       pos_weight=pos_weight)
        if args.focal_gamma > 0:
            with torch.no_grad():
                p = torch.sigmoid(logits)
                pt = y * p + (1.0 - y) * (1.0 - p)
                mod = (1.0 - pt).clamp(min=0.0, max=1.0) ** args.focal_gamma
            loss_elem = loss_elem * mod
        loss = (loss_elem.sum(dim=-1) * mask).sum() / (mask.sum() * 6.0).clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running_loss += float(loss.item())
        if (step + 1) % args.log_every == 0:
            msg = (f'[train] step {step + 1}/{args.steps} loss={running_loss / args.log_every:.4f} '
                   f'lr={lr_at(step):.2e} elapsed={time.time() - t_start:.0f}s')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
            running_loss = 0.0
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            tv = time.time()
            model.eval()
            metrics, _, _ = evaluate(model, cache, val_idx, device)
            msg = (f'[val] step {step + 1} macro_ap={metrics["macro_ap"]} macro_auc={metrics["macro_auc"]} '
                   f'macro_f1={metrics["macro_f1"]} ({time.time() - tv:.1f}s)')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step + 1, 'val': metrics}) + '\n')
            if metrics['macro_ap'] > best_ap:
                best_ap = metrics['macro_ap']
                best_step = step + 1
                ckpt = {
                    'model': model.state_dict(),
                    'config': model.config,
                    'mel_mean': cache.norm['mel_mean'],
                    'mel_std': cache.norm['mel_std'],
                    'step': step + 1,
                    'val_metrics': metrics,
                    'label_rates': cache.norm['label_rates'],
                    'train_args': {
                        'crop_len': args.crop_len, 'aug': args.aug,
                        'noise_prob': args.noise_prob, 'focal_gamma': args.focal_gamma,
                    },
                }
                torch.save(ckpt, best_path)
                print(f'[train] saved best.pt (macro_ap={best_ap}, step={best_step})', flush=True)
    print(f'[train] done in {time.time() - t_start:.0f}s; best macro_ap={best_ap} @ step {best_step}', flush=True)


if __name__ == '__main__':
    main()
