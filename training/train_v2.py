"""Train the frame-level causal technique model (v2 pipeline).

Improvements over train.py (all optional; defaults reproduce train.py recipe):
  - --ram-cache: load train/val arrays into RAM (E: memmap random reads dominate step time)
  - GPU augmentation (noise mixing incl. extended noise bank, reverb taps, SpecAug,
    gain/tilt/noise/f0 jitter) -> ~3-4x faster steps
  - --ema-decay: exponential moving average weights, used for val selection + checkpoint
  - --focal-gamma, --class-sampling-weights: loss / sampling tweaks
  - --phon-aux-weight: phoneme-pooled auxiliary BCE using true phoneme indices (train only)
  - --kd-cache / --kd-lambda / --kd-temp: soft-label distillation from a teacher cache

Run from Tech-Recognition/:
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/train_v2.py --help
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
from model import FrameTechNet  # noqa: E402


class RamCacheView:
    """Compact RAM copy of selected items, keeping the original item indexing."""

    def __init__(self, cache, keep_indices, log=print):
        self.norm = cache.norm
        self.index = cache.index
        self.noise = cache.noise
        self.noise_clips = cache.noise_clips
        self.noise2 = None
        self.noise2_clips = []
        self.items = [dict(e) for e in cache.items]
        self.orig_off = np.asarray([e['offset'] for e in cache.items], dtype=np.int64)
        keep = sorted(set(int(i) for i in keep_indices))
        total = int(sum(self.items[i]['frames'] for i in keep))
        t0 = time.time()
        self.mel = np.empty((total, 80), dtype=np.float16)
        self.f0 = np.empty((total,), dtype=np.float32)
        self.labels = np.empty((total, 6), dtype=np.uint8)
        self.valid = np.empty((total,), dtype=np.uint8)
        self.note = np.empty((total, 3), dtype=np.float16) if cache.note is not None else None
        self.ph = np.empty((total,), dtype=np.uint16) if cache.ph is not None else None
        self.phon = np.empty((total, 3), dtype=np.float16) if cache.phon is not None else None
        cur = 0
        for i in keep:
            e = self.items[i]
            o, T = int(e['offset']), int(e['frames'])
            self.mel[cur:cur + T] = cache.mel[o:o + T]
            self.f0[cur:cur + T] = cache.f0[o:o + T]
            self.labels[cur:cur + T] = cache.labels[o:o + T]
            self.valid[cur:cur + T] = cache.valid[o:o + T]
            if self.note is not None:
                self.note[cur:cur + T] = cache.note[o:o + T]
            if self.ph is not None:
                self.ph[cur:cur + T] = cache.ph[o:o + T]
            if self.phon is not None:
                self.phon[cur:cur + T] = cache.phon[o:o + T]
            e['offset'] = cur
            cur += T
        self.ram_off = np.full(len(self.items), -1, dtype=np.int64)
        self.ram_off[keep] = [self.items[i]['offset'] for i in keep]
        log(f'[ram-cache] loaded {len(keep)} items / {total / 187.5 / 3600:.1f} h '
            f'({total * 80 * 2 / 1e9:.2f} GB mel) in {time.time() - t0:.1f}s')


class NoiseBank:
    """One or more noise mel banks concatenated in RAM."""

    def __init__(self, arrays, clips):
        self.mel = np.concatenate(arrays, axis=0) if arrays else None
        self.clips = clips

    @classmethod
    def from_cache(cls, cache, cache_dir, ext=True):
        arrays, clips = [], []
        if cache.noise is not None and cache.noise_clips:
            arrays.append(np.array(cache.noise))
            clips.extend(cache.noise_clips)
        if ext:
            p = os.path.join(cache_dir, 'noise_mel_ext.f16')
            pi = os.path.join(cache_dir, 'noise_index_ext.json')
            if os.path.exists(p) and os.path.exists(pi):
                with open(pi, encoding='utf-8') as f:
                    ni = json.load(f)
                arr = np.memmap(p, dtype=np.float16, mode='r',
                                shape=(ni['total_frames'], 80))
                arrays.append(np.array(arr))
                clips.extend(list(zip(ni['offsets'], ni['lengths'])))
        return cls(arrays, clips)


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


def sample_raw(cache, train_idx, cum_frames, total_frames, pos_index, rng, batch_size,
               uniform_ratio, crop_len, use_note, note_dim, class_weights=None,
               orig_off=None):
    """Gather crops (numpy, CPU) -> dict of numpy arrays."""
    n_uniform = int(batch_size * uniform_ratio)
    n_target = batch_size - n_uniform
    specs = []
    picks = np.searchsorted(cum_frames, rng.integers(0, total_frames, size=n_uniform),
                            side='right')
    for ii in picks:
        li = int(train_idx[int(ii)])
        T = cache.items[li]['frames']
        start = 0 if T <= crop_len else int(rng.integers(0, T - crop_len + 1))
        specs.append((li, start))
    if class_weights is None:
        classes = np.arange(6)
        rng.shuffle(classes)
        cls_seq = [int(classes[j % 6]) for j in range(n_target)]
    else:
        w = np.asarray(class_weights, dtype=np.float64)
        w = w / w.sum()
        cls_seq = rng.choice(6, size=n_target, p=w).astype(int).tolist()
    for j in range(n_target):
        c = cls_seq[j]
        if len(pos_index.items[c]) == 0:
            continue
        k = int(rng.integers(0, len(pos_index.items[c])))
        li = int(pos_index.items[c][k])
        fr = int(pos_index.frames[c][k])
        dst = int(rng.integers(crop_len * 3 // 4, crop_len))
        specs.append((li, fr - dst))
    B = len(specs)
    mel = np.full((B, crop_len, 80), MEL_PAD, dtype=np.float32)
    f0 = np.zeros((B, crop_len), dtype=np.float32)
    y = np.zeros((B, crop_len, 6), dtype=np.float32)
    mask = np.zeros((B, crop_len), dtype=np.float32)
    note = np.zeros((B, crop_len, note_dim), dtype=np.float32) if use_note else None
    ph = np.full((B, crop_len), -1, dtype=np.int32)
    fidx = np.full((B, crop_len), -1, dtype=np.int64)
    item_arr = np.zeros(B, dtype=np.int64)
    start_arr = np.zeros(B, dtype=np.int64)
    ram_off = getattr(cache, 'ram_off', None)
    for b, (li, start) in enumerate(specs):
        item_arr[b] = li
        start_arr[b] = start
        e = cache.items[li]
        o = int(ram_off[li]) if ram_off is not None else int(e['offset'])
        oo = int(orig_off[li]) if orig_off is not None else int(e['offset'])
        T = e['frames']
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
        if cache.ph is not None:
            pv = cache.ph[o + s0:o + s1]
            pv = pv.astype(np.int32)
            pv[pv == 65535] = -1
            ph[b, d0:d1] = pv
        fidx[b, d0:d1] = oo + s0 + np.arange(s1 - s0, dtype=np.int64)
    return {'mel': mel, 'f0': f0, 'y': y, 'mask': mask, 'note': note,
            'ph': ph, 'fidx': fidx, 'B': B,
            'item_idx': item_arr, 'start': start_arr}


def sample_noise_segments(noise_bank, sel, rng, crop_len):
    """Return numpy float32 [len(sel), crop_len, 80] noise mel crops."""
    if len(sel) == 0 or noise_bank is None or noise_bank.mel is None or not noise_bank.clips:
        return None
    out = np.full((len(sel), crop_len, 80), MEL_PAD, dtype=np.float32)
    n_clips = len(noise_bank.clips)
    ok = np.zeros(len(sel), dtype=bool)
    for k in range(len(sel)):
        for _ in range(4):
            off, length = noise_bank.clips[int(rng.integers(0, n_clips))]
            if length < crop_len:
                continue
            s = int(rng.integers(0, length - crop_len + 1))
            out[k] = noise_bank.mel[off + s:off + s + crop_len]
            ok[k] = True
            break
    return out, ok


def augment_on_gpu(raw, device, noise_bank, rng, args):
    """Baseline-equivalent + extended augmentation on GPU tensors."""
    mel = torch.from_numpy(raw['mel']).to(device)
    f0 = torch.from_numpy(raw['f0']).to(device)
    note = None if raw['note'] is None else torch.from_numpy(raw['note']).to(device)
    B, T, _ = mel.shape
    strong = args.aug == 'strong'

    # 1) noise mixing (amplitude-domain, same math as train.py)
    if args.noise_prob > 0 and noise_bank is not None and noise_bank.mel is not None \
            and len(noise_bank.clips) > 0:
        sel = np.flatnonzero(rng.random(B) < args.noise_prob)
        if len(sel):
            res = sample_noise_segments(noise_bank, sel, rng, T)
            if res is not None:
                seg_np, ok = res
                segs = torch.from_numpy(seg_np).to(device)
                snr = torch.empty(len(sel), device=device).uniform_(
                    float(args.noise_snr_min), float(args.noise_snr_max))
                m_sel = mel[sel]
                sa = torch.pow(10.0, m_sel)
                na = torch.pow(10.0, segs)
                sig_p = torch.mean(sa * sa, dim=(1, 2), keepdim=True).clamp(min=1e-12)
                noi_p = torch.mean(na * na, dim=(1, 2), keepdim=True).clamp(min=1e-12)
                scale = sig_p / (noi_p * torch.pow(10.0, snr / 10.0).view(-1, 1, 1))
                mixed = torch.sqrt(sa * sa + scale * na * na)
                out = torch.log10(mixed.clamp(min=1e-6))
                keep = torch.from_numpy(ok).to(device)
                out = torch.where(keep.view(-1, 1, 1), out, m_sel)
                mel = mel.clone()
                mel[sel] = out

    # 2) reverb-like energy smear (random delayed copies on energy spectrogram)
    if args.reverb_prob > 0:
        sel = np.flatnonzero(rng.random(B) < args.reverb_prob)
        if len(sel):
            mel = mel.clone()
            for b in sel:
                d = int(rng.integers(args.reverb_delay_min, args.reverb_delay_max + 1))
                g = float(rng.uniform(args.reverb_gain_min, args.reverb_gain_max))
                if d <= 0 or d >= T:
                    continue
                a = torch.pow(10.0, mel[b])
                a2 = a.clone()
                a2[d:] = torch.sqrt(a[d:] * a[d:] + (g * a[:-d]) * (g * a[:-d]))
                mel[b] = torch.log10(a2.clamp(min=1e-6))

    # 3) gain / tilt / light noise / f0 jitter (matching train.py)
    if strong:
        gain_db = torch.empty(B, 1, 1, device=device).uniform_(-8.0, 8.0)
        mel = mel + gain_db / 20.0
        tilt = torch.empty(B, 1, 1, device=device).uniform_(-0.15, 0.15)
        axis = torch.linspace(-1.0, 1.0, 80, device=device).view(1, 1, 80)
        mel = mel + tilt * axis
        if rng.random() < 0.5:
            n_noisy = max(1, B // 4)
            idx = rng.choice(B, size=n_noisy, replace=False)
            sigma = float(rng.uniform(0.01, 0.04))
            mel = mel.clone()
            mel[idx] += torch.randn(n_noisy, T, 80, device=device) * sigma
        pos = f0 > 0
        npos = int(pos.sum().item())
        if npos > 0:
            vals = f0[pos]
            vals = vals * torch.pow(2.0, torch.randn(npos, device=device) * 0.18 / 12.0)
            drop = torch.rand(npos, device=device) < 0.05
            vals = torch.where(drop, torch.zeros_like(vals), vals)
            f0 = f0.clone()
            f0[pos] = vals
    else:
        gain_db = torch.empty(B, 1, 1, device=device).uniform_(-6.0, 6.0)
        mel = mel + gain_db / 20.0
        if rng.random() < 0.6:
            n_noisy = max(1, B // 4)
            idx = rng.choice(B, size=n_noisy, replace=False)
            sigma = float(rng.uniform(0.01, 0.04))
            mel = mel.clone()
            mel[idx] += torch.randn(n_noisy, T, 80, device=device) * sigma
        pos = f0 > 0
        npos = int(pos.sum().item())
        if npos > 0:
            vals = f0[pos]
            vals = vals * torch.pow(2.0, torch.randn(npos, device=device) * 0.12 / 12.0)
            drop = torch.rand(npos, device=device) < 0.03
            vals = torch.where(drop, torch.zeros_like(vals), vals)
            f0 = f0.clone()
            f0[pos] = vals

    # 4) SpecAugment-style band/time masking (replaces with crop mean)
    if args.specaug_prob > 0:
        sel = np.flatnonzero(rng.random(B) < args.specaug_prob)
        if len(sel):
            mel = mel.clone()
            for b in sel:
                mean_val = float(mel[b].mean().item())
                if rng.random() < 0.8:
                    w = int(rng.integers(2, args.specaug_freq_max + 1))
                    f0b = int(rng.integers(0, 80 - w + 1))
                    mel[b, :, f0b:f0b + w] = mean_val
                if rng.random() < 0.8:
                    w = int(rng.integers(2, args.specaug_time_max + 1))
                    t0b = int(rng.integers(0, T - w + 1))
                    mel[b, t0b:t0b + w, :] = mean_val

    # 5) note-feature dropout / phoneme->note fallback
    if note is not None and args.note_dropout > 0:
        drop = rng.random(B) < args.note_dropout
        if drop.any():
            note = note.clone()
            note[torch.from_numpy(drop).to(device)] = 0.0
    if note is not None and args.note_dim >= 6 and args.phon_fallback_dropout > 0:
        fb = rng.random(B) < args.phon_fallback_dropout
        if fb.any():
            note = note.clone()
            idx = torch.from_numpy(fb).to(device)
            note[idx, :, 3:6] = note[idx, :, :3]

    y = torch.from_numpy(raw['y']).to(device)
    mask = torch.from_numpy(raw['mask']).to(device)
    return mel, f0, y, mask, note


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
def collect_probs(model, cache, item_indices, device, batch_items=32):
    model.eval()
    order = sorted(item_indices, key=lambda i: cache.items[i]['frames'])
    note_dim = int(getattr(model, 'note_dim', 0))
    lookahead = int(getattr(model, 'lookahead', 0))
    ys, ps = [], []

    def flush(batch):
        if not batch:
            return
        max_t = max(cache.items[i]['frames'] for i in batch)
        t_eff = max_t + lookahead
        mel = np.full((len(batch), t_eff, 80), MEL_PAD, dtype=np.float32)
        f0 = np.zeros((len(batch), t_eff), dtype=np.float32)
        note = (np.zeros((len(batch), t_eff, note_dim), dtype=np.float32)
                if note_dim > 0 else None)
        for b, ii in enumerate(batch):
            e = cache.items[ii]
            o, T = e['offset'], e['frames']
            mel[b, :T] = cache.mel[o:o + T]
            f0[b, :T] = cache.f0[o:o + T]
            if lookahead > 0:
                mel[b, T:T + lookahead] = cache.mel[o + T - 1]
                f0[b, T:T + lookahead] = cache.f0[o + T - 1]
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
                if lookahead > 0:
                    note[b, T:T + lookahead] = note[b, T - 1:T]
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
    return compute_metrics(ys, ps, threshold=threshold)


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
            # Preserve learned columns; zero-init newly added feature columns.
            cur[k][:, :v.shape[1]] = v
            cur[k][:, v.shape[1]:] = 0.0
            loaded += 1
        else:
            skipped.append(k)
    model.load_state_dict(cur)
    return loaded, skipped


def phoneme_aux_loss(logits, y, ph, mask, pos_weight):
    sel = (ph >= 0) & (mask > 0)
    if not bool(sel.any()):
        return logits.sum() * 0.0
    B = logits.shape[0]
    device = logits.device
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(ph)
    ids = (b_idx * 65536 + ph.clamp(min=0))[sel]
    uniq, inv = torch.unique(ids, return_inverse=True)
    lg = logits[sel]
    yy = y[sel]
    n = int(uniq.shape[0])
    counts = torch.zeros(n, device=device, dtype=logits.dtype)
    counts.index_add_(0, inv, torch.ones_like(inv, dtype=logits.dtype))
    sums = torch.zeros((n, 6), device=device, dtype=logits.dtype)
    sums.index_add_(0, inv, lg)
    tsum = torch.zeros((n, 6), device=device, dtype=logits.dtype)
    tsum.index_add_(0, inv, yy)
    c = counts.clamp(min=1.0).unsqueeze(-1)
    return F.binary_cross_entropy_with_logits(sums / c, tsum / c,
                                              pos_weight=pos_weight.squeeze(0).squeeze(0)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--out-dir', default='data/frame_model')
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--total-steps', type=int, default=0,
                    help='lr schedule horizon (default = steps; set > steps for early-stopped grid runs)')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--dilations', default='1,1,2,4,8,16')
    ap.add_argument('--note-dim', type=int, default=0)
    ap.add_argument('--use-dsp-feats', action='store_true')
    ap.add_argument('--use-dsp-v2', action='store_true')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--lookahead', type=int, default=0,
                    help='future frames aggregated into the head (0 = causal)')
    ap.add_argument('--lookahead-rank', type=int, default=32)
    ap.add_argument('--lookahead-ds', action='store_true',
                    help='compute lookahead at the strided hidden rate (cheaper; ~same L frames)')
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--crop-len', type=int, default=CROP_LEN)
    ap.add_argument('--aug', choices=['classic', 'strong'], default='classic')
    ap.add_argument('--noise-prob', type=float, default=0.0)
    ap.add_argument('--noise-snr-min', type=float, default=6.0)
    ap.add_argument('--noise-snr-max', type=float, default=20.0)
    ap.add_argument('--no-noise-ext', action='store_true')
    ap.add_argument('--note-dropout', type=float, default=0.3)
    ap.add_argument('--phon-fallback-dropout', type=float, default=0.15)
    ap.add_argument('--focal-gamma', type=float, default=0.0)
    ap.add_argument('--init-ckpt', default='')
    ap.add_argument('--include-val', action='store_true')
    ap.add_argument('--val-every', type=int, default=1000)
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--pos-weight', type=str, default='auto')
    ap.add_argument('--ram-cache', action='store_true')
    ap.add_argument('--ema-decay', type=float, default=0.0)
    ap.add_argument('--class-sampling-weights', type=str, default='',
                    help='comma list of 6 weights for targeted sampling classes')
    ap.add_argument('--phon-aux-weight', type=float, default=0.0)
    ap.add_argument('--reverb-prob', type=float, default=0.0)
    ap.add_argument('--reverb-delay-min', type=int, default=2)
    ap.add_argument('--reverb-delay-max', type=int, default=24)
    ap.add_argument('--reverb-gain-min', type=float, default=0.1)
    ap.add_argument('--reverb-gain-max', type=float, default=0.45)
    ap.add_argument('--specaug-prob', type=float, default=0.0)
    ap.add_argument('--specaug-freq-max', type=int, default=12)
    ap.add_argument('--specaug-time-max', type=int, default=16)
    ap.add_argument('--kd-cache', default='',
                    help='teacher logits .f16 memmap file [total_frames, 6] (float16 logits)')
    ap.add_argument('--kd-lambda', type=float, default=0.0)
    ap.add_argument('--kd-temp', type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[train_v2] device={device}', flush=True)

    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    orig_off = np.asarray([e['offset'] for e in cache.items], dtype=np.int64)
    if args.ram_cache:
        cache = RamCacheView(cache, train_idx + val_idx)
    noise_bank = NoiseBank.from_cache(cache, args.cache_dir, ext=not args.no_noise_ext)
    print(f'[train_v2] items train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} '
          f'noise_clips={len(noise_bank.clips)} note={"yes" if cache.note is not None else "no"}',
          flush=True)

    dilations = tuple(int(x) for x in args.dilations.split(',') if x.strip())
    rates = np.asarray(cache.norm['label_rates'], dtype=np.float64)
    if args.pos_weight == 'auto':
        w = np.clip(np.sqrt((1.0 - rates) / np.maximum(rates, 1e-4)) * 0.6, 1.0, 5.0)
    else:
        w = np.asarray([float(x) for x in args.pos_weight.split(',')], dtype=np.float64)
    pos_weight = torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, 6)
    print(f'[train_v2] label rates={rates.round(4).tolist()} pos_weight={w.round(3).tolist()}',
          flush=True)
    class_weights = None
    if args.class_sampling_weights:
        class_weights = [float(x) for x in args.class_sampling_weights.split(',')]

    if args.include_val:
        train_idx = train_idx + val_idx
    model = FrameTechNet(hidden=args.hidden, dropout=args.dropout, dilations=dilations,
                         note_dim=args.note_dim, use_dsp_feats=args.use_dsp_feats,
                         use_dsp_v2=args.use_dsp_v2, stride=args.stride,
                         lookahead=args.lookahead, lookahead_rank=args.lookahead_rank,
                         lookahead_ds=args.lookahead_ds).to(device)
    model.set_norm(cache.norm['mel_mean'], cache.norm['mel_std'])
    if args.init_ckpt:
        loaded, skipped = _load_init_weights(model, args.init_ckpt)
        print(f'[train_v2] init from {args.init_ckpt}: loaded {loaded}, skipped {skipped}',
              flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[train_v2] model params={n_params} config={model.config} crop_len={args.crop_len} '
          f'aug={args.aug} noise_prob={args.noise_prob} focal={args.focal_gamma} '
          f'ema={args.ema_decay} phon_aux={args.phon_aux_weight} kd={args.kd_lambda}',
          flush=True)

    teacher = None
    if args.kd_cache:
        # teacher cache is a flat float16 [total_frames, 6] logits memmap over the original layout
        import json as _json
        meta_path = os.path.join(os.path.dirname(args.kd_cache), 'teacher_meta.json')
        total_frames = int(cache.index['total_frames'])
        if os.path.exists(meta_path):
            with open(meta_path, encoding='utf-8') as f:
                tm = _json.load(f)
            total_frames = int(tm.get('total_frames', total_frames))
        teacher = np.asarray(np.memmap(args.kd_cache, dtype=np.float16, mode='r',
                                       shape=(total_frames, 6)))
        if args.ram_cache:
            teacher = np.array(teacher)
        print(f'[train_v2] teacher cache={args.kd_cache} frames={total_frames} '
              f'lambda={args.kd_lambda} T={args.kd_temp} ram={args.ram_cache}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.total_steps if args.total_steps > 0 else args.steps
    warmup = min(500, max(1, total_steps // 10))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 1e-5 + (args.lr - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))

    train_frames = np.asarray([cache.items[i]['frames'] for i in train_idx], dtype=np.int64)
    cum_frames = np.cumsum(train_frames)
    total_train_frames = int(cum_frames[-1])
    pos_index = PosIndex(cache, train_idx)
    print(f'[train_v2] pos index: {[len(x) for x in pos_index.items]}', flush=True)
    rng = np.random.default_rng(args.seed)

    ema = None
    if args.ema_decay > 0:
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def ema_update():
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(args.ema_decay).add_(v.detach(), alpha=1.0 - args.ema_decay)
                else:
                    ema[k].copy_(v)

    def eval_with_ema():
        if ema is None:
            return evaluate(model, cache, val_idx, device)
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        m = evaluate(model, cache, val_idx, device)
        model.load_state_dict(backup)
        return m

    best_ap = -1.0
    best_step = -1
    log_path = os.path.join(args.out_dir, 'train.log')
    best_path = os.path.join(args.out_dir, 'best.pt')
    t_start = time.time()
    running_loss = 0.0
    running_hard = 0.0
    running_kd = 0.0
    for step in range(args.steps):
        for pg in opt.param_groups:
            pg['lr'] = lr_at(step)
        model.train()
        raw = sample_raw(cache, train_idx, cum_frames, total_train_frames, pos_index, rng,
                         args.batch_size, 0.5, args.crop_len, args.note_dim > 0, args.note_dim,
                         class_weights=class_weights, orig_off=orig_off)
        mel, f0, y, mask, note = augment_on_gpu(raw, device, noise_bank, rng, args)
        if args.note_dim > 0:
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
        hard = (loss_elem.sum(dim=-1) * mask).sum() / (mask.sum() * 6.0).clamp(min=1.0)
        loss = hard
        kd_loss = torch.zeros((), device=device)
        if teacher is not None and args.kd_lambda > 0:
            fidx = raw['fidx']
            t_np = np.zeros((raw['B'], args.crop_len, 6), dtype=np.float32)
            valid_mask = fidx >= 0
            if valid_mask.any():
                t_np[valid_mask] = teacher[fidx[valid_mask]]
            t_logits = torch.from_numpy(t_np).to(device)
            T = args.kd_temp
            q = torch.sigmoid(t_logits / T)
            kd_elem = F.binary_cross_entropy_with_logits(logits / T, q, reduction='none') \
                * (T * T)
            kd_loss = (kd_elem.sum(dim=-1) * mask).sum() / (mask.sum() * 6.0).clamp(min=1.0)
            loss = loss + args.kd_lambda * kd_loss
        aux = torch.zeros((), device=device)
        if args.phon_aux_weight > 0:
            ph_t = torch.from_numpy(raw['ph']).to(device)
            aux = phoneme_aux_loss(logits, y, ph_t, mask, pos_weight)
            loss = loss + args.phon_aux_weight * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            ema_update()
        running_loss += float(loss.item())
        running_hard += float(hard.item())
        running_kd += float(kd_loss.item())
        if (step + 1) % args.log_every == 0:
            msg = (f'[train_v2] step {step + 1}/{args.steps} '
                   f'loss={running_loss / args.log_every:.4f} '
                   f'hard={running_hard / args.log_every:.4f} '
                   f'kd={running_kd / args.log_every:.4f} '
                   f'lr={lr_at(step):.2e} elapsed={time.time() - t_start:.0f}s')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
            running_loss = running_hard = running_kd = 0.0
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            tv = time.time()
            model.eval()
            metrics = eval_with_ema()
            msg = (f'[val] step {step + 1} macro_ap={metrics["macro_ap"]} '
                   f'macro_auc={metrics["macro_auc"]} macro_f1={metrics["macro_f1"]} '
                   f'({time.time() - tv:.1f}s)')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step + 1, 'val': metrics}) + '\n')
            if metrics['macro_ap'] > best_ap:
                best_ap = metrics['macro_ap']
                best_step = step + 1
                best_state = ema if ema is not None else {
                    k: v.detach().clone() for k, v in model.state_dict().items()}
                ckpt = {
                    'model': best_state,
                    'config': model.config,
                    'mel_mean': cache.norm['mel_mean'],
                    'mel_std': cache.norm['mel_std'],
                    'step': step + 1,
                    'val_metrics': metrics,
                    'label_rates': cache.norm['label_rates'],
                    'train_args': {k: v for k, v in vars(args).items()},
                }
                torch.save(ckpt, best_path)
                print(f'[train_v2] saved best.pt (macro_ap={best_ap}, step={best_step})',
                      flush=True)
    print(f'[train_v2] done in {time.time() - t_start:.0f}s; best macro_ap={best_ap} '
          f'@ step {best_step}', flush=True)


if __name__ == '__main__':
    main()
