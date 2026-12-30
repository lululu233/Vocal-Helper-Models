"""Shared helpers for the offline teacher: true-boundary features + inference."""
import numpy as np
import torch

import train_v2 as tv2
from common import MEL_PAD


def ph_boundary_feats(ph_arr):
    """ph_arr: int32 [T] with -1 outside phonemes. Returns float32 [T,5]:
    [progress, remaining, in_phoneme, edge_distance=min(progress,remaining),
     normalized log phoneme duration]."""
    T = len(ph_arr)
    out = np.zeros((T, 5), dtype=np.float32)
    if T == 0:
        return out
    idx = np.flatnonzero(ph_arr >= 0)
    if len(idx) == 0:
        return out
    vals = ph_arr[idx]
    starts = np.r_[0, np.flatnonzero((vals[1:] != vals[:-1]) | (np.diff(idx) != 1)) + 1]
    ends = np.r_[starts[1:], len(idx)]
    for s, e in zip(starts, ends):
        pos = idx[s:e]
        n = len(pos)
        prog = (np.arange(n, dtype=np.float32) + 0.5) / n
        out[pos, 0] = prog
        out[pos, 1] = 1.0 - prog
        out[pos, 2] = 1.0
        out[pos, 3] = np.minimum(prog, 1.0 - prog)
        out[pos, 4] = float(np.clip(np.log(max(n, 1) / 20.0) / 2.0, -1.0, 1.0))
    return out


def ph_feat_for_crop(full_ph, s0, s1):
    """True-boundary features for crop [s0, s1) computed over full-item run lengths."""
    n = max(0, s1 - s0)
    out = np.zeros((n, 5), dtype=np.float32)
    if n == 0:
        return out
    T = len(full_ph)
    i = s0
    while i < s1:
        pid = int(full_ph[i])
        if pid < 0:
            i += 1
            continue
        ls = i
        while ls > 0 and full_ph[ls - 1] == pid:
            ls -= 1
        re = i + 1
        while re < T and full_ph[re] == pid:
            re += 1
        end = min(re, s1)
        run_len = re - ls
        prog = (np.arange(i - ls, end - ls, dtype=np.float32) + 0.5) / run_len
        out[i - s0:end - s0, 0] = prog
        out[i - s0:end - s0, 1] = 1.0 - prog
        out[i - s0:end - s0, 2] = 1.0
        out[i - s0:end - s0, 3] = np.minimum(prog, 1.0 - prog)
        out[i - s0:end - s0, 4] = float(np.clip(np.log(max(run_len, 1) / 20.0) / 2.0, -1.0, 1.0))
        i = end
    return out


def gather_ph_feats(cache, raw):
    B, T = raw['ph'].shape
    out = np.zeros((B, T, 5), dtype=np.float32)
    for b in range(B):
        li = int(raw['item_idx'][b])
        e = cache.items[li]
        o = int(e['offset'])
        T_item = e['frames']
        start = int(raw['start'][b])
        s0 = max(0, start)
        s1 = min(T_item, start + T)
        if s1 <= s0:
            continue
        full = np.asarray(cache.ph[o:o + T_item], dtype=np.int32)
        full[full == 65535] = -1
        d0 = s0 - start
        d1 = d0 + (s1 - s0)
        out[b, d0:d1] = ph_feat_for_crop(full, s0, s1)
    return out


@torch.no_grad()
def collect_teacher_logits(model, cache, indices, device, batch_items=8, note_mode='cache',
                           ph_mode='true'):
    model.eval()
    order = sorted(indices, key=lambda i: cache.items[i]['frames'])
    out = {}

    def flush(batch):
        if not batch:
            return
        max_t = max(cache.items[i]['frames'] for i in batch)
        n = len(batch)
        mel = np.full((n, max_t, 80), MEL_PAD, dtype=np.float32)
        f0 = np.zeros((n, max_t), dtype=np.float32)
        phf = np.zeros((n, max_t, 5), dtype=np.float32)
        note = np.zeros((n, max_t, 3), dtype=np.float32)
        for b, ii in enumerate(batch):
            e = cache.items[ii]
            o, t = e['offset'], e['frames']
            mel[b, :t] = cache.mel[o:o + t]
            f0[b, :t] = cache.f0[o:o + t]
            if ph_mode == 'true' and cache.ph is not None:
                ph = np.asarray(cache.ph[o:o + t], dtype=np.int32)
                ph[ph == 65535] = -1
                phf[b, :t] = ph_boundary_feats(ph)
            if note_mode != 'zeros' and cache.note is not None:
                note[b, :t] = cache.note[o:o + t]
        z = model(torch.from_numpy(mel).to(device), torch.from_numpy(f0).to(device),
                  torch.from_numpy(phf).to(device), torch.from_numpy(note).to(device))
        z = z.float().cpu().numpy()
        for b, ii in enumerate(batch):
            t = cache.items[ii]['frames']
            out[ii] = z[b, :t].astype(np.float32)

    batch = []
    for ii in order:
        batch.append(ii)
        if len(batch) >= batch_items:
            flush(batch)
            batch = []
    flush(batch)
    return out


def load_teacher(path, device):
    from teacher_model import OfflineTechNet
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = dict(ck['config'])
    cfg.pop('arch', None)
    net = OfflineTechNet(**cfg)
    net.set_norm(ck['mel_mean'], ck['mel_std'])
    net.load_state_dict(ck['model'])
    net.to(device).eval()
    return net, ck


def evaluate_teacher(model, cache, indices, device, meta=None, cal=None,
                     batch_items=8, note_mode='cache', threshold=0.8):
    from evaluate import apply_calibration, evaluate_outputs
    outputs = collect_teacher_logits(model, cache, indices, device,
                                     batch_items=batch_items, note_mode=note_mode)
    ys, ps = [], []
    for ii in indices:
        e = cache.items[ii]
        o, t = e['offset'], e['frames']
        valid = cache.valid[o:o + t] > 0
        if valid.any():
            ys.append(cache.labels[o:o + t][valid])
            ps.append(apply_calibration(outputs[ii], cal)[valid])
    frame = tv2.compute_metrics(ys, ps, threshold=threshold)
    result = {'frame': frame, 'threshold': threshold}
    if meta:
        ev = evaluate_outputs(cache, outputs, indices, meta, threshold=threshold, cal=cal,
                              include_groups=True)
        result['phoneme'] = ev.get('phoneme', {})
        result['by_group'] = ev.get('by_group', {})
        result['by_song'] = ev.get('by_song', {})
    return result, outputs
