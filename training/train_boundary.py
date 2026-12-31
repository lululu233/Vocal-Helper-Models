"""Train the lightweight phoneme-boundary feature predictor (Plan B1).

Supervises `BoundaryNet` with true phoneme-run targets from `cache.ph`
(`boundary_targets.f16`): is_boundary/in_phoneme BCE + progress/remaining/
edge_distance/log_duration L1 on augmented mel/f0/note_feat crops.

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/train_boundary.py \
    --cache-dir E:/project/GTSinger/data/frame_cache \
    --out-dir E:/project/GTSinger/models/v2_boundary/b1_h96 --ram-cache --ram-targets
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
from common import Cache, MEL_PAD, split_indices  # noqa: E402
from boundary_model import BOUNDARY_DIM, BoundaryNet, boundary_logits_to_feats  # noqa: E402
import train_v2 as tv2  # noqa: E402
from evaluate import best_f1_threshold  # noqa: E402


def load_targets(path, ram=False):
    meta_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                             'boundary_targets_meta.json')
    total = None
    if os.path.exists(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            total = int(json.load(f)['total_frames'])
    if total is None:
        raise SystemExit('boundary_targets_meta.json missing; run make_boundary_targets.py')
    mm = np.memmap(path, dtype=np.float16, mode='r', shape=(total, BOUNDARY_DIM))
    return np.array(mm) if ram else mm


def boundary_targets_for_raw(targets, fidx):
    B, T = fidx.shape
    out = np.zeros((B, T, BOUNDARY_DIM), dtype=np.float32)
    sel = fidx >= 0
    if sel.any():
        out[sel] = targets[fidx[sel]]
    return out


def boundary_loss(logits, tgt, mask, pos_weight_b):
    w = mask.to(logits.dtype)
    denom = w.sum().clamp(min=1.0)
    pw = torch.as_tensor(pos_weight_b, dtype=logits.dtype, device=logits.device)
    lb = F.binary_cross_entropy_with_logits(
        logits[..., 0], tgt[..., 0].to(logits.dtype), reduction='none',
        pos_weight=pw)
    lb = (lb * w).sum() / denom
    lin = F.binary_cross_entropy_with_logits(
        logits[..., 3], tgt[..., 3].to(logits.dtype), reduction='none')
    lin = (lin * w).sum() / denom
    idx = torch.tensor([1, 2, 4], device=logits.device)
    pred = torch.sigmoid(logits.index_select(-1, idx))
    lreg = ((pred - tgt.index_select(-1, idx).to(logits.dtype)).abs().mean(dim=-1) * w).sum() / denom
    ld = torch.tanh(logits[..., 5])
    ldur = ((ld - tgt[..., 5].to(logits.dtype)).abs() * w).sum() / denom
    total = lb + 0.5 * lin + 1.0 * lreg + 0.5 * ldur
    return total, {'b': float(lb.item()), 'in': float(lin.item()),
                   'reg': float(lreg.item()), 'dur': float(ldur.item())}


def _note_feat_cache(cache, o, t, note_dim):
    out = np.zeros((t, note_dim), dtype=np.float32)
    if note_dim <= 0:
        return out
    k3 = min(3, note_dim)
    if cache.note is not None:
        out[:, :k3] = cache.note[o:o + t, :k3]
    if note_dim > 3:
        kp = min(3, note_dim - 3)
        if cache.phon is not None:
            out[:, 3:3 + kp] = cache.phon[o:o + t, :kp]
        else:
            out[:, 3:3 + kp] = out[:, :kp]
    return out


@torch.no_grad()
def collect_boundary_logits(model, cache, indices, device, batch_items=16):
    model.eval()
    order = sorted(indices, key=lambda i: cache.items[i]['frames'])
    note_dim = int(getattr(model, 'note_dim', 0))
    lookahead = int(getattr(model, 'lookahead', 0))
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
        for b, ii in enumerate(batch):
            e = cache.items[ii]
            o, t = e['offset'], e['frames']
            mel[b, :t] = cache.mel[o:o + t]
            f0[b, :t] = cache.f0[o:o + t]
            if lookahead > 0:
                mel[b, t:t + lookahead] = cache.mel[o + t - 1]
                f0[b, t:t + lookahead] = cache.f0[o + t - 1]
            if note is not None:
                note[b, :t] = _note_feat_cache(cache, o, t, note_dim)
                if lookahead > 0:
                    note[b, t:t + lookahead] = note[b, t - 1]
        Z = model(torch.from_numpy(mel).to(device), torch.from_numpy(f0).to(device),
                  torch.from_numpy(note).to(device) if note is not None else None)
        Z = Z.float().cpu().numpy()
        for b, ii in enumerate(batch):
            t = cache.items[ii]['frames']
            out[ii] = Z[b, :t].astype(np.float32)

    batch = []
    for ii in order:
        batch.append(ii)
        if len(batch) >= batch_items:
            flush(batch)
            batch = []
    flush(batch)
    return out


def evaluate_boundary(model, cache, indices, targets, orig_off, device, batch_items=16):
    logits_map = collect_boundary_logits(model, cache, indices, device, batch_items)
    ys, ps = [], []
    for ii in indices:
        e = cache.items[ii]
        t = e['frames']
        o = int(e['offset'])
        oo = int(orig_off[ii])
        valid = cache.valid[o:o + t] > 0
        if not valid.any():
            continue
        ys.append(targets[oo:oo + t][valid].astype(np.float32))
        ps.append(boundary_logits_to_feats(torch.from_numpy(logits_map[ii])).numpy()[valid])
    y = np.concatenate(ys, axis=0)
    p = np.concatenate(ps, axis=0)
    res = {}
    # boundary
    yb = (y[:, 0] > 0.5).astype(np.int64)
    sb = p[:, 0].astype(np.float64)
    bt, bf1 = best_f1_threshold(yb, sb)
    pred_b = sb >= bt
    tp = int((pred_b & (yb == 1)).sum())
    fp = int((pred_b & (yb == 0)).sum())
    fn = int((~pred_b & (yb == 1)).sum())
    p_at = tp / max(tp + fp, 1)
    r_at = tp / max(tp + fn, 1)
    pred_05 = sb >= 0.5
    tp5 = int((pred_05 & (yb == 1)).sum())
    fp5 = int((pred_05 & (yb == 0)).sum())
    fn5 = int((~pred_05 & (yb == 1)).sum())
    f1_05 = 2 * tp5 / max(2 * tp5 + fp5 + fn5, 1)
    res['boundary'] = {
        'ap': round(float(tv2.average_precision(yb, sb)), 5),
        'auc': round(float(tv2.roc_auc(yb, sb)), 5),
        'best_f1': round(float(bf1), 5),
        'best_threshold': round(float(bt), 5),
        'precision_at_best': round(float(p_at), 5),
        'recall_at_best': round(float(r_at), 5),
        'f1_at_0.5': round(float(f1_05), 5),
        'support': int(yb.sum()),
        'rate': round(float(yb.mean()), 5),
    }
    # in phoneme
    yi = (y[:, 3] > 0.5).astype(np.int64)
    si = p[:, 3].astype(np.float64)
    res['in_phoneme'] = {
        'ap': round(float(tv2.average_precision(yi, si)), 5),
        'auc': round(float(tv2.roc_auc(yi, si)), 5),
        'f1_at_0.5': round(float(2 * ((si >= 0.5) & (yi == 1)).sum()
                                 / max(2 * ((si >= 0.5) & (yi == 1)).sum()
                                       + ((si >= 0.5) & (yi == 0)).sum()
                                       + ((si < 0.5) & (yi == 1)).sum(), 1)), 5),
    }
    # regression MAE (inside true phoneme for progress/remaining/edge/dur)
    inside = y[:, 3] > 0.5
    mae = {}
    for k, name in ((1, 'progress'), (2, 'remaining'), (4, 'edge_distance'), (5, 'log_duration')):
        d = np.abs(p[:, k].astype(np.float64) - y[:, k].astype(np.float64))
        mae[name + '_mae_in'] = round(float(d[inside].mean()), 5) if inside.any() else None
        mae[name + '_mae_all'] = round(float(d.mean()), 5)
    res['mae'] = mae
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--targets', default='')
    ap.add_argument('--out-dir', default='E:/project/GTSinger/models/v2_boundary/b1')
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--total-steps', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--hidden', type=int, default=96)
    ap.add_argument('--dilations', default='1,2,4')
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--note-dim', type=int, default=6)
    ap.add_argument('--no-dsp-feats', action='store_true')
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--lookahead', type=int, default=0)
    ap.add_argument('--lookahead-rank', type=int, default=32)
    ap.add_argument('--lookahead-ds', action='store_true')
    ap.add_argument('--center-pad', action='store_true')
    ap.add_argument('--crop-len', type=int, default=512)
    ap.add_argument('--aug', choices=['classic', 'strong'], default='strong')
    ap.add_argument('--noise-prob', type=float, default=0.65)
    ap.add_argument('--noise-snr-min', type=float, default=6.0)
    ap.add_argument('--noise-snr-max', type=float, default=20.0)
    ap.add_argument('--no-noise-ext', action='store_true')
    ap.add_argument('--note-dropout', type=float, default=0.3)
    ap.add_argument('--phon-fallback-dropout', type=float, default=0.15)
    ap.add_argument('--reverb-prob', type=float, default=0.35)
    ap.add_argument('--reverb-delay-min', type=int, default=2)
    ap.add_argument('--reverb-delay-max', type=int, default=24)
    ap.add_argument('--reverb-gain-min', type=float, default=0.1)
    ap.add_argument('--reverb-gain-max', type=float, default=0.45)
    ap.add_argument('--specaug-prob', type=float, default=0.15)
    ap.add_argument('--specaug-freq-max', type=int, default=12)
    ap.add_argument('--specaug-time-max', type=int, default=16)
    ap.add_argument('--ema-decay', type=float, default=0.999)
    ap.add_argument('--init-ckpt', default='')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ram-cache', action='store_true')
    ap.add_argument('--ram-targets', action='store_true')
    ap.add_argument('--val-every', type=int, default=1000)
    ap.add_argument('--log-every', type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[train_boundary] device={device}', flush=True)

    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    orig_off = np.asarray([e['offset'] for e in cache.items], dtype=np.int64)
    tpath = args.targets or os.path.join(args.cache_dir, 'boundary_targets.f16')
    targets = load_targets(tpath, ram=args.ram_targets)
    if args.ram_cache:
        cache = tv2.RamCacheView(cache, train_idx + val_idx)
    noise_bank = tv2.NoiseBank.from_cache(cache, args.cache_dir, ext=not args.no_noise_ext)
    print(f'[train_boundary] items train={len(train_idx)} val={len(val_idx)} '
          f'targets={"ram" if args.ram_targets else "memmap"} note=yes', flush=True)

    dilations = tuple(int(x) for x in args.dilations.split(',') if x.strip())
    # pos_weight for boundary from train split target rate (computed over items)
    b_sum, frames = 0.0, 0
    for ii in train_idx[:]:
        o, t = int(orig_off[ii]), int(cache.items[ii]['frames'])
        b_sum += float(targets[o:o + t, 0].sum())
        frames += t
    rate_b = max(b_sum / max(frames, 1), 1e-4)
    pos_weight_b = float(np.clip(math.sqrt((1.0 - rate_b) / rate_b) * 0.6, 1.0, 5.0))
    print(f'[train_boundary] train boundary rate={rate_b:.5f} pos_weight_b={pos_weight_b:.3f}',
          flush=True)

    model = BoundaryNet(hidden=args.hidden, dropout=args.dropout, dilations=dilations,
                        note_dim=args.note_dim, use_dsp_feats=not args.no_dsp_feats,
                        stride=args.stride, lookahead=args.lookahead,
                        lookahead_rank=args.lookahead_rank,
                        lookahead_ds=args.lookahead_ds,
                        center_pad=args.center_pad).to(device)
    model.set_norm(cache.norm['mel_mean'], cache.norm['mel_std'])
    if args.init_ckpt:
        loaded, skipped = tv2._load_init_weights(model, args.init_ckpt)
        print(f'[train_boundary] init from {args.init_ckpt}: loaded {loaded}, skipped {skipped}',
              flush=True)
    print(f'[train_boundary] params={sum(p.numel() for p in model.parameters())} '
          f'config={model.config} crop_len={args.crop_len} aug={args.aug} '
          f'noise={args.noise_prob} reverb={args.reverb_prob} specaug={args.specaug_prob}',
          flush=True)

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
    pos_index = tv2.PosIndex(cache, train_idx)
    rng = np.random.default_rng(args.seed)

    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def ema_update():
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(args.ema_decay).add_(v.detach(), alpha=1.0 - args.ema_decay)
                else:
                    ema[k].copy_(v)

    def eval_with_ema():
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        m = evaluate_boundary(model, cache, val_idx, targets, orig_off, device)
        model.load_state_dict(backup)
        return m

    best_ap = -1.0
    best_step = -1
    log_path = os.path.join(args.out_dir, 'train.log')
    best_path = os.path.join(args.out_dir, 'best.pt')
    t_start = time.time()
    running = {'loss': 0.0, 'b': 0.0, 'in': 0.0, 'reg': 0.0, 'dur': 0.0}
    for step in range(args.steps):
        for pg in opt.param_groups:
            pg['lr'] = lr_at(step)
        model.train()
        raw = tv2.sample_raw(cache, train_idx, cum_frames, total_train_frames, pos_index, rng,
                             args.batch_size, 0.5, args.crop_len, args.note_dim > 0,
                             args.note_dim, orig_off=orig_off)
        tgt_np = boundary_targets_for_raw(targets, raw['fidx'])
        tgt = torch.from_numpy(tgt_np).to(device)
        mask = torch.from_numpy(raw['mask']).to(device) * (torch.from_numpy(
            (raw['fidx'] >= 0).astype(np.float32)).to(device))
        mel, f0, y, mask_y, note = tv2.augment_on_gpu(raw, device, noise_bank, rng, args)
        logits = model(mel, f0, note)
        loss, parts = boundary_loss(logits, tgt, mask, pos_weight_b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema_update()
        running['loss'] += float(loss.item())
        for k in ('b', 'in', 'reg', 'dur'):
            running[k] += parts[k]
        if (step + 1) % args.log_every == 0:
            msg = (f'[train_boundary] step {step + 1}/{args.steps} '
                   f'loss={running["loss"] / args.log_every:.4f} b={running["b"] / args.log_every:.4f} '
                   f'in={running["in"] / args.log_every:.4f} reg={running["reg"] / args.log_every:.4f} '
                   f'dur={running["dur"] / args.log_every:.4f} lr={lr_at(step):.2e} '
                   f'elapsed={time.time() - t_start:.0f}s')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
            for k in running:
                running[k] = 0.0
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            tv = time.time()
            metrics = eval_with_ema()
            bm = metrics['boundary']
            msg = (f'[val] step {step + 1} boundary AP={bm["ap"]} AUC={bm["auc"]} '
                   f'F1best={bm["best_f1"]}@{bm["best_threshold"]} F1@.5={bm["f1_at_0.5"]} '
                   f'progMAE={metrics["mae"]["progress_mae_in"]} '
                   f'edgeMAE={metrics["mae"]["edge_distance_mae_in"]} '
                   f'inph_AP={metrics["in_phoneme"]["ap"]} ({time.time() - tv:.1f}s)')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step + 1, 'val': metrics}) + '\n')
            if bm['ap'] > best_ap:
                best_ap = bm['ap']
                best_step = step + 1
                ckpt = {
                    'model': {k: v.detach().clone() for k, v in ema.items()},
                    'config': model.config,
                    'mel_mean': cache.norm['mel_mean'],
                    'mel_std': cache.norm['mel_std'],
                    'step': step + 1,
                    'val_metrics': metrics,
                    'train_args': {k: v for k, v in vars(args).items()},
                }
                torch.save(ckpt, best_path)
                print(f'[train_boundary] saved best.pt (boundary_ap={best_ap}, step={best_step})',
                      flush=True)
    print(f'[train_boundary] done in {time.time() - t_start:.0f}s; best boundary_ap={best_ap} '
          f'@ step {best_step}', flush=True)


if __name__ == '__main__':
    main()
