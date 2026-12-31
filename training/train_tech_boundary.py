"""Train boundary-conditioned technique student (Plan B2).

Single ONNX model: BoundaryNet prediction branch + FrameTechNet backbone with
extra 6-dim boundary input features. Warm-start from a technique checkpoint
(v1.1.0 or Plan A best) with prefix-compatible in_proj extension (new columns
zero-init), plus a pretrained BoundaryNet. During training each crop uses true
boundary features with probability `--boundary-mix-prob` (default 0.5) and the
in-graph predicted features otherwise; 1.0 trains the oracle comparison group.
The boundary branch is supervised by true targets (`boundary_aux_weight`).

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/train_tech_boundary.py \
    --cache-dir E:/project/GTSinger/data/frame_cache \
    --out-dir E:/project/GTSinger/models/v2_boundary/b2_mix \
    --init-ckpt E:/project/GTSinger/models/v1.1.0/best.pt \
    --boundary-ckpt E:/project/GTSinger/models/v2_boundary/b1_h96/best.pt \
    --ram-cache --ram-targets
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
from common import Cache, split_indices  # noqa: E402
from model import FrameTechNet  # noqa: E402
from boundary_model import (  # noqa: E402
    BOUNDARY_DIM, BoundaryNet, FrameTechBoundaryNet, boundary_logits_to_feats,
)
from train_boundary import (  # noqa: E402
    boundary_loss, boundary_targets_for_raw, collect_boundary_logits,
    evaluate_boundary, load_targets,
)
from evaluate import collect_logits  # noqa: E402
import train_v2 as tv2  # noqa: E402


def load_tech_weights(tech_net, path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    sd = ck['model']
    if any(k.startswith('tech_net.') for k in sd):
        sd = {k[len('tech_net.'):]: v for k, v in sd.items()
              if k.startswith('tech_net.')}
    cur = tech_net.state_dict()
    new = {k: v.clone() for k, v in cur.items()}
    loaded, skipped = 0, []
    for k, v in sd.items():
        if k not in new:
            skipped.append(k)
            continue
        if new[k].shape == v.shape:
            new[k] = v.clone()
            loaded += 1
        elif (k == 'in_proj.weight' and v.ndim == 2 and new[k].ndim == 2
              and v.shape[0] == new[k].shape[0] and v.shape[1] < new[k].shape[1]):
            t = torch.zeros_like(new[k])
            t[:, :v.shape[1]] = v
            new[k] = t
            loaded += 1
        else:
            skipped.append(f'{k}:{tuple(v.shape)}->{tuple(new[k].shape)}')
    tech_net.load_state_dict(new)
    return loaded, skipped, ck


def load_boundary_weights(bnet, path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    bnet.load_state_dict(ck['model'])
    return ck


def boundary_pos_weight(tpath, targets, train_idx, orig_off, items):
    meta_path = os.path.join(os.path.dirname(os.path.abspath(tpath)),
                             'boundary_targets_meta.json')
    rate_b = None
    if os.path.exists(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)
        rate_b = float(meta['split_stats']['train']['boundary_rate'])
    if rate_b is None:
        b_sum, frames = 0.0, 0
        for ii in train_idx:
            o, t = int(orig_off[ii]), int(items[ii]['frames'])
            b_sum += float(targets[o:o + t, 0].sum())
            frames += t
        rate_b = max(b_sum / max(frames, 1), 1e-4)
    return float(np.clip(math.sqrt((1.0 - rate_b) / rate_b) * 0.6, 1.0, 5.0)), rate_b


@torch.no_grad()
def val_tech_metrics(model, cache, val_idx, device, targets, orig_off,
                     boundary_mode='pred'):
    logits_map = collect_logits(model, cache, val_idx, device, batch_items=8,
                                note_mode='cache', boundary_mode=boundary_mode,
                                boundary_targets=targets, orig_off=orig_off)
    ys, ps = [], []
    for ii in val_idx:
        e = cache.items[ii]
        o, t = e['offset'], e['frames']
        valid = cache.valid[o:o + t] > 0
        if not valid.any():
            continue
        ys.append(cache.labels[o:o + t][valid].astype(np.uint8))
        ps.append((1.0 / (1.0 + np.exp(-logits_map[ii][valid].astype(np.float64)))).astype(np.float32))
    return tv2.compute_metrics(ys, ps, threshold=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--targets', default='')
    ap.add_argument('--out-dir', default='E:/project/GTSinger/models/v2_boundary/b2_mix')
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--total-steps', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--boundary-lr-scale', type=float, default=0.5)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--hidden', type=int, default=160)
    ap.add_argument('--dilations', default='1,1,2,4,8,16,32')
    ap.add_argument('--note-dim', type=int, default=6)
    ap.add_argument('--use-dsp-feats', action='store_true')
    ap.add_argument('--use-dsp-v2', action='store_true')
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--lookahead', type=int, default=0)
    ap.add_argument('--lookahead-rank', type=int, default=32)
    ap.add_argument('--lookahead-ds', action='store_true')
    ap.add_argument('--dropout', type=float, default=0.1)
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
    ap.add_argument('--class-sampling-weights', type=str, default='1,1,1.5,1,1,1')
    ap.add_argument('--lang-sampling-weights', type=str, default='',
                    help='comma list Language:weight for uniform-crop sampling, e.g. Russian:2.0,Korean:1.5')
    ap.add_argument('--pos-weight', type=str, default='auto')
    ap.add_argument('--ema-decay', type=float, default=0.999)
    ap.add_argument('--init-ckpt', default='E:/project/GTSinger/models/v1.1.0/best.pt')
    ap.add_argument('--boundary-ckpt', default='')
    ap.add_argument('--freeze-boundary', action='store_true')
    ap.add_argument('--boundary-mix-prob', type=float, default=0.5,
                    help='prob of true boundary features per crop; 1.0 = oracle group')
    ap.add_argument('--boundary-aux-weight', type=float, default=0.3)
    ap.add_argument('--eval-boundary-mode', default='pred', choices=['pred', 'true'])
    ap.add_argument('--kd-cache', default='E:/project/GTSinger/data/teacher_cache_noph/teacher_logits.f16')
    ap.add_argument('--kd-lambda', type=float, default=1.0)
    ap.add_argument('--kd-temp', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ram-cache', action='store_true')
    ap.add_argument('--ram-targets', action='store_true')
    ap.add_argument('--val-every', type=int, default=2000)
    ap.add_argument('--log-every', type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[train_tb] device={device}', flush=True)

    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    orig_off = np.asarray([e['offset'] for e in cache.items], dtype=np.int64)
    tpath = args.targets or os.path.join(args.cache_dir, 'boundary_targets.f16')
    targets = load_targets(tpath, ram=args.ram_targets)
    if args.ram_cache:
        cache = tv2.RamCacheView(cache, train_idx + val_idx)
    noise_bank = tv2.NoiseBank.from_cache(cache, args.cache_dir, ext=not args.no_noise_ext)
    print(f'[train_tb] items train={len(train_idx)} val={len(val_idx)} '
          f'targets={"ram" if args.ram_targets else "memmap"}', flush=True)

    dilations = tuple(int(x) for x in args.dilations.split(',') if x.strip())
    rates = np.asarray(cache.norm['label_rates'], dtype=np.float64)
    if args.pos_weight == 'auto':
        w = np.clip(np.sqrt((1.0 - rates) / np.maximum(rates, 1e-4)) * 0.6, 1.0, 5.0)
    else:
        w = np.asarray([float(x) for x in args.pos_weight.split(',')], dtype=np.float64)
    pos_weight = torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, 6)
    pos_weight_b, rate_b = boundary_pos_weight(tpath, targets, train_idx, orig_off, cache.items)
    print(f'[train_tb] pos_weight={w.round(3).tolist()} boundary_rate={rate_b:.5f} '
          f'pos_weight_b={pos_weight_b:.3f}', flush=True)
    class_weights = None
    if args.class_sampling_weights:
        class_weights = [float(x) for x in args.class_sampling_weights.split(',')]

    bnet = BoundaryNet(hidden=96, dilations=(1, 2, 4), note_dim=args.note_dim,
                       use_dsp_feats=True, stride=2, dropout=args.dropout)
    if args.boundary_ckpt:
        bck = torch.load(args.boundary_ckpt, map_location='cpu', weights_only=True)
        bcfg = dict(bck['config'])
        bcfg.pop('arch', None)
        bnet = BoundaryNet(**bcfg)
        bnet.load_state_dict(bck['model'])
        print(f'[train_tb] boundary init from {args.boundary_ckpt} step={bck.get("step")} '
              f'config={bnet.config}', flush=True)
    bnet.set_norm(cache.norm['mel_mean'], cache.norm['mel_std'])
    bnet.to(device)
    tech_net = FrameTechNet(hidden=args.hidden, dropout=args.dropout, dilations=dilations,
                            note_dim=args.note_dim, use_dsp_feats=args.use_dsp_feats,
                            use_dsp_v2=args.use_dsp_v2, stride=args.stride,
                            lookahead=args.lookahead, lookahead_rank=args.lookahead_rank,
                            boundary_dim=BOUNDARY_DIM,
                            lookahead_ds=args.lookahead_ds).to(device)
    tech_net.set_norm(cache.norm['mel_mean'], cache.norm['mel_std'])
    if args.init_ckpt:
        loaded, skipped, tck = load_tech_weights(tech_net, args.init_ckpt)
        print(f'[train_tb] tech init from {args.init_ckpt}: loaded {loaded}, '
              f'skipped {skipped}, init_step={tck.get("step")}', flush=True)
    if args.freeze_boundary:
        for p in bnet.parameters():
            p.requires_grad_(False)
    model = FrameTechBoundaryNet(bnet, tech_net).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[train_tb] params={n_params} tech_params={sum(p.numel() for p in tech_net.parameters())} '
          f'boundary_params={sum(p.numel() for p in bnet.parameters())} '
          f'lookahead={args.lookahead} mix_prob={args.boundary_mix_prob} '
          f'aux_w={args.boundary_aux_weight} freeze_boundary={args.freeze_boundary}',
          flush=True)

    teacher = None
    if args.kd_cache and args.kd_lambda > 0:
        meta_path = os.path.join(os.path.dirname(args.kd_cache), 'teacher_meta.json')
        total_frames = int(cache.index['total_frames'])
        if os.path.exists(meta_path):
            with open(meta_path, encoding='utf-8') as f:
                tm = json.load(f)
            total_frames = int(tm.get('total_frames', total_frames))
        teacher = np.asarray(np.memmap(args.kd_cache, dtype=np.float16, mode='r',
                                       shape=(total_frames, 6)))
        if args.ram_cache:
            teacher = np.array(teacher)
        print(f'[train_tb] teacher cache={args.kd_cache} frames={total_frames} '
              f'lambda={args.kd_lambda} T={args.kd_temp}', flush=True)

    param_groups = [
        {'params': tech_net.parameters(), 'lr': args.lr},
    ]
    if not args.freeze_boundary:
        param_groups.append({'params': bnet.parameters(), 'lr': args.lr * args.boundary_lr_scale})
    opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.total_steps if args.total_steps > 0 else args.steps
    warmup = min(500, max(1, total_steps // 10))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 1e-5 + (args.lr - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))

    train_frames = np.asarray([cache.items[i]['frames'] for i in train_idx], dtype=np.int64)
    lang_w = {}
    if args.lang_sampling_weights:
        for part in args.lang_sampling_weights.split(','):
            if ':' in part:
                k, v = part.split(':', 1)
                lang_w[k.strip()] = float(v)
        w_item = np.asarray([lang_w.get(cache.items[i].get('language', ''), 1.0)
                             for i in train_idx], dtype=np.float64)
        train_frames = np.rint(train_frames * w_item).astype(np.int64)
        tot = max(int(train_frames.sum()), 1)
        fr_by = {}
        for j, i in enumerate(train_idx):
            lg = cache.items[i].get('language', '')
            fr_by[lg] = fr_by.get(lg, 0) + int(train_frames[j])
        print('[train_tb] lang sampling weights', lang_w, 'effective frame share',
              {k: round(v / tot, 3) for k, v in sorted(fr_by.items(), key=lambda x: -x[1])},
              flush=True)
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
        m = val_tech_metrics(model, cache, val_idx, device, targets, orig_off,
                             boundary_mode=args.eval_boundary_mode)
        bm = None
        if args.eval_boundary_mode == 'pred' and args.boundary_ckpt:
            bm = evaluate_boundary(model.boundary_net, cache, val_idx, targets, orig_off,
                                   device)
        model.load_state_dict(backup)
        return m, bm

    best_ap = -1.0
    best_step = -1
    log_path = os.path.join(args.out_dir, 'train.log')
    best_path = os.path.join(args.out_dir, 'best.pt')
    t_start = time.time()
    run = {'loss': 0.0, 'hard': 0.0, 'kd': 0.0, 'baux': 0.0}
    for step in range(args.steps):
        lr_now = lr_at(step)
        for gi, pg in enumerate(opt.param_groups):
            pg['lr'] = lr_now * (args.boundary_lr_scale if gi > 0 else 1.0)
        model.train()
        if args.freeze_boundary:
            model.boundary_net.eval()
        raw = tv2.sample_raw(cache, train_idx, cum_frames, total_train_frames, pos_index, rng,
                             args.batch_size, 0.5, args.crop_len, args.note_dim > 0,
                             args.note_dim, class_weights=class_weights, orig_off=orig_off)
        tgt_np = boundary_targets_for_raw(targets, raw['fidx'])
        tgt = torch.from_numpy(tgt_np).to(device)
        fidx_valid = torch.from_numpy((raw['fidx'] >= 0).astype(np.float32)).to(device)
        mel, f0, y, mask, note = tv2.augment_on_gpu(raw, device, noise_bank, rng, args)
        bf_logits = None
        bf_pred = None
        if args.boundary_mix_prob < 1.0 or args.boundary_aux_weight > 0:
            bf_logits = model.predict_boundary_logits(mel, f0, note)
            bf_pred = boundary_logits_to_feats(bf_logits)
        B = mel.shape[0]
        if args.boundary_mix_prob >= 1.0:
            bf = tgt
        elif args.boundary_mix_prob <= 0.0:
            bf = bf_pred
        else:
            use_true = rng.random(B) < args.boundary_mix_prob
            use_true_t = torch.from_numpy(use_true).to(device).view(B, 1, 1)
            bf = torch.where(use_true_t, tgt, bf_pred)
        logits = model(mel, f0, note, boundary_feat=bf)
        loss_elem = F.binary_cross_entropy_with_logits(logits, y, reduction='none',
                                                       pos_weight=pos_weight)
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
            kd_elem = F.binary_cross_entropy_with_logits(logits / T, q, reduction='none') * (T * T)
            kd_loss = (kd_elem.sum(dim=-1) * mask).sum() / (mask.sum() * 6.0).clamp(min=1.0)
            loss = loss + args.kd_lambda * kd_loss
        aux = torch.zeros((), device=device)
        if args.boundary_aux_weight > 0 and bf_logits is not None:
            aux_mask = mask * fidx_valid
            aux, _ = boundary_loss(bf_logits, tgt, aux_mask, pos_weight_b)
            loss = loss + args.boundary_aux_weight * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema_update()
        run['loss'] += float(loss.item())
        run['hard'] += float(hard.item())
        run['kd'] += float(kd_loss.item())
        run['baux'] += float(aux.item())
        if (step + 1) % args.log_every == 0:
            msg = (f'[train_tb] step {step + 1}/{args.steps} '
                   f'loss={run["loss"] / args.log_every:.4f} '
                   f'hard={run["hard"] / args.log_every:.4f} '
                   f'kd={run["kd"] / args.log_every:.4f} '
                   f'baux={run["baux"] / args.log_every:.4f} '
                   f'lr={lr_now:.2e} elapsed={time.time() - t_start:.0f}s')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
            for k in run:
                run[k] = 0.0
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            tv = time.time()
            metrics, bmetrics = eval_with_ema()
            msg = (f'[val] step {step + 1} macro_ap={metrics["macro_ap"]} '
                   f'macro_auc={metrics["macro_auc"]} macro_f1={metrics["macro_f1"]}')
            if bmetrics is not None:
                bm = bmetrics['boundary']
                msg += (f' | b_ap={bm["ap"]} b_f1={bm["best_f1"]} '
                        f'progMAE={bmetrics["mae"]["progress_mae_in"]}')
            msg += f' ({time.time() - tv:.1f}s)'
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                rec = {'step': step + 1, 'val': metrics}
                if bmetrics is not None:
                    rec['val_boundary'] = bmetrics
                f.write(json.dumps(rec) + '\n')
            if metrics['macro_ap'] > best_ap:
                best_ap = metrics['macro_ap']
                best_step = step + 1
                ckpt = {
                    'model': {k: v.detach().clone() for k, v in ema.items()},
                    'config': model.config,
                    'mel_mean': cache.norm['mel_mean'],
                    'mel_std': cache.norm['mel_std'],
                    'step': step + 1,
                    'val_metrics': metrics,
                    'val_boundary': bmetrics,
                    'label_rates': cache.norm['label_rates'],
                    'train_args': {k: v for k, v in vars(args).items()},
                }
                torch.save(ckpt, best_path)
                print(f'[train_tb] saved best.pt (macro_ap={best_ap}, step={best_step})',
                      flush=True)
    print(f'[train_tb] done in {time.time() - t_start:.0f}s; best macro_ap={best_ap} '
          f'@ step {best_step}', flush=True)


if __name__ == '__main__':
    main()
