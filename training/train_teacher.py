"""Train the offline non-causal teacher model (Phase 2).

Uses true phoneme-boundary features from GTSinger metadata (`cache.ph`), score-note
features (dropped randomly) and full bidirectional context (crop 768, RF ~1025).
Checkpoint goes to E:/project/GTSinger/models/teacher_v2/ (never deployed directly).

Run from Tech-Recognition/:
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/train_teacher.py ...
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
from common import Cache, MEL_PAD, load_metadata, resolve_metadata_path, split_indices  # noqa: E402
from teacher_model import OfflineTechNet  # noqa: E402
import teacher_utils as tu  # noqa: E402
import train_v2 as tv2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--out-dir', default='E:/project/GTSinger/models/teacher_v2')
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=8e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--dilations', default='1,1,2,4,8,16,32,64,128')
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--crop-len', type=int, default=768)
    ap.add_argument('--note-dim', type=int, default=3)
    ap.add_argument('--use-dsp-feats', action='store_true')
    ap.add_argument('--aug', choices=['classic', 'strong'], default='strong')
    ap.add_argument('--noise-prob', type=float, default=0.55)
    ap.add_argument('--noise-snr-min', type=float, default=6.0)
    ap.add_argument('--noise-snr-max', type=float, default=20.0)
    ap.add_argument('--no-noise-ext', action='store_true')
    ap.add_argument('--note-dropout', type=float, default=0.2)
    ap.add_argument('--phon-fallback-dropout', type=float, default=0.0)
    ap.add_argument('--reverb-prob', type=float, default=0.25)
    ap.add_argument('--reverb-delay-min', type=int, default=2)
    ap.add_argument('--reverb-delay-max', type=int, default=24)
    ap.add_argument('--reverb-gain-min', type=float, default=0.1)
    ap.add_argument('--reverb-gain-max', type=float, default=0.45)
    ap.add_argument('--specaug-prob', type=float, default=0.1)
    ap.add_argument('--specaug-freq-max', type=int, default=12)
    ap.add_argument('--specaug-time-max', type=int, default=16)
    ap.add_argument('--phon-aux-weight', type=float, default=0.3)
    ap.add_argument('--ema-decay', type=float, default=0.999)
    ap.add_argument('--init-ckpt', default='')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ram-cache', action='store_true')
    ap.add_argument('--val-every', type=int, default=1500)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--eval-batch-items', type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[teacher] device={device}', flush=True)

    cache = Cache(args.cache_dir)
    train_idx, val_idx, test_idx = split_indices(cache)
    orig_off = np.asarray([e['offset'] for e in cache.items], dtype=np.int64)
    if args.ram_cache:
        cache = tv2.RamCacheView(cache, train_idx + val_idx)
    noise_bank = tv2.NoiseBank.from_cache(cache, args.cache_dir, ext=not args.no_noise_ext)
    meta_path = resolve_metadata_path(cache)
    meta = load_metadata(meta_path) if meta_path else {}

    dilations = tuple(int(x) for x in args.dilations.split(',') if x.strip())
    rates = np.asarray(cache.norm['label_rates'], dtype=np.float64)
    w = np.clip(np.sqrt((1.0 - rates) / np.maximum(rates, 1e-4)) * 0.6, 1.0, 5.0)
    pos_weight = torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, 6)

    model = OfflineTechNet(hidden=args.hidden, dropout=args.dropout, dilations=dilations,
                           note_dim=args.note_dim, ph_dim=5,
                           use_dsp_feats=args.use_dsp_feats).to(device)
    model.set_norm(cache.norm['mel_mean'], cache.norm['mel_std'])
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location='cpu', weights_only=True)
        loaded, skipped = tv2._load_init_weights(model, args.init_ckpt)
        print(f'[teacher] init from {args.init_ckpt}: loaded={loaded} skipped={skipped}',
              flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[teacher] params={n_params} config={model.config} crop_len={args.crop_len} '
          f'noise_prob={args.noise_prob} phon_aux={args.phon_aux_weight}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = min(800, max(1, args.steps // 10))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 1e-5 + (args.lr - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))

    train_frames = np.asarray([cache.items[i]['frames'] for i in train_idx], dtype=np.int64)
    cum_frames = np.cumsum(train_frames)
    total_train_frames = int(cum_frames[-1])
    pos_index = tv2.PosIndex(cache, train_idx)
    print(f'[teacher] pos index: {[len(x) for x in pos_index.items]}', flush=True)
    rng = np.random.default_rng(args.seed)

    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def ema_update():
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(args.ema_decay).add_(v.detach(), alpha=1.0 - args.ema_decay)
                else:
                    ema[k].copy_(v)

    log_path = os.path.join(args.out_dir, 'train.log')
    best_path = os.path.join(args.out_dir, 'best.pt')
    last_path = os.path.join(args.out_dir, 'last.pt')
    best_ap = -1.0
    best_step = -1
    t_start = time.time()
    run_loss = 0.0
    run_hard = 0.0
    run_aux = 0.0
    for step in range(args.steps):
        for pg in opt.param_groups:
            pg['lr'] = lr_at(step)
        model.train()
        raw = tv2.sample_raw(cache, train_idx, cum_frames, total_train_frames, pos_index, rng,
                             args.batch_size, 0.5, args.crop_len, args.note_dim > 0,
                             args.note_dim, orig_off=orig_off)
        phf_np = tu.gather_ph_feats(cache, raw)
        mel, f0, y, mask, note = tv2.augment_on_gpu(raw, device, noise_bank, rng, args)
        phf = torch.from_numpy(phf_np).to(device)
        logits = model(mel, f0, phf, note)
        loss_elem = F.binary_cross_entropy_with_logits(logits, y, reduction='none',
                                                       pos_weight=pos_weight)
        hard = (loss_elem.sum(dim=-1) * mask).sum() / (mask.sum() * 6.0).clamp(min=1.0)
        aux = torch.zeros((), device=device)
        loss = hard
        if args.phon_aux_weight > 0:
            ph_t = torch.from_numpy(raw['ph']).to(device)
            aux = tv2.phoneme_aux_loss(logits, y, ph_t, mask, pos_weight)
            loss = loss + args.phon_aux_weight * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema_update()
        run_loss += float(loss.item())
        run_hard += float(hard.item())
        run_aux += float(aux.item())
        if (step + 1) % args.log_every == 0:
            msg = (f'[teacher] step {step + 1}/{args.steps} loss={run_loss / args.log_every:.4f} '
                   f'hard={run_hard / args.log_every:.4f} aux={run_aux / args.log_every:.4f} '
                   f'lr={lr_at(step):.2e} elapsed={time.time() - t_start:.0f}s')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
            run_loss = run_hard = run_aux = 0.0
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            tv = time.time()
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
            res, _ = tu.evaluate_teacher(model, cache, val_idx, device, meta=meta, cal=None,
                                         batch_items=args.eval_batch_items, note_mode='cache')
            model.load_state_dict(backup)
            fm = res['frame']
            phm = res.get('phoneme', {})
            msg = (f'[teacher-val] step {step + 1} frame_ap={fm["macro_ap"]} '
                   f'frame_auc={fm["macro_auc"]} frame_f1={fm["macro_f1"]} '
                   f'phon_f1={phm.get("macro_f1")} ({time.time() - tv:.1f}s)')
            print(msg, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step + 1, 'val': {
                    'frame': fm, 'phoneme_f1': phm.get('macro_f1'),
                    'phoneme_ap': phm.get('macro_ap')}}) + '\n')
            ckpt = {
                'model': {k: v.detach().clone() for k, v in ema.items()},
                'config': model.config,
                'mel_mean': cache.norm['mel_mean'],
                'mel_std': cache.norm['mel_std'],
                'step': step + 1,
                'val_metrics': res['frame'],
                'label_rates': cache.norm['label_rates'],
                'train_args': {k: v for k, v in vars(args).items()},
            }
            torch.save(ckpt, last_path)
            if fm['macro_ap'] > best_ap:
                best_ap = fm['macro_ap']
                best_step = step + 1
                torch.save(ckpt, best_path)
                print(f'[teacher] saved best.pt (frame_ap={best_ap}, step={best_step})',
                      flush=True)
    print(f'[teacher] done in {time.time() - t_start:.0f}s; best frame_ap={best_ap} '
          f'@ step {best_step}', flush=True)


if __name__ == '__main__':
    main()
