"""Unified frame/phoneme comparison between the ONNX model and the plugin DSP tracker.

Both methods are scored on the same DSP frame grid (plugin `tech_frames` export:
one frame every ~10.7 ms, timestamps in ms) against the GTSinger per-phoneme labels.

Usage (from Tech-Recognition/):
  # 1) export DSP frames for the test songs (example list: <name>\\t<wav_path> per line)
  #    cargo run -p abc_vocal_core --example tech_frames --release -- list.tsv dsp_test.jsonl
  # 2) compare
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/compare_dsp.py \
    --ckpt data/frame_model/best.pt \
    --calibration data/frame_model/calibration.json \
    --dsp-jsonl /d/tmp/gtsrun/test_frames_new2.jsonl \
    --out data/frame_model/compare_dsp_test.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import (  # noqa: E402
    Cache, HOP, SR, TECH_NAMES, load_metadata, resolve_metadata_path, split_indices,
)
from evaluate import (  # noqa: E402
    apply_calibration, average_precision, collect_logits, load_calibration, load_net,
    prf_acc, roc_auc,
)

DSP_LABEL_BREATHY = 5
DSP_LABEL_FALSETTO = 6
DSP_LABEL_MIXED = 8
DSP_LABEL_BELT = 9
DSP_LABEL_TWANG = 10


def dsp_frame_preds(frames):
    """frames: array [N, >=15] of tech_frames JSON rows -> bool [N, 6]."""
    fr = np.asarray(frames, dtype=np.float64)
    label = fr[:, 1].astype(np.int64)
    mod = fr[:, 2].astype(np.int64)
    voiced = fr[:, 3] > 0.5
    preds = np.zeros((fr.shape[0], 6), dtype=bool)
    preds[:, 0] = voiced & ((label == DSP_LABEL_BREATHY) | ((mod & 1) > 0))
    preds[:, 1] = voiced & ((label == DSP_LABEL_TWANG) | ((mod & 2) > 0))
    preds[:, 2] = voiced & ((mod & 16) > 0)
    preds[:, 3] = voiced & ((mod & 32) > 0)
    preds[:, 4] = voiced & np.isin(label, [DSP_LABEL_MIXED, DSP_LABEL_BELT])
    preds[:, 5] = voiced & (label == DSP_LABEL_FALSETTO)
    return preds


def metrics_from_pred(y, pred, score=None):
    res = {}
    f1s = []
    for c, name in enumerate(TECH_NAMES):
        yc = y[:, c].astype(np.int64)
        pc = pred[:, c].astype(bool)
        tp = int((pc & (yc == 1)).sum())
        fp = int((pc & (yc == 0)).sum())
        fn = int((~pc & (yc == 1)).sum())
        tn = int((~pc & (yc == 0)).sum())
        p, r, f1, acc = prf_acc(tp, fp, fn, tn)
        row = {'precision': round(p, 4), 'recall': round(r, 4),
               'f1': round(f1, 4), 'acc': round(acc, 4), 'support': int(yc.sum())}
        if score is not None:
            row['auc'] = round(roc_auc(yc, score[:, c]), 4)
            row['ap'] = round(average_precision(yc, score[:, c]), 4)
        res[name] = row
        f1s.append(f1)
    res['macro_f1'] = round(float(np.mean(f1s)), 4)
    if score is not None:
        res['macro_auc'] = round(float(np.mean([res[n]['auc'] for n in TECH_NAMES])), 4)
        res['macro_ap'] = round(float(np.mean([res[n]['ap'] for n in TECH_NAMES])), 4)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='data/frame_cache')
    ap.add_argument('--ckpt', default='data/frame_model/best.pt')
    ap.add_argument('--metadata', default='')
    ap.add_argument('--calibration', default='')
    ap.add_argument('--dsp-jsonl', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--threshold', type=float, default=0.8)
    ap.add_argument('--batch-items', type=int, default=16)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    cache = Cache(args.cache_dir)
    split_map = dict(zip(('train', 'val', 'test'), split_indices(cache)))
    idxs = split_map[args.split]
    meta_path = resolve_metadata_path(cache, args.metadata)
    meta = load_metadata(meta_path)
    cal = load_calibration(args.calibration)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net, _ = load_net(args.ckpt, device)
    logits = collect_logits(net, cache, idxs, device, batch_items=args.batch_items)

    dsp = {}
    with open(args.dsp_jsonl, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            dsp[o['name']] = o['frames']

    y_frame, dsp_frame, model_frame = [], [], []
    model_score_frame = []
    # phoneme-level records
    ph_y, ph_dsp, ph_model = [], [], []
    ph_model_score = []
    n_items = 0
    n_ph = 0
    per_item = []
    for ii in idxs:
        e = cache.items[ii]
        if e['name'] not in dsp:
            continue
        item_dsp = dsp[e['name']]
        if not item_dsp:
            continue
        item_meta = meta.get(e['name'])
        if item_meta is None:
            continue
        probs = apply_calibration(logits[ii], cal)
        t_frames = probs.shape[0]
        arr = np.asarray(item_dsp, dtype=np.float64)
        ts = arr[:, 0] / 1000.0
        ph_durs = item_meta['ph_durs']
        nph = len(ph_durs)
        if nph == 0:
            continue
        bounds = np.cumsum(np.r_[0.0, ph_durs])
        pi = np.searchsorted(bounds, ts, side='right') - 1
        valid = (ts >= 0.0) & (pi >= 0) & (pi < nph)
        if not valid.all():
            arr = arr[valid]
            ts = ts[valid]
            pi = pi[valid]
        if len(ts) == 0:
            continue
        # model frame index nearest to the DSP timestamp (mel frames at 24k/hop128)
        midx = np.rint(ts * SR / HOP).astype(np.int64)
        midx = np.clip(midx, 0, t_frames - 1)
        gp = item_meta['labels'][pi]  # [N, 6]
        dsp_preds = dsp_frame_preds(arr)
        model_preds = probs[midx] >= args.threshold
        y_frame.append(gp)
        dsp_frame.append(dsp_preds)
        model_frame.append(model_preds)
        model_score_frame.append(probs[midx])
        # phoneme aggregation (majority of binary frame predictions)
        for p in range(nph):
            sel = pi == p
            n_sel = int(sel.sum())
            if n_sel > 0:
                dsp_maj = dsp_preds[sel].mean(axis=0) >= 0.5
                model_maj = model_preds[sel].mean(axis=0) >= 0.5
                model_mean = probs[midx[sel]].mean(axis=0)
            else:
                dsp_maj = np.zeros(6, dtype=bool)
                model_maj = np.zeros(6, dtype=bool)
                model_mean = np.zeros(6, dtype=np.float32)
            ph_y.append(item_meta['labels'][p])
            ph_dsp.append(dsp_maj)
            ph_model.append(model_maj)
            ph_model_score.append(model_mean)
        n_items += 1
        n_ph += nph
        per_item.append(e['name'])

    y_f = np.concatenate(y_frame, axis=0)
    dsp_f = np.concatenate(dsp_frame, axis=0)
    model_f = np.concatenate(model_frame, axis=0)
    mscore_f = np.concatenate(model_score_frame, axis=0)
    y_p = np.stack(ph_y, axis=0)
    dsp_p = np.stack(ph_dsp, axis=0)
    model_p = np.stack(ph_model, axis=0)
    mscore_p = np.stack(ph_model_score, axis=0)

    out = {
        'n_items': n_items,
        'n_frames': int(y_f.shape[0]),
        'n_phonemes': int(y_p.shape[0]),
        'threshold': args.threshold,
        'grid': 'dsp_frames',
        'frame': {
            'dsp': metrics_from_pred(y_f, dsp_f),
            'model': metrics_from_pred(y_f, model_f, score=mscore_f),
        },
        'phoneme': {
            'dsp': metrics_from_pred(y_p, dsp_p),
            'model': metrics_from_pred(y_p, model_p, score=mscore_p),
        },
    }
    frame_delta = out['frame']['model']['macro_f1'] - out['frame']['dsp']['macro_f1']
    phoneme_delta = out['phoneme']['model']['macro_f1'] - out['phoneme']['dsp']['macro_f1']
    out['frame']['delta_model_minus_dsp'] = round(frame_delta, 4)
    out['phoneme']['delta_model_minus_dsp'] = round(phoneme_delta, 4)

    print(f"items={n_items} frames={out['n_frames']} phonemes={out['n_phonemes']} "
          f"thr={args.threshold}")
    for scope in ('frame', 'phoneme'):
        print(f'-- {scope} (DSP grid) --')
        print(f"{'tech':11s} | {'DSP P/R/F1/Acc':26s} | {'MODEL P/R/F1/Acc':29s} | model AUC/AP")
        for name in TECH_NAMES:
            d = out[scope]['dsp'][name]
            m = out[scope]['model'][name]
            print(f"{name:11s} | {d['precision']:.3f} {d['recall']:.3f} {d['f1']:.3f} {d['acc']:.3f}"
                  f"         | {m['precision']:.3f} {m['recall']:.3f} {m['f1']:.3f} {m['acc']:.3f}"
                  f"            | {m['auc']:.3f}/{m['ap']:.3f}")
        d = out[scope]['dsp']; m = out[scope]['model']
        print(f"macro       | F1={d['macro_f1']:.3f}               | F1={m['macro_f1']:.3f} "
              f"                  | AUC={m['macro_auc']:.3f}/AP={m['macro_ap']:.3f}")
        print(f"delta (model - dsp) macro_f1 = "
              f"{out[scope]['delta_model_minus_dsp']:+.4f}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
