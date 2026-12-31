# Technique Model v1.2.0 — Model Card

## Summary

- Name: `tech_recognition`
- Version: `1.2.0`
- Release tag (GitHub Release assets): `v1.2.0`
- Artifact snapshot tag: `model-v1.2.0`
- License: CC BY-NC-SA 4.0 (derived from GTSinger; see `../../../NOTICE.md`)
- Supersedes: `v1.1.0` (still available under `models/tech_recognition/v1.1.0/` and
  Release `v1.1.0`; no v1.1.0 or v1.0.0 artifact was modified or overwritten).
- Headline changes vs v1.1.0:
  1. **Lookahead head (Plan A)**: the technique head aggregates a mean of the next
     48 frames of strided hidden states, so the model predicts frame `p` using audio
     through frame `p+48`. The ONNX wrapper shifts logits right by 48 frames
     (`out[q] = probs(q-48)`), so the plugin's last-frame readout is delayed by
     **48 frames ≈ 256 ms** (v1.1.0 lag ≤ 1 frame). Input/output shapes are unchanged.
  2. **In-graph predicted phoneme-boundary branch (Plan B)**: a tiny causal
     `BoundaryNet` (hidden 32, 3 blocks, stride 4, lookahead 24, 16,470 params)
     predicts 6 boundary features (`is_boundary, progress, remaining, in_phoneme,
     edge_distance, log_duration`) from the shared mel/f0/note features; they are
     concatenated into the technique backbone input. Boundary features were trained
     from true phoneme runs (`cache.ph`) and mixed 50% true / 50% predicted during
     technique fine-tuning. Still a **single ONNX** with the same external contract.

## Artifacts

| File | Size | SHA-256 |
| --- | --- | --- |
| `tech_recognition.onnx` | 2,662,007 | `a7aa915bb86b4e610fd069262acf3a68d65016b944d48e0e9158051b7f473d61` |
| `best.pt` (PyTorch checkpoint) | 2,547,005 | `af6a0a25d8b8f749db7509a3c3673ef8e5d35870ab9d2812223a96d7f74ad073` |
| `calibration.json` | 1,020 | `5dee1c4ade79088dd707eddcb8a626383803c4f13b9ab867bca1671d152216a1` |
| `model_meta.json` | 3,423 | `214ee27b2c381cd67b6db7d4be3260530104e5aa07ceddca103b24b04d00ce6e` |

`SHA256SUMS.txt` covers all files in this directory; verify with
`sha256sum -c SHA256SUMS.txt`.

## Architecture

- Technique backbone (`FrameTechNet`): causal **stride-2** gated TCN, `hidden=160`,
  7 residual blocks, kernel 5, dilations `1,1,2,4,8,16,32`, GLU, LayerNorm, dropout 0.1
  (same backbone as v1.1.0, 611,718 params including the lookahead and boundary
  input columns).
- Features into `in_proj` (113 dims): 80 log10 mel + 2 f0 (semitone, voiced) + 19
  in-graph acoustic features (8 v1.1.0 base + 11 pitch-modulation/vibrato) + 6
  `note_feat` (note + equal-slot phoneme) + 6 predicted boundary features.
- **Lookahead (Plan A)**: after `out_norm` at the strided (93.75 fps) hidden rate,
  `_future_avg(h, 24)` computes the mean of the next 24 strided states (≈ 48 mel
  frames; right edge clamped via prefix-sum/CumSum). A bottleneck residual
  `cat([h, fut]) -> Linear(320→32) -> SiLU -> Linear(32→160)` is added to `h`
  (`la_out` zero-initialised; v1.1.0 warm start is exactly causal at step 0). The
  upsampled logits `z[p]` are aligned to frame `p`; `FrameTechExport` shifts them
  right by L=48 frames with `z[0]` as placeholder for the first 48 outputs, so
  `out[q] = sigmoid(cal·z[q-48]+bias)` for `q ≥ 48`.
- **Boundary branch (`BoundaryNet`, in graph)**: shares mel/f0/dsp/note base features;
  `in_proj` Linear(96→32), causal depthwise conv k=5 stride 4 with symmetric pad
  (`center_pad`, 2 left + 2 right), 3 gated TCN blocks (dilations 1,2,4 at 47 fps),
  frame-rate lookahead 24 (rank 16, prefix-sum mean), nearest-repeat upsample to
  frame rate, head Linear(32→6). Output transform: sigmoid for the first 5 channels,
  tanh for `log_duration`. Trained standalone on true phoneme-run targets
  (`boundary_targets.f16`: BCE for `is_boundary`/`in_phoneme`, L1 for
  progress/remaining/edge/log-duration; boundary AP 0.299 / F1 0.409 / progress MAE
  0.138 on val). It is combined with the Plan B technique backbone (trained with
  50% true / 50% predicted boundary features; see below) and evaluated as a single
  graph.
- Parameters: **628,188** (`tech_net` 611,718 + `boundary_net` 16,470).
- Static input window **512 mel frames (2.73 s at 24 kHz / hop 128)** — same as v1.1.0.
- Inputs: `mel [1,512,80]` log10 Slaney 80-mel (24 kHz, n_fft 512, win 512 periodic
  Hann, hop 128, center zero-pad 256, no loudness normalization), `f0_hz [1,512]`
  (YIN, 0 = unvoiced), `note_feat [1,512,6]` (note progress/remaining/in_note +
  equal-slot phoneme progress/remaining/in_phoneme from built-in zh/en dictionary).
- Output: `probs [1,512,6]` for `[breathe, pharyngeal, vibrato, glissando, mix,
  falsetto]`; per-class calibration `sigmoid(scale*logit+bias)` embedded in the ONNX
  wrapper (group-balanced validation fit, `balance: group`, 5 GTSinger technique
  groups equally weighted). **Latency semantics**: `probs[q]` is the prediction for
  frame `q-48` (256 ms earlier); the plugin reading the last frame 511 obtains the
  prediction for frame 463, i.e. ~256 ms behind real time instead of ~5 ms in v1.1.0.

## Training data & recipe

- Data: full GTSinger (9 languages, 20 singers, 28,628 items, 81.04 h), song-level
  split: train 68.27 h / 24,271 items; val 6.98 h / 2,406 items; test 5.78 h /
  1,951 items / 100 songs.
- **Offline teacher** (unchanged from v1.1.0, not deployed): non-causal bidirectional
  gated TCN, hidden 256, 9 blocks, 1,822,214 params, true phoneme-boundary features;
  boundary-free soft-label cache `teacher_cache_noph/teacher_logits.f16` (val AP
  0.7146).
- **Plan A lookahead student**: warm start from v1.1.0 `best.pt`; 4k-step scan
  L∈{24,48,96} (val AP 0.7245 / 0.7318 / 0.7398; L=0/v1.1.0 0.7134). L=48 full run:
  12,000 steps (cosine horizon 16k), lr 3e-4, batch 64, crop 512, EMA 0.999, seed 42,
  strong aug + extended noise bank (p 0.65) + reverb (0.35) + SpecAug (0.15) +
  note dropout 0.3 + phoneme-fallback dropout 0.15 + class sampling weights
  `1,1,1.5,1,1,1`, KD noph λ=1 T=1 → val macro-AP **0.7378** (best step 12k, 543 s).
- **Boundary targets** (`make_boundary_targets.py`): derived from `cache.ph`
  (54.7M frames): `is_boundary = ph[t] != ph[t-1]` (2.34% rate), progress/remaining/
  in_phoneme/edge_distance/log_duration over true run lengths; saved as
  `boundary_targets.f16`.
- **Boundary predictor (Plan B1)**: `train_boundary.py` supervises `BoundaryNet` with
  strong aug (noise 0.65, reverb 0.35, SpecAug 0.15, note dropout 0.2, fallback 0.1),
  EMA 0.999, 8,000 steps, lr 8e-4, crop 512, batch 64, seed 42. Mainline
  `h80 stride2 lookahead24` reached boundary AP 0.586 / F1 0.608 / progress MAE
  0.126; the release `h32 stride4 centered lookahead24/rank16` variant trades some
  boundary-only precision (AP 0.299 / F1 0.409 / progress MAE 0.138) for ~0.20 ms
  lower inference latency while keeping downstream test metrics identical.
- **Boundary-conditioned student (Plan B2)**: `train_tech_boundary.py`, warm start
  from Plan A best (in_proj prefix extension: 6 new boundary columns zero-init),
  12,000 steps (total 16k), lr 3e-4, EMA 0.999, seed 42, KD noph λ=1 T=1, same aug;
  50% crops use true boundary features, 50% use in-graph predicted features; boundary
  auxiliary loss weight 0.3 (boundary lr scale 0.5). Best val macro-AP **0.7458**
  (step 6k, 427 s, h64/s4 boundary at that stage). The released graph combines this
  technique backbone with the separately trained h32 boundary predictor; the
  zero-shot combination was selected on val (macro-AP **0.7459**) and never tuned on
  test.
- Comparison groups (all same eval protocol/calibration): v1.1.0 no-boundary
  (val AP 0.7134); Plan A lookahead only (val AP 0.7378); oracle true-boundary
  features (val AP 0.7419, test ON F1 0.7023 / AP 0.7746; not deployable);
  predicted-boundary B2 (release).
- Calibration: `calibrate_group.py --balance group` fits per-class temperature
  (weighted val NLL) and bias (weighted val F1-optimal threshold → 0.8) with val
  frames equally weighted per technique group (metadata only).

## Held-out test metrics (100 songs / 1,951 items / 5.78 h, threshold 0.8)

Frame-level (3,903,640 valid frames) and phoneme-level (87,561 phonemes):

| Mode | Frame F1 | Frame AP | Frame AUC | Phoneme F1 | Phoneme AP | Phoneme AUC |
| --- | --- | --- | --- | --- | --- | --- |
| ON (score assist) | **0.7075** | **0.7785** | **0.9422** | **0.6888** | **0.7576** | **0.9346** |
| OFF (audio only) | 0.6678 | 0.7295 | 0.9195 | 0.6548 | 0.7143 | 0.9140 |
| fallback (no phoneme mapping) | 0.7063 | 0.7775 | 0.9418 | 0.6879 | 0.7566 | 0.9342 |

- vs v1.1.0 ON: frame F1 **+0.0321** (0.6754 → 0.7075), AP **+0.0357** (0.7428 →
  0.7785), AUC +0.0144; phoneme F1 +0.0384 (0.6504 → 0.6888), phoneme AP +0.0436.
- vs v1.1.0 OFF: frame F1 +0.0262, AP +0.0349, AUC +0.0137; phoneme F1 +0.0315.
- vs v1.1.0 fallback: frame F1 +0.0314, AP +0.0354, AUC +0.0143; phoneme F1 +0.0380.
- vs Plan A lookahead-only (frame F1 0.6987 / AP 0.7698): F1 +0.0088 / AP +0.0087.
- Frame-level per-class ON F1 / AP (v1.1.0 → v1.2.0): breathe 0.6307/0.678 →
  **0.6424**/0.6982, pharyngeal 0.6216/0.704 → **0.6584**/0.7398, vibrato
  0.5548/0.583 → **0.6104**/0.6373, glissando 0.6716/0.750 → **0.7389**/0.8270,
  mix 0.7830/0.875 → **0.7929**/0.8831, falsetto 0.7907/0.869 → **0.8018**/0.8855.
  All six classes improve; vibrato (weakest in v1.1.0) +0.0556 F1.
- Validation (2,406 items / 4.71M frames, group-calibrated): frame F1 0.6862 /
  AP 0.7459 / AUC 0.9400; phoneme F1 0.6603 / AP 0.7170 / AUC 0.9284.
- Protocol diagnostics (`protocol_v120_test_on.json`): oracle phoneme-boundary
  smoothed frame F1 0.7109 / AP 0.7867 / AUC 0.9454; threshold sweep best 0.7075
  @ 0.80; per-song frame macro-F1 mean 0.2826 / std 0.1118 (v1.1.0 0.259 / 0.111).
- Unified DSP frame-grid comparison (`compare_dsp_test.json`, 1,945,925 frames /
  88,276 phonemes): model frame macro-F1 **0.7077** vs DSP 0.2922 (+0.4155);
  phoneme macro-F1 **0.6850** vs DSP 0.2753 (+0.4097). Model wins all six classes.

## Runtime

- ONNX 2,662,007 bytes; inputs `mel [1,512,80]`, `f0_hz [1,512]`,
  `note_feat [1,512,6]`; output `probs [1,512,6]`; opset 17; static T=512.
- PyTorch–ONNX parity max abs diff **4.17e-7** (≤1e-5), mean 6.8e-8.
- Single-thread CPU ORT (plugin-identical session options, 300 iters): median
  **3.898 ms**, mean **3.990 ms**, p95 **4.485 ms**, p99 5.183 ms (v1.1.0 median
  3.544 / p95 4.253).
- In-plugin `dev_server` model latency EMA (30 samples over 60 s of playback):
  **4.105–4.846 ms**, mean **4.333 ms**, 0/30 samples above 5 ms (v1.1.0 3.9–4.4 ms);
  per 21.3 ms inference step ≈ **19–22.7% single core** (≤ 25% budget).
- **Output delay**: L=48 frames ≈ **256 ms** (vs ≤1 frame / 5.3 ms in v1.1.0).
  Plugin contract unchanged (same inputs/outputs/window; plugin reads last frame,
  so the reported probabilities correspond to ~256 ms earlier audio; the plugin's
  50 ms probability EMA, mutual exclusion, 160 ms hysteresis and note-stability
  post-processing are unchanged and simply act on the delayed stream). No plugin
  source change was required.
- The first 48 output frames of the window are placeholder copies of `z[0]` and are
  not read by the plugin in normal 512-frame operation.

## Known limitations

- 256 ms lookahead latency may be noticeable for fast interactive feedback; it is
  the cost of the Plan A gain (+0.023 F1 / +0.027 AP over v1.1.0 alone).
- The release boundary predictor is a tiny causal+24-frame-lookahead model
  (val boundary AP 0.299 / F1 0.409 / progress MAE 0.138); hard boundary detection
  remains weak. The boundary branch provides a modest +0.0088 F1 / +0.0087 AP over
  the lookahead-only Plan A model; oracle true-boundary features give only +0.0036
  F1 / +0.0048 AP over Plan A in this backbone, so boundary feature quality is a
  smaller lever than lookahead.
- Vibrato is still the weakest class (F1 0.610 / AP 0.637); Russian/Korean/Japanese
  and per-song variance remain open issues (see metrics JSONs).
- Test metrics were computed on the fixed 100-song holdout with group-balanced
  validation calibration; no test labels were used for training, calibration or
  model selection.
- The released graph's last 48 window frames use edge-clamped lookahead context
  (negligible share of real-time operation); evaluation uses full-sequence aligned
  logits with per-item tail replication (future context for the final L frames uses
  the item's own last frame).

## Reproduction

Training/evaluation scripts and recipe snapshot are in `../../../training/`
(including new `boundary_model.py`, `make_boundary_targets.py`, `train_boundary.py`,
`train_tech_boundary.py`, updated `model.py`, `train_v2.py`, `evaluate.py`,
`eval_protocol.py`, `eval_suite.py`, `calibrate_group.py`, `export_onnx.py`, and
`train_recipe.json`). Calibration is reproducible from `best.pt` with
`calibrate_group.py --balance group --boundary-mode pred`; ONNX export via
`export_onnx.py --static-t 512 --calibration calibration.json`; verification via
`check_onnx.py`.
