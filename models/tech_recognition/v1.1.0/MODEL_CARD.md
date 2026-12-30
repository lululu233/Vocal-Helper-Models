# Technique Model v1.1.0 — Model Card

## Summary

- Name: `tech_recognition`
- Version: `1.1.0`
- Release tag (GitHub Release assets): `v1.1.0`
- Artifact snapshot tag: `model-v1.1.0`
- License: CC BY-NC-SA 4.0 (derived from GTSinger; see `../../../NOTICE.md`)
- Supersedes: `v1.0.0` (still available under `models/tech_recognition/v1.0.0/` and
  Release `v1.0.0`; no v1.0.0 artifact was modified or overwritten).

## Artifacts

| File | Size | SHA-256 |
| --- | --- | --- |
| `tech_recognition.onnx` | 2,492,302 | `5b6b56fd9146b05467898c92c5e4e0e95a737d2deb4bec805d4757157db5384c` |
| `best.pt` (PyTorch checkpoint) | 2,402,233 | `39ff9af3b9e143dde2ec202197f77c7de345a210ad14acdf55e9bfc2fc3af275` |
| `calibration.json` | 995 | `f60a8c68df370b407e1593346655d8f2e2bb620e62200c1d218ac98bf1101818` |
| `model_meta.json` | 2,722 | `499151f4f79140d5eeacf0fffa9d38687906a423347e0955f88581b3da40b993` |

`SHA256SUMS.txt` covers all files in this directory; verify with
`sha256sum -c SHA256SUMS.txt`.

## Architecture

- Causal **stride-2** gated TCN (`FrameTechNet`, `hidden=160`, 7 residual blocks,
  kernel 5, dilations `1,1,2,4,8,16,32`, GLU, LayerNorm, dropout 0.1).
- Downsampling stem: causal depthwise conv (k=5, stride 2, left pad 4) + pointwise
  projection + SiLU; main blocks run at 93.75 fps (2× frame step); nearest-repeat
  upsampling back to mel frame rate before the head.
- Parameters: **595,206**; effective receptive field 1,025 mel frames; static input
  window **512 frames (2.73 s at 24 kHz / hop 128)** — the plugin's maximum allowed
  window. Last frame uses only left context (causal; last emitted frame lags by at most
  one mel frame / 5.3 ms due to the stride-2 alignment).
- Inputs: `mel [1,512,80]` log10 Slaney 80-mel (24 kHz, n_fft 512, win 512 periodic
  Hann, hop 128, center zero-pad 256, no loudness normalization), `f0_hz [1,512]`
  (YIN/pyworld, 0 = unvoiced), `note_feat [1,512,6]` (note progress/remaining/in_note +
  phoneme progress/remaining/in_phoneme from built-in zh/en dictionary).
- In-graph auxiliary acoustic features (19): the v1.0.0 8 features (causal F0 deltas
  4/8/16, 12-frame pitch std, voiced fraction, log-mel energy, spectral slope, spectral
  flux) plus 11 pitch-modulation / spectral features (`d2`, slow `d32`/`d64`, 32-frame
  pitch std, detrended pitch std and mean abs deviation, detrended pitch
  autocorrelation at lags 28/34/40 frames for vibrato 4.5–6.7 Hz, high−low band energy,
  mid relative energy).
- Output: `probs [1,512,6]` for `[breathe, pharyngeal, vibrato, glissando, mix,
  falsetto]`; per-class calibration `sigmoid(scale*logit+bias)` embedded in the ONNX
  wrapper so the fixed 0.8 threshold is calibrated (group-balanced validation fit,
  `balance: group`, 5 GTSinger technique groups equally weighted).

## Training data & recipe

- Data: full GTSinger (9 languages, 20 singers, 28,628 items, 81.04 h), song-level split:
  train 68.27 h / 24,271 items; val 6.98 h / 2,406 items; test 5.78 h / 1,951 items /
  100 songs (5 test songs per singer, one per technique group).
- **Offline teacher** (`teacher_model.py` / `train_teacher.py`): non-causal
  bidirectional gated TCN, hidden 256, 9 blocks, dilations `1..128`, 1,822,214 params,
  RF 1,025 frames; inputs mel + f0 + 5-dim true phoneme-boundary features (progress,
  remaining, in_phoneme, edge distance, log duration) + 3-dim note features + 8 dsp
  features; frame BCE (auto pos_weight) + phoneme-pooled aux BCE (0.3); 24k steps
  (12k + 12k warm restart), crop 768, batch 32, EMA 0.999, strong aug + extended noise
  bank + reverb/SpecAug. Val frame macro-AP 0.7648; test frame F1 0.730 / AP 0.801 /
  AUC 0.957 (phoneme F1 0.721 / AP 0.795). Not deployed.
- **Teacher soft-label cache** (`make_teacher_cache.py`): boundary-free variant (teacher
  phoneme features zeroed; val AP 0.7146), train split 46M frames,
  `teacher_logits.f16` / meta recorded in `train_recipe.json`.
- **Student** (`train_v2.py`): initialized from v1.0.0 `best.pt`; 16,000 steps with
  EMA 0.999, strong aug + extended synthetic noise bank (480 clips) + energy-domain
  reverb (p=0.35) + SpecAug (p=0.15), 30% note dropout, 15% phoneme fallback dropout,
  teacher KD (BCE soft-target, λ=1, T=1, boundary-free teacher) — val macro-AP 0.6870;
  then stride-2 / window-512 warm-start fine-tune (12,000 steps, lr 4e-4, KD) — val
  macro-AP 0.7088; then continuation (R2, 10,000 steps, lr 3e-4, KD + 11 new pitch
  modulation features + vibrato sampling weight 1.5, seed 44) — best step 8,000,
  val macro-AP **0.7134**. All runs recorded in `train_recipe.json` and logs here.
- Calibration: `calibrate_group.py` fits per-class temperature (weighted val NLL) and
  bias (weighted val F1-optimal threshold → 0.8) with val frames equally weighted per
  technique group (`fit_metrics_after` unweighted val frame F1 0.6596).

## Held-out test metrics (100 songs / 1,951 items / 5.78 h, threshold 0.8)

Frame-level (3,903,640 valid frames) and phoneme-level (87,561 phonemes):

| Mode | Frame F1 | Frame AP | Frame AUC | Phoneme F1 | Phoneme AP | Phoneme AUC |
| --- | --- | --- | --- | --- | --- | --- |
| ON (score assist) | **0.6754** | **0.7428** | **0.9278** | **0.6504** | **0.7140** | **0.9150** |
| OFF (audio only) | 0.6416 | 0.6946 | 0.9058 | 0.6233 | 0.6788 | 0.8984 |
| fallback (no phoneme mapping) | 0.6749 | 0.7421 | 0.9275 | 0.6499 | 0.7134 | 0.9148 |

Frame-level per-class (ON, F1 / AP / AUC): breathe 0.631 / 0.678 / 0.954,
pharyngeal 0.622 / 0.704 / 0.954, vibrato 0.555 / 0.583 / 0.900,
glissando 0.672 / 0.750 / 0.856, mix 0.783 / 0.875 / 0.926,
falsetto 0.791 / 0.869 / 0.977. All six classes have frame F1 ≥ 0.55.

- vs v1.0.0 ON: frame F1 +0.0360 (0.6394 → 0.6754), AP +0.0536 (0.6892 → 0.7428),
  AUC +0.0138; phoneme F1 +0.0265 (0.6239 → 0.6504), phoneme AP +0.0426.
- vs v1.0.0 OFF: frame F1 +0.0286, AP +0.0459, AUC +0.0102 (no regression).
- Validation (2,406 items / 4.71M frames, group-calibrated): frame F1 0.6596 /
  AP 0.7134 / AUC 0.9266; phoneme F1 0.6276 / AP 0.6756.
- Oracle phoneme-boundary smoothed frame caliber (diagnostic): F1 0.6824 /
  AP 0.7559 / AUC 0.9323; per-song frame macro-F1 mean 0.259 / std 0.111.
- Unified DSP frame-grid comparison (`compare_dsp_test.json`, 1,945,925 frames /
  88,276 phonemes): model frame macro-F1 **0.676** vs DSP 0.292 (+0.384); phoneme
  macro-F1 **0.647** vs DSP 0.275 (+0.372). Model wins all six classes.
- Phoneme-level / alignment features: equal-slot phoneme channels give +0.0005 F1 over
  the note-level fallback (ON 0.6754 vs fallback 0.6749); no new note/feature contract
  change was adopted (contract remains `note_feat [1,T,6]`).

## Runtime

- Pretrained ONNX is 2.49 MB; single-thread CPU ORT (plugin-identical session options)
  median **3.54 ms**, p95 **4.25 ms** (120 iters, idle 20-core host); in-plugin
  `dev_server` model latency EMA **3.9–4.4 ms** per 21.3 ms inference step
  (~18–21% of one core), under the 5 ms (prefer ≤4.5 ms) budget.
- ONNX inputs `mel [1,512,80]`, `f0_hz [1,512]`, `note_feat [1,512,6]`; output
  `probs [1,512,6]`; opset 17; static T=512. PyTorch–ONNX parity max abs diff
  **3.58e-7** (≤1e-5), mean 6.6e-8. Plugin loads it automatically (`windowFrames: 512`).
- The plugin's existing post-processing (50 ms probability EMA, mix/falsetto mutual
  exclusion, 160 ms hysteresis, score-assist note stability) is unchanged.

## Known limitations

- Vibrato remains the weakest class (F1 0.555 / AP 0.583); pharyngeal/breathe are
  moderate (AP 0.70/0.68); glissando/mix/falsetto are strong (AP 0.75–0.87).
- Russian (phoneme F1 0.368), Korean (0.506) and Japanese (0.548) lag behind Italian
  (0.739), French (0.662) and English (0.620); per-song frame macro-F1 std 0.111.
- Offline teacher reaches frame F1 0.730 / AP 0.801 (test) with non-causal full-song
  context and true phoneme boundaries; the real-time causal student trades part of
  that gap for the 5 ms single-thread CPU budget. True phoneme-boundary features were
  not available at runtime (equal-slot approximation gives negligible gain).
- Teacher training used the full GTSinger training split with score-note and true
  phoneme boundary metadata; no test-split data or labels were used for training,
  calibration, or model selection.

## Reproduction

Training/evaluation scripts and recipe snapshot are in `../../../training/`
(`model.py`, `train_v2.py`, `teacher_model.py`, `train_teacher.py`,
`make_teacher_cache.py`, `calibrate_group.py`, `eval_protocol.py`, `eval_suite.py`,
`eval_teacher.py`, `export_onnx.py`, `check_onnx.py`, `bench_ort.py`,
`train_recipe.json`). Calibration is reproducible from `best.pt` with
`calibrate_group.py --balance group`.
