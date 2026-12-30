# Technique Model v1.0.0 — Model Card

## Summary

- Name: `tech_recognition`
- Version: `1.0.0`
- Release tag (GitHub Release assets): `v1.0.0`
- Artifact snapshot tag: `model-v1.0.0`
- License: CC BY-NC-SA 4.0 (derived from GTSinger; see `../../../NOTICE.md`)

## Artifacts

| File | Size | SHA-256 |
| --- | --- | --- |
| `tech_recognition.onnx` | 2,325,238 | `b0fcec6df117d14db2943928f7a7143135d6d54f1431e3f5f14d092057287a98` |
| `best.pt` (PyTorch checkpoint) | 2,288,145 | `db148912b2176e9f0fd73ea6b59a44ef2956fc59240f1b543f4b2ed8912cb6ef` |
| `calibration.json` | 863 | `eb1512639b929c4c30f84a2f854bf7c46556bf97b6385730157edbfc9886b70e` |
| `model_meta.json` | 2,536 | `dae81ee3f4c575435019a8256385262031241ff7d4ed5b47e97264139a67df17` |

`SHA256SUMS.txt` covers all files in this directory (including metrics and reference
inputs); verify with `sha256sum -c SHA256SUMS.txt`.

## Architecture

- Causal depthwise-separable gated TCN (`hidden=160`, 7 residual blocks, kernel 5,
  dilations `1,1,2,4,8,16,32`, GLU, LayerNorm, dropout 0.1).
- Parameters: 566,726; receptive field 257 frames (1.37 s); static input window 282
  frames (1.50 s at 24 kHz / hop 128).
- Inputs: `mel [1,282,80]` log10 Slaney 80-mel (24 kHz, n_fft 512, win 512 periodic
  Hann, hop 128, center zero-pad 256, no loudness normalization), `f0_hz [1,282]`
  (YIN/pyworld, 0 = unvoiced), `note_feat [1,282,6]` (note progress/remaining/in_note +
  phoneme progress/remaining/in_phoneme from built-in zh/en dictionary).
- In-graph auxiliary acoustic features (8): causal F0 deltas 4/8/16 frames, 12-frame
  pitch std, voiced fraction, mean log-mel energy, spectral slope, spectral flux.
- Output: `probs [1,282,6]` for `[breathe, pharyngeal, vibrato, glissando, mix,
  falsetto]`; per-class calibration `sigmoid(scale*logit+bias)` embedded in the ONNX
  wrapper so the fixed 0.8 threshold is calibrated.

## Training data & recipe

- Data: full GTSinger (9 languages, 20 singers, 28,628 items, 81.04 h) split by song:
  train 68.27 h / 24,271 items / 1,140 songs; val 6.98 h / 2,406 items; test 5.78 h /
  1,951 items / 100 songs (5 test songs per singer).
- Augmentation: ±8 dB gain, spectral tilt, log-mel noise, F0 jitter (0.18 st) + 5%
  dropout, synthetic colored-noise bank mixed at 6–20 dB SNR, 30% note-feature dropout,
  15% phoneme fallback dropout; class-targeted sampling 50% + uniform 50%; masked BCE
  with auto per-class pos_weight; AdamW cosine.
- Phases: Phase 1 full data 315k params (30k steps); Phase 2 160 hidden + 8 acoustic
  features + 282 window (25k steps); Phase 3 3-dim note features (18k steps); Phase 3b
  6-dim note+phoneme features (12k steps, warm start from Phase 3). Selected checkpoint:
  Phase 3b step 12000. See `../../../training/train_recipe.json`.

## Held-out test metrics (100 songs / 1,951 items / 5.78 h, calibrated 0.8)

Frame-level macro-F1 0.639, macro-AP 0.689, macro-AUC 0.914; phoneme-level macro-F1
0.624 / AP 0.671 / AUC 0.904 (score assist ON). Audio-only OFF: frame macro-F1 0.613 /
AP 0.649 / AUC 0.896. Note-level fallback (no phoneme mapping): frame 0.639 / 0.689 /
0.914. Full per-class metrics in `metrics_test_on.json` and per-class DSP comparison in
`compare_dsp_test.json` (model frame macro-F1 0.640 vs DSP 0.292).

## Runtime

Pretrained ONNX is 2.3 MB, single-thread CPU inference ~3.8–4.5 ms per 21.3 ms step in
the plugin (~19–21% of one core); no training data or audio is required at runtime.
