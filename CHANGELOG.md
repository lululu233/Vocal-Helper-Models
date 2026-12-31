# Changelog

## v1.3.0 (2026-12-31)

- Fourth public model release: `tech_recognition.onnx` (2,662,007 bytes,
  SHA-256 `90cd2ef0...da207`), 628,188 params, static 512-frame window,
  `note_feat [1,512,6]`, calibrated threshold 0.8. Same single-ONNX architecture as
  v1.2.0 (stride-2 gated TCN backbone + in-graph predicted phoneme-boundary branch)
  with:
  - **Lookahead L=64** (was L=48): the last output frame now corresponds to **64
    frames (~341.3 ms) earlier** (v1.2.0: 48 frames / 256 ms; still ≤ 0.5 s).
    Input/output shapes and plugin contract unchanged.
  - **Vibrato / low-resource-language fine-tune** from v1.2.0 `best.pt`: 6,000 steps,
    lr 1.5e-4, seed 42, vibrato sampling weight 2.5×, language sampling weights
    up-weighting Russian/Korean/Japanese/Spanish/German; best val macro-AP 0.7506
    (step 5,000).
- Test metrics (100 songs / 1,951 items / 5.78 h): score assist ON frame macro-F1
  **0.7139** / AP **0.7837** / AUC **0.9447**, phoneme F1 **0.6959** / AP 0.7645;
  OFF 0.6718 / 0.7341 / 0.9219; fallback 0.7126 / 0.7824 / 0.9443. All 6 class F1
  values improve (vibrato 0.6104 → 0.6285); all 9 languages improve (language frame
  macro-F1 mean 0.6389 → 0.6470). vs v1.2.0 ON: frame F1 +0.0064 / AP +0.0052.
- Runtime: single-thread ORT median 3.91 ms / mean 4.02 ms / p95 4.69 ms; in-plugin
  `dev_server` EMA 4.13–4.74 ms (30 samples, mean 4.32 ms, 0/30 > 5 ms), ~19.4–22.2%
  single core. PyTorch parity 4.77e-7. Compatible with plugin 0.1.1+ (no plugin code
  change). v1.0.0/v1.1.0/v1.2.0 Releases, tags and directories untouched.
- Versioned git artifacts under `models/tech_recognition/v1.3.0/` and updated training
  snapshot under `training/` (`--lang-sampling-weights` in `train_tech_boundary.py`,
  `train_recipe.json` v1_3_0 section, updated README).

## v1.2.0 (2026-12-31)

- Third public model release: `tech_recognition.onnx` (2,662,007 bytes,
  SHA-256 `a7aa915b...3d61`), 628,188 params, static 512-frame window,
  `note_feat [1,512,6]`, calibrated threshold 0.8. Adds two changes on top of the
  v1.1.0 stride-2 gated TCN backbone:
  - **Lookahead head (Plan A)**: mean of the next 24 strided hidden states (~48 mel
    frames) mixed into the output head; the ONNX wrapper shifts logits right by 48
    frames. The last output frame now corresponds to **48 frames (~256 ms) earlier**
    (v1.1.0 lag ≤ 1 frame). Input/output shapes and plugin contract unchanged.
  - **In-graph predicted phoneme-boundary branch (Plan B)**: tiny causal+lookahead
    `BoundaryNet` (hidden 32, 3 blocks, stride 4 centered, lookahead 24, 16,470
    params) predicts 6 boundary features from shared mel/f0/note features; supervised
    from true `cache.ph` runs and mixed 50% true / 50% predicted during technique
    fine-tuning.
- Test metrics (100 songs / 1,951 items / 5.78 h): score assist ON frame macro-F1
  **0.7075** / AP **0.7785** / AUC **0.9422**, phoneme F1 **0.6888** / AP 0.7576;
  OFF 0.6678 / 0.7295 / 0.9195; fallback 0.7063 / 0.7775 / 0.9418; all 6 classes
  frame F1 > 0.64 (vibrato 0.6104). vs v1.1.0 ON: frame F1 +0.0321 / AP +0.0357.
- Runtime: single-thread ORT median 3.90 ms / mean 3.99 ms / p95 4.49 ms; in-plugin
  `dev_server` EMA 4.11–4.85 ms (30 samples, mean 4.33 ms, 0/30 > 5 ms), ~20–22.7%
  single core. PyTorch parity 4.17e-7. Compatible with plugin 0.1.1+ (no plugin code
  change). v1.0.0/v1.1.0 Releases, tags and directories untouched.
- Versioned git artifacts under `models/tech_recognition/v1.2.0/` and updated training
  snapshot under `training/` (new `boundary_model.py`, `make_boundary_targets.py`,
  `train_boundary.py`, `train_tech_boundary.py`, updated `model.py`, `train_v2.py`,
  `evaluate.py`, `eval_*.py`, `calibrate_group.py`, `export_onnx.py`, `train_recipe.json`).

## v1.1.0 (2026-12-31)

- Second public model release: `tech_recognition.onnx` (2,492,302 bytes,
  SHA-256 `5b6b56fd...384c`), stride-2 causal gated TCN (595,206 params, static 512-frame
  window / 2.73 s context, `note_feat [1,512,6]`, 19 in-graph acoustic features,
  per-class calibration from group-balanced validation, threshold 0.8).
- Pipeline: offline non-causal teacher (1,822,214 params, true phoneme boundaries) →
  boundary-free soft-label KD → stride-2 / window-512 warm-start fine-tune → R2 vibrato
  feature continuation. Full metrics/ablations in `models/tech_recognition/v1.1.0/MODEL_CARD.md`.
- Test metrics (100 songs / 1,951 items / 5.78 h): score assist ON frame macro-F1
  0.6754 / AP 0.7428 / AUC 0.9278, phoneme F1 0.6504; OFF 0.6416 / 0.6946 / 0.9058;
  fallback 0.6749 / 0.7421 / 0.9275; all 6 classes frame F1 ≥ 0.55 (vibrato 0.5548).
  vs v1.0.0 ON: frame F1 +0.0360 / AP +0.0536.
- Runtime: single-thread ORT median 3.54 ms / p95 4.25 ms; in-plugin dev_server EMA
  3.9–4.4 ms per 21.3 ms step (within 5 ms budget). Compatible with plugin 0.1.1+;
  v1.0.0 Release/tag/directory untouched.
- Versioned git artifacts under `models/tech_recognition/v1.1.0/` and updated training
  snapshot under `training/` (`train_recipe.json`, teacher/KD/stride2/calibration scripts).

## v1.0.0 (2026-12-30)

- First public model release: `tech_recognition.onnx` (2,325,238 bytes,
  SHA-256 `b0fcec6d...7a98`), Phase 3b full GTSinger model (566,726 params, static
  282-frame window, `note_feat [1,282,6]`, calibrated 0.8 threshold).
- Test metrics (100 songs / 1,951 items / 5.78 h): score assist ON frame macro-F1
  0.639 / AP 0.689 / AUC 0.914; OFF 0.613 / 0.649 / 0.896; DSP frame 0.292.
- Added versioned git artifacts under `models/tech_recognition/v1.0.0/` and training
  pipeline snapshot under `training/`.
