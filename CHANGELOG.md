# Changelog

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
