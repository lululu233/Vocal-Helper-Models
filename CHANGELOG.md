# Changelog

## v1.0.0 (2026-12-30)

- First public model release: `tech_recognition.onnx` (2,325,238 bytes,
  SHA-256 `b0fcec6d...7a98`), Phase 3b full GTSinger model (566,726 params, static
  282-frame window, `note_feat [1,282,6]`, calibrated 0.8 threshold).
- Test metrics (100 songs / 1,951 items / 5.78 h): score assist ON frame macro-F1
  0.639 / AP 0.689 / AUC 0.914; OFF 0.613 / 0.649 / 0.896; DSP frame 0.292.
- Added versioned git artifacts under `models/tech_recognition/v1.0.0/` and training
  pipeline snapshot under `training/`.
