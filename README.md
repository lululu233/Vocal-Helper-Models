# Vocal Helper Technique Models

Public release assets and versioned artifact history for the optional ONNX
technique-recognition model used by Vocal Helper (FX). The plugin source repository is
maintained separately.

## Latest release

- Latest version: **v1.3.0** (2026-12-31) — release assets and git snapshot `models/tech_recognition/v1.3.0/`
- Latest manifest: https://github.com/lululu233/Vocal-Helper-Models/releases/latest/download/model-manifest.json
- Latest release assets: `tech_recognition.onnx`, `model-manifest.json`,
  `calibration.json`, `model_meta.json`, `SHA256SUMS.txt`.

The plugin fetches the manifest, verifies size and SHA-256, and replaces
`%APPDATA%\abc-vocal-prompter\models\tech_recognition.onnx`; it never downloads in
the background.

## Versioned model registry (git)

| Version | Model card | ONNX SHA-256 |
| --- | --- | --- |
| v1.0.0 | [models/tech_recognition/v1.0.0/MODEL_CARD.md](models/tech_recognition/v1.0.0/MODEL_CARD.md) | `b0fcec6df117d14db2943928f7a7143135d6d54f1431e3f5f14d092057287a98` |
| v1.1.0 | [models/tech_recognition/v1.1.0/MODEL_CARD.md](models/tech_recognition/v1.1.0/MODEL_CARD.md) | `5b6b56fd9146b05467898c92c5e4e0e95a737d2deb4bec805d4757157db5384c` |
| v1.2.0 | [models/tech_recognition/v1.2.0/MODEL_CARD.md](models/tech_recognition/v1.2.0/MODEL_CARD.md) | `a7aa915bb86b4e610fd069262acf3a68d65016b944d48e0e9158051b7f473d61` |
| v1.3.0 | [models/tech_recognition/v1.3.0/MODEL_CARD.md](models/tech_recognition/v1.3.0/MODEL_CARD.md) | `90cd2ef0b64f9e7803ec8043b2169e9e2bc2701fb5873f7621514c0b29dba207` |

Each version directory tracks the deployed ONNX, PyTorch checkpoint (`best.pt`),
calibration, model metadata, evaluation metrics, DSP comparison and checksums. Training
scripts/recipe snapshots are under `training/`. Model weights are also attached to the
GitHub Release tagged `v1.0.0` / `v1.1.0` / `v1.2.0` / `v1.3.0` (GitHub Release "latest" is what the
plugin reads; `model-v1.0.0` / `model-v1.1.0` / `model-v1.2.0` / `model-v1.3.0` are the git
artifact snapshot tags).

> v1.2.0 / v1.3.0 note: same ONNX input/output shapes and 512-frame window, but the
> lookahead head shifts the output by 48 frames (~256 ms, v1.2.0) or 64 frames
> (~341 ms, v1.3.0): the last output frame reports the prediction for those frames
> earlier. See the respective MODEL_CARD files under `models/tech_recognition/`.

## License and attribution

Model weights and metadata are derived from the **GTSinger** dataset and are distributed
for non-commercial use under **CC BY-NC-SA 4.0**. See [NOTICE.md](NOTICE.md) and
[MODEL_CARD.md](models/tech_recognition/v1.0.0/MODEL_CARD.md). No audio recordings or
lyrics are redistributed here.
