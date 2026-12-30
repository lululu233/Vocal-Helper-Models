# Vocal Helper Technique Models

Public release assets and versioned artifact history for the optional ONNX
technique-recognition model used by Vocal Helper (FX). The plugin source repository is
maintained separately.

## Latest release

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

Each version directory tracks the deployed ONNX, PyTorch checkpoint (`best.pt`),
calibration, model metadata, evaluation metrics, DSP comparison and checksums. Training
scripts/recipe snapshots are under `training/`. Model weights are also attached to the
GitHub Release tagged `v1.0.0` (GitHub Release "latest" is what the plugin reads;
`model-v1.0.0` is the git artifact snapshot tag).

## License and attribution

Model weights and metadata are derived from the **GTSinger** dataset and are distributed
for non-commercial use under **CC BY-NC-SA 4.0**. See [NOTICE.md](NOTICE.md) and
[MODEL_CARD.md](models/tech_recognition/v1.0.0/MODEL_CARD.md). No audio recordings or
lyrics are redistributed here.
