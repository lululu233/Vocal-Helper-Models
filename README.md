# Vocal Helper Technique Models

Public release assets for the optional ONNX technique-recognition model used by
Vocal Helper (FX). The plugin source repository is maintained separately.

## Latest release assets

- `model-manifest.json` — version, file name, size, SHA-256 and contract metadata.
- `tech_recognition.onnx` — frame-level 6-class technique model (24 kHz log-mel + F0 +
  optional 6-dim note/phoneme features; static 282-frame window).
- `calibration.json`, `model_meta.json`, `SHA256SUMS.txt` — metadata and checksums.

The plugin reads the fixed latest-manifest URL:

```
https://github.com/lululu233/Vocal-Helper-Models/releases/latest/download/model-manifest.json
```

and verifies the downloaded model size and SHA-256 before replacing
`%APPDATA%\abc-vocal-prompter\models\tech_recognition.onnx`.

## License and attribution

Model weights and metadata in this repository are derived from the **GTSinger**
dataset and are distributed for non-commercial use under
**CC BY-NC-SA 4.0** (attribution, non-commercial, share-alike). See
[NOTICE.md](NOTICE.md) for attribution details. No audio recordings or lyrics are
redistributed here.
