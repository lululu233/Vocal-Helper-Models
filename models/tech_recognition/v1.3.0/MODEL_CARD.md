# Technique Model v1.3.0 — Model Card

## Summary

- Name: `tech_recognition`
- Version: `1.3.0`
- Release tag (GitHub Release assets): `v1.3.0`
- Artifact snapshot tag: `model-v1.3.0`
- License: CC BY-NC-SA 4.0 (derived from GTSinger; see `../../../NOTICE.md`)
- Supersedes: `v1.2.0` (still available under `models/tech_recognition/v1.2.0/` and
  Release `v1.2.0`; no v1.2.0/v1.1.0/v1.0.0 artifact was modified or overwritten).
- Headline changes vs v1.2.0:
  1. **Lookahead L=64** (was L=48): the head aggregates a mean of the next 32 strided
     hidden states (≈ 64 mel frames). The ONNX wrapper shifts logits right by 64
     frames, so the plugin's last-frame readout is delayed by **64 frames ≈ 341.3 ms**
     (v1.2.0: 48 frames ≈ 256 ms; +85 ms, still ≤ 0.5 s). Input/output shapes, the
     512-frame window and the plugin contract are unchanged.
  2. **Weak-class / low-resource-language fine-tune**: continuation from v1.2.0
     `best.pt` (6,000 steps, lr 1.5e-4, seed 42) with vibrato-targeted sampling
     weight 2.5× and language sampling weights up-weighting low-resource languages
     (Russian 2.5×, Korean 1.8×, Japanese 1.4×, Spanish/German 1.2×, English 0.85×,
     Chinese 0.75×). Same 628,188-param single-ONNX architecture (stride-2 gated TCN
     backbone + in-graph predicted phoneme-boundary branch).

## Artifacts

| File | Size | SHA-256 |
| --- | --- | --- |
| `tech_recognition.onnx` | 2,662,007 | `90cd2ef0b64f9e7803ec8043b2169e9e2bc2701fb5873f7621514c0b29dba207` |
| `best.pt` (PyTorch checkpoint) | 2,547,773 | `cb1ca0ddb5a9a792c09458a613f6162c99620bedba61d1833d2014c92b20b93a` |
| `calibration.json` | 1,021 | `dbd0792c4ef012f5c8e19a7cb9b6f4e47434bd768894073da9a68bce1ab35157` |
| `model_meta.json` | 3,426 | `fea4502152ebb3e845d1b0645c6eb026582b80aff00f47a215221874ee81fece` |

`SHA256SUMS.txt` covers all files in this directory; verify with
`sha256sum -c SHA256SUMS.txt`.

## Architecture

- Technique backbone (`FrameTechNet`): causal **stride-2** gated TCN, `hidden=160`,
  7 residual blocks, kernel 5, dilations `1,1,2,4,8,16,32`, GLU, LayerNorm, dropout 0.1
  (611,718 params including lookahead and boundary input columns).
- Features into `in_proj` (113 dims): 80 log10 mel + 2 f0 (semitone, voiced) + 19
  in-graph acoustic features (8 base + 11 pitch-modulation/vibrato) + 6 `note_feat`
  (note + equal-slot phoneme) + 6 predicted boundary features.
- **Lookahead L=64 (`lookahead_ds=True`)**: after `out_norm` at the strided
  (93.75 fps) hidden rate, `_future_avg(h, 32)` computes the mean of the next 32
  strided states (≈ 64 mel frames; right edge clamped via prefix-sum/CumSum). A
  bottleneck residual `cat([h, fut]) -> Linear(320→32) -> SiLU -> Linear(32→160)` is
  added to `h`; logits `z[p]` are aligned to frame `p`, and `FrameTechExport` shifts
  them right by L=64 with `z[0]` placeholder for the first 64 outputs
  (`out[q] = sigmoid(cal·z[q-64]+bias)` for `q ≥ 64`).
- **Boundary branch (`BoundaryNet`, in graph)**: h32, 3 gated TCN blocks (dilations
  1,2,4), causal depthwise conv k=5 stride 4 with symmetric pad (`center_pad`),
  frame-rate lookahead 24 (rank 16, prefix-sum mean), head Linear(32→6) outputting
  `[is_boundary, progress, remaining, in_phoneme, edge_distance, log_duration]`
  (5×sigmoid + tanh); 16,470 params; shares mel/f0/dsp/note base features with the
  technique backbone (exact math, no extra params). Trained from true `cache.ph`
  phoneme-run targets (`boundary_targets.f16`).
- Parameters: **628,188** (`tech_net` 611,718 + `boundary_net` 16,470).
- Static input window **512 mel frames (2.73 s at 24 kHz / hop 128)**.
- Inputs: `mel [1,512,80]` log10 Slaney 80-mel, `f0_hz [1,512]` (YIN, 0 = unvoiced),
  `note_feat [1,512,6]`; output `probs [1,512,6]` for `[breathe, pharyngeal, vibrato,
  glissando, mix, falsetto]`; per-class calibration `sigmoid(scale*logit+bias)`
  embedded in the ONNX wrapper (group-balanced validation fit, `balance: group`,
  5 GTSinger technique groups equally weighted).
- **Latency semantics**: `probs[q]` is the prediction for frame `q-64` (341.3 ms
  earlier); the plugin reading the last frame 511 obtains the prediction for frame
  447. Plugin contract/post-processing unchanged.

## Training data & recipe

- Data: full GTSinger (9 languages, 20 singers, 28,628 items, 81.04 h), song-level
  split: train 68.27 h / 24,271 items; val 6.98 h / 2,406 items; test 5.78 h /
  1,951 items / 100 songs.
- Base model: **v1.2.0** (Plan A lookahead L=48 + Plan B in-graph predicted
  boundary branch, trained from v1.1.0 with offline-teacher KD `teacher_cache_noph`,
  λ=1, T=1, boundary mix 50% true / 50% predicted, aux 0.3, group-balanced val
  calibration).
- v1.3.0 continuation (`train_tech_boundary.py`): warm start from v1.2.0 `best.pt`;
  `--lookahead 64 --lookahead-rank 32 --lookahead-ds`, boundary head
  `b1_tiny_h32_s4c_la24` (re-used, still trained jointly), 6,000 steps (cosine),
  lr 1.5e-4, batch 64, crop 512, EMA 0.999, seed 42, strong aug + noise 0.65 +
  reverb 0.35 + SpecAug 0.15 + note dropout 0.3 + phoneme-fallback dropout 0.15,
  KD noph λ=1 T=1, boundary mix 0.5, boundary aux 0.3, boundary lr×0.5,
  `--class-sampling-weights 1,1,2.5,1,1,1`,
  `--lang-sampling-weights Russian:2.5,Korean:1.8,Japanese:1.4,Spanish:1.2,German:1.2,French:1.0,Italian:1.0,English:0.85,Chinese:0.75`.
  Best val macro-AP **0.7506** at step 5,000 (356 s):
  val 0.7494@1k → 0.7500@2k → 0.7499@3k → 0.7502@4k → **0.7506@5k** → 0.7503@6k.
- Attribute controls (val AP): v1.2.0 0.7459; zero-shot L64 swap 0.7486; L64 default
  sampling 0.7488; L48 + same sampling 0.7467; L64 + sampling + breathe adjusted
  continuation 0.7502; weight soups ≤ 0.7468. L=64 is the main contributor; sampling
  adds robustness across vibrato and 9 languages.
- Calibration: `calibrate_group.py --balance group --boundary-mode pred` (val frames
  equally weighted per technique group; metadata only). Val calibrated: frame F1
  0.6914 / AP 0.7506 / AUC 0.9424; phoneme F1 0.6673 / AP 0.7242 / AUC 0.9315.

## Held-out test metrics (100 songs / 1,951 items / 5.78 h, threshold 0.8)

Frame-level (3,903,640 valid frames) and phoneme-level (87,561 phonemes):

| Mode | Frame F1 | Frame AP | Frame AUC | Phoneme F1 | Phoneme AP | Phoneme AUC |
| --- | --- | --- | --- | --- | --- | --- |
| ON (score assist) | **0.7139** | **0.7837** | **0.9447** | **0.6959** | **0.7645** | **0.9378** |
| OFF (audio only) | 0.6718 | 0.7341 | 0.9219 | 0.6585 | 0.7203 | 0.9171 |
| fallback (no phoneme mapping) | 0.7126 | 0.7824 | 0.9443 | 0.6945 | 0.7632 | 0.9373 |

- vs v1.2.0 ON: frame F1 **+0.0064** (0.7075 → 0.7139), AP **+0.0052** (0.7785 →
  0.7837), AUC +0.0025; phoneme F1 +0.0071 (0.6888 → 0.6959), phoneme AP +0.0069.
- vs v1.2.0 OFF: frame F1 +0.0040, AP +0.0046, AUC +0.0024; phoneme F1 +0.0037.
- vs v1.2.0 fallback: frame F1 +0.0063, AP +0.0049, AUC +0.0025; phoneme F1 +0.0066.
- Frame-level per-class ON F1 / AP (v1.2.0 → v1.3.0): breathe 0.6424/0.6982 →
  **0.6430**/0.6953, pharyngeal 0.6584/0.7398 → **0.6601**/0.7447, vibrato
  0.6104/0.6373 → **0.6285**/0.6518, glissando 0.7389/0.8270 → **0.7481**/0.8373,
  mix 0.7929/0.8831 → **0.7976**/0.8859, falsetto 0.8018/0.8855 → **0.8065**/0.8870.
  All six class F1 values improve; vibrato +0.0181 F1 / +0.0145 AP.
- 9-language frame macro-F1 (`frame_by_group.language`): mean 0.6389 → **0.6470**,
  all 9 improve (Russian 0.4505 → 0.4669, Korean 0.6100 → 0.6168, Spanish 0.6031 →
  0.6118, German 0.6083 → 0.6133, Japanese 0.6506 → 0.6508, Chinese 0.6672 →
  0.6778, English 0.6987 → 0.7158, French 0.7004 → 0.7037, Italian 0.7615 → 0.7659);
  per-song frame macro-F1 mean 0.2826 → 0.2858 (std 0.1118 → 0.1124).
- Protocol diagnostics (`protocol_v130_test_on.json`): oracle phoneme-boundary
  smoothed frame F1 0.718 / AP 0.791 / AUC 0.948; threshold sweep best 0.714 @ 0.80.
- Unified DSP frame-grid comparison (`compare_dsp_test.json`, 1,945,925 frames /
  88,276 phonemes): model frame macro-F1 **0.7142** vs DSP 0.2922 (+0.4220);
  phoneme macro-F1 **0.6923** vs DSP 0.2753 (+0.4170).

## Runtime

- ONNX 2,662,007 bytes; inputs `mel [1,512,80]`, `f0_hz [1,512]`,
  `note_feat [1,512,6]`; output `probs [1,512,6]`; opset 17; static T=512.
- PyTorch–ONNX parity max abs diff **4.77e-7** (≤1e-5), mean 8.1e-8.
- Single-thread CPU ORT (plugin-identical session options, 300 iters): median
  **3.913 ms**, mean **4.016 ms**, p95 **4.687 ms**, p99 5.433 ms.
- In-plugin `dev_server` model latency EMA (30 samples over 60 s of playback):
  **4.127–4.742 ms**, mean **4.317 ms**, 0/30 samples above 5 ms; per 21.3 ms
  inference step ≈ **19.4–22.2% single core** (≤ 25% budget).
- **Output delay**: L=64 frames ≈ **341.3 ms** (v1.2.0: 256 ms; v1.1.0: ≤ 1 frame).
  Plugin contract unchanged; the first 64 output frames are placeholder copies of
  `z[0]` and are not read in normal 512-frame operation.

## Known limitations

- Output delay increased from 256 ms to 341 ms for the +0.006 F1 / +0.005 AP gain;
  L=48 remains available in v1.2.0 for lower latency.
- Gains over v1.2.0 are incremental; the model is within ~0.016 F1 / ~0.018 AP of
  the offline oracle-boundary teacher (0.7300 / 0.8014, non-causal 1.82M, not
  deployable). Larger gains require a stronger teacher/offline mode or relaxing the
  5 ms CPU / 512-frame real-time contract.
- Vibrato is still the weakest class (F1 0.629 / AP 0.652); Russian remains the
  weakest language (frame macro-F1 0.467). The boundary predictor itself stays tiny
  (standalone val boundary AP 0.31 / progress MAE 0.138).
- No test labels were used for training, calibration or model selection.

## Reproduction

Training/evaluation scripts and recipe snapshot are in `../../../training/`
(including new `--lang-sampling-weights` in `train_tech_boundary.py` and updated
`train_recipe.json` v1_3_0 section). Calibration is reproducible from `best.pt`
with `calibrate_group.py --balance group --boundary-mode pred`; ONNX export via
`export_onnx.py --static-t 512 --calibration calibration.json`; verification via
`check_onnx.py`.
