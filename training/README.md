# Frame-level streaming technique model (ONNX for Vocal Helper FX)

Trains a frame-level 6-class technique classifier from GTSinger and exports an ONNX
model matching Vocal Helper's contract (`docs/TECH-MODEL.md` in `vst-abc-plug`).

The v2 pipeline (2026-12-30) supports the full GTSinger corpus (9 languages, 20 singers,
28,628 items / ~81 h, including `Control_Group`), score-note features (`note_feat`),
per-class calibration, dual frame/phoneme evaluation and a unified comparison against
the plugin's DSP tracker.

## Current release: v1.3.0 (2026-12-31)

The deployed model is **v1.3.0** (`E:/project/GTSinger/models/v1.3.0/`, published to
`lululu233/Vocal-Helper-Models` under `models/tech_recognition/v1.3.0/`, tag
`model-v1.3.0`, Release `v1.3.0`): same 628,188-param single ONNX as v1.2.0
(stride-2 gated TCN backbone + in-graph predicted phoneme-boundary branch, static
512-frame window, `note_feat [1,512,6]`), with:

1. **Lookahead L=64** (was L=48): the head aggregates the next 32 strided hidden
   states (≈ 64 mel frames); wrapper shifts logits right by 64 frames, so the plugin
   last-frame readout lags **64 frames ≈ 341.3 ms** (v1.2.0 256 ms, still ≤0.5 s).
2. **Vibrato / low-resource-language fine-tune**: continuation from v1.2.0 `best.pt`
   (6,000 steps, lr 1.5e-4, seed 42) with vibrato sampling weight 2.5× and
   `--lang-sampling-weights` up-weighting low-resource languages (Russian 2.5×,
   Korean 1.8×, Japanese 1.4×, Spanish/German 1.2×, English 0.85×, Chinese 0.75×).

Test metrics (100 songs / 1,951 items / 5.78 h, threshold 0.8, group-balanced val
calibration):

| model | frame F1 | frame AP | frame AUC | phoneme F1 | phoneme AP | phoneme AUC |
| --- | --- | --- | --- | --- | --- | --- |
| v1.2.0 ON | 0.7075 | 0.7785 | 0.9422 | 0.6888 | 0.7576 | 0.9346 |
| **v1.3.0 ON** | **0.7139** | **0.7837** | **0.9447** | **0.6959** | **0.7645** | **0.9378** |
| v1.3.0 OFF | 0.6718 | 0.7341 | 0.9219 | 0.6585 | 0.7203 | 0.9171 |
| v1.3.0 fallback | 0.7126 | 0.7824 | 0.9443 | 0.6945 | 0.7632 | 0.9373 |
| v1.3.0 oracle-boundary smoothed | 0.718 | 0.791 | 0.948 | — | — | — |

- vs v1.2.0 ON: frame F1 +0.0064 / AP +0.0052 / AUC +0.0025; phoneme F1 +0.0071.
  All six class F1 values improve: breathe 0.643, pharyngeal 0.660, vibrato **0.629**
  (+0.018), glissando 0.748, mix 0.798, falsetto 0.807. All 9 language frame
  macro-F1 improve (mean 0.6389→0.6470; Russian 0.4505→0.4669, Korean 0.6100→0.6168,
  English 0.6987→0.7158). DSP comparison: model frame F1 0.714 vs DSP 0.292,
  phoneme 0.692 vs DSP 0.275.
- ONNX: 2,662,007 bytes, parity max 4.77e-7; single-thread ORT median 3.913 ms /
  mean 4.016 / p95 4.687 ms (300 iters); dev_server EMA 4.127–4.742 ms (30 samples,
  mean 4.317, 0/30 >5 ms), ~19.4–22.2% single core. Output delay L=64 ≈ 341.3 ms.
- Ablations (val AP): v1.2.0 0.7459; zero-shot L64 0.7486; L64 default-sampling
  control 0.7488; L48 + same sampling 0.7467; L64 + vibrato/language sampling
  **0.7506** (best step 5k). Full log: `docs/plans/MODEL_IMPROVEMENT_V2_EXECUTION.md`
  stages 6–10.

## Previous release: v1.2.0 (2026-12-31)

The deployed model is **v1.2.0** (`E:/project/GTSinger/models/v1.2.0/`, published to
`lululu233/Vocal-Helper-Models` under `models/tech_recognition/v1.2.0/`, tag
`model-v1.2.0`, Release `v1.2.0`): v1.1.0 stride-2 gated TCN backbone (hidden 160,
7 blocks, dilations `1,1,2,4,8,16,32`, 512-frame window, `note_feat [1,512,6]`,
19 in-graph acoustic features, **628,188 params** total) plus:

1. **Lookahead head** (Plan A): a bottleneck residual aggregates the mean of the next
   24 strided hidden states (≈ 48 mel frames) at the head. The ONNX wrapper shifts
   logits right by 48 frames (`out[q] = probs(q-48)`), so the plugin's last-frame
   readout lags **48 frames ≈ 256 ms** (v1.1.0 ≤ 1 frame / ~5 ms). Input/output
   shapes and the 512-frame window are unchanged.
2. **In-graph predicted phoneme-boundary branch** (Plan B): a tiny causal
   `BoundaryNet` (hidden 32, 3 blocks, stride 4 centered, lookahead 24, 16,470
   params) predicts 6 features (`is_boundary, progress, remaining, in_phoneme,
   edge_distance, log_duration`) from shared mel/f0/note/dsp features; these are
   concatenated into the technique backbone input. Trained from true `cache.ph` runs
   (`boundary_targets.f16`) and mixed 50% true / 50% predicted during technique
   fine-tuning. Still a single ONNX with the same external contract.

Test metrics (100 songs / 1,951 items / 5.78 h, threshold 0.8, group-balanced val
calibration):

| model | frame F1 | frame AP | frame AUC | phoneme F1 | phoneme AP | phoneme AUC |
| --- | --- | --- | --- | --- | --- | --- |
| v1.0.0 ON | 0.6394 | 0.6892 | 0.9140 | 0.6239 | 0.6714 | 0.9035 |
| v1.1.0 ON | 0.6754 | 0.7428 | 0.9278 | 0.6504 | 0.7140 | 0.9150 |
| **v1.2.0 ON** | **0.7075** | **0.7785** | **0.9422** | **0.6888** | **0.7576** | **0.9346** |
| v1.2.0 OFF | 0.6678 | 0.7295 | 0.9195 | 0.6548 | 0.7143 | 0.9140 |
| v1.2.0 fallback | 0.7063 | 0.7775 | 0.9418 | 0.6879 | 0.7566 | 0.9342 |
| v1.2.0 oracle-boundary smoothed | 0.7109 | 0.7867 | 0.9454 | — | — | — |

- v1.2.0 ON per-class frame F1/AP: breathe 0.642/0.698, pharyngeal 0.658/0.740,
  vibrato 0.610/0.637, glissando 0.739/0.827, mix 0.793/0.883, falsetto 0.802/0.886
  (all six classes ≥ 0.64 F1; vibrato +0.0556 vs v1.1.0). vs v1.1.0: frame F1
  +0.0321 / AP +0.0357; OFF frame F1 +0.0262 / AP +0.0349; fallback +0.0314/+0.0354.
  vs Plan A lookahead-only (F1 0.6987 / AP 0.7698): +0.0088 / +0.0087.
- Ablation/teacher context: v1.1.0 0.6754/0.7428; Plan A lookahead-only (L=48)
  0.6987/0.7698; B2 with oracle true-boundary features 0.7023/0.7746 (not
  deployable); offline teacher (non-causal, true boundaries) 0.7300/0.8014.
- DSP comparison on the plugin frame grid: model frame F1 0.708 vs DSP 0.292
  (+0.416); phoneme 0.685 vs DSP 0.275 (+0.410).
- ONNX: 2,662,007 bytes, `mel [1,512,80]` + `f0_hz [1,512]` + `note_feat [1,512,6]`
  → `probs [1,512,6]`, opset 17; PyTorch parity max 4.17e-7; single-thread ORT median
  3.898 ms / mean 3.990 ms / p95 4.485 ms (300 iters); in-plugin `dev_server` EMA
  4.105–4.846 ms (30 samples, mean 4.333 ms, 0/30 > 5 ms), ~20–22.7% single core.
  **Output semantics**: last emitted frame corresponds to L=48 frames (~256 ms) earlier.
- Pipeline: ① v1.1.0 warm start → lookahead L∈{24,48,96} 4k scan (val AP 0.7245 /
  0.7318 / 0.7398) → L=48 12k full run (val AP 0.7378, KD noph λ=1 T=1, seed 42);
  ② boundary target cache from `cache.ph` (`make_boundary_targets.py`); ③ lightweight
  `BoundaryNet` (`train_boundary.py`: h80/s2/lookahead24 val boundary AP 0.586; final
  release uses h32/s4-centered/lookahead24, 16.5k params); ④ boundary-conditioned
  technique student (`train_tech_boundary.py`, 6 boundary-dim in_proj extension,
  50% true / 50% predicted features, aux loss 0.3, 12k steps, val AP 0.7458);
  ⑤ released graph combines the Plan B technique backbone with the h32 boundary
  predictor (zero-shot val AP 0.7459, no test tuning); ⑥ group-balanced calibration
  on val (`calibrate_group.py --balance group --boundary-mode pred`).
- Full ablation/experiment log: `docs/plans/MODEL_IMPROVEMENT_V2_EXECUTION.md` stages
  6–8; artifact hashes and per-class metrics in
  `models/tech_recognition/v1.2.0/MODEL_CARD.md` on the public model repository.

## Earlier release: v1.1.0 (2026-12-31)

The previously deployed model is **v1.1.0** (`E:/project/GTSinger/models/v1.1.0/`, published to
`lululu233/Vocal-Helper-Models` under `models/tech_recognition/v1.1.0/`, tag
`model-v1.1.0`, Release `v1.1.0`): causal **stride-2** gated TCN, hidden 160, 7 blocks,
dilations `1,1,2,4,8,16,32`, **595,206 params**, static **512-frame** window (2.73 s),
`note_feat [1,512,6]`, 19 in-graph acoustic features (8 v1.0.0 + 11 pitch-modulation
features), per-class calibration from group-balanced validation, distilled from an
offline non-causal teacher (`teacher_model.py`, 1,822,214 params, true phoneme-boundary
features, not deployed). Test metrics (100 songs / 1,951 items / 5.78 h, threshold 0.8):

| model | frame F1 | frame AP | frame AUC | phoneme F1 | phoneme AP | phoneme AUC |
| --- | --- | --- | --- | --- | --- | --- |
| v1.0.0 ON | 0.6394 | 0.6892 | 0.9140 | 0.6239 | 0.6714 | 0.9035 |
| **v1.1.0 ON** | **0.6754** | **0.7428** | **0.9278** | **0.6504** | **0.7140** | **0.9150** |
| v1.1.0 OFF | 0.6416 | 0.6946 | 0.9058 | 0.6233 | 0.6788 | 0.8984 |
| v1.1.0 fallback | 0.6749 | 0.7421 | 0.9275 | 0.6499 | 0.7134 | 0.9148 |
| v1.1.0 oracle-boundary smoothed | 0.6824 | 0.7559 | 0.9323 | — | — | — |

- v1.1.0 ON per-class frame F1/AP: breathe 0.631/0.678, pharyngeal 0.622/0.704,
  vibrato 0.555/0.583, glissando 0.672/0.750, mix 0.783/0.875, falsetto 0.791/0.869
  (all six classes ≥ 0.55 F1). vs v1.0.0: frame F1 +0.0360 / AP +0.0536; OFF frame F1
  +0.0286 / AP +0.0459.
- DSP comparison on the plugin frame grid: model frame F1 0.676 vs DSP 0.292
  (+0.384); phoneme 0.647 vs DSP 0.275 (+0.372).
- ONNX: 2,492,302 bytes, `mel [1,512,80]` + `f0_hz [1,512]` + `note_feat [1,512,6]`
  → `probs [1,512,6]`, opset 17; PyTorch parity max 3.58e-7; single-thread ORT median
  3.54 ms / p95 4.25 ms; in-plugin `dev_server` EMA 3.9–4.4 ms (≤4.5 ms).
- Pipeline: ① offline teacher (non-causal bidirectional TCN, true phoneme-boundary
  features, 24k steps, test frame F1 0.730 / AP 0.801); ② boundary-free teacher logits
  cache (`make_teacher_cache.py --ph-mode zeros`); ③ student KD distillation
  (`train_v2.py --kd-cache`, λ=1, T=1) initialized from v1.0.0 with EMA + extended noise
  bank (`prepare_noise_ext.py`) + reverb/SpecAug (16k steps, val AP 0.6870); ④ stride-2
  / window-512 warm-start fine-tune from the strided checkpoint (12k steps, val AP
  0.7088); ⑤ 10k-step continuation (R2) adding 11 in-graph pitch-modulation/vibrato
  features (`use_dsp_v2`) and vibrato sampling weight 1.5 (best step 8k, val AP 0.7134);
  ⑥ group-balanced calibration on val (`calibrate_group.py --balance group`: val frames
  equally weighted over the 5 technique groups, metadata only).
- Full ablation/experiment log: `docs/plans/MODEL_IMPROVEMENT_V2_EXECUTION.md` in the
  GTSinger repo; artifact hashes and per-class metrics in
  `models/tech_recognition/v1.1.0/MODEL_CARD.md` on the public model repository.

## 1. Feature cache

Raw audio and metadata live under `E:/project/GTSinger/`:

- `raw/meta/metadata_all.json` — full GTSinger metadata (`processed/All/metadata.json`).
- `processed/gtsinger/<Language>/<Singer>/.../<item>.wav` — 48 kHz / 24-bit mono wavs.

`prepare_cache.py` reads metadata + wav directly (no binary dataset needed):

- resample with `librosa.load(..., sr=24000)` (same call as the old binarizer),
- STFT `n_fft=512 / win=512 periodic Hann / hop=128 / center pad 256`, magnitude,
  Slaney 80-mel (30–12000 Hz), `log10(max(1e-6, ·))` — plugin-identical, **no loud_norm**,
- pyworld `harvest` F0 at 24 kHz (0 = unvoiced),
- per-frame labels `[breathe, pharyngeal, vibrato, glissando, mix, falsetto]` expanded
  from per-phoneme `*_tech` fields through the same duration alignment as the old
  `TechExtractionBinarizer.process_align`,
- `ph.u16` phoneme index per frame (65535 = outside),
- `note.f16 [T,3]` score-note features `[progress 0..1, remaining 0..1, in_note 0/1]`
  derived from `ep_types` (1 rest / 2 lyric / 3 slur), `ep_pitches`, `ep_notedurs`,
  `ph2words` and `ph_durs` (note breaks on rest, word change, pitch change or nominal
  note-duration change),
- optional `phon.f16 [T,3]` phoneme-boundary features `[phoneme progress, remaining,
  in_phoneme]` from `prepare_phon_feat.py`: note spans are split into equal phoneme
  slots using the lyric-to-phoneme dictionary (`build_lyric_phonemes.py`, derived from
  GTSinger metadata; 1,738 Chinese chars + 1,602 English words). Unknown tokens /
  unsupported languages / skip tokens fall back to note-level channels, matching the
  plugin (`lyric_phonemes.rs`);
- split by song key `singer#group#song`: 5 test songs per singer (round-robin over the
  5 technique groups) + 8% val per `(singer, group)` stratum from the rest.

Partial caches (per language group) are merged by `merge_caches.py`, which compacts
frames (removes allocation strides) and assigns the global split deterministically.

```bash
cd Tech-Recognition
# full cache (or run with --languages ... for partial caches, then merge_caches.py)
PYTHONUTF8=1 /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/prepare_cache.py \
  --workers 18 --out-dir E:/project/GTSinger/data/frame_cache
# merge partial caches, e.g. cache_part6 (Chinese,English,French,German,Japanese,Italian)
# + cache_part3 (Korean,Russian,Spanish)
/d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/merge_caches.py \
  --cache-dirs E:/project/GTSinger/data/cache_part6,E:/project/GTSinger/data/cache_part3 \
  --out-dir E:/project/GTSinger/data/frame_cache
```

Cache format (full): `mel.f16`, `f0.f32`, `labels.u8`, `valid.u8`, `ph.u16`, `note.f16`,
`phon.f16` (optional Phase 3b), `index.json`, `norm.json` (~10 GB for 81 h).
Phase 3b extras:

```bash
# lyric -> phoneme dictionary (JSON for training + tab data for plugin)
/d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/build_lyric_phonemes.py \
  --json-out E:/project/GTSinger/data/frame_cache/lyric_phonemes.json \
  --rust-out D:/project/vst-abc-plug/crates/core/src/lyric_phonemes_data.txt
# phoneme-boundary features matching the plugin's equal-slot rule
/d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/prepare_phon_feat.py \
  --cache-dir E:/project/GTSinger/data/frame_cache
```

## 2. Noise bank

MUSAN (OpenSLR) download was unusable from this machine (~0.3–0.7 MB/s), so
`prepare_noise.py` builds a deterministic bank of colored / band-limited / amplitude-
modulated noise clips with the same 24 kHz log10-mel frontend (240 × 8 s, 57 MB):
`noise_mel.f16` + `noise_index.json` in the cache directory.

```bash
/d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/prepare_noise.py \
  --out-dir E:/project/GTSinger/data/frame_cache
```

`train.py` mixes a noise segment into a random fraction of training crops in the
amplitude domain (`sqrt(sig^2 + α·noise^2)` in log10-mel) at random SNR 6–20 dB.

## 3. Model

`model.py` — causal depthwise gated TCN `FrameTechNet`:

- Inputs: `mel [B,T,80]` standardized, `f0_hz [B,T]` → log2 semitone + voiced mask.
- Optional `note_dim=3` input (`note_feat`) and `use_dsp_feats=True`: 8 causal
  in-graph acoustic features (f0 deltas over 4/8/16 frames, 12-frame pitch std,
  voiced fraction, mean log-mel energy, spectral slope, spectral flux).
- Residual blocks: CausalDepthwiseConv k=5 + GLU pointwise + projection; configurable
  width and dilations.
- `FrameTechExport` wraps sigmoid + per-class calibration `sigmoid(scale*logit + bias)`.

Configurations used:

| name | hidden | dilations | dsp feats | note | params | RF |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 128 | 1,1,2,4,8,16 | no | no | 315,014 | 129 |
| phase2 | 160 | 1,1,2,4,8,16,32 | yes | no | 565,766 | 257 |
| phase3 | 160 | 1,1,2,4,8,16,32 | yes | yes (3) | 566,246 | 257 |
| phase3b | 160 | 1,1,2,4,8,16,32 | yes | yes (6: note+phoneme) | 566,726 | 257 |

## 4. Training

```bash
# Phase 1: current 315k architecture on full data (+ strong aug / noise)
PYTHONUTF8=1 /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/train.py \
  --cache-dir E:/project/GTSinger/data/frame_cache \
  --out-dir E:/project/GTSinger/models/phase1_cn_arch_full \
  --steps 30000 --batch-size 64 --hidden 128 --dilations 1,1,2,4,8,16 \
  --aug strong --noise-prob 0.65 --init-ckpt data/frame_model/best.pt \
  --val-every 2500 --log-every 500

# Phase 2: larger context model + in-graph acoustic features
... train.py --cache-dir ... --out-dir E:/project/GTSinger/models/phase2_big \
  --steps 25000 --hidden 160 --dilations 1,1,2,4,8,16,32 --use-dsp-feats \
  --crop-len 282 --aug strong --noise-prob 0.65 --val-every 2500

# Phase 3: note-conditioned model, warm start from phase2 (in_proj re-initialised)
... train.py --cache-dir ... --out-dir E:/project/GTSinger/models/phase3_score \
  --steps 18000 --hidden 160 --dilations 1,1,2,4,8,16,32 --use-dsp-feats \
  --note-dim 3 --note-dropout 0.3 --crop-len 282 --aug strong --noise-prob 0.65 \
  --init-ckpt E:/project/GTSinger/models/phase2_big/best.pt \
  --lr 8e-4 --val-every 2000

# Phase 3b: note+phoneme features, warm start from phase3 (in_proj columns extended)
... train.py --cache-dir ... --out-dir E:/project/GTSinger/models/phase3b_phoneme \
  --steps 12000 --hidden 160 --dilations 1,1,2,4,8,16,32 --use-dsp-feats \
  --note-dim 6 --note-dropout 0.3 --phon-fallback-dropout 0.15 \
  --crop-len 282 --aug strong --noise-prob 0.65 \
  --init-ckpt E:/project/GTSinger/models/phase3_score/best.pt \
  --lr 6e-4 --val-every 2000
```

Training details: 50% uniform + 50% class-targeted crops (target frame in last
quarter), ±8 dB gain, spectral tilt, light log-mel noise, F0 jitter (±0.18 st) +
5% dropout, amplitude-domain noise at 6–20 dB SNR, optional note-feature dropout
(30% of crops), masked BCE-with-logits with auto per-class `pos_weight`, AdamW
cosine, best checkpoint by val macro-AP.

## 5. Calibration

`calibrate.py` fits per-class temperature `scale` (val NLL) and bias `bias` so that the
plugin's fixed 0.8 threshold equals the validation-optimal F1 threshold (`raw logit
threshold l* → scale*l* + bias = logit(0.8)`). Parameters are embedded in the ONNX
wrapper.

```bash
/d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/calibrate.py \
  --cache-dir E:/project/GTSinger/data/frame_cache \
  --ckpt E:/project/GTSinger/models/phase3_score/best.pt \
  --out E:/project/GTSinger/models/phase3_score/calibration.json --note-mode cache
```

## 6. Evaluation

- `evaluate.py` reports frame-level and phoneme-level (majority of frame predictions
  per phoneme) P/R/F1/Acc/AUC/AP, plus per-song and per-language/singer summaries.
- `--note-mode cache|zeros|phoneme|fallback` for note-conditioned models:
  - `cache` = ON (score-note / phoneme features from GTSinger metadata / ABC-MIDI equivalent),
  - `zeros` = OFF (no score / audio-only streaming),
  - `fallback` = note channels with phoneme channels duplicated from note channels
    (simulates unmapped lyrics / no phoneme dictionary),
  - `phoneme` = oracle phoneme-boundary features (old diagnostic; not an upper bound).
- `export_dsp_list.py` + plugin `tech_frames` example + `compare_dsp.py` score the
  DSP tracker and the ONNX model on the same DSP frame grid.

```bash
/d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/evaluate.py \
  --cache-dir E:/project/GTSinger/data/frame_cache \
  --ckpt E:/project/GTSinger/models/phase3_score/best.pt \
  --calibration E:/project/GTSinger/models/phase3_score/calibration.json \
  --split test --note-mode cache --sweep --out .../metrics_test_on.json
```

## 7. Results

### 7.1 Baseline (Chinese subset, `data/frame_model/`, 383 test items / 0.81 h)

| system | frame macro-F1 | frame macro-AP | frame macro-AUC | phoneme macro-F1 |
| --- | --- | --- | --- | --- |
| DSP tracker (`compare_dsp.py`) | 0.285 | — | — | 0.292 |
| ONNX baseline @0.8 raw | 0.318 | 0.365 | 0.775 | 0.306 |
| ONNX baseline calibrated | 0.386 | 0.365 | 0.775 | 0.397 |

### 7.2 Full test split (100 songs, 1,951 items, 5.78 h; 9 languages / 20 singers)

All numbers at the calibrated 0.8 threshold unless noted; AP/AUC are threshold-free.

| model / note mode | frame F1 | frame AP | frame AUC | phoneme F1 | phoneme AP | phoneme AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Phase 1 (315k, 188-window, full data) | 0.589 | 0.607 | 0.881 | 0.573 | 0.599 | 0.875 |
| Phase 2 (566k, 282-window, DSP feats) | 0.611 | 0.636 | 0.890 | 0.596 | 0.626 | 0.884 |
| Phase 3 / score assist ON | 0.626 | 0.673 | 0.908 | 0.610 | 0.654 | 0.897 |
| Phase 3 / score assist OFF (zeros) | 0.605 | 0.637 | 0.892 | 0.593 | 0.629 | 0.886 |
| Phase 3b / phoneme ON | **0.639** | **0.689** | **0.914** | **0.624** | **0.671** | **0.904** |
| Phase 3b / note fallback (no phonemes) | 0.639 | 0.689 | 0.914 | 0.624 | 0.671 | 0.903 |
| Phase 3b / score assist OFF (zeros) | 0.613 | 0.649 | 0.896 | 0.603 | 0.642 | 0.890 |
| Phase 3 / phoneme-boundary oracle* | 0.580 | 0.599 | 0.878 | 0.586 | 0.610 | 0.878 |
| **v1.1.0 / stride2 T512 + KD + vibrato feats (ON)** | **0.675** | **0.743** | **0.928** | **0.650** | **0.714** | **0.915** |
| v1.1.0 / OFF | 0.642 | 0.695 | 0.906 | 0.623 | 0.679 | 0.898 |
| v1.1.0 / fallback | 0.675 | 0.742 | 0.928 | 0.650 | 0.713 | 0.915 |

\* Oracle used true GTSinger phoneme boundaries as note spans and is out-of-distribution
relative to the score-note training features; it is not a usable upper bound.

Validation best checkpoints: Phase 1 step 30000 (macro-AP 0.578 / AUC 0.880),
Phase 2 step 25000 (0.605 / 0.889), Phase 3 step 18000 (0.651 / 0.908),
Phase 3b step 12000 (0.667 / 0.913).
Val–test AP gap for the selected Phase 3b model is 0.667 − 0.689 = −0.022 (test
higher; no overfitting gap > 0.08).

Phase 3b ON per-class test metrics:

| class | AUC | AP | P | R | F1 | fallback F1 | OFF F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| breathe | 0.939 | 0.586 | 0.551 | 0.603 | 0.576 | 0.576 | 0.560 |
| pharyngeal | 0.940 | 0.628 | 0.589 | 0.573 | 0.581 | 0.581 | 0.566 |
| vibrato | 0.884 | 0.515 | 0.592 | 0.449 | 0.511 | 0.511 | 0.502 |
| glissando | 0.835 | 0.713 | 0.611 | 0.684 | 0.645 | 0.644 | 0.568 |
| mix | 0.914 | 0.852 | 0.728 | 0.814 | 0.768 | 0.768 | 0.746 |
| falsetto | 0.973 | 0.842 | 0.706 | 0.811 | 0.755 | 0.755 | 0.736 |

- Phase 3b ON vs OFF: +2.6 macro-F1 points (glissando +7.7, mix +2.2, falsetto +1.9,
  breathe +1.6, pharyngeal +1.5, vibrato +0.9) and +4.1 macro-AP.
- Phase 3b ON vs note-level fallback: +0.0002 macro-F1 / +0.0004 macro-AP / +0.0001
  macro-AUC — the equal-slot phoneme boundary features add essentially no measurable
  gain over note features with the same model. The improvement from Phase 3
  (0.626 → 0.639 F1) is mainly from the additional 12k steps of training (Phase 3 was
  still improving at step 18000), not from the phoneme mapping. OFF fallback remains
  slightly above Phase 3 OFF (0.613 vs 0.605).
- Per-song macro-F1 on the 100 test songs: mean 0.255, std 0.103 (future work:
  worst-song coverage / per-language stratification diagnostics are in
  `metrics_test_on.json` under `by_song` and `by_group`).
- Final ONNX (Phase 3b): static T = 282 frames (~1.50 s, RF 257), inputs `mel`,
  `f0_hz`, `note_feat(6)`; PyTorch parity max diff 5.1e-7; single-thread CPU Python
  ORT latency median 4.87 ms / p95 8.73 ms (loaded CPU); in-plugin dev_server EMA
  **4.4–4.5 ms** per inference (every 4 mel frames ≈ 21.3 ms, ~21% single core). The
  5 ms p95 target is marginally exceeded; relaxing the inference interval to 6 frames
  would bring CPU usage below 20% at the cost of ~10 ms extra update granularity.
### 7.3 Unified DSP comparison (full test split, DSP grid: 1,945,925 frames / 88,276 phonemes)

`compare_dsp.py` with the v1.0.0 Phase 3b model (score assist ON) on the plugin DSP frame grid
(v1.1.0: model frame F1 0.676 vs DSP 0.292, phoneme 0.647 vs DSP 0.275 — see
`models/v1.1.0/compare_dsp_test.json`):

| scope | DSP macro-F1 | Model macro-F1 | delta (model − DSP) |
| --- | --- | --- | --- |
| frame | 0.292 | **0.640** | **+0.347** |
| phoneme | 0.275 | **0.620** | **+0.345** |

Frame-level per-class F1 (DSP vs model): breathe 0.208 vs 0.576, pharyngeal 0.260 vs
0.581, vibrato 0.238 vs 0.511, glissando 0.382 vs 0.646, mix 0.355 vs 0.769,
falsetto 0.310 vs 0.755. The model wins all six classes on the full multilingual test
split (saved in `models/phase3b_phoneme/compare_dsp_test.json`).

## 8. Export & deploy

```bash
PYTHONPATH="D:/tmp/onnx39" /d/tmp/gtsrun/venv/Scripts/python.exe \
  research/singtech/frame/export_onnx.py \
  --ckpt E:/project/GTSinger/models/phase3b_phoneme/best.pt \
  --calibration E:/project/GTSinger/models/phase3b_phoneme/calibration.json \
  --static-t 282 --out E:/project/GTSinger/models/phase3b_phoneme/tech_recognition.onnx
```

Copy the exported `tech_recognition.onnx` to
`%APPDATA%\abc-vocal-prompter\models\tech_recognition.onnx` (default auto-scan path).
The exported ONNX has inputs `mel [1,282,80]`, `f0_hz [1,282]`, `note_feat [1,282,6]`
and output `probs [1,282,6]`; the plugin detects the static window (282 frames ≈ 1.5 s),
the note_feat width and its optional `note_feat` input automatically.

## 9. Score assist (plugin side)

The plugin (`vst-abc-plug` `docs/TECH-MODEL.md` §5) exposes `TechniqueSettings.scoreAssist`
(default on). It computes `note_feat` from the active ABC/MIDI note and `rel_beat`, keeps
labels stable inside a note (switch only when confidence is ≥0.15 higher), aggregates
post-processed model probabilities over each note's stable segment (onset 15% / release
10% trimmed) for the per-note report, and automatically falls back to audio-only when no
score/beat is available.

For 6-dim `note_feat` models (Phase 3b) the plugin maps the active note's lyric through
the built-in dictionary (`crates/core/src/lyric_phonemes.rs`): Chinese characters are
looked up per character (pinyin-style phones), English words case-insensitively with
surrounding punctuation stripped; the note is split into `n` equal phoneme slots and the
phoneme progress/remaining/in_phoneme channels are computed from the same `rel_beat`.
Unknown lyrics or skip/rest tokens fall back to the note-level channels. The dictionary
is derived from GTSinger Chinese/English metadata (see `THIRD_PARTY_NOTICES.md`).

## Limitations

- Noise augmentation uses synthetic colored noise instead of MUSAN (mirror throttling).
- Phase 2/3 model width/window were chosen to keep single-thread ONNX CPU latency near
  the 5 ms budget on this machine (static 282 frames / ~1.5 s, RF 257 frames); a wider
  1–2 M model at 376–512 frames exceeded the latency budget in single-thread CPU tests.
- `note_feat` uses score-note and (for 6-dim models) rule-based equal-slot phoneme
  boundaries; true forced-alignment phoneme durations are not known at runtime. Phase 3b
  showed negligible gain over note-level fallback (+0.0002 F1) with this rule.
- Frame labels are derived from per-phoneme annotations; `glissando` labels cover note
  transitions across many songs.

Files: `common.py`, `prepare_cache.py`, `merge_caches.py`, `prepare_noise.py`,
`prepare_noise_ext.py`, `build_lyric_phonemes.py`, `prepare_phon_feat.py`, `model.py`,
`boundary_model.py`, `make_boundary_targets.py`, `train.py`, `train_v2.py`,
`train_boundary.py`, `train_tech_boundary.py`, `teacher_model.py`, `train_teacher.py`,
`teacher_utils.py`, `make_teacher_cache.py`, `calibrate.py`, `calibrate_group.py`,
`evaluate.py`, `eval_protocol.py`, `eval_suite.py`, `eval_teacher.py`,
`compare_dsp.py`, `export_dsp_list.py`, `export_onnx.py`, `check_onnx.py`,
`bench_ort.py`, `make_bench_onnx.py`, `expand_hidden_ckpt.py`, this README.

### v1.3.0 notes / new command

```bash
# continuation from v1.2.0 best.pt: L=64 lookahead + vibrato 2.5x + low-resource language weighting
python research/singtech/frame/train_tech_boundary.py --out-dir .../opt_l64_vib_lang \
  --steps 6000 --total-steps 6000 --lr 1.5e-4 --hidden 160 --dilations 1,1,2,4,8,16,32 \
  --use-dsp-feats --use-dsp-v2 --note-dim 6 --stride 2 --lookahead 64 --lookahead-rank 32 \
  --lookahead-ds --crop-len 512 --aug strong --noise-prob 0.65 --reverb-prob 0.35 \
  --specaug-prob 0.15 --note-dropout 0.3 --phon-fallback-dropout 0.15 \
  --class-sampling-weights 1,1,2.5,1,1,1 \
  --lang-sampling-weights Russian:2.5,Korean:1.8,Japanese:1.4,Spanish:1.2,German:1.2,French:1.0,Italian:1.0,English:0.85,Chinese:0.75 \
  --kd-cache .../teacher_cache_noph/teacher_logits.f16 --kd-lambda 1.0 --kd-temp 1.0 \
  --ema-decay 0.999 --init-ckpt E:/project/GTSinger/models/v1.2.0/best.pt \
  --boundary-ckpt .../b1_tiny_h32_s4c_la24/best.pt --boundary-mix-prob 0.5 \
  --boundary-aux-weight 0.3 --boundary-lr-scale 0.5 --eval-boundary-mode pred \
  --seed 42 --ram-cache --ram-targets --val-every 1000
```

### v1.2.0 notes / new commands

```bash
# Plan A: lookahead scan / full run (from v1.1.0 best.pt)
python research/singtech/frame/train_v2.py --out-dir E:/project/GTSinger/models/v2_lookahead/la48_scan4k \
  --steps 4000 --total-steps 16000 --hidden 160 --dilations 1,1,2,4,8,16,32 \
  --use-dsp-feats --use-dsp-v2 --note-dim 6 --stride 2 --crop-len 512 --aug strong \
  --noise-prob 0.65 --reverb-prob 0.35 --specaug-prob 0.15 --note-dropout 0.3 \
  --phon-fallback-dropout 0.15 --ema-decay 0.999 --class-sampling-weights 1,1,1.5,1,1,1 \
  --kd-cache .../teacher_cache_noph/teacher_logits.f16 --kd-lambda 1.0 --kd-temp 1.0 \
  --init-ckpt .../v1.1.0/best.pt --lookahead 48 --lookahead-rank 32 --seed 42 --ram-cache
# full: --steps 12000 --total-steps 16000 --lr 3e-4 --out-dir .../la48_full12k

# Plan B: boundary targets + BoundaryNet + mixed-feature technique student
python research/singtech/frame/make_boundary_targets.py --cache-dir E:/project/GTSinger/data/frame_cache
python research/singtech/frame/train_boundary.py --out-dir .../b1_tiny_h32_s4c_la24 \
  --steps 8000 --total-steps 8000 --lr 8e-4 --hidden 32 --dilations 1,2,4 --stride 4 \
  --center-pad --lookahead 24 --lookahead-rank 16 --note-dim 6 --crop-len 512 --aug strong \
  --noise-prob 0.65 --reverb-prob 0.35 --specaug-prob 0.15 --note-dropout 0.2 \
  --phon-fallback-dropout 0.1 --ema-decay 0.999 --seed 42 --ram-cache --ram-targets
python research/singtech/frame/train_tech_boundary.py --out-dir .../b2_final_mix \
  --steps 12000 --total-steps 16000 --lr 3e-4 --hidden 160 --dilations 1,1,2,4,8,16,32 \
  --use-dsp-feats --use-dsp-v2 --note-dim 6 --stride 2 --lookahead 48 --lookahead-rank 32 \
  --lookahead-ds --crop-len 512 --aug strong --noise-prob 0.65 --reverb-prob 0.35 \
  --specaug-prob 0.15 --note-dropout 0.3 --phon-fallback-dropout 0.15 --ema-decay 0.999 \
  --class-sampling-weights 1,1,1.5,1,1,1 --kd-cache .../teacher_cache_noph/teacher_logits.f16 \
  --kd-lambda 1.0 --kd-temp 1.0 --init-ckpt .../la48_full12k/best.pt \
  --boundary-ckpt .../b1_c_h64_s4_la24/best.pt --boundary-mix-prob 0.5 \
  --boundary-aux-weight 0.3 --boundary-lr-scale 0.5 --eval-boundary-mode pred \
  --seed 42 --ram-cache --ram-targets
# eval/calibration/export (boundary models add --boundary-mode pred|true)
python research/singtech/frame/calibrate_group.py --ckpt .../best.pt --out .../calibration.json \
  --balance group --boundary-mode pred
python research/singtech/frame/eval_suite.py --ckpt .../best.pt --out-dir ... \
  --calibration-out .../calibration.json --reuse-calibration --split test --boundary-mode pred
python research/singtech/frame/eval_protocol.py --ckpt .../best.pt --calibration .../calibration.json \
  --split test --note-mode cache --boundary-mode pred --sweep --out .../protocol_v120_test_on.json
PYTHONPATH=D:/tmp/onnx39 python research/singtech/frame/export_onnx.py --ckpt .../best.pt \
  --calibration .../calibration.json --static-t 512 --out .../tech_recognition.onnx
PYTHONPATH=D:/tmp/ort-py312 python research/singtech/frame/check_onnx.py --onnx ... \
  --ref .../onnx_ref_inputs.npz --iters 300
```

### v1.1.0 notes / commands

```bash
# extended noise bank (reverb/transient/hum/wind/babble/crackle, 240 x 8 s)
python research/singtech/frame/prepare_noise_ext.py --out-dir E:/project/GTSinger/data/frame_cache

# offline teacher (non-causal, true phoneme boundaries): 12k + 16k warm restart
python research/singtech/frame/train_teacher.py --out-dir E:/project/GTSinger/models/teacher_v2 \
  --steps 12000 --batch-size 32 --lr 8e-4 --hidden 256 --crop-len 768 --ram-cache \
  --use-dsp-feats --noise-prob 0.55 --reverb-prob 0.25 --specaug-prob 0.1 \
  --phon-aux-weight 0.3 --ema-decay 0.999 --val-every 2000
python research/singtech/frame/eval_teacher.py --ckpt .../teacher_v2/best_step24000.pt \
  --out-dir .../teacher_v2 --split test --refit-calibration
python research/singtech/frame/make_teacher_cache.py --ckpt .../best_step24000.pt \
  --out-dir E:/project/GTSinger/data/teacher_cache_noph --ph-mode zeros --ram-cache
# student: warm-start KD -> stride2 T512 -> R2 vibrato features (see train_recipe.json)
python research/singtech/frame/train_v2.py --out-dir .../v1.1.0 --stride 2 --crop-len 512 \
  --use-dsp-feats --use-dsp-v2 --kd-cache .../teacher_cache_noph/teacher_logits.f16 \
  --kd-lambda 1.0 --kd-temp 1.0 --ema-decay 0.999 --ram-cache ...
python research/singtech/frame/calibrate_group.py --ckpt .../best.pt \
  --out .../calibration.json --balance group
python research/singtech/frame/eval_suite.py --ckpt .../best.pt --out-dir ... \
  --calibration-out .../calibration.json --reuse-calibration
PYTHONPATH=D:/tmp/onnx39 python research/singtech/frame/export_onnx.py --ckpt .../best.pt \
  --calibration .../calibration.json --static-t 512 --out .../tech_recognition.onnx
PYTHONPATH=D:/tmp/ort-py312 python research/singtech/frame/check_onnx.py --onnx ... \
  --ref .../onnx_ref_inputs.npz
```
