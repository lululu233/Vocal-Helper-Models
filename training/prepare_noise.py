"""Generate a deterministic synthetic ambient-noise mel bank for training augmentation.

Real MUSAN downloads were impractical on this machine (mirror throttled), so this
builds a bank of colored / band-limited / amplitude-modulated noise clips with the
same 24 kHz log10-mel frontend as the cache. Training mixes these in the amplitude
domain at random SNRs (see train.py).

Outputs to --out-dir:
  noise_mel.f16     [frames, 80] float16
  noise_index.json  clip offsets/lengths (frames) for contiguous sampling

Run from Tech-Recognition/:
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/prepare_noise.py \
    --out-dir E:/project/GTSinger/data/frame_cache
"""
import argparse
import json
import os

import numpy as np

SR = 24000
HOP = 128
N_FFT = 512
WIN = 512
N_MELS = 80
FMIN = 30.0
FMAX = 12000.0


def synth_noise_clip(rng, n_samples):
    kind = int(rng.integers(0, 4))
    x = rng.standard_normal(n_samples).astype(np.float32)
    if kind == 0:  # pink-ish
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(n_samples, 1.0 / SR)
        shape = 1.0 / np.maximum(freqs, 20.0) ** float(rng.uniform(0.3, 0.9))
        x = np.fft.irfft(spec * shape, n_samples).astype(np.float32)
    elif kind == 1:  # brown-ish
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(n_samples, 1.0 / SR)
        shape = 1.0 / np.maximum(freqs, 20.0) ** float(rng.uniform(0.9, 1.6))
        x = np.fft.irfft(spec * shape, n_samples).astype(np.float32)
    elif kind == 2:  # band-limited
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(n_samples, 1.0 / SR)
        lo = float(rng.uniform(60.0, 1500.0))
        hi = float(rng.uniform(max(lo * 1.5, 800.0), 9000.0))
        mask = ((freqs >= lo) & (freqs <= hi)).astype(np.float32)
        # soft edges
        x = np.fft.irfft(spec * mask, n_samples).astype(np.float32)
    else:  # white + optional mains hum
        pass
    # gentle amplitude modulation (room/AC/rumble feel)
    if rng.random() < 0.7:
        t = np.arange(n_samples, dtype=np.float32) / SR
        f = float(rng.uniform(0.1, 2.5))
        depth = float(rng.uniform(0.0, 0.6))
        phase = float(rng.uniform(0.0, 2 * np.pi))
        x = x * (1.0 + depth * np.sin(2 * np.pi * f * t + phase))
    if kind == 3 and rng.random() < 0.5:
        t = np.arange(n_samples, dtype=np.float32) / SR
        hum = 0.2 * np.sin(2 * np.pi * rng.choice([50.0, 60.0, 100.0, 120.0]) * t)
        x = x + hum.astype(np.float32)
    x = x - float(x.mean())
    rms = float(np.sqrt(np.mean(x * x))) + 1e-9
    return (x / rms * 0.05).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--clips', type=int, default=240)
    ap.add_argument('--seconds', type=float, default=8.0)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    import librosa
    mel_basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    rng = np.random.default_rng(args.seed)
    n_samples = int(args.seconds * SR)
    clips = []
    for _ in range(args.clips):
        x = synth_noise_clip(rng, n_samples)
        S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP, win_length=WIN,
                                window='hann', pad_mode='constant'))
        mel = np.log10(np.maximum(1e-6, mel_basis @ S)).T.astype(np.float16)
        clips.append(mel)
    lengths = [int(m.shape[0]) for m in clips]
    offsets = np.cumsum([0] + lengths[:-1]).tolist()
    total = int(sum(lengths))
    out = np.empty((total, N_MELS), dtype=np.float16)
    for off, m in zip(offsets, clips):
        out[off:off + m.shape[0]] = m
    np.memmap(os.path.join(args.out_dir, 'noise_mel.f16'), dtype=np.float16,
              mode='w+', shape=out.shape)[:] = out
    with open(os.path.join(args.out_dir, 'noise_index.json'), 'w', encoding='utf-8') as f:
        json.dump({'offsets': offsets, 'lengths': lengths, 'total_frames': total,
                   'seconds': args.seconds, 'clips': args.clips, 'kind': 'synthetic_colored_noise'}, f)
    print(f'wrote {args.clips} clips, {total} frames ({total * HOP / SR / 60:.1f} min) '
          f'to {args.out_dir}')


if __name__ == '__main__':
    main()
