"""Generate an extended synthetic noise bank (reverb/transient/hum/wind/babble/crackle).

Complement to prepare_noise.py; same 24 kHz log10-mel frontend, 8 s clips. Written to
`noise_mel_ext.f16` + `noise_index_ext.json` and concatenated with the original bank by
train_v2.py.

Run from Tech-Recognition/:
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/prepare_noise_ext.py \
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


def _spec_shape(x, sr, gain_fn):
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    return np.fft.irfft(spec * gain_fn(freqs), len(x)).astype(np.float32)


def _norm(x):
    x = x - float(x.mean())
    rms = float(np.sqrt(np.mean(x * x))) + 1e-9
    return (x / rms * 0.05).astype(np.float32)


def synth_ext_clip(rng, n):
    kind = int(rng.integers(0, 6))
    t = np.arange(n, dtype=np.float32) / SR
    x = rng.standard_normal(n).astype(np.float32)
    if kind == 0:  # reverb-like ambient: noise convolved with decaying multi-tap IR
        k = int(rng.uniform(0.08, 0.6) * SR)
        ir = rng.standard_normal(k).astype(np.float32) * np.exp(
            -np.arange(k, dtype=np.float32) / (k * rng.uniform(0.15, 0.4)))
        ir[: int(0.01 * SR)] += rng.uniform(0.5, 2.0)
        spec = np.fft.rfft(rng.standard_normal(n + k - 1).astype(np.float32))
        ir_spec = np.fft.rfft(ir, n + k - 1)
        y = np.fft.irfft(spec * ir_spec, n + k - 1)[:n].astype(np.float32)
        x = y
    elif kind == 1:  # transient / impulsive noise (clicks, pops, knocks)
        y = np.zeros(n, dtype=np.float32)
        n_ev = int(rng.integers(4, 40))
        for _ in range(n_ev):
            pos = int(rng.integers(0, n - 1))
            decay = rng.uniform(0.005, 0.08) * SR
            L = int(min(n - pos, decay * 4))
            if L < 4:
                continue
            env = np.exp(-np.arange(L, dtype=np.float32) / decay)
            burst = rng.standard_normal(L).astype(np.float32) * env
            y[pos:pos + L] += burst * rng.uniform(0.3, 2.0)
        x = y + 0.05 * rng.standard_normal(n).astype(np.float32)
    elif kind == 2:  # harmonic hum / electrical interference
        y = np.zeros(n, dtype=np.float32)
        f0 = float(rng.choice([50.0, 60.0, 100.0, 120.0])) * float(rng.uniform(0.95, 1.05))
        for h in range(1, int(rng.integers(3, 9))):
            amp = float(rng.uniform(0.2, 1.0)) / h
            y += amp * np.sin(2 * np.pi * f0 * h * t + float(rng.uniform(0, 6.28)))
        y *= 1.0 + 0.4 * np.sin(2 * np.pi * float(rng.uniform(0.2, 3.0)) * t)
        x = y + 0.15 * rng.standard_normal(n).astype(np.float32)
    elif kind == 3:  # wind / breath-like moving band noise
        lo = float(rng.uniform(100.0, 600.0))
        hi = float(rng.uniform(max(lo * 2, 800.0), 5000.0))
        x = _spec_shape(x, SR, lambda f: ((f >= lo) & (f <= hi)).astype(np.float32))
        env = 0.4 + 0.6 * np.clip(
            np.sin(2 * np.pi * float(rng.uniform(0.1, 0.8)) * t
                   + float(rng.uniform(0, 6.28))), -1.0, 1.0)
        x = x * env.astype(np.float32)
    elif kind == 4:  # babble-like: syllabic band-limited noise voices
        y = np.zeros(n, dtype=np.float32)
        for _ in range(int(rng.integers(2, 5))):
            v = rng.standard_normal(n).astype(np.float32)
            c = float(rng.uniform(300.0, 1800.0))
            bw = float(rng.uniform(150.0, 600.0))
            v = _spec_shape(v, SR, lambda f, c=c, bw=bw: np.exp(-0.5 * ((f - c) / bw) ** 2))
            rate = float(rng.uniform(2.0, 6.0))
            ph = float(rng.uniform(0, 6.28))
            env = np.clip(np.sin(2 * np.pi * rate * t + ph), 0.0, 1.0) ** 1.5
            y += v * env.astype(np.float32) * float(rng.uniform(0.5, 1.5))
        x = y
    else:  # colored noise + crackle
        x = _spec_shape(x, SR, lambda f: 1.0 / np.maximum(f, 20.0) ** float(rng.uniform(0.2, 1.2)))
        n_cr = int(rng.integers(20, 120))
        idx = rng.integers(0, n, size=n_cr)
        x[idx] += rng.normal(0.0, 0.4, size=n_cr).astype(np.float32)
    return _norm(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--clips', type=int, default=240)
    ap.add_argument('--seconds', type=float, default=8.0)
    ap.add_argument('--seed', type=int, default=2027)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    import librosa
    mel_basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    rng = np.random.default_rng(args.seed)
    n_samples = int(args.seconds * SR)
    clips = []
    for _ in range(args.clips):
        x = synth_ext_clip(rng, n_samples)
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
    np.memmap(os.path.join(args.out_dir, 'noise_mel_ext.f16'), dtype=np.float16,
              mode='w+', shape=out.shape)[:] = out
    with open(os.path.join(args.out_dir, 'noise_index_ext.json'), 'w', encoding='utf-8') as f:
        json.dump({'offsets': offsets, 'lengths': lengths, 'total_frames': total,
                   'seconds': args.seconds, 'clips': args.clips,
                   'kind': 'extended_reverb_transient_hum_wind_babble_crackle'}, f)
    print(f'wrote {args.clips} ext clips, {total} frames to {args.out_dir}')


if __name__ == '__main__':
    main()
