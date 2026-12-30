"""Shared cache / metadata / label-alignment helpers for the frame model."""
import json
import os

import numpy as np

MEL_PAD = -6.0
CROP_LEN = 188
SR = 24000
HOP = 128
TECH_KEYS = [
    'breathy_tech',
    'pharyngeal_tech',
    'vibrato_tech',
    'glissando_tech',
    'mix_tech',
    'falsetto_tech',
]
TECH_NAMES = ['breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto']


class Cache:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, 'index.json'), encoding='utf-8') as f:
            idx = json.load(f)
        self.index = idx
        self.items = idx['items']
        self.total = idx['total_frames']
        with open(os.path.join(cache_dir, 'norm.json'), encoding='utf-8') as f:
            self.norm = json.load(f)
        self.mel = np.asarray(np.memmap(os.path.join(cache_dir, 'mel.f16'), dtype=np.float16,
                                        mode='r', shape=(self.total, 80)))
        self.f0 = np.asarray(np.memmap(os.path.join(cache_dir, 'f0.f32'), dtype=np.float32,
                                       mode='r', shape=(self.total,)))
        self.labels = np.asarray(np.memmap(os.path.join(cache_dir, 'labels.u8'), dtype=np.uint8,
                                           mode='r', shape=(self.total, 6)))
        self.valid = np.asarray(np.memmap(os.path.join(cache_dir, 'valid.u8'), dtype=np.uint8,
                                          mode='r', shape=(self.total,)))
        self.note = None
        note_path = os.path.join(cache_dir, 'note.f16')
        if os.path.exists(note_path):
            self.note = np.asarray(np.memmap(note_path, dtype=np.float16, mode='r',
                                             shape=(self.total, 3)))
        self.ph = None
        ph_path = os.path.join(cache_dir, 'ph.u16')
        if os.path.exists(ph_path):
            self.ph = np.asarray(np.memmap(ph_path, dtype=np.uint16, mode='r',
                                           shape=(self.total,)))
        self.phon = None
        phon_path = os.path.join(cache_dir, 'phon.f16')
        if os.path.exists(phon_path):
            self.phon = np.asarray(np.memmap(phon_path, dtype=np.float16, mode='r',
                                             shape=(self.total, 3)))
        self.noise = None
        self.noise_clips = []
        noise_path = os.path.join(cache_dir, 'noise_mel.f16')
        noise_idx = os.path.join(cache_dir, 'noise_index.json')
        if os.path.exists(noise_path) and os.path.exists(noise_idx):
            with open(noise_idx, encoding='utf-8') as f:
                ni = json.load(f)
            self.noise = np.asarray(np.memmap(noise_path, dtype=np.float16, mode='r',
                                              shape=(ni['total_frames'], 80)))
            self.noise_clips = list(zip(ni['offsets'], ni['lengths']))


def split_indices(cache):
    train_idx = [i for i, e in enumerate(cache.items) if e['split'] == 'train']
    val_idx = [i for i, e in enumerate(cache.items) if e['split'] == 'val']
    test_idx = [i for i, e in enumerate(cache.items) if e['split'] == 'test']
    return train_idx, val_idx, test_idx


def resolve_metadata_path(cache, explicit=''):
    if explicit:
        return explicit
    idx = getattr(cache, 'index', {}) or {}
    meta = idx.get('metadata_path')
    if meta and os.path.exists(meta):
        return meta
    default = os.path.join('data', 'processed', 'gtsinger', 'Chinese', 'metadata.json')
    if os.path.exists(default):
        return default
    return ''


def load_metadata(metadata_path):
    """Return dict item_name -> compact metadata (durations + per-phoneme labels)."""
    with open(metadata_path, encoding='utf-8') as f:
        raw = json.load(f)
    out = {}
    for it in raw:
        labels = np.stack(
            [np.asarray(it[k], dtype=np.uint8) for k in TECH_KEYS], axis=1
        ) if len(it['ph_durs']) else np.zeros((0, 6), dtype=np.uint8)
        out[it['item_name']] = {
            'ph_durs': np.asarray(it['ph_durs'], dtype=np.float64),
            'labels': labels,
            'language': it.get('language', ''),
            'singer': it.get('singer', ''),
        }
    return out


def align_phonemes(ph_durs, n_frames, sr=SR, hop=HOP):
    """Frame -> 1-based phoneme index (0 = outside any phoneme).

    Mirrors `TechExtractionBinarizer.process_align` in the data pipeline.
    """
    mel2ph = np.zeros(int(n_frames), dtype=np.int32)
    start = 0.0
    for p, d in enumerate(ph_durs):
        sf = int(start * sr / hop + 0.5)
        ef = int((start + float(d)) * sr / hop + 0.5)
        if sf >= n_frames:
            break
        if ef > sf:
            mel2ph[sf:min(ef, int(n_frames))] = p + 1
        start += float(d)
    return mel2ph


def phoneme_ranges(ph_durs, n_frames, sr=SR, hop=HOP):
    """Return list of (phoneme_idx, start_frame, end_frame) clipped to n_frames."""
    out = []
    start = 0.0
    for p, d in enumerate(ph_durs):
        sf = int(start * sr / hop + 0.5)
        ef = int((start + float(d)) * sr / hop + 0.5)
        if sf >= n_frames:
            break
        s = max(0, sf)
        e = min(int(n_frames), ef)
        if e > s:
            out.append((p, s, e))
        start += float(d)
    return out
