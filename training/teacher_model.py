"""Offline non-causal teacher model (Phase 2).

Bidirectional gated dilated TCN over mel + f0 + true phoneme-boundary features
(progress / remaining / in_phoneme / edge-distance) + optional score-note features.
Trained on full GTSinger metadata labels; used to generate soft frame logits for
distilling the real-time causal student. Not exported to ONNX / not deployed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

TECH_NAMES = ['breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto']
N_MELS = 80
DEFAULT_TEACHER_DILATIONS = (1, 1, 2, 4, 8, 16, 32, 64, 128)


class NonCausalGatedBlock(nn.Module):
    def __init__(self, hidden: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        total_pad = (kernel_size - 1) * dilation
        self.pad_left = total_pad // 2
        self.pad_right = total_pad - self.pad_left
        self.dw = nn.Conv1d(hidden, hidden, kernel_size, dilation=dilation, groups=hidden)
        self.pw = nn.Conv1d(hidden, hidden * 2, kernel_size=1)
        self.proj = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B, T, C]
        h = self.norm(x).transpose(1, 2)
        if self.pad_left or self.pad_right:
            h = F.pad(h, (self.pad_left, self.pad_right))
        h = self.dw(h)
        h = self.pw(h)
        h = F.glu(h, dim=1)
        h = self.proj(h).transpose(1, 2)
        return x + self.drop(h)


class OfflineTechNet(nn.Module):
    def __init__(self, hidden: int = 256, kernel_size: int = 5, dropout: float = 0.1,
                 dilations=DEFAULT_TEACHER_DILATIONS, note_dim: int = 3, ph_dim: int = 5,
                 use_dsp_feats: bool = False):
        super().__init__()
        self.use_dsp_feats = bool(use_dsp_feats)
        self.note_dim = int(note_dim)
        self.ph_dim = int(ph_dim)
        self.config = {
            'arch': 'offline_tcn',
            'hidden': hidden,
            'kernel_size': kernel_size,
            'dropout': dropout,
            'dilations': list(dilations),
            'note_dim': int(note_dim),
            'ph_dim': int(ph_dim),
            'use_dsp_feats': self.use_dsp_feats,
        }
        extra = 8 if self.use_dsp_feats else 0
        self.register_buffer('mel_mean', torch.zeros(N_MELS))
        self.register_buffer('mel_std', torch.ones(N_MELS))
        self.register_buffer('avg_w12', torch.full((1, 1, 12), 1.0 / 12.0), persistent=False)
        self.register_buffer('spec_axis', torch.linspace(-1.0, 1.0, N_MELS), persistent=False)
        in_dim = N_MELS + 2 + extra + self.ph_dim + self.note_dim
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList(
            [NonCausalGatedBlock(hidden, kernel_size, int(d), dropout) for d in dilations]
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, len(TECH_NAMES))
        self.drop = nn.Dropout(dropout)

    def set_norm(self, mean, std):
        self.mel_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.mel_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    @staticmethod
    def _shift(x, k):
        t = x.shape[1]
        return F.pad(x.unsqueeze(1), (k, 0))[:, 0, :t]

    @staticmethod
    def _causal_avg(x, weight):
        t = x.shape[1]
        k = weight.shape[-1]
        return F.conv1d(F.pad(x.unsqueeze(1), (k - 1, 0)), weight)[:, 0, :t]

    def forward(self, mel, f0_hz, ph_feat, note_feat=None):
        x = (mel - self.mel_mean) / self.mel_std
        voiced = (f0_hz > 1.0).to(mel.dtype)
        semis = torch.where(
            voiced > 0,
            torch.log2(f0_hz.clamp(min=40.0) / 440.0) * (12.0 / 24.0),
            torch.zeros_like(f0_hz),
        )
        parts = [x, semis.unsqueeze(-1), voiced.unsqueeze(-1), ph_feat.to(mel.dtype)]
        if self.use_dsp_feats:
            s = semis * voiced
            d4 = s - self._shift(s, 4)
            d8 = s - self._shift(s, 8)
            d16 = s - self._shift(s, 16)
            m1 = self._causal_avg(s, self.avg_w12)
            m2 = self._causal_avg(s * s, self.avg_w12)
            std12 = torch.sqrt((m2 - m1 * m1).clamp(min=0.0) + 1e-8)
            vfrac = self._causal_avg(voiced, self.avg_w12)
            energy = x.mean(dim=-1)
            slope = (x * self.spec_axis).mean(dim=-1)
            flux = (x - F.pad(x[:, :-1, :], (0, 0, 1, 0))).abs().mean(dim=-1)
            parts.append(torch.stack([d4, d8, d16, std12, vfrac, energy, slope, flux], dim=-1))
        if self.note_dim > 0:
            if note_feat is None:
                note_feat = torch.zeros((*mel.shape[:2], self.note_dim),
                                        dtype=mel.dtype, device=mel.device)
            parts.append(note_feat.to(mel.dtype))
        feats = torch.cat(parts, dim=-1)
        h = F.silu(self.in_proj(feats))
        h = self.drop(h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.drop(self.out_norm(h)))
