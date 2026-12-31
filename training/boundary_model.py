"""Phoneme-boundary feature predictor and boundary-conditioned technique model (Plan B).

`BoundaryNet` predicts 6 frame-aligned boundary features from mel/f0/note_feat:
  [is_boundary, progress, remaining, in_phoneme, edge_distance, log_duration]
supervised by true phoneme runs from `cache.ph` (see `make_boundary_targets.py`).

`FrameTechBoundaryNet` wraps a `BoundaryNet` + a `FrameTechNet(boundary_dim=6)`
into a single ONNX-exportable module: predicted boundary features are computed
in-graph from mel/f0/note_feat and concatenated into the technique backbone's
input features, so the external ONNX contract is unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
    CausalDepthwiseConv, FrameTechNet, GatedTCNBlock, N_MELS, TECH_NAMES,
)

BOUNDARY_NAMES = [
    'is_boundary', 'progress', 'remaining', 'in_phoneme', 'edge_distance', 'log_duration',
]
BOUNDARY_DIM = len(BOUNDARY_NAMES)


class BoundaryNet(nn.Module):
    def __init__(self, hidden: int = 96, kernel_size: int = 5, dropout: float = 0.1,
                 dilations=(1, 2, 4), note_dim: int = 6, use_dsp_feats: bool = True,
                 stride: int = 2, lookahead: int = 0, lookahead_rank: int = 32,
                 lookahead_ds: bool = False, center_pad: bool = False):
        super().__init__()
        self.hidden = int(hidden)
        self.stride = int(stride)
        self.note_dim = int(note_dim)
        self.use_dsp_feats = bool(use_dsp_feats)
        self.lookahead = int(lookahead)
        self.lookahead_rank = int(lookahead_rank) if self.lookahead > 0 else 0
        self.lookahead_ds = bool(lookahead_ds)
        self.center_pad = bool(center_pad)
        self.config = {
            'arch': 'boundary',
            'hidden': hidden,
            'kernel_size': kernel_size,
            'dropout': dropout,
            'dilations': list(dilations),
            'note_dim': self.note_dim,
            'use_dsp_feats': self.use_dsp_feats,
            'stride': self.stride,
            'lookahead': self.lookahead,
            'lookahead_rank': self.lookahead_rank,
            'lookahead_ds': self.lookahead_ds,
            'center_pad': self.center_pad,
        }
        extra = 8 if self.use_dsp_feats else 0
        self.register_buffer('mel_mean', torch.zeros(N_MELS))
        self.register_buffer('mel_std', torch.ones(N_MELS))
        self.register_buffer('avg_w12', torch.full((1, 1, 12), 1.0 / 12.0), persistent=False)
        self.register_buffer('spec_axis', torch.linspace(-1.0, 1.0, N_MELS), persistent=False)
        self.in_proj = nn.Linear(N_MELS + 2 + extra + self.note_dim, hidden)
        if self.stride > 1:
            self.ds_pad = kernel_size - 1
            self.ds_dw = nn.Conv1d(hidden, hidden, kernel_size, stride=self.stride,
                                   groups=hidden)
            self.ds_proj = nn.Conv1d(hidden, hidden, 1)
        self.blocks = nn.ModuleList(
            [GatedTCNBlock(hidden, kernel_size, int(d), dropout) for d in dilations]
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, BOUNDARY_DIM)
        self.drop = nn.Dropout(dropout)
        if self.lookahead > 0:
            self.la_in = nn.Linear(hidden * 2, self.lookahead_rank)
            self.la_out = nn.Linear(self.lookahead_rank, hidden)
            nn.init.zeros_(self.la_out.weight)
            nn.init.zeros_(self.la_out.bias)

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

    @staticmethod
    def _future_avg(x, lookahead):
        t = x.shape[1]
        tail = x[:, -1:, :].expand(-1, lookahead, -1)
        xp = torch.cat([x, tail], dim=1)
        c = torch.cumsum(xp, dim=1)
        c = torch.cat([torch.zeros_like(x[:, :1, :]), c], dim=1)
        return (c[:, lookahead + 1:lookahead + 1 + t, :] - c[:, 1:1 + t, :]) / float(lookahead)

    def _forward_base_feats(self, base_feats, T):
        h = F.silu(self.in_proj(base_feats))
        h = self.drop(h)
        if self.stride > 1:
            ht = h.transpose(1, 2)
            if self.ds_pad > 0:
                if self.center_pad:
                    pad_c = self.ds_pad // 2
                    ht = F.pad(ht, (pad_c, pad_c))
                else:
                    ht = F.pad(ht, (self.ds_pad, 0))
            ht = self.ds_dw(ht)
            ht = F.silu(self.ds_proj(ht))
            h = ht.transpose(1, 2)
            h = self.drop(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.drop(self.out_norm(h))
        if self.lookahead > 0 and self.lookahead_ds:
            Ld = max(1, int(round(self.lookahead / max(self.stride, 1))))
            fut = self._future_avg(h, Ld)
            delta = self.la_out(F.silu(self.la_in(torch.cat([h, fut], dim=-1))))
            h = h + self.drop(delta)
        if self.stride > 1:
            h = h.repeat_interleave(self.stride, dim=1)[:, :T]
        if self.lookahead > 0 and not self.lookahead_ds:
            fut = self._future_avg(h, self.lookahead)
            delta = self.la_out(F.silu(self.la_in(torch.cat([h, fut], dim=-1))))
            h = h + self.drop(delta)
        return self.head(h)

    def forward(self, mel, f0_hz, note_feat=None):
        x = (mel - self.mel_mean) / self.mel_std
        voiced = (f0_hz > 1.0).to(mel.dtype)
        semis = torch.where(
            voiced > 0,
            torch.log2(f0_hz.clamp(min=40.0) / 440.0) * (12.0 / 24.0),
            torch.zeros_like(f0_hz),
        )
        parts = [x, semis.unsqueeze(-1), voiced.unsqueeze(-1)]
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
            parts.append(torch.stack(
                [d4, d8, d16, std12, vfrac, energy, slope, flux], dim=-1))
        if self.note_dim > 0:
            if note_feat is None:
                note_feat = torch.zeros(
                    (*mel.shape[:2], self.note_dim), dtype=mel.dtype, device=mel.device
                )
            parts.append(note_feat)
        return self._forward_base_feats(torch.cat(parts, dim=-1), mel.shape[1])


def boundary_logits_to_feats(z):
    """[B, T, 6] logits -> boundary features [B, T, 6] in target space."""
    p = torch.sigmoid(z[..., :5])
    ld = torch.tanh(z[..., 5:6])
    return torch.cat([p, ld], dim=-1)


class FrameTechBoundaryNet(nn.Module):
    """Boundary predictor + technique backbone in one module (single ONNX)."""

    def __init__(self, boundary_net: BoundaryNet, tech_net: FrameTechNet):
        super().__init__()
        self.boundary_net = boundary_net
        self.tech_net = tech_net
        self.note_dim = tech_net.note_dim
        self.lookahead = tech_net.lookahead
        self.boundary_dim = tech_net.boundary_dim
        self.config = {
            'arch': 'tech_boundary',
            'boundary': dict(boundary_net.config),
            'tech': dict(tech_net.config),
        }

    def set_norm(self, mean, std):
        self.boundary_net.set_norm(mean, std)
        self.tech_net.set_norm(mean, std)

    @staticmethod
    def from_config(cfg):
        cfg = dict(cfg)
        bcfg = dict(cfg['boundary'])
        tcfg = dict(cfg['tech'])
        bcfg.pop('arch', None)
        tcfg.pop('arch', None)
        bnet = BoundaryNet(**bcfg)
        tnet = FrameTechNet(**tcfg)
        return FrameTechBoundaryNet(bnet, tnet)

    def predict_boundary_logits(self, mel, f0_hz, note_feat=None):
        if self.note_dim > 0:
            return self.boundary_net(mel, f0_hz, note_feat)
        return self.boundary_net(mel, f0_hz)

    def forward(self, mel, f0_hz, note_feat=None, boundary_feat=None,
                return_boundary=False):
        bf_logits = None
        if boundary_feat is None:
            # Share base features (mel norm/f0/dsp/note) between the boundary branch
            # and the technique backbone: same math as separate forwards, no extra
            # parameters, compatible with existing combined checkpoints.
            shared = (self.boundary_net.use_dsp_feats == self.tech_net.use_dsp_feats
                      and self.boundary_net.note_dim == self.tech_net.note_dim
                      and self.tech_net.boundary_dim == BOUNDARY_DIM)
            if shared:
                T = mel.shape[1]
                parts, x, semis, voiced = self.tech_net._base_parts(mel, f0_hz, note_feat)
                base_feats = torch.cat(parts, dim=-1)
                bf_logits = self.boundary_net._forward_base_feats(base_feats, T)
                boundary_feat = boundary_logits_to_feats(bf_logits)
                tech_parts = list(parts)
                if self.tech_net.use_dsp_v2:
                    tech_parts.append(self.tech_net._dsp_v2_feats(x, semis, voiced))
                tech_parts.append(boundary_feat)
                z = self.tech_net._forward_feats(torch.cat(tech_parts, dim=-1), T)
                if return_boundary:
                    return z, bf_logits, boundary_feat
                return z
            bf_logits = self.predict_boundary_logits(mel, f0_hz, note_feat)
            boundary_feat = boundary_logits_to_feats(bf_logits)
        if self.note_dim > 0:
            z = self.tech_net(mel, f0_hz, note_feat, boundary_feat=boundary_feat)
        else:
            z = self.tech_net(mel, f0_hz, boundary_feat=boundary_feat)
        if return_boundary:
            if bf_logits is None:
                bf_logits = self.predict_boundary_logits(mel, f0_hz, note_feat)
            return z, bf_logits, boundary_feat
        return z
