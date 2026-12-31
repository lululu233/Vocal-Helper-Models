"""Frame-level causal technique model (streaming, ONNX-friendly).

Input:  mel [B, T, 80] log10 mel (plugin preprocessing) + f0_hz [B, T] (0 = unvoiced)
Output: logits [B, T, 6] for [breathe, pharyngeal, vibrato, glissando, mix, falsetto]

Receptive field with default dilations (1, 1, 2, 4, 8, 16) and kernel 5 is 129 frames,
well inside the plugin's 188-frame (~1 s) sliding window.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

TECH_NAMES = ['breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto']
N_MELS = 80
DEFAULT_DILATIONS = (1, 1, 2, 4, 8, 16)


class CausalDepthwiseConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, groups=channels)

    def forward(self, x):
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class GatedTCNBlock(nn.Module):
    def __init__(self, hidden: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.dw = CausalDepthwiseConv(hidden, kernel_size, dilation)
        self.pw = nn.Conv1d(hidden, hidden * 2, kernel_size=1)
        self.proj = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B, T, C]
        h = self.norm(x).transpose(1, 2)
        h = self.dw(h)
        h = self.pw(h)
        h = F.glu(h, dim=1)
        h = self.proj(h).transpose(1, 2)
        return x + self.drop(h)


class FrameTechNet(nn.Module):
    def __init__(self, hidden: int = 128, kernel_size: int = 5, dropout: float = 0.1,
                 dilations=DEFAULT_DILATIONS, note_dim: int = 0, use_dsp_feats: bool = False,
                 use_dsp_v2: bool = False, stride: int = 1, lookahead: int = 0,
                 lookahead_rank: int = 32, boundary_dim: int = 0, lookahead_ds: bool = False):
        super().__init__()
        self.use_dsp_feats = bool(use_dsp_feats)
        self.use_dsp_v2 = bool(use_dsp_v2)
        self.stride = int(stride)
        self.lookahead = int(lookahead)
        self.lookahead_rank = int(lookahead_rank) if self.lookahead > 0 else 0
        self.boundary_dim = int(boundary_dim)
        self.lookahead_ds = bool(lookahead_ds)
        self.config = {
            'hidden': hidden,
            'kernel_size': kernel_size,
            'dropout': dropout,
            'dilations': list(dilations),
            'note_dim': int(note_dim),
            'use_dsp_feats': self.use_dsp_feats,
            'use_dsp_v2': self.use_dsp_v2,
            'stride': self.stride,
            'lookahead': self.lookahead,
            'lookahead_rank': self.lookahead_rank,
            'boundary_dim': self.boundary_dim,
            'lookahead_ds': self.lookahead_ds,
        }
        self.note_dim = int(note_dim)
        extra = (8 if self.use_dsp_feats else 0) + (11 if self.use_dsp_v2 else 0)
        self.register_buffer('mel_mean', torch.zeros(N_MELS))
        self.register_buffer('mel_std', torch.ones(N_MELS))
        self.register_buffer('avg_w12', torch.full((1, 1, 12), 1.0 / 12.0), persistent=False)
        self.register_buffer('avg_w32', torch.full((1, 1, 32), 1.0 / 32.0), persistent=False)
        self.register_buffer('spec_axis', torch.linspace(-1.0, 1.0, N_MELS), persistent=False)
        self.in_proj = nn.Linear(N_MELS + 2 + extra + self.note_dim + self.boundary_dim, hidden)
        if self.stride > 1:
            self.ds_pad = kernel_size - 1
            self.ds_dw = nn.Conv1d(hidden, hidden, kernel_size, stride=self.stride,
                                   groups=hidden)
            self.ds_proj = nn.Conv1d(hidden, hidden, 1)
        self.blocks = nn.ModuleList(
            [GatedTCNBlock(hidden, kernel_size, int(d), dropout) for d in dilations]
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, len(TECH_NAMES))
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
        """Mean of hidden states at p+1..p+L with edge clamping (x: [B, T, C]).

        Computed with a prefix sum (CumSum op) instead of AveragePool(k=L): math
        identical up to float rounding (~1e-6) but ~0.5 ms cheaper in ORT.
        """
        t = x.shape[1]
        tail = x[:, -1:, :].expand(-1, lookahead, -1)
        xp = torch.cat([x, tail], dim=1)
        c = torch.cumsum(xp, dim=1)
        c = torch.cat([torch.zeros_like(x[:, :1, :]), c], dim=1)
        return (c[:, lookahead + 1:lookahead + 1 + t, :] - c[:, 1:1 + t, :]) / float(lookahead)

    def _base_parts(self, mel, f0_hz, note_feat=None):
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
            extra = torch.stack([d4, d8, d16, std12, vfrac, energy, slope, flux], dim=-1)
            parts.append(extra)
        if self.note_dim > 0:
            if note_feat is None:
                note_feat = torch.zeros(
                    (*mel.shape[:2], self.note_dim), dtype=mel.dtype, device=mel.device
                )
            parts.append(note_feat)
        return parts, x, semis, voiced

    def _dsp_v2_feats(self, x, semis, voiced):
        s0 = semis * voiced
        d2 = s0 - self._shift(s0, 2)
        d32 = (s0 - self._shift(s0, 32)) * 0.5
        d64 = (s0 - self._shift(s0, 64)) * 0.5
        m1_32 = self._causal_avg(s0, self.avg_w32)
        m2_32 = self._causal_avg(s0 * s0, self.avg_w32)
        std32 = torch.sqrt((m2_32 - m1_32 * m1_32).clamp(min=0.0) + 1e-8)
        det = s0 - m1_32
        m2det = self._causal_avg(det * det, self.avg_w32)
        var32 = m2det + 1e-6
        det_std = torch.sqrt(m2det.clamp(min=0.0) + 1e-8)
        det_abs = self._causal_avg(det.abs(), self.avg_w32)
        corr28 = self._causal_avg(det * self._shift(det, 28), self.avg_w32) / var32
        corr34 = self._causal_avg(det * self._shift(det, 34), self.avg_w32) / var32
        corr40 = self._causal_avg(det * self._shift(det, 40), self.avg_w32) / var32
        low = x[:, :, :20].mean(dim=-1)
        mid = x[:, :, 20:50].mean(dim=-1)
        high = x[:, :, 50:].mean(dim=-1)
        bright = high - low
        midrel = mid - 0.5 * (low + high)
        return torch.stack(
            [d2, d32, d64, std32, det_std, det_abs,
             corr28, corr34, corr40, bright, midrel], dim=-1)

    def _forward_feats(self, feats, T):
        h = F.silu(self.in_proj(feats))
        h = self.drop(h)
        if self.stride > 1:
            ht = h.transpose(1, 2)
            if self.ds_pad > 0:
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

    def forward(self, mel, f0_hz, note_feat=None, boundary_feat=None):
        T = mel.shape[1]
        parts, x, semis, voiced = self._base_parts(mel, f0_hz, note_feat)
        if self.use_dsp_v2:
            parts.append(self._dsp_v2_feats(x, semis, voiced))
        if self.boundary_dim > 0:
            if boundary_feat is None:
                boundary_feat = torch.zeros(
                    (*mel.shape[:2], self.boundary_dim), dtype=mel.dtype, device=mel.device
                )
            parts.append(boundary_feat)
        return self._forward_feats(torch.cat(parts, dim=-1), T)


class FrameTechExport(nn.Module):
    """ONNX export wrapper: raw inputs -> calibrated sigmoid probs [1, T, 6].

    With lookahead L > 0 the wrapped net outputs aligned logits z[p] (frame p uses
    future context p..p+L); the wrapper shifts them right by L so out[q] = z[q-L]
    for q >= L (the plugin reads the last frame and gets the L-frame-delayed
    prediction), with out[0:L] filled by a placeholder copy of z[0].
    """

    def __init__(self, net: FrameTechNet, scale=None, bias=None):
        super().__init__()
        self.net = net
        if scale is None:
            scale = torch.ones(len(TECH_NAMES))
        if bias is None:
            bias = torch.zeros(len(TECH_NAMES))
        self.register_buffer('cal_scale', torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer('cal_bias', torch.as_tensor(bias, dtype=torch.float32))

    def forward(self, mel, f0_hz, note_feat=None):
        if self.net.note_dim > 0:
            z = self.net(mel, f0_hz, note_feat)
        else:
            z = self.net(mel, f0_hz)
        L = int(getattr(self.net, 'lookahead', 0))
        if L > 0:
            t = z.shape[1]
            if t > L:
                z = torch.cat([z[:, :1, :].expand(-1, L, -1), z[:, :t - L, :]], dim=1)
            else:
                z = z[:, :1, :].expand(-1, t, -1)
        return torch.sigmoid(z * self.cal_scale + self.cal_bias)
