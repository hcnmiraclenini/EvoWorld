"""S34 inference kernels from the supplied SpecInit IIR module. Coefficients are restored."""

from __future__ import annotations
from typing import NamedTuple
from torch import Tensor
import math
import torch
from torch import nn

L, K = 96, 1920
N_REAL, N_COMPLEX = 8, 12
D_FILTER, S = 32, 34
RATE_FLOOR = 7.0 / K
DC_GAIN = -math.expm1(-math.log(2.0) / 384)
CLIP = 10.0


class IIRCoefficients(NamedTuple):
    real_gain: Tensor
    osc_real: Tensor
    osc_imag: Tensor
    osc_gain: Tensor


@torch.jit.script
def _advance(
    state: Tensor,
    x: Tensor,
    real_gain: Tensor,
    osc_real: Tensor,
    osc_imag: Tensor,
    osc_gain: Tensor,
    dc_gain: float,
) -> Tensor:
    # state [..., C, 34]: 8 level, 12 real, 12 imag, 1 DC base, 1 variance.
    x = x.unsqueeze(-1)
    level, zr, zi = state[..., :8], state[..., 8:20], state[..., 20:32]
    base, variance = state[..., 32:33], state[..., 33:34]
    u = x - base
    return torch.cat(
        (
            level + real_gain * (x - level),
            osc_real * zr - osc_imag * zi + osc_gain * u,
            osc_imag * zr + osc_real * zi,
            base + dc_gain * u,
            variance + dc_gain * (u.square() - variance),
        ),
        dim=-1,
    )


@torch.jit.script
def _replay(
    state: Tensor,
    observations: Tensor,
    real_gain: Tensor,
    osc_real: Tensor,
    osc_imag: Tensor,
    osc_gain: Tensor,
    dc_gain: float,
) -> Tensor:
    for x in observations:
        state = _advance(state, x, real_gain, osc_real, osc_imag, osc_gain, dc_gain)
    return state


def _normalize(numerator: Tensor, scale: Tensor) -> Tensor:
    scale = scale.unsqueeze(-1)
    positive = scale > 0
    aligned = numerator / torch.where(positive, scale, 1.0)
    return torch.where(positive, aligned.clamp(-CLIP, CLIP), 0.0)


class SpecInitIIRPlugin(nn.Module):
    """Channel-shared poles and residual MLP. Outputs [B, H, C] in the input's units."""

    def __init__(self):
        super().__init__()
        self.real_log_rate = nn.Parameter(torch.zeros(8))
        self.complex_log_rate = nn.Parameter(torch.zeros(12))
        self.frequency_logit = nn.Parameter(torch.zeros(12))
        self.head = nn.Sequential(
            nn.Linear(32, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Linear(64, 128),
        )

    def physical(self, dtype=None) -> tuple[Tensor, Tensor, Tensor]:
        """Rates lambda >= 7/K, hence all pole radii r <= exp(-7/K)."""
        dtype = dtype or self.real_log_rate.dtype
        real = self.real_log_rate.to(dtype).clamp(-12, 3).exp() + RATE_FLOOR
        osc = self.complex_log_rate.to(dtype).clamp(-12, 3).exp() + RATE_FLOOR
        return real, osc, math.pi * self.frequency_logit.to(dtype).sigmoid()

    @torch.no_grad()
    def coefficients(self) -> IIRCoefficients:
        """Cache once after training, then reuse for each online observation."""
        a, b, w = self.physical()
        radius = (-b).exp()
        return IIRCoefficients(
            (-a).expm1().neg(), radius * w.cos(), radius * w.sin(), (-b).expm1().neg()
        )

    @staticmethod
    def initial_state(first: Tensor) -> Tensor:
        """Consume the series' first observation [C] (or [B, C]) into [..., C, 34]."""
        first = first.unsqueeze(-1)
        zeros = first.new_zeros((*first.shape[:-1], 2 * N_COMPLEX))
        return torch.cat(
            (first.expand(*first.shape[:-1], N_REAL), zeros, first, torch.zeros_like(first)), dim=-1
        )

    @staticmethod
    @torch.no_grad()
    def iir_step(state: Tensor, old_value: Tensor, coefficients: IIRCoefficients) -> Tensor:
        """Consume exactly one arriving old value, using only the 34 scalars per channel."""
        return _advance(state, old_value, *coefficients, DC_GAIN)

    @torch.no_grad()
    def warmup(self, observations: Tensor, coefficients: IIRCoefficients | None = None) -> Tensor:
        """Consume a causal prefix [time, C]. For subsequent arrivals use iir_step."""
        if len(observations) == 0:
            raise ValueError("A stream needs at least one old observation to initialize.")
        coeffs = self.coefficients() if coefficients is None else coefficients
        return _replay(self.initial_state(observations[0]), observations[1:], *coeffs, DC_GAIN)

    @staticmethod
    def iir_features(raw_window: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Read [..., C, 34] against [..., 96, C]; return features and physical scale."""
        var, mean = torch.var_mean(raw_window, dim=-2, unbiased=False)
        scale = (var + state[..., 33]).clamp_min(0.0).sqrt()
        levels = state[..., :8] - mean.unsqueeze(-1)
        osc = torch.stack((state[..., 8:20], state[..., 20:32]), dim=-1).flatten(-2)
        return _normalize(torch.cat((levels, osc), -1), scale), scale
