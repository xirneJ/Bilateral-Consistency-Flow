"""V3 shared base distribution and raw-step routing.

The V3 base distribution is defined independently of alpha:

    p0(t, r) = q_diag * p_diag(t, r) + (1 - q_diag) * p_off(t, r)

First round uses:

* p_diag: r = t, t ~ Uniform(0, 1)
* p_off:  U, V ~ Uniform(0, 1), t = max(U, V), r = min(U, V)

The Stage-5 alternative uses the official alpha-Flow logit-normal sampler
(location -0.4, scale 1.0): U, V ~ LogitNormal, t = max, r = min for the
non-boundary component (and optionally the same logit-normal distribution for
the boundary component).  The diagonal/non-diagonal mixture is sampled per
sample from the common stream.  Routing always uses the raw delta = t - r,
never alpha * (t - r).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch


def _logit_norm_draw(
    batch_size: int,
    device: torch.device | str,
    generator: Optional[torch.Generator],
    location: float = -0.4,
    scale: float = 1.0,
    eps: float = 0.0,
) -> torch.Tensor:
    """Match the official alpha-Flow logit-normal time sampler."""
    z = torch.randn(batch_size, device=device, generator=generator)
    return torch.sigmoid(z * float(scale) + float(location)) * (1.0 - float(eps))


def sample_shared_p0(
    batch_size: int,
    q_diag: float,
    device: torch.device | str,
    generator: Optional[torch.Generator] = None,
    dtype: torch.dtype = torch.float32,
    diag_distribution: str = 'uniform',
    offdiag_distribution: str = 'uniform_triangle',
    diag_location: float = -0.4,
    diag_scale: float = 1.0,
    diag_eps: float = 0.0,
    offdiag_location: float = -0.4,
    offdiag_scale: float = 1.0,
    offdiag_eps: float = 0.0,
    offdiag_group_weights: Optional[Sequence[float]] = None,
    offdiag_group_edges: Optional[Sequence[float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (t, r, is_diag) from the configured common p0.

    `q_diag` is the probability of an r=t boundary sample.  It must be fixed
    from the common base distribution, not made expert-specific.  Stage-1/2/4/
    5 use this same function with different distribution settings.

    Supported components:
      diag:     'uniform', 'logit_norm'
      offdiag:  'uniform_triangle', 'logit_norm_triangle'
    """
    if not 0.0 <= q_diag <= 1.0:
        raise ValueError(f'q_diag must be in [0, 1], got {q_diag}')
    if batch_size < 0:
        raise ValueError(f'batch_size must be non-negative, got {batch_size}')
    if offdiag_group_weights is not None and offdiag_distribution != 'uniform_triangle':
        raise ValueError('offdiag_group_weights currently supports uniform_triangle only')

    is_diag = torch.rand(batch_size, device=device, generator=generator) < q_diag

    if diag_distribution == 'uniform':
        diag_t = torch.rand(batch_size, device=device, generator=generator)
    elif diag_distribution == 'logit_norm':
        diag_t = _logit_norm_draw(batch_size, device, generator, diag_location, diag_scale, diag_eps)
    else:
        raise ValueError(f'Unknown diagonal distribution {diag_distribution!r}')

    if offdiag_distribution == 'uniform_triangle' and offdiag_group_weights is not None:
        # Reweight only the A-region delta groups while preserving both the
        # total off-diagonal mass below the first edge (the B region) and the
        # total off-diagonal mass above it (the A region).  Within each group
        # the original uniform-triangle conditional density is retained.
        edges = list(offdiag_group_edges) if offdiag_group_edges is not None else [0.2, 0.4, 0.6, 0.8, 1.0]
        weights = [float(w) for w in offdiag_group_weights]
        if len(edges) != len(weights) + 1:
            raise ValueError(f'offdiag_group_edges must have len(weights)+1 entries, got {len(edges)} and {len(weights)}')
        if len(weights) == 0 or any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError('offdiag_group_weights must be non-empty, non-negative, and have positive sum')
        if any(b <= a for a, b in zip(edges[:-1], edges[1:])) or edges[0] <= 0.0 or abs(edges[-1] - 1.0) > 1e-9:
            raise ValueError(f'offdiag_group_edges must start above 0, increase, and end at 1: {edges}')
        def _cdf(x: float) -> float:
            return 1.0 - (1.0 - x) ** 2
        b_mass = _cdf(edges[0])
        base_a = [_cdf(edges[i + 1]) - _cdf(edges[i]) for i in range(len(weights))]
        weighted = [w * m for w, m in zip(weights, base_a)]
        weighted_total = sum(weighted)
        a_total = 1.0 - b_mass
        probs = [b_mass] + [a_total * m / weighted_total for m in weighted]
        probs_t = torch.tensor(probs, device=device, dtype=torch.float32)
        cdf = torch.cumsum(probs_t, dim=0)
        u_group = torch.rand(batch_size, device=device, generator=generator)
        group = torch.searchsorted(cdf, u_group, right=False).clamp(max=len(probs) - 1)
        lo = torch.tensor([0.0] + edges[:-1], device=device, dtype=torch.float32)[group]
        hi = torch.tensor(edges, device=device, dtype=torch.float32)[group]
        u_delta = torch.rand(batch_size, device=device, generator=generator)
        f_lo = 1.0 - (1.0 - lo) ** 2
        f_hi = 1.0 - (1.0 - hi) ** 2
        f_val = f_lo + u_delta * (f_hi - f_lo)
        delta = 1.0 - torch.sqrt(torch.clamp(1.0 - f_val, min=0.0))
        offdiag_r = torch.rand(batch_size, device=device, generator=generator) * (1.0 - delta)
        offdiag_t = offdiag_r + delta
    else:
        if offdiag_distribution == 'uniform_triangle':
            u = torch.rand(batch_size, device=device, generator=generator)
            v = torch.rand(batch_size, device=device, generator=generator)
        elif offdiag_distribution == 'logit_norm_triangle':
            u = _logit_norm_draw(batch_size, device, generator, offdiag_location, offdiag_scale, offdiag_eps)
            v = _logit_norm_draw(batch_size, device, generator, offdiag_location, offdiag_scale, offdiag_eps)
        else:
            raise ValueError(f'Unknown off-diagonal distribution {offdiag_distribution!r}')

        offdiag_t = torch.maximum(u, v)
        offdiag_r = torch.minimum(u, v)
    t = torch.where(is_diag, diag_t, offdiag_t)
    r = torch.where(is_diag, diag_t, offdiag_r)
    return t.to(dtype), r.to(dtype), is_diag


def sample_uniform_shared_p0(
    batch_size: int,
    q_diag: float,
    device: torch.device | str,
    generator: Optional[torch.Generator] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward-compatible name for the first-round Uniform base p0."""
    return sample_shared_p0(batch_size, q_diag, device, generator=generator, dtype=dtype)


def route_by_raw_delta(t: torch.Tensor, r: torch.Tensor, tau_train: float) -> torch.Tensor:
    """Return the A mask using raw t-r, strictly greater than tau_train.

    All r=t (diagonal) samples have t-r=0 and therefore route to B for any
    valid tau_train >= 0.  This function must not receive an alpha-scaled dt.
    """
    if tau_train < 0.0:
        raise ValueError(f'tau_train must be non-negative, got {tau_train}')
    return (t - r) > tau_train
