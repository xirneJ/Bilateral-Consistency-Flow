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

from typing import Optional, Tuple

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

    is_diag = torch.rand(batch_size, device=device, generator=generator) < q_diag

    if diag_distribution == 'uniform':
        diag_t = torch.rand(batch_size, device=device, generator=generator)
    elif diag_distribution == 'logit_norm':
        diag_t = _logit_norm_draw(batch_size, device, generator, diag_location, diag_scale, diag_eps)
    else:
        raise ValueError(f'Unknown diagonal distribution {diag_distribution!r}')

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
