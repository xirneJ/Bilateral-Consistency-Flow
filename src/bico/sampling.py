"""V3 shared base distribution and raw-step routing.

The first-round V3 base distribution is defined independently of alpha:

    p0(t, r) = q_diag * p_diag(t, r) + (1 - q_diag) * p_off(t, r)

* p_diag: r = t, t ~ Uniform(0, 1)
* p_off:  U, V ~ Uniform(0, 1), t = max(U, V), r = min(U, V)

The diagonal/non-diagonal mixture is sampled per sample from the common stream.
Routing always uses the raw delta = t - r, never alpha * (t - r).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch


def sample_uniform_shared_p0(
    batch_size: int,
    q_diag: float,
    device: torch.device | str,
    generator: Optional[torch.Generator] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (t, r, is_diag) from the V3 first-round shared p0.

    `q_diag` is the probability of an r=t boundary sample.  It must be fixed
    from the common base distribution, not made expert-specific.
    """
    if not 0.0 <= q_diag <= 1.0:
        raise ValueError(f'q_diag must be in [0, 1], got {q_diag}')
    if batch_size < 0:
        raise ValueError(f'batch_size must be non-negative, got {batch_size}')

    is_diag = torch.rand(batch_size, device=device, generator=generator) < q_diag
    diag_t = torch.rand(batch_size, device=device, generator=generator)

    u = torch.rand(batch_size, device=device, generator=generator)
    v = torch.rand(batch_size, device=device, generator=generator)
    offdiag_t = torch.maximum(u, v)
    offdiag_r = torch.minimum(u, v)

    t = torch.where(is_diag, diag_t, offdiag_t)
    r = torch.where(is_diag, diag_t, offdiag_r)
    return t.to(dtype), r.to(dtype), is_diag


def route_by_raw_delta(t: torch.Tensor, r: torch.Tensor, tau_train: float) -> torch.Tensor:
    """Return the A mask using raw t-r, strictly greater than tau_train.

    All r=t (diagonal) samples have t-r=0 and therefore route to B for any
    valid tau_train >= 0.  This function must not receive an alpha-scaled dt.
    """
    if tau_train < 0.0:
        raise ValueError(f'tau_train must be non-negative, got {tau_train}')
    return (t - r) > tau_train
