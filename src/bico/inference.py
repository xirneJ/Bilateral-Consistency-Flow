"""Small inference integration layer for BiCo-Flow V3."""
from __future__ import annotations

from typing import Any, Sequence

import torch

from src.bico.router import BiCoRouter
from src.inference import sample
from src.structs import TensorLike, TensorGroup


def sample_bico(
    net_a: torch.nn.Module,
    net_b: torch.nn.Module,
    tau_route: float,
    sampling_cfg,
    seeds: list,
    cond: Sequence[TensorGroup | None],
    force_expert_sequence: Sequence[str] | str | None = None,
    **sample_kwargs,
) -> tuple[TensorLike, dict[str, int]]:
    """Sample with two full networks and return trajectories plus NFE counts.

    The time grid must be a tensor grid.  Routing uses the raw interval set by
    run_reverse_diffusion before each step, so this works for ODE,
    consistency-sampling, CFG and multi-step custom grids.
    """
    if not hasattr(sampling_cfg, 'enable_trajectory_sampling') and not hasattr(sampling_cfg, 'get'):
        raise TypeError('sampling_cfg must be an OmegaConf/EasyDict-like sampling config.')
    router = BiCoRouter(net_a=net_a, net_b=net_b, tau_route=float(tau_route))
    if force_expert_sequence is not None:
        router.set_force_expert_sequence(force_expert_sequence)
    router.reset_nfe()
    trajectories = sample(router, sampling_cfg, seeds, cond, **sample_kwargs)
    return trajectories, router.nfe_counts()
