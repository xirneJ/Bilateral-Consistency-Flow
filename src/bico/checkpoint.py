"""Load BiCo-Flow V3 combined snapshots as inference networks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.structs import DTYPE_STRING_TO_DTYPE, EasyDict
from src.training import network_utils


def load_bico_snapshot(snapshot_path: str | Path, device: torch.device | str = 'cpu',
                       use_ema: bool = True) -> tuple[dict[str, torch.nn.Module], EasyDict, dict[str, Any]]:
    """Instantiate every expert in a V3 snapshot and load its selected weights.

    Returns ``(nets, cfg, snapshot)``.  The snapshot cfg is required; V3
    snapshots saved by src.bico.trainer include it.
    """
    snapshot = torch.load(Path(snapshot_path), map_location='cpu', weights_only=False)
    if snapshot.get('bico_version') != 3:
        raise ValueError(f'Not a BiCo-Flow V3 snapshot: bico_version={snapshot.get("bico_version")!r}')
    if 'cfg' not in snapshot:
        raise KeyError('V3 snapshot has no cfg; cannot reconstruct the network.')
    cfg = EasyDict.init_recursively(snapshot['cfg'])
    experts = snapshot.get('experts')
    if not isinstance(experts, dict) or not experts:
        raise KeyError('V3 snapshot has no expert states.')
    parameter_dtype = DTYPE_STRING_TO_DTYPE[cfg.model.param_dtype]
    nets: dict[str, torch.nn.Module] = {}
    for name, state in experts.items():
        net = network_utils.instantiate_network_from_cfg(cfg)
        net = net.to(device=device, dtype=parameter_dtype)
        key = 'ema' if use_ema else 'net'
        weights = state.get(key)
        if weights is None:
            raise KeyError(f'V3 expert {name!r} has no {key} state.')
        net.load_state_dict(weights, strict=True)
        net.eval()
        nets[name] = net
    return nets, cfg, snapshot
