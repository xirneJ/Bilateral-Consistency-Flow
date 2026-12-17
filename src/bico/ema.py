"""EMA update used independently by each BiCo-Flow expert."""
from __future__ import annotations

from typing import Optional

import torch

from src.structs import EasyDict


def update_ema(cfg: EasyDict, net: torch.nn.Module, ema: Optional[torch.nn.Module], k: int) -> float:
    if ema is None:
        return 1.0
    cur_halflife = float(cfg.model.ema_halflife_steps)
    if cfg.model.ema_rampup_ratio is not None:
        cur_halflife = min(cur_halflife, float(k) * float(cfg.model.ema_rampup_ratio))
    beta = 0.5 ** (1.0 / max(cur_halflife, 1e-8))
    with torch.no_grad():
        named_net = dict(net.named_parameters())
        named_net.update(dict(net.named_buffers()))
        named_ema = dict(ema.named_parameters())
        named_ema.update(dict(ema.named_buffers()))
        for name, p_net in named_net.items():
            if not p_net.dtype.is_floating_point:
                continue
            named_ema[name].lerp_(p_net, 1.0 - beta)
    return float(beta)
