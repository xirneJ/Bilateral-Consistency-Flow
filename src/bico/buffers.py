"""Independent A/B sample buffers for the V3 shared-sampling trainer.

Each buffer owns samples assigned to one expert.  Samples are never shared
between buffers.  A buffer update consumes exactly `capacity` samples; any
residual samples remain in the same buffer for the next update.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from src.structs import TensorGroup


@dataclass
class BufferedSample:
    x: torch.Tensor                 # [1, ...]
    cond: TensorGroup               # tensors with leading batch dimension 1
    t: torch.Tensor                 # [1]
    r: torch.Tensor                 # [1]
    is_diag: torch.Tensor           # [1] bool


@dataclass
class ExpertBuffer:
    capacity: int
    samples: list[BufferedSample] = field(default_factory=list)
    assigned: int = 0
    used: int = 0
    discarded: int = 0

    def __len__(self) -> int:
        return len(self.samples)

    def append(
        self,
        x: torch.Tensor,
        cond: TensorGroup,
        t: torch.Tensor,
        r: torch.Tensor,
        is_diag: torch.Tensor,
    ) -> None:
        """Append a batch of already-routed samples in stream order."""
        b = x.shape[0]
        assert len(cond) == b and t.shape[0] == b and r.shape[0] == b and is_diag.shape[0] == b
        for i in range(b):
            self.samples.append(BufferedSample(
                x=x[i:i + 1].detach(),
                cond=cond[i:i + 1].detach(),
                t=t[i:i + 1].detach().reshape(1),
                r=r[i:i + 1].detach().reshape(1),
                is_diag=is_diag[i:i + 1].detach().bool(),
            ))
        self.assigned += b

    def pop_batch(self) -> Optional[dict[str, Any]]:
        """Remove and return exactly `capacity` samples, or None if not full."""
        if len(self.samples) < self.capacity:
            return None
        chosen = self.samples[:self.capacity]
        del self.samples[:self.capacity]
        self.used += self.capacity
        return {
            'x': torch.cat([s.x for s in chosen], dim=0),
            'cond': TensorGroup.cat([s.cond for s in chosen], dim=0),
            't': torch.cat([s.t for s in chosen], dim=0),
            'r': torch.cat([s.r for s in chosen], dim=0),
            'is_diag': torch.cat([s.is_diag for s in chosen], dim=0),
        }

    def clear_as_discarded(self) -> int:
        """Discard residual samples without using them (e.g. at freeze)."""
        n = len(self.samples)
        self.samples.clear()
        self.discarded += n
        return n

    def to(self, device: torch.device) -> 'ExpertBuffer':
        self.samples = [
            BufferedSample(
                x=s.x.to(device),
                cond=s.cond.to(device),
                t=s.t.to(device),
                r=s.r.to(device),
                is_diag=s.is_diag.to(device),
            )
            for s in self.samples
        ]
        return self

    def state_dict(self) -> dict[str, Any]:
        """CPU state for a complete checkpoint."""
        return {
            'capacity': self.capacity,
            'assigned': self.assigned,
            'used': self.used,
            'discarded': self.discarded,
            'samples': [
                {
                    'x': s.x.detach().cpu(),
                    'cond': {k: v.detach().cpu() for k, v in s.cond.items()},
                    't': s.t.detach().cpu(),
                    'r': s.r.detach().cpu(),
                    'is_diag': s.is_diag.detach().cpu(),
                }
                for s in self.samples
            ],
        }

    @staticmethod
    def from_state_dict(state: dict[str, Any], device: torch.device) -> 'ExpertBuffer':
        buf = ExpertBuffer(capacity=int(state['capacity']))
        buf.assigned = int(state.get('assigned', 0))
        buf.used = int(state.get('used', 0))
        buf.discarded = int(state.get('discarded', 0))
        buf.samples = [
            BufferedSample(
                x=s['x'].to(device),
                cond=TensorGroup(**{k: v.to(device) for k, v in s['cond'].items()}),
                t=s['t'].to(device),
                r=s['r'].to(device),
                is_diag=s['is_diag'].to(device),
            )
            for s in state.get('samples', [])
        ]
        return buf
