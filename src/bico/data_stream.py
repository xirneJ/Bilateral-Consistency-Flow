"""Deterministic, resumable latent data stream for V3 training.

The sampler owns the data order (not the global torch RNG).  Its position is
represented by the number of consumed samples, so a checkpoint can reconstruct
the exact next batch without relying on DataLoader iterator state.
"""
from __future__ import annotations

from typing import Iterator

import torch


class ResumableInfiniteSampler(torch.utils.data.Sampler[int]):
    """Infinite, deterministic epoch-shuffled sampler resumable by sample count."""

    def __init__(self, dataset_size: int, seed: int, start_index: int = 0):
        if dataset_size <= 0:
            raise ValueError('dataset_size must be positive')
        if start_index < 0:
            raise ValueError('start_index must be non-negative')
        self.dataset_size = int(dataset_size)
        self.seed = int(seed)
        self.start_index = int(start_index)

    def _epoch_permutation(self, epoch: int) -> torch.Tensor:
        # Keep this generator independent from the training RNG; the order must
        # be reconstructible from (seed, epoch) on resume.
        g = torch.Generator(device='cpu')
        g.manual_seed((self.seed * 1_000_003 + epoch) % (2**63 - 1))
        return torch.randperm(self.dataset_size, generator=g)

    def __iter__(self) -> Iterator[int]:
        position = self.start_index
        while True:
            epoch, offset = divmod(position, self.dataset_size)
            perm = self._epoch_permutation(epoch)
            for idx in perm[offset:].tolist():
                yield int(idx)
            position += self.dataset_size - offset

    def __len__(self) -> int:
        # The DataLoader treats this as an effectively infinite sampler.  The
        # trainer stops on its own global-budget counter.
        return 10**12


def make_resumable_dataloader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    seed: int,
    consumed_samples: int = 0,
    num_workers: int = 0,
    pin_memory: bool = True,
    prefetch_factor: int | None = 2,
    persistent_workers: bool = False,
) -> torch.utils.data.DataLoader:
    """Build a DataLoader whose data order can be reconstructed from a count."""
    sampler = ResumableInfiniteSampler(len(dataset), seed=seed, start_index=consumed_samples)
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    # torch>=2.0 rejects prefetch_factor/persistent_workers with num_workers=0.
    if num_workers > 0:
        kwargs['prefetch_factor'] = prefetch_factor
        kwargs['persistent_workers'] = persistent_workers
    return torch.utils.data.DataLoader(**kwargs)
