"""Inference-time BiCo-Flow router.

The official sampler calls a network once per reverse-time step with t_cur and
t_next.  run_reverse_diffusion now calls ``set_route_times(t_cur, t_next)`` on
the bare network before each step when that method exists.  The router uses
those raw times (not sigma_next, which may be zero under consistency sampling)
to route each sample by the raw interval t_cur - t_next.

For a batch-uniform time grid, exactly one expert is called per forward.  If a
batch mixes times, the batch is split and both experts are called; per-sample
outputs and extra outputs are recombined.  NFE counters count actual expert
forward calls (one per call, not multiplied by batch size), matching the
convention that a forward call contributes one NFE.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import torch

from src.structs import TensorGroup


def _flatten_time(value: Any, batch_size: int, device: torch.device) -> torch.Tensor:
    if isinstance(value, TensorGroup):
        raise TypeError('BiCo V3 routing expects a tensor time grid, not a TensorGroup.')
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    value = value.to(device=device, dtype=torch.float32)
    if value.numel() == batch_size:
        return value.reshape(batch_size)
    if value.numel() == 1:
        return value.reshape(1).expand(batch_size)
    raise ValueError(f'Cannot align route-time tensor of shape {tuple(value.shape)} to batch {batch_size}.')


class BiCoRouter(torch.nn.Module):
    """Route each sample to net_a when raw (t - t_next) > tau_route."""

    is_bico_router = True

    def __init__(self, net_a: torch.nn.Module, net_b: torch.nn.Module, tau_route: float):
        super().__init__()
        self.net_a = net_a
        self.net_b = net_b
        self.tau_route = float(tau_route)
        self._route_t_cur: Optional[torch.Tensor] = None
        self._route_t_next: Optional[torch.Tensor] = None
        self.nfe_a = 0
        self.nfe_b = 0
        self.sample_nfe_a = 0
        self.sample_nfe_b = 0
        self.force_expert_sequence: Optional[tuple[str, ...]] = None
        self.step_index: int = 0

    # Delegation to expert A for attributes used by the official inference
    # machinery (cfg, input_shape, autoencoder, encode, denormalize_latents,
    # label_shape, construct_cond_from_labels, and similar).
    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in ('net_a', 'net_b'):
                raise
            modules = self.__dict__.get('_modules', {})
            if 'net_a' in modules:
                return getattr(modules['net_a'], name)
            raise

    def set_route_times(self, t_cur: Any, t_next: Any) -> None:
        self._route_t_cur = t_cur
        self._route_t_next = t_next

    def set_force_expert_sequence(self, sequence: Optional[Sequence[str] | str]) -> None:
        """Force one expert per reverse step for inference diagnostics.

        This bypasses the learned raw-delta router only for the diagnostic
        call.  It does not modify tau_route, tau_train, model parameters, or
        the training definition.  ``None`` restores normal routing.
        """
        if sequence is None:
            self.force_expert_sequence = None
            return
        if isinstance(sequence, str):
            text = sequence.strip().upper().replace('->', ',').replace(' ', ',')
            tokens = text.split(',') if ',' in text else list(text)
        else:
            tokens = list(sequence)
        parsed = tuple(str(token).strip().upper() for token in tokens if str(token).strip())
        if not parsed:
            raise ValueError('force_expert_sequence must contain at least one expert.')
        invalid = sorted({token for token in parsed if token not in ('A', 'B')})
        if invalid:
            raise ValueError(f'force_expert_sequence contains invalid experts: {invalid}')
        self.force_expert_sequence = parsed

    def set_step_index(self, step_index: int) -> None:
        self.step_index = int(step_index)

    def reset_nfe(self) -> None:
        self.nfe_a = 0
        self.nfe_b = 0
        self.sample_nfe_a = 0
        self.sample_nfe_b = 0

    @property
    def nfe_total(self) -> int:
        return self.nfe_a + self.nfe_b

    @property
    def sample_nfe_total(self) -> int:
        return self.sample_nfe_a + self.sample_nfe_b

    def nfe_counts(self) -> dict[str, int]:
        return {
            # Number of actual expert forward calls (the guide's NFE count).
            'nfe_a': self.nfe_a,
            'nfe_b': self.nfe_b,
            'nfe_total': self.nfe_total,
            # Sum over samples of expert assignments; divide by the number of
            # generated samples to obtain per-sample NFE_A/NFE_B.
            'sample_nfe_a': self.sample_nfe_a,
            'sample_nfe_b': self.sample_nfe_b,
            'sample_nfe_total': self.sample_nfe_total,
        }

    def _route_mask(self, x: torch.Tensor, sigma: Any, sigma_next: Any) -> torch.Tensor:
        batch_size = len(x)
        device = x.device
        if self._route_t_cur is not None and self._route_t_next is not None:
            t_cur = _flatten_time(self._route_t_cur, batch_size, device)
            t_next = _flatten_time(self._route_t_next, batch_size, device)
        else:
            if sigma is None or sigma_next is None:
                raise ValueError(
                    'BiCoRouter needs raw route times; call set_route_times(t_cur, t_next) '
                    'or pass both sigma and sigma_next.'
                )
            t_cur = _flatten_time(sigma, batch_size, device)
            t_next = _flatten_time(sigma_next, batch_size, device)
        return (t_cur - t_next) > self.tau_route

    @staticmethod
    def _split(value: Any, mask: torch.Tensor, batch_size: int) -> Any:
        if isinstance(value, TensorGroup):
            return TensorGroup({k: BiCoRouter._split(v, mask, batch_size) for k, v in value.items()})
        if isinstance(value, torch.Tensor):
            if value.ndim > 0 and value.shape[0] == batch_size:
                return value[mask]
            return value
        if isinstance(value, dict):
            return {k: BiCoRouter._split(v, mask, batch_size) for k, v in value.items()}
        if isinstance(value, list):
            return [BiCoRouter._split(v, mask, batch_size) for v in value]
        if isinstance(value, tuple):
            return tuple(BiCoRouter._split(v, mask, batch_size) for v in value)
        return value

    @staticmethod
    def _merge(values: list[Any], masks: list[torch.Tensor], batch_size: int, template: Any) -> Any:
        sizes = [int(m.sum().item()) for m in masks]
        if isinstance(template, TensorGroup):
            keys = template.keys()
            return TensorGroup({k: BiCoRouter._merge([v[k] for v in values], masks, batch_size, template[k]) for k in keys})
        if isinstance(template, dict):
            return {k: BiCoRouter._merge([v[k] for v in values], masks, batch_size, template[k]) for k in template}
        if isinstance(template, torch.Tensor):
            per_sample = all(isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == size for v, size in zip(values, sizes))
            if per_sample:
                out = torch.empty((batch_size, *template.shape[1:]), dtype=template.dtype, device=template.device)
                for mask, value in zip(masks, values):
                    out[mask] = value
                return out
            first = values[0]
            if all(v is None and first is None for v in values):
                return None
            if all(isinstance(v, torch.Tensor) and torch.equal(v, first) for v in values):
                return first
            raise ValueError('Cannot merge a non-per-sample extra-output tensor from two experts.')
        if template is None:
            return None
        first = values[0]
        if all(v == first for v in values):
            return first
        raise ValueError('Cannot merge a non-tensor extra-output value from two experts.')

    def _call(self, net: torch.nn.Module, x_noised, sigma, cond, sigma_next, force_fp32: bool,
              return_extra_output: bool, kwargs: dict[str, Any]):
        return net(
            x_noised,
            sigma=sigma,
            cond=cond,
            sigma_next=sigma_next,
            force_fp32=force_fp32,
            return_extra_output=return_extra_output,
            **kwargs,
        )

    def forward(self, x_noised, sigma=None, cond=None, sigma_next=None, force_fp32: bool = False,
                return_extra_output: bool = False, **model_kwargs):
        batch_size = len(x_noised)
        if self.force_expert_sequence is not None:
            if not 0 <= self.step_index < len(self.force_expert_sequence):
                raise ValueError(
                    f'Forced expert sequence length {len(self.force_expert_sequence)} '
                    f'does not cover step {self.step_index}.'
                )
            forced = self.force_expert_sequence[self.step_index]
            if forced == 'A':
                self.nfe_a += 1
                self.sample_nfe_a += batch_size
                return self._call(self.net_a, x_noised, sigma, cond, sigma_next, force_fp32, return_extra_output, model_kwargs)
            self.nfe_b += 1
            self.sample_nfe_b += batch_size
            return self._call(self.net_b, x_noised, sigma, cond, sigma_next, force_fp32, return_extra_output, model_kwargs)
        a_mask = self._route_mask(x_noised, sigma, sigma_next)
        n_a = int(a_mask.sum().item())

        if n_a == batch_size:
            self.nfe_a += 1
            self.sample_nfe_a += batch_size
            return self._call(self.net_a, x_noised, sigma, cond, sigma_next, force_fp32, return_extra_output, model_kwargs)
        if n_a == 0:
            self.nfe_b += 1
            self.sample_nfe_b += batch_size
            return self._call(self.net_b, x_noised, sigma, cond, sigma_next, force_fp32, return_extra_output, model_kwargs)

        # Mixed raw times inside one batch: split and call both experts.
        b_mask = ~a_mask
        self.nfe_a += 1
        self.nfe_b += 1
        self.sample_nfe_a += n_a
        self.sample_nfe_b += batch_size - n_a
        split_args = dict(
            sigma=sigma, cond=cond, sigma_next=sigma_next, force_fp32=force_fp32,
            return_extra_output=return_extra_output, model_kwargs=model_kwargs,
        )
        a_args = {k: self._split(v, a_mask, batch_size) for k, v in split_args.items()}
        b_args = {k: self._split(v, b_mask, batch_size) for k, v in split_args.items()}
        out_a = self._call(self.net_a, x_noised[a_mask], a_args['sigma'], a_args['cond'], a_args['sigma_next'],
                           a_args['force_fp32'], a_args['return_extra_output'], a_args['model_kwargs'])
        out_b = self._call(self.net_b, x_noised[b_mask], b_args['sigma'], b_args['cond'], b_args['sigma_next'],
                           b_args['force_fp32'], b_args['return_extra_output'], b_args['model_kwargs'])

        if not return_extra_output:
            return self._merge([out_a, out_b], [a_mask, b_mask], batch_size, out_a)
        main_a, extra_a = out_a
        main_b, extra_b = out_b
        main = self._merge([main_a, main_b], [a_mask, b_mask], batch_size, main_a)
        extra = self._merge([extra_a, extra_b], [a_mask, b_mask], batch_size, extra_a)
        return main, extra
