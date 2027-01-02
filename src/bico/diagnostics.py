"""Opt-in training diagnostics for BiCo-Flow V3.

The default trainer path is unchanged.  When ``bico.diagnostics.enabled`` is
set, the trainer additionally records:

* pre-/post-gradient-clipping norms and whether clipping fired;
* parameter-update norm and ``||Delta theta|| / ||theta||``;
* EMA-versus-raw distance;
* gradient direction cosines against the same expert's previous gradient and
  the other expert's most recent gradient;
* per-delta-t group counts, loss mean/variance, and (at a lower cadence)
  group gradient norms on the model's loss.

The group gradient norm is the norm of the gradient of the group's total-loss
contribution (sum of group losses divided by the expert update capacity).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import torch

from src.structs import LossPhase


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')


def param_norm(params: Iterable[torch.nn.Parameter]) -> float:
    total = 0.0
    for p in params:
        total += float(p.detach().float().pow(2).sum().item())
    return math.sqrt(total)


def flatten_grads(params: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    parts = []
    for p in params:
        if p.grad is None:
            parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            parts.append(p.grad.detach().reshape(-1).float())
    if not parts:
        return torch.empty(0)
    return torch.cat(parts)


def _chunked_cos(a: torch.Tensor, b: torch.Tensor, chunk: int = 16_000_000) -> Optional[float]:
    if a.numel() != b.numel() or a.numel() == 0:
        return None
    dot = 0.0
    na = 0.0
    nb = 0.0
    for start in range(0, a.numel(), chunk):
        end = min(start + chunk, a.numel())
        av = a[start:end].float()
        bv = b[start:end].float()
        dot += float(torch.dot(av, bv).item())
        na += float(torch.dot(av, av).item())
        nb += float(torch.dot(bv, bv).item())
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 0.0:
        return None
    return dot / denom


def adamw_update_norm(optimizer: torch.optim.Optimizer) -> float:
    """Exact AdamW parameter-update norm derived from post-step optimizer state.

    For AdamW with beta1/beta2 and optional decoupled weight decay, the step
    applied at iteration t is

        lr * (m_t/(1-beta1**t) / (sqrt(v_t/(1-beta2**t)) + eps)
              + weight_decay * theta)

    The optimizer stores m_t and v_t after the step.  Weight decay is zero in
    the BiCo V3 runs, but is included here for completeness.
    """
    total = 0.0
    for group in optimizer.param_groups:
        params = group['params']
        state0 = None
        for p in params:
            st = optimizer.state.get(p)
            if st and 'step' in st and 'exp_avg' in st:
                state0 = st
                break
        if state0 is None:
            continue
        step = state0['step']
        step = int(step.item() if torch.is_tensor(step) else step)
        if step <= 0:
            continue
        beta1, beta2 = group['betas']
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        eps = float(group['eps'])
        lr = float(group['lr'])
        weight_decay = float(group.get('weight_decay', 0.0))
        for p in params:
            st = optimizer.state.get(p)
            if not st or 'exp_avg' not in st or 'exp_avg_sq' not in st:
                continue
            m = st['exp_avg'].detach().float()
            v = st['exp_avg_sq'].detach().float()
            update = (m / bc1) / (torch.sqrt(v / bc2) + eps)
            if weight_decay != 0.0:
                # AdamW decoupled weight decay uses the pre-step parameter.
                # Recover it from the post-step value; this is exact up to
                # floating-point roundoff for weight_decay != 0.
                theta_before = p.detach().float() / (1.0 - lr * weight_decay)
                update = update + weight_decay * theta_before
            total += float((lr * update).pow(2).sum().item())
    return math.sqrt(total)


def ema_raw_diff_norm(net: torch.nn.Module, ema: torch.nn.Module) -> Optional[float]:
    if ema is None:
        return None
    total = 0.0
    raw_params = list(net.parameters())
    ema_params = list(ema.parameters())
    if len(raw_params) != len(ema_params):
        return None
    for p, e in zip(raw_params, ema_params):
        total += float((p.detach().float() - e.detach().float()).pow(2).sum().item())
    return math.sqrt(total)


class BicoDiagnostics:
    """Stateful optional diagnostic logger for one BiCo training process."""

    def __init__(self, cfg, output_dir: Path, device: torch.device):
        d = cfg.bico.get('diagnostics', {}) if hasattr(cfg.bico, 'get') else {}
        self.enabled = bool(d.get('enabled', False))
        self.group_every = int(d.get('group_every', 25) or 0)
        self.dt_experts = set(d.get('dt_experts', ['A']))
        self.dt_edges = [float(x) for x in d.get('dt_bins', [0.2, 0.4, 0.6, 0.8, 1.0])]
        self.direction = bool(d.get('direction', True))
        self.ema_diff = bool(d.get('ema_diff', True))
        self.group_cosine = bool(d.get('group_cosine', True))
        self.per_sample_grad_every = int(d.get('per_sample_grad_every', 0) or 0)
        self.device = device
        self.logs_dir = Path(output_dir) / 'bico_logs'
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.update_path = self.logs_dir / 'diagnostics_updates.jsonl'
        self.dt_path = self.logs_dir / 'diagnostics_dt.jsonl'
        self.last_grad: dict[str, torch.Tensor] = {}
        self.last_k: dict[str, int] = {}

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def log_update(
        self,
        expert: str,
        k: int,
        n_sampled: int,
        lr: float,
        param_norm_before: Optional[float],
        update_norm: Optional[float],
        grad_norm_pre: Optional[float],
        grad_norm_post: Optional[float],
        clip_norm: Optional[float],
        clip_active: bool,
        grad_flat: Optional[torch.Tensor],
        ema_diff: Optional[float],
        loss_total: Optional[float] = None,
        loss_tfm: Optional[float] = None,
    ) -> None:
        if not self.enabled:
            return
        other = 'B' if expert == 'A' else 'A'
        cos_same = None
        cos_other = None
        if self.direction and grad_flat is not None:
            prev_same = self.last_grad.get(expert)
            if prev_same is not None:
                cos_same = _chunked_cos(grad_flat, prev_same)
            prev_other = self.last_grad.get(other)
            if prev_other is not None:
                cos_other = _chunked_cos(grad_flat, prev_other)
        record = {
            'event': 'update',
            'expert': expert,
            'k': int(k),
            'n_sampled': int(n_sampled),
            'lr': float(lr),
            'loss_total': None if loss_total is None else float(loss_total),
            'loss_tfm': None if loss_tfm is None else float(loss_tfm),
            'param_norm_before': None if param_norm_before is None else float(param_norm_before),
            'update_norm': None if update_norm is None else float(update_norm),
            'relative_update': None if (update_norm is None or not param_norm_before) else float(update_norm / param_norm_before),
            'grad_norm_pre': None if grad_norm_pre is None else float(grad_norm_pre),
            'grad_norm_post': None if grad_norm_post is None else float(grad_norm_post),
            'clip_norm': None if clip_norm is None else float(clip_norm),
            'clip_active': bool(clip_active),
            'ema_raw_diff_norm': None if ema_diff is None else float(ema_diff),
            'ema_raw_diff_rel': None if (ema_diff is None or not param_norm_before) else float(ema_diff / param_norm_before),
            'grad_cos_prev_same': cos_same,
            'grad_cos_prev_other': cos_other,
            'prev_same_k': self.last_k.get(expert),
            'prev_other_k': self.last_k.get(other),
            'time': time.time(),
        }
        _write_jsonl(self.update_path, record)
        if self.direction and grad_flat is not None:
            # Keep the latest gradient in half precision; cosine is computed
            # in chunks so this does not need a second full-size copy.
            self.last_grad[expert] = grad_flat.detach().to(torch.float16)
            self.last_k[expert] = int(k)

    def _bins(self, expert: str, t: torch.Tensor, r: torch.Tensor, is_diag: torch.Tensor):
        dt = (t.detach().float() - r.detach().float())
        if expert == 'A':
            return [
                (lo, hi, (dt > lo) & (dt <= hi))
                for lo, hi in zip(self.dt_edges[:-1], self.dt_edges[1:])
            ]
        # B diagnostic bins are optional; include diagonal explicitly.
        return [
            ('diag', 0.0, dt == 0.0),
            ('short', float(self.dt_edges[0]), (dt > 0.0) & (dt <= float(self.dt_edges[0]))),
        ]

    def log_dt_update(
        self,
        expert: str,
        k: int,
        n_sampled: int,
        t: torch.Tensor,
        r: torch.Tensor,
        is_diag: torch.Tensor,
        loss_total: Optional[torch.Tensor],
        loss_tfm: Optional[torch.Tensor],
    ) -> None:
        if not self.enabled or expert not in self.dt_experts or loss_tfm is None:
            return
        groups = []
        for lo, hi, mask in self._bins(expert, t, r, is_diag):
            vals = loss_tfm[mask.to(loss_tfm.device)].detach().float().cpu()
            tot = loss_total[mask.to(loss_total.device)].detach().float().cpu() if loss_total is not None else None
            n = int(vals.numel())
            if n == 0:
                groups.append({'lo': lo, 'hi': hi, 'n': 0})
                continue
            mean = float(vals.mean().item())
            var = float(vals.var(unbiased=False).item()) if n > 1 else 0.0
            std = math.sqrt(max(0.0, var))
            outlier = float((vals > mean + 2.0 * std).float().mean().item()) if std > 0 else 0.0
            g = {
                'lo': lo,
                'hi': hi,
                'n': n,
                'loss_tfm_mean': mean,
                'loss_tfm_var': var,
                'loss_tfm_outlier_frac': outlier,
            }
            if tot is not None and tot.numel() == n:
                g['loss_total_mean'] = float(tot.mean().item())
                g['loss_total_var'] = float(tot.var(unbiased=False).item()) if n > 1 else 0.0
            groups.append(g)
        _write_jsonl(self.dt_path, {
            'event': 'dt_update',
            'expert': expert,
            'k': int(k),
            'n_sampled': int(n_sampled),
            'groups': groups,
            'time': time.time(),
        })

    def log_dt_group_gradients(
        self,
        expert: str,
        k: int,
        cur_step: int,
        n_sampled: int,
        net: torch.nn.Module,
        loss_fn,
        batch: dict[str, Any],
        alpha: float,
        capacity: int,
        micro_batch: int,
        device: torch.device,
        full_grad_norm: Optional[float] = None,
        noise: Optional[torch.Tensor] = None,
        adaptive_loss_scope: str = 'per_sample',
        target_net=None,
        imf_tangent: bool = False,
    ) -> None:
        """Compute per-dt-group gradient norms on a diagnostic subset.

        This is deliberately cadence-limited because it requires a second
        forward/backward pass.  It is logged as a separate event so it never
        changes the main optimizer update.
        """
        if not self.enabled or expert not in self.dt_experts:
            return
        if self.group_every <= 0 or int(k) % self.group_every != 0:
            return
        t = batch['t'].to(device)
        r = batch['r'].to(device)
        is_diag = batch['is_diag'].to(device)
        params = [p for p in net.parameters() if p.requires_grad]
        groups = []
        group_labels = []
        group_vecs = []
        for group_idx, (lo, hi, mask) in enumerate(self._bins(expert, t, r, is_diag)):
            label = f'G{group_idx + 1}' if expert == 'A' else str(lo)
            group_labels.append(label)
            idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
            n = int(idx.numel())
            if n == 0:
                groups.append({'label': label, 'lo': lo, 'hi': hi, 'n': 0, 'grad_norm_contrib': None})
                group_vecs.append(None)
                continue
            acc = None
            x_all = batch['x'][idx].to(device)
            cond_all = batch['cond'][idx]
            t_all = batch['t'][idx].to(device)
            r_all = batch['r'][idx].to(device)
            noise_all = noise.to(device)[idx] if noise is not None else None
            for start in range(0, n, max(1, micro_batch)):
                end = min(start + micro_batch, n)
                x = x_all[start:end]
                cond = cond_all[start:end]
                tt = t_all[start:end]
                rr = r_all[start:end]
                losses = loss_fn(
                    net=net, x=x, cond=cond, phase=LossPhase.Gen,
                    cur_step=cur_step, forced_t=tt, forced_t_next=rr,
                    forced_alpha=alpha,
                    forced_noise=None if noise_all is None else noise_all[start:end],
                    adaptive_loss_scope=adaptive_loss_scope, target_net=target_net,
                    imf_tangent=imf_tangent,
                )
                loss = losses.total.sum() / float(capacity)
                grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
                flat = []
                for g, p in zip(grads, params):
                    flat.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32) if g is None else g.detach().reshape(-1).float())
                flat = torch.cat(flat)
                acc = flat if acc is None else acc + flat
            contrib_norm = float(acc.norm().item())
            mean_norm = contrib_norm * float(capacity) / float(n)
            groups.append({
                'label': label,
                'lo': lo,
                'hi': hi,
                'n': n,
                'grad_norm_contrib': contrib_norm,
                'grad_norm_mean': mean_norm,
                'grad_norm_contrib_ratio': None if not full_grad_norm else contrib_norm / float(full_grad_norm),
            })
            group_vecs.append(acc.detach().to(torch.float16))
        cos_matrix = None
        if self.group_cosine:
            cos_matrix = []
            for i in range(len(group_vecs)):
                row = []
                for j in range(len(group_vecs)):
                    if i == j:
                        row.append(1.0 if group_vecs[i] is not None else None)
                    elif group_vecs[i] is None or group_vecs[j] is None:
                        row.append(None)
                    else:
                        row.append(_chunked_cos(group_vecs[i], group_vecs[j]))
                cos_matrix.append(row)
        _write_jsonl(self.dt_path, {
            'event': 'dt_group_grad',
            'expert': expert,
            'k': int(k),
            'n_sampled': int(n_sampled),
            'groups': groups,
            'group_labels': group_labels,
            'cos_matrix': cos_matrix,
            'full_grad_norm': full_grad_norm,
            'time': time.time(),
        })
        if self.per_sample_grad_every > 0 and int(k) % self.per_sample_grad_every == 0:
            self.log_dt_per_sample_gradients(
                expert=expert, k=k, cur_step=cur_step, n_sampled=n_sampled,
                net=net, loss_fn=loss_fn, batch=batch, alpha=alpha,
                device=device, noise=noise, adaptive_loss_scope=adaptive_loss_scope,
                target_net=target_net, imf_tangent=imf_tangent,
            )

    def log_dt_per_sample_gradients(
        self,
        expert: str,
        k: int,
        cur_step: int,
        n_sampled: int,
        net: torch.nn.Module,
        loss_fn,
        batch: dict[str, Any],
        alpha: float,
        device: torch.device,
        noise: Optional[torch.Tensor] = None,
        adaptive_loss_scope: str = 'per_sample',
        target_net=None,
        imf_tangent: bool = False,
    ) -> None:
        """Per-sample gradient norms for the selected update.

        This is intentionally much rarer than the group-gradient pass: it runs
        one backward per sample.  It exists to test whether a group spike is
        caused by a few samples rather than the whole interval.
        """
        if not self.enabled or expert not in self.dt_experts:
            return
        t = batch['t'].to(device)
        r = batch['r'].to(device)
        is_diag = batch['is_diag'].to(device)
        params = [p for p in net.parameters() if p.requires_grad]
        groups = []
        for group_idx, (lo, hi, mask) in enumerate(self._bins(expert, t, r, is_diag)):
            idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
            label = f'G{group_idx + 1}' if expert == 'A' else str(lo)
            if idx.numel() == 0:
                groups.append({'label': label, 'lo': lo, 'hi': hi, 'n': 0})
                continue
            norms = []
            loss_tfms = []
            loss_totals = []
            ts = []
            rs = []
            for j in idx.tolist():
                x = batch['x'][j:j + 1].to(device)
                cond = batch['cond'][j:j + 1]
                tt = batch['t'][j:j + 1].to(device)
                rr = batch['r'][j:j + 1].to(device)
                losses = loss_fn(
                    net=net, x=x, cond=cond, phase=LossPhase.Gen,
                    cur_step=cur_step, forced_t=tt, forced_t_next=rr,
                    forced_alpha=alpha,
                    forced_noise=None if noise is None else noise[j:j + 1].to(device),
                    adaptive_loss_scope=adaptive_loss_scope, target_net=target_net,
                    imf_tangent=imf_tangent,
                )
                total = losses.total.sum()
                tfm = losses.get('trajectory_FM', losses.total).sum()
                grads = torch.autograd.grad(total, params, retain_graph=False, allow_unused=True)
                sq = 0.0
                for g in grads:
                    if g is not None:
                        sq += float(g.detach().float().pow(2).sum().item())
                norms.append(math.sqrt(sq))
                loss_tfms.append(float(tfm.detach().item()))
                loss_totals.append(float(total.detach().item()))
                ts.append(float(tt.reshape(-1)[0].item()))
                rs.append(float(rr.reshape(-1)[0].item()))
            groups.append({
                'label': label,
                'lo': lo,
                'hi': hi,
                'n': len(norms),
                'sample_grad_norms': norms,
                'sample_loss_tfm': loss_tfms,
                'sample_loss_total': loss_totals,
                'sample_t': ts,
                'sample_r': rs,
            })
        _write_jsonl(self.dt_path, {
            'event': 'dt_per_sample_grad',
            'expert': expert,
            'k': int(k),
            'n_sampled': int(n_sampled),
            'groups': groups,
            'time': time.time(),
        })
