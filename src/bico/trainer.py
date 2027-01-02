"""BiCo-Flow V3 dual/single trainer.

This is the V3 shared-sampling implementation:
  * one common p0(t,r) stream,
  * per-sample routing by raw t-r,
  * independent A/B buffers,
  * native alpha-Flow loss evaluated with forced (t,r,alpha),
  * independent optimizer / EMA / LR scheduler / alpha clock per expert,
  * global-equivalent-budget accounting.

It intentionally runs as a single process (one GPU).  The V3 code contract does
not authorize starting training; this module is the implementation only.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from src.bico.assignment import assign_samples
from src.bico.buffers import ExpertBuffer
from src.bico.data_stream import make_resumable_dataloader
from src.bico.diagnostics import BicoDiagnostics, adamw_update_norm, ema_raw_diff_norm, flatten_grads, param_norm
from src.bico.ema import update_ema
from src.bico.sampling import sample_shared_p0
from src.data import Data, construct_inputs_from_batch
from src.structs import EasyDict, LossPhase, Nets, Optimizers
from src.training import network_utils
from src.utils import misc
from src.utils.os_utils import construct_class_by_name


# ---------------------------------------------------------------------------
# Small helpers


def _to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _strip_prefix_if_needed(state: dict[str, Any]) -> dict[str, Any]:
    for prefix in ('module.', '_fsdp_wrapped_module.'):
        if state and all(k.startswith(prefix) for k in state):
            return {k[len(prefix):]: v for k, v in state.items()}
        if state and any(k.startswith(prefix) for k in state) and all(k.startswith(prefix) for k in state):
            return {k[len(prefix):]: v for k, v in state.items()}
    return state


def _read_raw_state(path: Path, weight_type: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if weight_type not in ('raw', 'ema'):
        raise ValueError(f"init_weight_type must be 'raw' or 'ema', got {weight_type!r}")
    snapshot = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(snapshot, dict) and 'net' in snapshot:
        state = snapshot['net'] if weight_type == 'raw' else snapshot.get('ema')
        if state is None:
            raise KeyError(f'Checkpoint {path} has no {weight_type} state')
        meta = snapshot.get('cfg')
    else:
        state = snapshot
        meta = None
    if not isinstance(state, dict):
        raise TypeError(f'Unsupported initialization state in {path}: {type(state)}')
    return _strip_prefix_if_needed(state), (meta if isinstance(meta, dict) else {})


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**31 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state() -> dict[str, Any]:
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and 'cuda' in state:
        torch.cuda.set_rng_state_all(state['cuda'])


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')


def _alpha_cfg(cfg: EasyDict, name: str) -> EasyDict:
    if name == 'A':
        custom = cfg.bico.get('alpha_a')
    elif name == 'B':
        custom = cfg.bico.get('alpha_b')
    else:
        # The single-expert C1 control has no A/B split; it must use the
        # common loss.alpha schedule rather than an unrelated alpha_a.
        custom = None
    return custom if custom is not None else cfg.loss.alpha


@dataclass
class Expert:
    name: str
    nets: Nets
    optimizers: Optimizers
    buffer: ExpertBuffer
    k: int = 0
    frozen: bool = False
    used_diag: int = 0


# Update the official AlphaFlowLoss's forward to accept externally forced times.
# (The actual edit is in src/training/loss.py; this trainer calls those kwargs.)


def _apply_initial_weights(nets: Nets, state: dict[str, Any], label: str) -> None:
    net = nets.net
    ema = nets.ema
    # Loading raw selected weights into both the model and its new independent EMA.
    missing, unexpected = net.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f'{label} net load mismatch: missing={missing}, unexpected={unexpected}')
    if ema is not None:
        missing, unexpected = ema.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f'{label} ema load mismatch: missing={missing}, unexpected={unexpected}')


def _load_expert_state(exp: Expert, state: dict[str, Any]) -> None:
    exp.nets.net.load_state_dict(state['net'], strict=True)
    if exp.nets.ema is not None:
        exp.nets.ema.load_state_dict(state['ema'], strict=True)
    exp.optimizers.optimizer.load_state_dict(state['optimizer'])
    if state.get('lr_scheduler') is not None and exp.optimizers.lr_scheduler is not None:
        exp.optimizers.lr_scheduler.load_state_dict(state['lr_scheduler'])
    exp.k = int(state.get('k', 0))
    exp.frozen = bool(state.get('frozen', False))
    exp.used_diag = int(state.get('used_diag', 0))


def _expert_state(exp: Expert) -> dict[str, Any]:
    return {
        'net': _to_cpu(exp.nets.net.state_dict()),
        'ema': _to_cpu(exp.nets.ema.state_dict()) if exp.nets.ema is not None else None,
        'optimizer': _to_cpu(exp.optimizers.optimizer.state_dict()),
        'lr_scheduler': _to_cpu(exp.optimizers.lr_scheduler.state_dict()) if exp.optimizers.lr_scheduler is not None else None,
        'k': exp.k,
        'frozen': exp.frozen,
        'used_diag': exp.used_diag,
    }


def _optimizer_update(cfg: EasyDict, exp: Expert, loss_fn, device: torch.device,
                      batch: dict[str, Any], alpha: float, diagnostics=None,
                      n_sampled: int = 0) -> dict[str, Any]:
    """Accumulate gradients for exactly exp.buffer.capacity samples and step."""
    net = exp.nets.net
    net.train()
    optimizer = exp.optimizers.optimizer
    grad_scaler = exp.optimizers.grad_scaler
    optimizer.zero_grad(set_to_none=True)
    diag = diagnostics if diagnostics is not None and diagnostics.enabled else None
    k_before = exp.k
    bico_cfg = cfg.get('bico', {}) if hasattr(cfg, 'get') else {}
    loss_scope_map = bico_cfg.get('expert_loss_scope', None) if hasattr(bico_cfg, 'get') else None
    loss_scope = 'per_sample'
    if isinstance(loss_scope_map, dict) and exp.name in loss_scope_map:
        loss_scope = str(loss_scope_map[exp.name])
    lr_scale_map = bico_cfg.get('expert_lr_scale', None) if hasattr(bico_cfg, 'get') else None
    lr_scale = 1.0
    if isinstance(lr_scale_map, dict) and exp.name in lr_scale_map:
        lr_scale = float(lr_scale_map[exp.name])
    if lr_scale <= 0.0:
        raise ValueError(f'expert_lr_scale must be positive, got {lr_scale}')
    target_ema_map = bico_cfg.get('expert_target_ema', None) if hasattr(bico_cfg, 'get') else None
    use_target_ema = bool(
        isinstance(target_ema_map, dict)
        and target_ema_map.get(exp.name, False)
        and exp.nets.ema is not None
    )
    target_net = exp.nets.ema if use_target_ema else None
    imf_map = bico_cfg.get('expert_imf_tangent', None) if hasattr(bico_cfg, 'get') else None
    imf_tangent = bool(isinstance(imf_map, dict) and imf_map.get(exp.name, False))
    diag_total_parts = []
    diag_tfm_parts = []
    diag_noise_parts = []

    capacity = exp.buffer.capacity
    micro_batch = int(cfg.dataset.batch_gpu)
    diag_used = 0
    sums = {'loss_total': 0.0, 'loss_tfm': 0.0, 'loss_tc': 0.0}
    start = 0
    while start < capacity:
        end = min(start + micro_batch, capacity)
        n = end - start
        x = batch['x'][start:end].to(device)
        cond = batch['cond'][start:end].to(device)
        t = batch['t'][start:end].to(device)
        r = batch['r'][start:end].to(device)
        diag_used += int(batch['is_diag'][start:end].sum().item())
        if diag is not None:
            losses = loss_fn(
                net=net, x=x, cond=cond, phase=LossPhase.Gen, cur_step=k_before,
                forced_t=t, forced_t_next=r, forced_alpha=alpha, return_noise=True,
                adaptive_loss_scope=loss_scope, target_net=target_net,
                imf_tangent=imf_tangent,
            )
        else:
            losses = loss_fn(
                net=net, x=x, cond=cond, phase=LossPhase.Gen, cur_step=k_before,
                forced_t=t, forced_t_next=r, forced_alpha=alpha,
                adaptive_loss_scope=loss_scope, target_net=target_net,
                imf_tangent=imf_tangent,
            )
        if diag is not None:
            diag_total_parts.append(losses.total.detach().float().cpu())
            tfm = losses.get('trajectory_FM', torch.zeros_like(losses.total))
            diag_tfm_parts.append(tfm.detach().float().cpu())
            noise = losses.get('noise_unscaled')
            if noise is not None:
                diag_noise_parts.append(noise.detach().float().cpu())
        loss = losses.total.sum() / capacity
        if grad_scaler is None:
            loss.backward()
        else:
            grad_scaler.scale(loss).backward()
        sums['loss_total'] += float(losses.total.sum().detach().item())
        sums['loss_tfm'] += float(losses.get('trajectory_FM', torch.zeros_like(losses.total)).sum().detach().item())
        sums['loss_tc'] += float(losses.get('trajectory_consistency', torch.zeros_like(losses.total)).sum().detach().item())
        start = end

    if grad_scaler is not None:
        grad_scaler.unscale_(optimizer)
    # Match the official optimizer-side preprocessing: nan/inf cleanup then clipping.
    if cfg.training.grad_nan_to_num:
        misc.grad_nan_to_num_(net.named_parameters())
    grad_norm = 0.0
    clip_norm = None if cfg.model.grad_clip.norm is None else float(cfg.model.grad_clip.norm)
    expert_clip = bico_cfg.get('expert_grad_clip', None) if hasattr(bico_cfg, 'get') else None
    if isinstance(expert_clip, dict) and exp.name in expert_clip:
        clip_norm = float(expert_clip[exp.name])
    if clip_norm is not None:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), clip_norm))
    grad_flat = None
    grad_norm_post = None
    clip_active = False
    param_norm_before = None
    if diag is not None:
        params_for_diag = list(net.parameters())
        param_norm_before = param_norm(params_for_diag)
        grad_flat = flatten_grads(params_for_diag)
        grad_norm_post = float(grad_flat.norm().item())
        grad_norm_pre = grad_norm if clip_norm is not None else grad_norm_post
        clip_active = bool(clip_norm is not None and grad_norm_pre > clip_norm)
    else:
        grad_norm_pre = grad_norm if clip_norm is not None else None
    scheduler = exp.optimizers.lr_scheduler
    if lr_scale != 1.0 and scheduler is None:
        raise ValueError('expert_lr_scale requires a learning-rate scheduler')
    sched_lrs = scheduler.get_last_lr() if scheduler is not None else None
    if lr_scale != 1.0:
        for pg, sched_lr in zip(optimizer.param_groups, sched_lrs):
            pg['lr'] = float(sched_lr) * lr_scale
    used_lr = float(optimizer.param_groups[0]['lr'])
    if grad_scaler is None:
        optimizer.step()
    else:
        grad_scaler.step(optimizer)
    update_norm = None
    if diag is not None:
        update_norm = adamw_update_norm(optimizer)
    if lr_scale != 1.0:
        # Restore the scheduler's unscaled LR before stepping it, so the
        # multiplier is applied exactly once per update.
        for pg, sched_lr in zip(optimizer.param_groups, sched_lrs):
            pg['lr'] = float(sched_lr)
    if scheduler is not None:
        if hasattr(scheduler, 'set_cur_nimg'):
            scheduler.set_cur_nimg(k_before * exp.buffer.capacity)
        scheduler.step()
    if grad_scaler is not None:
        grad_scaler.update()
    ema_beta = update_ema(cfg, net, exp.nets.ema, k_before)
    ema_diff = None
    if diag is not None and diag.ema_diff:
        ema_diff = ema_raw_diff_norm(net, exp.nets.ema)
    exp.used_diag += diag_used
    exp.k += 1
    lr = used_lr
    if diag is not None:
        diag.log_update(
            expert=exp.name, k=exp.k, n_sampled=n_sampled, lr=lr,
            param_norm_before=param_norm_before, update_norm=update_norm,
            grad_norm_pre=grad_norm_pre, grad_norm_post=grad_norm_post,
            clip_norm=clip_norm, clip_active=clip_active,
            grad_flat=grad_flat, ema_diff=ema_diff,
            loss_total=sums['loss_total'] / capacity,
            loss_tfm=sums['loss_tfm'] / capacity,
        )
        # The per-delta-t loss statistics come from the main pass.  Group
        # gradient norms intentionally use a separate, cadence-limited pass.
        batch_t = batch['t'].detach().float().cpu()
        batch_r = batch['r'].detach().float().cpu()
        batch_is_diag = batch['is_diag'].detach().cpu()
        total_cpu = torch.cat(diag_total_parts) if diag_total_parts else None
        tfm_cpu = torch.cat(diag_tfm_parts) if diag_tfm_parts else None
        noise_cpu = torch.cat(diag_noise_parts) if diag_noise_parts else None
        diag.log_dt_update(
            expert=exp.name, k=exp.k, n_sampled=n_sampled,
            t=batch_t, r=batch_r, is_diag=batch_is_diag,
            loss_total=total_cpu, loss_tfm=tfm_cpu,
        )
        diag.log_dt_group_gradients(
            expert=exp.name, k=exp.k, cur_step=k_before, n_sampled=n_sampled,
            net=net, loss_fn=loss_fn, batch=batch, alpha=alpha,
            capacity=capacity, micro_batch=micro_batch, device=device,
            full_grad_norm=grad_norm_post, noise=noise_cpu,
            adaptive_loss_scope=loss_scope, target_net=target_net,
            imf_tangent=imf_tangent,
        )
    return {
        'loss_total': sums['loss_total'] / capacity,
        'loss_tfm': sums['loss_tfm'] / capacity,
        'loss_tc': sums['loss_tc'] / capacity,
        'grad_norm': grad_norm,
        'lr': lr,
        'ema_beta': ema_beta,
        'alpha': alpha,
        'diag_used': diag_used,
    }


def _freeze_controls(path: Path) -> dict[str, bool]:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'A': False, 'B': False, 'single': False}, indent=2), encoding='utf-8')
        return {'A': False, 'B': False, 'single': False}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return {k: bool(data.get(k, False)) for k in ('A', 'B', 'single')}
    except Exception as exc:  # pylint: disable=broad-except
        raise RuntimeError(f'Failed to parse freeze control file {path}: {exc}') from exc


def _apply_frozen(experts: dict[str, Expert], flags: dict[str, bool], log_path: Path, now: float) -> dict[str, int]:
    cleared: dict[str, int] = {}
    for name, exp in experts.items():
        flag = flags.get('single' if name == 'S' else name, False)
        if flag and not exp.frozen:
            n = exp.buffer.clear_as_discarded()
            exp.frozen = True
            cleared[name] = n
            _write_jsonl(log_path, {'event': 'freeze', 'expert': name, 'discarded_buffer': n, 'time': now})
    return cleared


def _make_snapshot(experts: dict[str, Expert], global_state: dict[str, Any], cfg: EasyDict,
                   target_samples: int, data_consumed: int) -> dict[str, Any]:
    return {
        'bico_version': 3,
        'created_at': time.time(),
        'cfg': cfg.to_dict(),
        'mode': cfg.bico.mode,
        'q_diag': float(cfg.bico.q_diag),
        'tau_train': None if cfg.bico.tau_train is None else float(cfg.bico.tau_train),
        'reference_batch': int(cfg.bico.reference_batch),
        'expert_batch': int(cfg.bico.expert_batch),
        'target_samples': int(target_samples),
        'data_consumed': int(data_consumed),
        'global_state': global_state,
        'experts': {name: {**_expert_state(exp), 'buffer': exp.buffer.state_dict()} for name, exp in experts.items()},
        'rng': _rng_state(),
    }


def _save_snapshot(path: Path, snapshot: dict[str, Any], latest_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(snapshot, tmp)
    os.replace(tmp, path)
    # A small pointer avoids copying multi-GB snapshots for every checkpoint.
    tmp_pointer = latest_path.with_name(latest_path.name + '.tmp')
    tmp_pointer.write_text(str(path), encoding='utf-8')
    os.replace(tmp_pointer, latest_path)


def _load_latest_snapshot(output_dir: Path, explicit: Optional[str]) -> Optional[dict[str, Any]]:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(explicit)
        return torch.load(path, map_location='cpu', weights_only=False)
    latest = output_dir / 'bico-latest.txt'
    if latest.is_file():
        path = Path(latest.read_text(encoding='utf-8').strip())
        if path.is_file():
            return torch.load(path, map_location='cpu', weights_only=False)
    return None


def run_bico_training(cfg: EasyDict) -> None:
    """Entry point for the V3 BiCo mode.

    This function performs no training unless explicitly invoked by the user.
    In particular, it does not start any process or reserve a GPU at import
    time.
    """
    if int(cfg.num_gpus) != 1:
        raise RuntimeError('The current BiCo V3 implementation is single-process/single-GPU only; set num_gpus=1.')
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required for BiCo V3 training.')
    if cfg.bico.q_diag is None:
        raise ValueError('bico.q_diag must be set explicitly (verified common-p0 diagonal probability).')
    if cfg.bico.mode not in ('single', 'dual'):
        raise ValueError("bico.mode must be 'single' or 'dual'.")
    if cfg.bico.mode == 'dual' and cfg.bico.tau_train is None:
        raise ValueError('bico.tau_train must be set for dual mode.')

    device = torch.device('cuda')
    # This V3 implementation is deliberately single-process/single-GPU.  It
    # does not call torch.distributed; use dp.strategy=None so init_networks
    # constructs plain modules rather than trying to wrap them in DDP.
    cfg.training.dp.strategy = None
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / 'bico_logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = BicoDiagnostics(cfg, output_dir, device)

    # Load resume state before constructing the data loader so that the loader
    # can start at exactly the consumed sample position.
    mode = cfg.bico.mode
    resume_snapshot = _load_latest_snapshot(output_dir, cfg.bico.resume_checkpoint) if cfg.bico.auto_resume or cfg.bico.resume_checkpoint else None
    if resume_snapshot is not None:
        if resume_snapshot.get('mode') != mode:
            raise RuntimeError(f"Resume snapshot mode={resume_snapshot.get('mode')} != config mode={mode}")
        if float(resume_snapshot.get('q_diag')) != float(cfg.bico.q_diag):
            raise RuntimeError('Resume snapshot q_diag differs from current config.')
        if int(resume_snapshot.get('reference_batch', cfg.bico.reference_batch)) != int(cfg.bico.reference_batch):
            raise RuntimeError('Resume snapshot reference_batch differs from current config.')
        if int(resume_snapshot.get('expert_batch', cfg.bico.expert_batch)) != int(cfg.bico.expert_batch):
            raise RuntimeError('Resume snapshot expert_batch differs from current config.')
        if cfg.bico.mode == 'dual' and resume_snapshot.get('tau_train') is not None and cfg.bico.tau_train is not None:
            if float(resume_snapshot['tau_train']) != float(cfg.bico.tau_train):
                raise RuntimeError('Resume snapshot tau_train differs from current config.')
        if cfg.bico.global_budget is None:
            # Recover the original global-equivalent budget target.
            cfg.bico.global_budget = resume_snapshot['target_samples'] / resume_snapshot['reference_batch']
        data_consumed = int(resume_snapshot['data_consumed'])
        n_sampled = int(resume_snapshot['global_state']['n_sampled'])
    else:
        data_consumed = 0
        n_sampled = 0
        if cfg.bico.global_budget is None:
            raise ValueError('bico.global_budget must be set for a new run.')

    if cfg.bico.global_budget is None:
        raise ValueError('bico.global_budget is required.')
    target_samples = int(round(float(cfg.bico.global_budget) * float(cfg.bico.reference_batch)))
    batch_gpu = int(cfg.dataset.batch_gpu)
    if target_samples % batch_gpu != 0:
        raise ValueError(f'Global budget target samples {target_samples} must be divisible by batch_gpu {batch_gpu}.')

    # Build the two (or one) networks.  dp.strategy is set to None within
    # init_networks; no DDP is used by this single-process trainer.
    experts: dict[str, Expert] = {}
    names = ['A', 'B'] if mode == 'dual' else ['S']
    for name in names:
        experts[name] = Expert(
            name=name,
            nets=network_utils.init_networks(cfg, device),
            optimizers=None,
            buffer=ExpertBuffer(capacity=int(cfg.bico.expert_batch)),
        )

    # The official composite LR scheduler requires max_steps >= warmup.  The
    # first-round scheduler is official warmup then final_lr=lr (constant after
    # 10K); using max(global_budget, 10K+1) avoids an invalid scheduler when a
    # Stage-1 engineering budget is smaller than the warmup.
    cfg.model.lr_scheduler.max_steps = max(int(cfg.bico.global_budget), int(cfg.model.lr_scheduler.num_warmup_steps) + 1)
    for exp in experts.values():
        exp.optimizers = network_utils.init_optimizers(cfg, exp.nets)

    _, loss_kwargs = network_utils.instantiate_network_kwargs(cfg)
    loss_fn = construct_class_by_name(**loss_kwargs).to(device)

    init_info: Optional[dict[str, Any]] = None
    if resume_snapshot is not None:
        for name, exp in experts.items():
            state = resume_snapshot['experts'][name]
            _load_expert_state(exp, state)
            exp.buffer = ExpertBuffer.from_state_dict(state['buffer'], device)
            exp.buffer.to(device)
        global_state = resume_snapshot['global_state']
        n_sampled = int(global_state['n_sampled'])
        data_consumed = int(resume_snapshot['data_consumed'])
    else:
        init_path = Path(cfg.bico.init_checkpoint)
        if not init_path.is_file():
            raise FileNotFoundError(f'bico.init_checkpoint not found: {init_path}')
        state, meta = _read_raw_state(init_path, cfg.bico.init_weight_type)
        for name, exp in experts.items():
            _apply_initial_weights(exp.nets, state, name)
        init_info = {
            'path': str(init_path),
            'sha256': _sha256(init_path),
            'weight_type': cfg.bico.init_weight_type,
            'source_cfg_git_hash': meta.get('git_hash') if isinstance(meta, dict) else None,
            'source_cfg_desc': meta.get('desc') if isinstance(meta, dict) else None,
        }
        global_state = {
            'n_sampled': 0,
            'routed': {name: 0 for name in names},
            'discarded': {name: 0 for name in names},
            'diag_routed_B': 0,
            'start_time': time.time(),
            'rng_seeded': True,
            'init_info': init_info,
            'data_seed': None,
        }

    # Working data loader.  The official Data object is used for the dataset
    # and preprocessing contract; its own iterator is not consumed.
    data = Data.init_from_cfg(cfg.dataset)
    data_seed = int(cfg.bico.data_seed if cfg.bico.data_seed is not None else cfg.training.seed)
    if resume_snapshot is not None and resume_snapshot.get('global_state', {}).get('data_seed') is not None:
        if int(resume_snapshot['global_state']['data_seed']) != data_seed:
            raise RuntimeError('Resume snapshot data_seed differs from current config.')
    global_state['data_seed'] = data_seed
    if resume_snapshot is not None:
        init_info = global_state.get('init_info')

    # The common p0 stream has its own generator so that loss-noise draws and
    # threshold-dependent update timing cannot change the t,r sequence.  This is
    # required for fair Stage-2 threshold comparisons on a common sample stream.
    p0_seed = int(cfg.bico.p0_seed if cfg.bico.p0_seed is not None else cfg.training.seed)
    if resume_snapshot is not None and resume_snapshot.get('global_state', {}).get('p0_seed') is not None:
        if int(resume_snapshot['global_state']['p0_seed']) != p0_seed:
            raise RuntimeError('Resume snapshot p0_seed differs from current config.')
    global_state['p0_seed'] = p0_seed
    p0_generator = torch.Generator(device=device.type)
    if resume_snapshot is not None and resume_snapshot.get('global_state', {}).get('p0_generator_state') is not None:
        p0_generator.set_state(resume_snapshot['global_state']['p0_generator_state'])
    else:
        p0_generator.manual_seed(p0_seed)
    dataloader = make_resumable_dataloader(
        data.dataset,
        batch_size=batch_gpu,
        seed=data_seed,
        consumed_samples=data_consumed,
        num_workers=int(cfg.dataset.num_workers),
        prefetch_factor=int(cfg.dataset.prefetch_factor),
        persistent_workers=bool(cfg.dataset.persistent_workers),
    )
    data_iter = iter(dataloader)

    if resume_snapshot is not None:
        _restore_rng_state(resume_snapshot['rng'])
        freeze_flags = resume_snapshot['global_state'].get('freeze_flags', {'A': False, 'B': False, 'single': False})
    else:
        _seed_all(int(cfg.training.seed))
        freeze_flags = {'A': False, 'B': False, 'single': False}

    freeze_file_cfg = cfg.bico.get('freeze_file') if hasattr(cfg.bico, 'get') else cfg.bico.freeze_file
    if freeze_file_cfg is None:
        freeze_path = output_dir / 'bico_freeze.json'
    else:
        freeze_path = Path(freeze_file_cfg)
        if not freeze_path.is_absolute():
            freeze_path = output_dir / freeze_path
    if resume_snapshot is None or not freeze_path.is_file():
        freeze_path.parent.mkdir(parents=True, exist_ok=True)
        freeze_path.write_text(json.dumps(freeze_flags, indent=2), encoding='utf-8')

    # Initialise counting state from a resume, if any.
    if resume_snapshot is not None:
        for name in names:
            pass

    # Logs: exactly one JSONL record per successful optimizer update and
    # periodic global records.  No FID is measured by this trainer.
    expert_log_path = logs_dir / 'expert_metrics.jsonl'
    global_log_path = logs_dir / 'global_metrics.jsonl'
    event_log_path = logs_dir / 'events.jsonl'

    def alpha_value(exp: Expert) -> float:
        return float(loss_fn.get_ratio(_alpha_cfg(cfg, exp.name), exp.k))

    def save_checkpoint(global_state_now: dict[str, Any], consumed_now: int) -> Path:
        global_state_now['p0_generator_state'] = p0_generator.get_state().cpu()
        snap = _make_snapshot(
            experts,
            {**global_state_now, 'freeze_flags': freeze_flags},
            cfg,
            target_samples=target_samples,
            data_consumed=consumed_now,
        )
        step_path = output_dir / f'bico-snapshot-{int(global_state_now["n_sampled"]):09d}.pt'
        _save_snapshot(step_path, snap, output_dir / 'bico-latest.txt')
        return step_path

    checkpoint_every = cfg.bico.checkpoint_every_global_samples
    checkpoint_every = int(checkpoint_every) if checkpoint_every is not None else None
    log_every = int(cfg.bico.log_every_global_samples)
    stop_at_a_k = cfg.bico.get('stop_at_a_k', None) if hasattr(cfg.bico, 'get') else None
    stop_at_a_k = int(stop_at_a_k) if stop_at_a_k is not None else None
    global_state['routed'] = resume_snapshot['global_state']['routed'] if resume_snapshot is not None else {name: 0 for name in names}
    global_state['discarded'] = resume_snapshot['global_state']['discarded'] if resume_snapshot is not None else {name: 0 for name in names}
    if resume_snapshot is not None:
        global_state['diag_routed_B'] = int(resume_snapshot['global_state'].get('diag_routed_B', 0))
        global_state['start_time'] = resume_snapshot['global_state'].get('start_time', time.time())
    else:
        global_state['diag_routed_B'] = 0
        global_state['start_time'] = time.time()

    while global_state['n_sampled'] < target_samples:
        if all(exp.frozen for exp in experts.values()):
            _write_jsonl(event_log_path, {'event': 'all_frozen_stop', 'n_sampled': global_state['n_sampled'], 'time': time.time()})
            break

        # External saturation controls (the code does not choose thresholds).
        if freeze_path.is_file():
            flags = _freeze_controls(freeze_path)
            # Freeze flags are monotonic for a training process; an omitted key
            # in a hand-edited control file must never unfreeze an expert.
            freeze_flags = {k: bool(freeze_flags.get(k, False) or flags.get(k, False)) for k in ('A', 'B', 'single')}
            cleared = _apply_frozen(experts, freeze_flags, event_log_path, time.time())
            for name, n in cleared.items():
                global_state['discarded'][name] = global_state['discarded'].get(name, 0) + n
            if cleared:
                save_checkpoint(global_state, global_state['n_sampled'])

        remaining = target_samples - global_state['n_sampled']
        if remaining <= 0:
            break
        batch = next(data_iter)
        # All runs use complete micro-batches; target_samples is batch-aligned.
        b = int(batch['video'].shape[0])
        global_state['n_sampled'] += b
        x, cond = construct_inputs_from_batch(batch, use_x_cond=cfg.model.use_x_cond, device=device)
        p0_cfg = cfg.bico.get('p0', {}) if hasattr(cfg.bico, 'get') else {}
        t, r, is_diag = sample_shared_p0(
            b, float(cfg.bico.q_diag), device, generator=p0_generator,
            diag_distribution=str(p0_cfg.get('diag_distribution', 'uniform')),
            offdiag_distribution=str(p0_cfg.get('offdiag_distribution', 'uniform_triangle')),
            diag_location=float(p0_cfg.get('diag_location', -0.4)),
            diag_scale=float(p0_cfg.get('diag_scale', 1.0)),
            diag_eps=float(p0_cfg.get('diag_eps', 0.0)),
            offdiag_location=float(p0_cfg.get('offdiag_location', -0.4)),
            offdiag_scale=float(p0_cfg.get('offdiag_scale', 1.0)),
            offdiag_eps=float(p0_cfg.get('offdiag_eps', 0.0)),
            offdiag_group_weights=p0_cfg.get('offdiag_group_weights', None),
            offdiag_group_edges=p0_cfg.get('offdiag_group_edges', None),
        )
        assign_samples(
            experts, global_state, x, cond, t, r, is_diag,
            tau_train=float(cfg.bico.tau_train) if mode != 'single' else 0.0,
            mode=mode,
        )

        # Execute any expert whose buffer reached the fixed effective batch.
        for name, exp in experts.items():
            while len(exp.buffer) >= exp.buffer.capacity and not exp.frozen:
                alpha = alpha_value(exp)
                popped = exp.buffer.pop_batch()
                stats = _optimizer_update(cfg, exp, loss_fn, device, popped, alpha,
                                          diagnostics=diagnostics, n_sampled=global_state['n_sampled'])
                record = {
                    'event': 'update',
                    'expert': name,
                    'k': exp.k,
                    'n_sampled': global_state['n_sampled'],
                    'alpha': stats['alpha'],
                    'lr': stats['lr'],
                    'loss_total': stats['loss_total'],
                    'loss_tfm': stats['loss_tfm'],
                    'loss_tc': stats['loss_tc'],
                    'grad_norm': stats['grad_norm'],
                    'ema_beta': stats['ema_beta'],
                    'used_diag': stats['diag_used'],
                    'buffer_len': len(exp.buffer),
                    'time': time.time(),
                }
                _write_jsonl(expert_log_path, record)

        if stop_at_a_k is not None and 'A' in experts and experts['A'].k >= stop_at_a_k:
            _write_jsonl(event_log_path, {
                'event': 'stop_at_a_k',
                'target_a_k': stop_at_a_k,
                'k': {name: exp.k for name, exp in experts.items()},
                'n_sampled': global_state['n_sampled'],
                'time': time.time(),
            })
            break

        if log_every > 0 and global_state['n_sampled'] % log_every < b:
            p_a = (1.0 - float(cfg.bico.q_diag)) * (1.0 - float(cfg.bico.tau_train)) ** 2 if mode == 'dual' else None
            _write_jsonl(global_log_path, {
                'event': 'global',
                'n_sampled': global_state['n_sampled'],
                'routed': global_state['routed'],
                'discarded': global_state['discarded'],
                'diag_routed_B': global_state['diag_routed_B'],
                'k': {name: exp.k for name, exp in experts.items()},
                'buffer_len': {name: len(exp.buffer) for name, exp in experts.items()},
                'q_diag': float(cfg.bico.q_diag),
                'tau_train': None if cfg.bico.tau_train is None else float(cfg.bico.tau_train),
                'p_a_theory': p_a,
                'p_b_theory': (1.0 - p_a) if p_a is not None else None,
                'time': time.time(),
            })

        if checkpoint_every is not None and checkpoint_every > 0 and global_state['n_sampled'] % checkpoint_every < b:
            save_checkpoint(global_state, global_state['n_sampled'])

    # Always leave a final complete snapshot.
    final_path = save_checkpoint(global_state, global_state['n_sampled'])
    p_a_theory = (
        (1.0 - float(cfg.bico.q_diag)) * (1.0 - float(cfg.bico.tau_train)) ** 2
        if mode == 'dual' else None
    )
    final_summary = {
        'event': 'run_end',
        'n_sampled': global_state['n_sampled'],
        'target_samples': target_samples,
        'global_budget': float(cfg.bico.global_budget),
        'reference_batch': int(cfg.bico.reference_batch),
        'expert_batch': int(cfg.bico.expert_batch),
        'routed': global_state['routed'],
        'discarded': global_state['discarded'],
        'diag_routed_B': int(global_state.get('diag_routed_B', 0)),
        'q_diag': float(cfg.bico.q_diag),
        'tau_train': None if cfg.bico.tau_train is None else float(cfg.bico.tau_train),
        'p_a_theory': p_a_theory,
        'p_b_theory': (1.0 - p_a_theory) if p_a_theory is not None else None,
        'p_a_actual': (global_state['routed']['A'] / max(1, global_state['n_sampled']) if mode == 'dual' else None),
        'p_b_actual': (global_state['routed']['B'] / max(1, global_state['n_sampled']) if mode == 'dual' else None),
        'k': {name: exp.k for name, exp in experts.items()},
        'alpha': {name: alpha_value(exp) for name, exp in experts.items()},
        'buffer_len': {name: len(exp.buffer) for name, exp in experts.items()},
        'checkpoint': str(final_path),
        'time': time.time(),
        'init': init_info,
    }
    # The guide requires final N_A/N_B, K_A/K_B, P_A/P_B and the B boundary
    # count even when a short engineering budget never reaches log_every.
    _write_jsonl(global_log_path, final_summary)
    _write_jsonl(event_log_path, final_summary)
    print(f'[BiCo V3] Done. N_sampled={global_state["n_sampled"]} target={target_samples} '
          f'K={[experts[n].k for n in experts]} checkpoint={final_path}', flush=True)
