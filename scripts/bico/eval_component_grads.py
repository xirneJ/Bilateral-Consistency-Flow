"""Diagnostic TFM/TC gradient statistics for a BiCo-Flow checkpoint.

This is an offline complement to the per-step loss logs. On one fixed eval
batch it instantiates the AlphaFlow loss at a chosen schedule step and computes
the gradients of the two unweighted diagnostic components returned by
``AlphaFlowLoss``:

* ``trajectory_FM`` (TFM term)
* ``trajectory_consistency`` (TC term)

It reports their separate gradient norms and the cosine between the two full
gradient vectors. The gradients are diagnostics, not the actual update: the
trainer optimizes the adaptive MeanFlow objective, so these numbers must not be
read as the contribution of a separately optimized TFM/TC loss. Use the same
seed, batch cache and step when comparing checkpoints or networks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Importing the capability helper also sets the offline HF environment before
# any diffusers/transformers code is imported.
import eval_capability as capability  # noqa: E402

import torch  # noqa: E402
from src.structs import LossPhase  # noqa: E402
from src.training.network_utils import load_snapshot  # noqa: E402
from src.utils.os_utils import construct_class_by_name  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--label', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--use-ema', action='store_true',
                        help='Use EMA weights (default: raw network weights, matching training gradients).')
    parser.add_argument('--batch-cache', default=None,
                        help='Fixed eval batch cache; defaults to <out_dir>/eval_batch.pt.')
    parser.add_argument('--batch-index', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--step', type=int, default=None,
                        help='Schedule step used to evaluate alpha/ratio_fm; default: parse snapshot-XXXX.pt.')
    return parser.parse_args()


def default_step(ckpt: str) -> int:
    match = re.search(r'snapshot-(\d+)\.pt$', ckpt)
    return int(match.group(1)) if match else 0


def grad_norm(grads) -> float:
    norm2 = 0.0
    for grad in grads:
        if grad is None:
            continue
        norm2 += float(grad.detach().float().double().pow(2).sum().item())
    return math.sqrt(norm2)


def grad_sum_norm(grads_a, grads_b) -> float:
    norm2 = 0.0
    for grad_a, grad_b in zip(grads_a, grads_b):
        if grad_a is None and grad_b is None:
            continue
        if grad_a is None:
            total = grad_b.detach().float().double()
        elif grad_b is None:
            total = grad_a.detach().float().double()
        else:
            total = grad_a.detach().float().double() + grad_b.detach().float().double()
        norm2 += float(total.pow(2).sum().item())
    return math.sqrt(norm2)


def grad_cosine(grads_a, grads_b) -> tuple[float, float, float]:
    dot = 0.0
    norm2_a = 0.0
    norm2_b = 0.0
    for grad_a, grad_b in zip(grads_a, grads_b):
        if grad_a is None or grad_b is None:
            continue
        a = grad_a.detach().float().double()
        b = grad_b.detach().float().double()
        dot += float((a * b).sum().item())
        norm2_a += float(a.pow(2).sum().item())
        norm2_b += float(b.pow(2).sum().item())
    norm_a = math.sqrt(norm2_a)
    norm_b = math.sqrt(norm2_b)
    return dot / (norm_a * norm_b + 1e-30), norm_a, norm_b


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt = os.path.abspath(args.ckpt)
    label = args.label or os.path.basename(ckpt)
    out_path = os.path.abspath(args.out)
    cache_path = args.batch_cache or os.path.join(os.path.dirname(out_path), 'eval_batch.pt')
    step = default_step(ckpt) if args.step is None else args.step

    net, _, cfg = load_snapshot(capability.snapshot_config(ckpt, use_ema=args.use_ema),
                                verbose=False, device=device)
    net = net.to(device).train()
    if hasattr(net, 'autoencoder'):
        net.autoencoder.eval()

    z0, z1, cond = capability.load_or_build_eval_batch(cfg, net, cache_path, device, args.batch_index, args.seed)
    _ = z1  # Only z0 and cond are needed for the component-loss diagnostic.
    if not hasattr(net, 'denormalize_latents'):
        raise TypeError('This diagnostic expects a LatentDiffusion checkpoint with denormalize_latents().')
    raw_x = net.denormalize_latents(z0)

    loss_fn = construct_class_by_name(class_name=cfg.loss.target, cfg=cfg.loss).to(device)
    loss_fn.train()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    losses = loss_fn(net=net, x=raw_x, cond=cond, cur_step=step, phase=LossPhase.Gen)
    for key in ('trajectory_FM', 'trajectory_consistency'):
        if key not in losses:
            raise KeyError(f'AlphaFlowLoss did not return {key}: got {list(losses.keys())}')

    loss_tfm = losses['trajectory_FM'].mean()
    loss_tc = losses['trajectory_consistency'].mean()
    params = [p for p in net.parameters() if p.requires_grad]

    grads_tfm = torch.autograd.grad(loss_tfm, params, retain_graph=True, allow_unused=True)
    grads_tc = torch.autograd.grad(loss_tc, params, retain_graph=True, allow_unused=True)
    cosine, norm_a, norm_b = grad_cosine(grads_tfm, grads_tc)

    def scalar(value):
        return float(value.detach().float().mean().cpu().item())

    record = {
        'checkpoint': ckpt,
        'label': label,
        'step': int(step),
        'seed': args.seed,
        'use_ema': bool(args.use_ema),
        'batch_size': int(len(z0)),
        'device': str(device),
        'batch_cache': cache_path,
        'num_trainable_params': int(sum(p.numel() for p in params)),
        'num_trainable_param_tensors': int(len(params)),
        'alpha': float(loss_fn.get_ratio(cfg.loss.alpha, step)),
        'ratio_fm': float(loss_fn.get_ratio(cfg.loss.ratio_fm, step)),
        'loss_total': scalar(losses.total),
        'loss_tfm': scalar(losses.trajectory_FM),
        'loss_tc': scalar(losses.trajectory_consistency),
        'loss_tfm_plus_tc': scalar(losses.trajectory_sum),
        'grad_norm_tfm': norm_a,
        'grad_norm_tc': norm_b,
        'grad_norm_tfm_plus_tc': grad_sum_norm(grads_tfm, grads_tc),
        'grad_cosine_tfm_tc': cosine,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2, sort_keys=True)
    print(json.dumps(record, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
