"""Provisional TFM/TC gradient diagnostics for a V3 expert.

This adapts the previous diagnostic to a combined V3 snapshot.  It uses the
snapshot's loss config sampling at the expert's K (the V3 first-round config
uses the same Uniform base components) and reports separate gradient norms and
cosine for the two unweighted loss components.  These are diagnostics only,
not the actual adaptive-alpha update and not the final V3 capability formula.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LEGACY = ROOT / 'scripts' / 'bico' / 'legacy'
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

import eval_capability as legacy  # noqa: E402

import torch  # noqa: E402
from src.bico.checkpoint import load_bico_snapshot  # noqa: E402
from src.structs import LossPhase  # noqa: E402
from src.utils.os_utils import construct_class_by_name  # noqa: E402


def grad_norm(grads) -> float:
    norm2 = 0.0
    for grad in grads:
        if grad is not None:
            norm2 += float(grad.detach().float().double().pow(2).sum().item())
    return math.sqrt(norm2)


def grad_sum_norm(grads_a, grads_b) -> float:
    norm2 = 0.0
    for grad_a, grad_b in zip(grads_a, grads_b):
        if grad_a is None and grad_b is None:
            continue
        total = (0.0 if grad_a is None else grad_a.detach().float().double()) + (
            0.0 if grad_b is None else grad_b.detach().float().double())
        norm2 += float(total.pow(2).sum().item())
    return math.sqrt(norm2)


def grad_cosine(grads_a, grads_b) -> tuple[float, float, float]:
    dot = norm2_a = norm2_b = 0.0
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--expert', default=None, choices=['A', 'B', 'S'])
    parser.add_argument('--label', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--use-net', action='store_true',
                        help='Use raw net weights instead of the default EMA weights.')
    parser.add_argument('--batch-cache', default=None)
    parser.add_argument('--batch-index', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--step', type=int, default=None,
                        help='Schedule step; default is the selected expert K from the snapshot.')
    return parser.parse_args()


def scalar(value):
    return float(value.detach().float().mean().cpu().item())


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt = os.path.abspath(args.ckpt)
    out_path = os.path.abspath(args.out)
    cache_path = args.batch_cache or os.path.join(os.path.dirname(out_path), 'eval_batch.pt')
    nets, cfg, snapshot = load_bico_snapshot(ckpt, device=device, use_ema=not args.use_net)
    expert = args.expert
    if expert is None:
        if 'A' in nets:
            expert = 'A'
        elif 'S' in nets:
            expert = 'S'
        else:
            raise ValueError(f'Cannot infer expert from {sorted(nets)}; pass --expert.')
    if expert not in nets:
        raise KeyError(f'Expert {expert!r} not in snapshot experts {sorted(nets)}')
    net = nets[expert].to(device).train()
    if hasattr(net, 'autoencoder'):
        net.autoencoder.eval()
    step = int(snapshot['experts'][expert]['k']) if args.step is None else int(args.step)

    z0, z1, cond = legacy.load_or_build_eval_batch(cfg, net, cache_path, device, args.batch_index, args.seed)
    _ = z1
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

    record = {
        'checkpoint': ckpt,
        'label': args.label or os.path.basename(ckpt),
        'expert': expert,
        'step': step,
        'seed': args.seed,
        'use_ema': not args.use_net,
        'batch_size': int(len(z0)),
        'device': str(device),
        'batch_cache': cache_path,
        'num_trainable_params': int(sum(p.numel() for p in params)),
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
        'formula_status': 'provisional',
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2, sort_keys=True)
    print(json.dumps(record, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
