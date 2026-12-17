"""Evaluate directional/interval capability of a V3 expert (provisional formulas).

The formulas are the same provisional capability formulas from the previous
crafted evaluator: direction cosine, interval displacement error and split
consistency on a fixed latent/noise batch.  They are diagnostics only; they
have not been adopted as final definitions by the V3 guide.

Usage:
    env/bin/python scripts/bico/eval_capability_v3.py \
        --ckpt <V3 snapshot> --expert A --out <json> --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LEGACY = ROOT / 'scripts' / 'bico' / 'legacy'
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

# The legacy helper imports src.* after fixing sys.path.  Importing it here is
# safe because ROOT is already on sys.path.
import eval_capability as legacy  # noqa: E402

import torch  # noqa: E402
from src.bico.checkpoint import load_bico_snapshot  # noqa: E402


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
    parser.add_argument('--t-grid', default='0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9')
    parser.add_argument('--delta-t-values', default='0.05,0.1,0.2,0.3,0.5,0.7,0.9')
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt = os.path.abspath(args.ckpt)
    out_path = os.path.abspath(args.out)
    cache_path = args.batch_cache or os.path.join(os.path.dirname(out_path), 'eval_batch.pt')
    nets, cfg, _snapshot = load_bico_snapshot(ckpt, device=device, use_ema=not args.use_net)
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
    net = nets[expert].to(device).eval()

    z0, z1, cond = legacy.load_or_build_eval_batch(cfg, net, cache_path, device, args.batch_index, args.seed)
    t_values = [float(x) for x in args.t_grid.split(',') if x.strip()]
    delta_t_values = [float(x) for x in args.delta_t_values.split(',') if x.strip()]
    results = legacy.evaluate(net, z0, z1, cond, t_values, delta_t_values)
    results.update({
        'checkpoint': ckpt,
        'label': args.label or os.path.basename(ckpt),
        'expert': expert,
        'use_ema': not args.use_net,
        'batch_cache': cache_path,
        'seed': args.seed,
        'device': str(device),
        'formula_status': 'provisional',
    })
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, sort_keys=True)
    print(f'Wrote capability report to {out_path}', flush=True)
    for delta_t in delta_t_values:
        entry = results['delta_t'].get(str(delta_t))
        if not entry:
            continue
        print(f"expert={expert} delta_t={delta_t:.2f} positions={entry['num_positions']} "
              f"cos={entry['direction_cosine']['mean']} "
              f"E_I={entry['interval_displacement_error']['mean']} "
              f"E_C={entry['split_consistency_error']['mean']}", flush=True)


if __name__ == '__main__':
    main()
