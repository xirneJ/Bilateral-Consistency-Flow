"""Run provisional capability and component-gradient diagnostics for both experts.

The capability reports are candidate Stage-3 formulas and remain provisional
until the output parameterization, time direction and trajectory definition
have been verified against the selected original AlphaFlow model. This is a
thin orchestration layer over ``eval_capability.py`` and
``eval_component_grads.py``. It locates the matching step for network A and
network B, uses one shared fixed batch cache, and writes a side-by-side JSON
summary under ``experiments/bico/<pair>/evals/stepNNNNNNNN/``.

Use ``--device cpu`` (the default) to keep evaluation off the training GPU; the
child processes are then started with CUDA hidden so autocast is not enabled on
a CPU device. Use ``--device cuda`` to evaluate on a GPU when it is free.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pair-name', required=True, help='Directory name under experiments/bico/.')
    parser.add_argument('--step', type=int, default=None,
                        help='Checkpoint step common to both networks; defaults to each network\'s latest.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--batch-cache', default=None)
    parser.add_argument('--t-grid', default='0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9')
    parser.add_argument('--delta-t-values', default='0.05,0.1,0.2,0.3,0.5,0.7,0.9')
    parser.add_argument('--use-net-for-capability', action='store_true',
                        help='Evaluate raw network weights instead of EMA for capability metrics.')
    parser.add_argument('--capability', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--grads', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--out-dir', default=None)
    return parser.parse_args()


def latest_step(ckpt_dir: Path) -> int | None:
    steps = []
    for path in ckpt_dir.glob('snapshot-*.pt'):
        match = re.search(r'snapshot-(\d+)\.pt$', path.name)
        if match:
            steps.append(int(match.group(1)))
    return max(steps) if steps else None


def file_for_step(ckpt_dir: Path, step: int) -> Path | None:
    path = ckpt_dir / f'snapshot-{step:08d}.pt'
    return path if path.is_file() else None


def child_env(device: str) -> dict:
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env.setdefault('HF_HUB_OFFLINE', '1')
    env.setdefault('TRANSFORMERS_OFFLINE', '1')
    env.setdefault('HF_DATASETS_OFFLINE', '1')
    if device == 'cpu':
        # Hide GPUs so torch.cuda.is_available() is false in the child and
        # maybe_autocast() does not try to use CUDA autocast on CPU tensors.
        env['CUDA_VISIBLE_DEVICES'] = ''
        env.setdefault('OMP_NUM_THREADS', '8')
        env.setdefault('MKL_NUM_THREADS', '8')
    return env


def run_logged(cmd: list[str], log_path: Path, env: dict) -> None:
    print(f'+ {" ".join(cmd)}', flush=True)
    with open(log_path, 'w', encoding='utf-8') as log_file:
        result = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        tail = '\n'.join(log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-30:])
        raise SystemExit(f'Command failed with exit code {result.returncode}. Log: {log_path}\n{tail}')


def read_last_metrics(path: Path, max_step: int | None) -> dict | None:
    if not path.is_file():
        return None
    last = None
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if max_step is not None and int(record.get('global_step', -1)) > max_step:
                continue
            last = record
    return last


def main():
    args = parse_args()
    pair_dir = REPO_ROOT / 'experiments' / 'bico' / args.pair_name
    if not pair_dir.is_dir():
        raise SystemExit(f'Pair directory does not exist: {pair_dir}')

    ckpt_dirs = {key: pair_dir / f'network_{key}' / 'output' for key in ('A', 'B')}
    if args.step is None:
        steps = {key: latest_step(path) for key, path in ckpt_dirs.items()}
        if any(step is None for step in steps.values()):
            raise SystemExit(f'Could not find snapshots for both networks: {steps}')
        step = min(steps.values())
    else:
        step = args.step
    checkpoints = {}
    for key, path in ckpt_dirs.items():
        ckpt = file_for_step(path, step)
        if ckpt is None:
            raise SystemExit(f'Missing checkpoint for network {key} at step {step}: {path}')
        checkpoints[key] = ckpt

    out_dir = Path(args.out_dir) if args.out_dir else pair_dir / 'evals' / f'step{step:08d}'
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.batch_cache) if args.batch_cache else REPO_ROOT / 'experiments' / 'bico' / '_shared' / 'eval_batch.pt'
    env = child_env(args.device)

    summary = {
        'pair_name': args.pair_name,
        'step': int(step),
        'device': args.device,
        'seed': args.seed,
        'checkpoints': {key: str(path) for key, path in checkpoints.items()},
        'batch_cache': str(cache),
        'outputs': {},
    }
    manifest_path = pair_dir / 'manifest.json'
    if manifest_path.is_file():
        with open(manifest_path, 'r', encoding='utf-8') as f:
            summary['manifest'] = json.load(f)

    for key in ('A', 'B'):
        net_out = out_dir / f'capability_{key}.json'
        net_grad_out = out_dir / f'grads_{key}.json'
        if args.capability:
            cmd = [
                sys.executable, str(REPO_ROOT / 'scripts' / 'bico' / 'eval_capability.py'),
                '--ckpt', str(checkpoints[key]),
                '--out', str(net_out),
                '--label', f'{args.pair_name}-{key}',
                '--device', args.device,
                '--batch-cache', str(cache),
                '--seed', str(args.seed),
                '--t-grid', args.t_grid,
                '--delta-t-values', args.delta_t_values,
            ]
            if args.use_net_for_capability:
                cmd.append('--use-net')
            run_logged(cmd, out_dir / f'capability_{key}.log', env)
        if args.grads:
            cmd = [
                sys.executable, str(REPO_ROOT / 'scripts' / 'bico' / 'eval_component_grads.py'),
                '--ckpt', str(checkpoints[key]),
                '--out', str(net_grad_out),
                '--label', f'{args.pair_name}-{key}',
                '--device', args.device,
                '--batch-cache', str(cache),
                '--seed', str(args.seed),
                '--step', str(step),
            ]
            run_logged(cmd, out_dir / f'grads_{key}.log', env)

    capability = {}
    grads = {}
    for key in ('A', 'B'):
        cap_path = out_dir / f'capability_{key}.json'
        grad_path = out_dir / f'grads_{key}.json'
        if args.capability and cap_path.is_file():
            capability[key] = json.loads(cap_path.read_text(encoding='utf-8'))
        if args.grads and grad_path.is_file():
            grads[key] = json.loads(grad_path.read_text(encoding='utf-8'))

    summary['outputs'] = {
        'capability_A': str(out_dir / 'capability_A.json'),
        'capability_B': str(out_dir / 'capability_B.json'),
        'grads_A': str(out_dir / 'grads_A.json'),
        'grads_B': str(out_dir / 'grads_B.json'),
    }

    if capability:
        comparison = {}
        if len(capability) == 2:
            a_dts = capability['A'].get('delta_t', {})
            b_dts = capability['B'].get('delta_t', {})
            for dt in sorted(set(a_dts) & set(b_dts), key=lambda x: float(x)):
                entry = {'A': {}, 'B': {}, 'A_minus_B': {}}
                for metric in ('direction_cosine', 'interval_displacement_error',
                               'split_consistency_error', 'split_consistency_relative_error'):
                    a_mean = a_dts[dt].get(metric, {}).get('mean')
                    b_mean = b_dts[dt].get(metric, {}).get('mean')
                    entry['A'][metric] = a_mean
                    entry['B'][metric] = b_mean
                    entry['A_minus_B'][metric] = None if a_mean is None or b_mean is None else a_mean - b_mean
                comparison[dt] = entry
        summary['capability_comparison'] = comparison

    if grads:
        comparison = {}
        for field in ('loss_total', 'loss_tfm', 'loss_tc', 'alpha', 'grad_norm_tfm',
                      'grad_norm_tc', 'grad_norm_tfm_plus_tc', 'grad_cosine_tfm_tc'):
            a = grads.get('A', {}).get(field)
            b = grads.get('B', {}).get(field)
            comparison[field] = {'A': a, 'B': b}
        summary['grad_comparison'] = comparison

    training_metrics = {}
    for key in ('A', 'B'):
        metrics = read_last_metrics(ckpt_dirs[key] / 'metrics.jsonl', step)
        if metrics is not None:
            training_metrics[key] = metrics
    summary['training_metrics'] = training_metrics

    summary_path = out_dir / 'pair_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f'Wrote pair summary to {summary_path}', flush=True)


if __name__ == '__main__':
    main()
