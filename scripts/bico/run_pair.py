"""Train a BiCo-Flow network pair (A and B) from one shared initialization.

The official AlphaFlow trainer already trains one network with independent
parameters, optimizer and EMA. BiCo-Flow's two experts are therefore trained by
two official trainer invocations, one per network, sharing:

* the same selected official AlphaFlow initialization checkpoint (the released
  B/2 velocity weights, converted for this environment),
* the same training seed,
* the same data loader / time-sampling configuration,
* the same backbone, optimizer, EMA and data.

Only the controlled variable (first the alpha schedule, later explicitly chosen
differences) changes between the two invocations.

Stable experiment layout::

    experiments/bico/<name>/network_A/
    experiments/bico/<name>/network_B/
    experiments/bico/<name>/manifest.json

Run from the repository root on the server, for example::

    python scripts/bico/run_pair.py --pair C0 --steps 400000 --device 0 \
        --init-ckpt experiments/bico/_shared/init-alphaflow-B-2-official.pt

Use ``--only A`` or ``--only B`` to run one expert at a time.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    REPO_ROOT,
    atomic_write_json,
    git_commit,
    init_provenance,
    launch_training,
    sha256_file,
    utc_now,
)

# Stage 1 baseline and Stage 2 confirmatory pairs from the experiment guide.
# A/B are only labels; no capability attribution is assumed for a schedule.
PAIR_ALIASES = {
    'C0': ('bico-orig', 'bico-orig'),
    'E1': ('bico-A1', 'bico-B1'),
    'E2': ('bico-A1', 'bico-B2'),
    'E3': ('bico-A2', 'bico-B2'),
    'E4': ('bico-A3', 'bico-B3'),
}

NETWORK_KEYS = ('A', 'B')


def network_has_snapshots(experiment_dir: Path) -> bool:
    output_dir = experiment_dir / 'output'
    return output_dir.is_dir() and any(output_dir.glob('snapshot-*.pt'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pair', choices=sorted(PAIR_ALIASES), default=None,
                        help='Named pair combination from the experiment guide.')
    parser.add_argument('--network-a', default=None, help='Experiment registry name for network A.')
    parser.add_argument('--network-b', default=None, help='Experiment registry name for network B.')
    parser.add_argument('--name', default=None,
                        help='Pair run name, used for experiments/bico/<name>/. Defaults to --pair.')
    parser.add_argument('--steps', type=int, required=True,
                        help='Target number of successful optimizer updates per network.')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default='0', help='CUDA_VISIBLE_DEVICES for both runs (sequential).')
    parser.add_argument('--init-ckpt', required=True,
                        help='Shared original-AlphaFlow initialization checkpoint for both networks.')
    parser.add_argument('--init-source-commit', default=None,
                        help='Optional source code commit recorded for the initialization checkpoint.')
    parser.add_argument('--only', choices=NETWORK_KEYS, default=None,
                        help='Run only one network of the pair.')
    args = parser.parse_args()

    if args.network_a and args.network_b:
        network_a, network_b = args.network_a, args.network_b
    elif args.pair:
        network_a, network_b = PAIR_ALIASES[args.pair]
    else:
        parser.error('Provide either --pair or both --network-a and --network-b.')

    pair_name = args.name or args.pair
    if not pair_name:
        parser.error('Provide --name when using --network-a/--network-b without --pair.')

    init_path = Path(args.init_ckpt)
    if not init_path.is_absolute():
        init_path = REPO_ROOT / init_path
    init_path = init_path.resolve()
    if not init_path.is_file():
        raise SystemExit(f'Initialization checkpoint does not exist: {init_path}')

    pair_root = REPO_ROOT / 'experiments' / 'bico' / pair_name
    manifest_path = pair_root / 'manifest.json'
    pair_root.mkdir(parents=True, exist_ok=True)
    init_sha = sha256_file(init_path)
    provenance = init_provenance(init_path)

    manifest = None
    if manifest_path.is_file():
        with open(manifest_path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)
        old_a = manifest.get('network_a')
        old_b = manifest.get('network_b')
        if (old_a, old_b) != (network_a, network_b):
            raise SystemExit(
                f'Pair {pair_name!r} already exists with network_a={old_a!r}, network_b={old_b!r}; '
                f'requested {network_a!r}, {network_b!r}. Choose a new --name to avoid mixing runs.'
            )
        if int(manifest.get('seed', args.seed)) != args.seed:
            raise SystemExit(
                f'Pair {pair_name!r} was created with seed={manifest.get("seed")}; '
                f'requested seed={args.seed}. Use the same seed or a new --name.'
            )
        old_init = manifest.get('init_checkpoint')
        if old_init is not None and Path(old_init) != init_path:
            raise SystemExit(
                f'Pair {pair_name!r} was created with initialization {old_init}; '
                f'requested {init_path}. Choose a new --name to avoid mixing initializations.'
            )
        old_sha = manifest.get('init_checkpoint_sha256')
        if old_sha and old_sha != init_sha and any(
                network_has_snapshots(pair_root / f'network_{key}') for key in NETWORK_KEYS):
            raise SystemExit(
                f'Initialization checkpoint {init_path} changed content (sha256 {old_sha} -> {init_sha}) '
                f'after snapshots already existed for {pair_name!r}.'
            )
        previous_steps = int(manifest.get('steps', 0))
        if args.steps < previous_steps:
            print(f'WARNING: requested steps={args.steps} is below the previous target '
                  f'steps={previous_steps}; training will stop at the new target.', flush=True)
    else:
        manifest = {
            'name': pair_name,
            'pair': args.pair,
            'network_a': network_a,
            'network_b': network_b,
            'seed': args.seed,
            'created_at': utc_now(),
            'runs': {},
        }

    manifest.update({
        'network_a': network_a,
        'network_b': network_b,
        'seed': args.seed,
        'steps': args.steps,
        'device': args.device,
        'init_checkpoint': str(init_path),
        'init_checkpoint_sha256': init_sha,
        'init_source_commit': args.init_source_commit,
        'init_provenance': provenance,
        'git_commit': git_commit(),
        'updated_at': utc_now(),
    })
    atomic_write_json(manifest_path, manifest)
    print(f'[{utc_now()}] Initialization: {init_path} (sha256={init_sha})', flush=True)

    network_experiments = {'A': network_a, 'B': network_b}
    keys_to_run = [args.only] if args.only else list(NETWORK_KEYS)

    for network_key in keys_to_run:
        experiment = network_experiments[network_key]
        experiment_dir = pair_root / f'network_{network_key}'
        if (experiment_dir / 'training_cmd.sh').is_file() or network_has_snapshots(experiment_dir):
            action = 'Resuming'
        else:
            action = 'Starting'
        print(f'[{utc_now()}] {action} network {network_key}: {experiment} -> {experiment_dir}', flush=True)

        manifest['runs'].setdefault(network_key, {})
        manifest['runs'][network_key].update({
            'experiment': experiment,
            'experiment_dir': str(experiment_dir),
            'status': 'running',
            'started_at': utc_now(),
            'steps': args.steps,
        })
        atomic_write_json(manifest_path, manifest)
        launch_training(
            experiment=experiment,
            desc=f'bico-{pair_name}-{network_key}',
            experiment_dir=experiment_dir,
            steps=args.steps,
            seed=args.seed,
            init_ckpt=init_path,
            device=args.device,
        )
        manifest['runs'][network_key]['status'] = 'finished'
        manifest['runs'][network_key]['finished_at'] = utc_now()
        atomic_write_json(manifest_path, manifest)

    print(f'[{utc_now()}] Done. Manifest: {manifest_path}', flush=True)


if __name__ == '__main__':
    main()
