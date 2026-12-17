"""Train one AlphaFlow/BiCo-Flow network with a stable, recorded run layout.

This launcher is used for the mandatory Stage-1 single-network Uniform control
and can also be used for the Stage-0 official-sampling reference run. It uses
the official AlphaFlow trainer; it does not implement any model math itself.

For the matched Stage-1 control, use the same ``--init-ckpt`` and ``--seed`` as
``run_pair.py --pair C0``. For a from-scratch run, pass ``--from-scratch``
instead of an initialization checkpoint.

Stable layout::

    experiments/bico/<name>/output/
    experiments/bico/<name>/manifest.json

Example (Stage-1 single-network Uniform control)::

    python scripts/bico/run_single.py --experiment bico-orig \
        --name stage1-single-uniform \
        --init-ckpt experiments/bico/_shared/init-alphaflow-B-2-official.pt \
        --steps 400000 --device 0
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


def output_has_snapshots(experiment_dir: Path) -> bool:
    output_dir = experiment_dir / 'output'
    return output_dir.is_dir() and any(output_dir.glob('snapshot-*.pt'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiment', default='bico-orig',
                        help='Experiment registry name (default: bico-orig, the Uniform baseline).')
    parser.add_argument('--name', required=True,
                        help='Stable run name, used for experiments/bico/<name>/.')
    parser.add_argument('--steps', type=int, required=True,
                        help='Target number of successful optimizer updates.')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default='0', help='CUDA_VISIBLE_DEVICES.')
    parser.add_argument('--init-ckpt', default=None,
                        help='Initialization checkpoint. Required unless --from-scratch is used.')
    parser.add_argument('--from-scratch', action='store_true',
                        help='Train from the official random initialization instead of a checkpoint.')
    parser.add_argument('--init-source-commit', default=None,
                        help='Optional source code commit recorded for the initialization checkpoint.')
    args = parser.parse_args()

    if bool(args.init_ckpt) == bool(args.from_scratch):
        parser.error('Pass exactly one of --init-ckpt PATH or --from-scratch.')

    init_path = Path(args.init_ckpt) if args.init_ckpt else None
    if init_path is not None:
        if not init_path.is_absolute():
            init_path = REPO_ROOT / init_path
        init_path = init_path.resolve()
        if not init_path.is_file():
            raise SystemExit(f'Initialization checkpoint does not exist: {init_path}')
    init_sha = sha256_file(init_path) if init_path is not None else None
    provenance = init_provenance(init_path)

    run_root = REPO_ROOT / 'experiments' / 'bico' / args.name
    # The manifest lives in the run root, while the actual experiment dir is a
    # child. launch.py treats an existing experiment_dir as an overwrite prompt
    # (it is not yet a resumable experiment), so do not pre-create it.
    experiment_dir = run_root / 'single'
    manifest_path = run_root / 'manifest.json'
    run_root.mkdir(parents=True, exist_ok=True)

    # Record these before any overwrite so a pre-existing manifest cannot be
    # silently replaced with a different experiment or initialization.
    manifest = None
    if manifest_path.is_file():
        with open(manifest_path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)
        if manifest.get('kind', 'single') != 'single':
            raise SystemExit(f'Run {args.name!r} is not a single-network run (kind={manifest.get("kind")!r}).')
        if manifest.get('experiment') != args.experiment:
            raise SystemExit(
                f'Run {args.name!r} already uses experiment {manifest.get("experiment")!r}; '
                f'requested {args.experiment!r}. Choose a new --name.'
            )
        if int(manifest.get('seed', args.seed)) != args.seed:
            raise SystemExit(
                f'Run {args.name!r} was created with seed={manifest.get("seed")}; '
                f'requested seed={args.seed}. Use the same seed or a new --name.'
            )
        old_init = manifest.get('init_checkpoint')
        if (old_init is None) != (init_path is None) or (old_init is not None and Path(old_init) != init_path):
            raise SystemExit(
                f'Run {args.name!r} already uses init {old_init!r}; requested {str(init_path) if init_path else "from-scratch"!r}. '
                f'Choose a new --name to avoid mixing initializations.'
            )
        old_sha = manifest.get('init_checkpoint_sha256')
        if old_sha and init_sha and old_sha != init_sha and output_has_snapshots(experiment_dir):
            raise SystemExit(
                f'Initialization checkpoint {init_path} changed content (sha256 {old_sha} -> {init_sha}) '
                f'after snapshots already existed for {args.name!r}.'
            )
    else:
        manifest = {
            'kind': 'single',
            'name': args.name,
            'experiment': args.experiment,
            'seed': args.seed,
            'created_at': utc_now(),
        }

    manifest.update({
        'experiment': args.experiment,
        'experiment_dir': str(experiment_dir),
        'steps': args.steps,
        'device': args.device,
        'init_checkpoint': str(init_path) if init_path is not None else None,
        'init_checkpoint_sha256': init_sha,
        'init_source_commit': args.init_source_commit,
        'init_provenance': provenance,
        'git_commit': git_commit(),
        'updated_at': utc_now(),
    })
    atomic_write_json(manifest_path, manifest)
    action = 'Resuming' if output_has_snapshots(experiment_dir) else 'Starting'
    print(f'[{utc_now()}] {action} {args.name}: {args.experiment} -> {experiment_dir}', flush=True)

    launch_training(
        experiment=args.experiment,
        desc=f'bico-{args.name}',
        experiment_dir=experiment_dir,
        steps=args.steps,
        seed=args.seed,
        init_ckpt=init_path,
        device=args.device,
    )
    manifest['status'] = 'finished'
    manifest['finished_at'] = utc_now()
    atomic_write_json(manifest_path, manifest)
    print(f'[{utc_now()}] Done. Manifest: {manifest_path}', flush=True)


if __name__ == '__main__':
    main()
