"""Convert the selected original AlphaFlow-B/2 checkpoint into a shared init.

The selected source is the official released AlphaFlow-B/2 velocity checkpoint
converted to net/ema weights (``alphaflow-B-2-finetune-init.pt`` on the
training server).  This script verifies that it is the original AlphaFlow
parameterization, compares its model configuration with the selected official
config in this repository, and writes a standard training snapshot with this
repository's current configuration and a step-0 training state.

The source checkpoint, source cfg git hash, source hashes and our code commit
are recorded next to the output in ``<output>.provenance.json``.  Both BiCo-Flow
experts and the matched Stage-1 single-network control must use this same file.

Run on the server from the repository root, for example::

    python scripts/bico/prepare_init_from_official.py \
        --source /data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt \
        --experiment bico-official \
        --output experiments/bico/_shared/init-alphaflow-B-2-official.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import REPO_ROOT, atomic_write_json, git_commit, sha256_file, utc_now  # noqa: E402

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_cfg(experiment: str):
    """Compose the resolved experiment configuration (same path as training)."""
    os.chdir(REPO_ROOT)
    from infra.launch import compute_overrides

    overrides = compute_overrides(experiment, [])
    from hydra import compose, initialize_config_dir
    from src.structs import EasyDict

    with initialize_config_dir(config_dir=str(REPO_ROOT / 'configs'), version_base=None):
        cfg = compose(config_name='train.yaml', overrides=overrides)
    # Resolve the _target_ entries that the trainer also resolves before
    # constructing the model. This must happen while cfg is an OmegaConf
    # DictConfig (recursive_instantiate does not descend into plain dicts).
    from infra.utils import recursive_instantiate
    recursive_instantiate(cfg)
    return EasyDict.init_recursively(cfg)


def _get_model_value(model, *keys, default=None):
    cur = model
    for key in keys:
        if isinstance(cur, dict):
            if key not in cur:
                return default
            cur = cur[key]
        else:
            if not hasattr(cur, key):
                return default
            cur = getattr(cur, key)
    return cur


def _compare_sampling_fields(source_cfg, cfg, mismatches: list[str]) -> None:
    """Verify that the selected official config keeps the source sampling."""
    paths = [
        ('loss', 'time_sampling_fm'),
        ('loss', 'distrib_t_t_next_mf', 'time_sampling_mf_t'),
        ('loss', 'distrib_t_t_next_mf', 'time_sampling_mf_t_next'),
    ]
    sampling_fields = ('timestep_distrib_type', 'scale', 'location', 'eps', 'min', 'max')
    for path in paths:
        for field in sampling_fields:
            src_value = _get_model_value(source_cfg, *path, field)
            cur_value = _get_model_value(cfg, *path, field)
            if src_value is None and cur_value is None:
                continue
            if src_value is None or cur_value is None or str(src_value) != str(cur_value):
                mismatches.append(
                    f'{"/".join(path)}/{field}: source={src_value!r}, current={cur_value!r}'
                )
    alpha_fields = (
        'scheduler', 'initial_value', 'end_value', 'change_init_steps',
        'change_end_steps', 'clamp_value', 'gamma', 'discrete_training',
    )
    for field in alpha_fields:
        src_value = _get_model_value(source_cfg, 'loss', 'alpha', field)
        cur_value = _get_model_value(cfg, 'loss', 'alpha', field)
        if src_value is None and cur_value is None:
            continue
        if src_value is None or cur_value is None or str(src_value) != str(cur_value):
            mismatches.append(f'loss/alpha/{field}: source={src_value!r}, current={cur_value!r}')
    for field in ('scheduler', 'initial_value', 'end_value', 'change_init_steps', 'change_end_steps'):
        src_value = _get_model_value(source_cfg, 'loss', 'ratio_fm', field)
        cur_value = _get_model_value(cfg, 'loss', 'ratio_fm', field)
        if src_value is None and cur_value is None:
            continue
        if src_value is None or cur_value is None or str(src_value) != str(cur_value):
            mismatches.append(f'loss/ratio_fm/{field}: source={src_value!r}, current={cur_value!r}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True, help='Official AlphaFlow-B/2 velocity checkpoint (net/ema/cfg).')
    parser.add_argument('--experiment', default='bico-official',
                        help='Experiment registry entry whose current cfg is stored in the wrapper.')
    parser.add_argument('--output', default='experiments/bico/_shared/init-alphaflow-B-2-official.pt',
                        help='Output init snapshot path (relative to the repository root).')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    source_path = Path(args.source)
    if not source_path.is_absolute():
        source_path = REPO_ROOT / source_path
    source_path = source_path.resolve()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    if not source_path.is_file():
        raise SystemExit(f'Source checkpoint not found: {source_path}')
    if output_path.exists() and not args.overwrite:
        raise SystemExit(f'Output already exists (use --overwrite to replace): {output_path}')

    cfg = build_cfg(args.experiment)
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    if not isinstance(source, dict) or 'net' not in source or 'ema' not in source:
        raise SystemExit(f'Source checkpoint does not contain net/ema: {source_path}')
    source_cfg = source.get('cfg')
    if source_cfg is None:
        raise SystemExit('Source checkpoint has no cfg; cannot verify its model provenance.')

    source_model = source_cfg.get('model', {}) if isinstance(source_cfg, dict) else source_cfg.model
    current_model = cfg.model
    required_model_fields = [
        'target_class', 'backbone_target_class', 'arch', 'precond', 'num_blocks',
        'dim', 'num_heads', 'label_dropout',
    ]
    mismatches = []
    for field in required_model_fields:
        src_value = _get_model_value(source_model, field)
        cur_value = _get_model_value(current_model, field)
        if str(src_value) != str(cur_value):
            mismatches.append(f'{field}: source={src_value!r}, current={cur_value!r}')
    src_tokenizer = _get_model_value(source_model, 'tokenizer', 'resolution')
    cur_tokenizer = _get_model_value(current_model, 'tokenizer', 'resolution')
    if str(src_tokenizer) != str(cur_tokenizer):
        mismatches.append(f'tokenizer.resolution: source={src_tokenizer!r}, current={cur_tokenizer!r}')
    if source_cfg.get('dataset', {}).get('resolution') != cfg.dataset.resolution:
        mismatches.append(
            f'dataset.resolution: source={source_cfg.get("dataset", {}).get("resolution")!r}, '
            f'current={cfg.dataset.resolution!r}'
        )
    if str(_get_model_value(source_model, 'precond')) != 'alphaflow':
        raise SystemExit(
            f'Source checkpoint is not an original AlphaFlow velocity model '
            f'(precond={_get_model_value(source_model, "precond")!r}).'
        )
    _compare_sampling_fields(source_cfg, cfg, mismatches)
    if mismatches:
        raise SystemExit('Model/sampling configuration mismatch between source checkpoint and selected config:\n  '
                         + '\n  '.join(mismatches))

    for module_name in ('net', 'ema'):
        state = source[module_name]
        for key in ('autoencoder_mean', 'autoencoder_var', 'are_ldm_stats_inited'):
            if key not in state:
                raise SystemExit(
                    f'Source {module_name} state is missing {key!r}; expected the official LDM '
                    'latent-statistics buffers in the released checkpoint.'
                )

    snapshot = {
        'net': source['net'],
        'ema': source['ema'],
        'lr_scheduler': None,
        'grad_scaler': None,
        'optimizer': None,
        'cfg': cfg.to_dict(),
        'stats': {
            'cur_nimg': 0,
            'cur_tick': 0,
            'cur_step': 0,
            'best_metric_value': float('inf'),
            'best_metric_step': 0,
            'best_metric_nimg': 0,
            'snapshot_descs': {},
            'is_first_tick_after_launch': True,
            'done': False,
            'start_time': time.time(),
        },
        'dataloader': None,
        'ddp_consistency_checks': {},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + '.tmp')
    torch.save(snapshot, tmp_path)
    os.replace(tmp_path, output_path)

    source_sha = sha256_file(source_path)
    output_sha = sha256_file(output_path)
    provenance = {
        'created_at': utc_now(),
        'source_checkpoint': str(source_path),
        'source_checkpoint_sha256': source_sha,
        'source_cfg_git_hash': source_cfg.get('git_hash'),
        'source_cfg_desc': source_cfg.get('desc'),
        'source_git_uncommited_changes_desc': source_cfg.get('git_uncommited_changes_desc'),
        'source_model': {
            'target_class': _get_model_value(source_model, 'target_class'),
            'backbone_target_class': _get_model_value(source_model, 'backbone_target_class'),
            'arch': _get_model_value(source_model, 'arch'),
            'precond': _get_model_value(source_model, 'precond'),
            'num_blocks': _get_model_value(source_model, 'num_blocks'),
            'dim': _get_model_value(source_model, 'dim'),
            'num_heads': _get_model_value(source_model, 'num_heads'),
            'tokenizer_resolution': _get_model_value(source_model, 'tokenizer', 'resolution'),
            'label_dropout': _get_model_value(source_model, 'label_dropout'),
            'is_lgm': _get_model_value(source_model, 'is_lgm'),
            'use_precomputed_latents': _get_model_value(source_model, 'use_precomputed_latents'),
        },
        'selected_experiment': args.experiment,
        'selected_code_commit': git_commit(),
        'output': str(output_path),
        'output_sha256': output_sha,
        'output_size_bytes': output_path.stat().st_size,
        'source_time_sampling_fm': source_cfg.get('loss', {}).get('time_sampling_fm'),
        'source_time_sampling_mf_t_t_next': source_cfg.get('loss', {}).get('distrib_t_t_next_mf'),
        'source_alpha': source_cfg.get('loss', {}).get('alpha'),
    }
    atomic_write_json(Path(str(output_path) + '.provenance.json'), provenance)

    print(json.dumps({
        'output': str(output_path),
        'output_sha256': output_sha,
        'output_size_gb': round(output_path.stat().st_size / 2**30, 3),
        'source_checkpoint': str(source_path),
        'source_checkpoint_sha256': source_sha,
        'source_cfg_git_hash': provenance['source_cfg_git_hash'],
        'source_cfg_desc': provenance['source_cfg_desc'],
        'source_model': provenance['source_model'],
        'selected_experiment': args.experiment,
        'selected_code_commit': provenance['selected_code_commit'],
        'provenance': str(output_path) + '.provenance.json',
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
