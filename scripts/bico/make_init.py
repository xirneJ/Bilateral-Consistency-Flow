"""Create a shared initial snapshot for a BiCo-Flow network pair.

Both BiCo-Flow networks must start from exactly the same parameters and EMA.
This script constructs the model from an experiment registry entry and saves
the standard training snapshot format understood by ``src.train``.  The two
networks can then start from this file through
``training.resume.on_start_ckpt_path``.

The script is run on the training server from the repository root, e.g.::

    python scripts/bico/make_init.py \
        --experiment bico-base \
        --output experiments/bico/_shared/init-seed1-<git>.pt

If a small LDM latent-statistics file exists under
``experiments/bico/_shared/ldm_stats.pt`` (or is passed explicitly), the
``autoencoder_mean`` / ``autoencoder_var`` buffers are copied from it.  This
keeps both networks and the existing AlphaFlow-X baseline on exactly the same
latent normalization.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The AlphaFlow VAE is initialized from a locally cached Hugging Face model.
# Force offline mode before any HF/transformers module is imported; otherwise
# from_pretrained may block on a network HEAD request on an offline server.
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
try:
    import yaml
    _user_cfg_path = REPO_ROOT / 'configs' / 'env' / 'user.yaml'
    if _user_cfg_path.is_file():
        _user_cfg = yaml.safe_load(_user_cfg_path.read_text(encoding='utf-8')) or {}
        _cache_dir = _user_cfg.get('cache_dir')
        if _cache_dir:
            os.environ.setdefault('HF_HOME', os.path.join(str(_cache_dir), 'huggingface'))
            os.environ.setdefault('TORCH_HOME', os.path.join(str(_cache_dir), 'torch'))
except Exception:  # pylint: disable=broad-except
    pass


def build_cfg(experiment: str, extra_overrides: list[str]):
    # compute_overrides expects paths relative to the repository root.
    os.chdir(REPO_ROOT)
    from infra.launch import compute_overrides

    overrides = compute_overrides(experiment, extra_overrides)
    from hydra import compose, initialize_config_dir
    from src.structs import EasyDict

    with initialize_config_dir(config_dir=str(REPO_ROOT / 'configs'), version_base=None):
        cfg = compose(config_name='train.yaml', overrides=overrides)
    # Resolve the same _target_ entries that infra/launch.py resolves before
    # constructing the model (e.g. dataset.resolution_str and the experiment
    # name). This must happen while cfg is still an OmegaConf DictConfig;
    # recursive_instantiate does not descend into plain dicts/EasyDicts.
    from infra.utils import recursive_instantiate
    recursive_instantiate(cfg)
    return EasyDict.init_recursively(cfg)


def load_stats_buffers(stats_path: str) -> dict:
    state = torch.load(stats_path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and isinstance(state.get('net'), dict):
        state = state['net']
    if not isinstance(state, dict):
        raise TypeError(f'Unsupported stats file format: {type(state)}')
    required = ('autoencoder_mean', 'autoencoder_var')
    missing = [key for key in required if key not in state]
    if missing:
        raise KeyError(f'Stats file {stats_path} is missing buffers: {missing}')
    selected = {key: state[key] for key in required}
    if 'are_ldm_stats_inited' in state:
        selected['are_ldm_stats_inited'] = state['are_ldm_stats_inited']
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', default='bico-base',
                        help='Experiment registry name whose model configuration is used.')
    parser.add_argument('--output', required=True, help='Output snapshot path (.pt).')
    parser.add_argument('--seed', type=int, default=None,
                        help='Override training.seed for model initialization.')
    parser.add_argument('--stats-from-ckpt', default=None,
                        help='Optional full training snapshot or small LDM stats file to copy '
                             'autoencoder_mean/autoencoder_var from.')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    output_path = Path(args.output).expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f'Refusing to overwrite existing init snapshot: {output_path}')

    extra_overrides = []
    if args.seed is not None:
        extra_overrides.append(f'training.seed={args.seed}')

    cfg = build_cfg(args.experiment, extra_overrides)
    seed = int(cfg.training.seed)

    # Mirror the trainer's world_size=1 seeding as closely as possible.
    np.random.seed(seed % (1 << 31))
    torch.manual_seed(int(np.random.randint(1 << 31)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    from src.training import network_utils

    net = network_utils.instantiate_network_from_cfg(cfg)
    ema = copy.deepcopy(net).eval().requires_grad_(False)

    project_path = str(cfg.env.project_path)
    default_stats = os.path.join(project_path, 'experiments', 'bico', '_shared', 'ldm_stats.pt')
    stats_path = args.stats_from_ckpt or default_stats
    stats_source = None
    if stats_path and os.path.isfile(stats_path):
        buffers = load_stats_buffers(stats_path)
        with torch.no_grad():
            for module in (net, ema):
                for name, value in buffers.items():
                    target = getattr(module, name)
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
                if 'are_ldm_stats_inited' in buffers:
                    getattr(module, 'are_ldm_stats_inited').fill_(1.0)
        stats_source = stats_path
        print(f'Copied LDM latent stats from {stats_path}', flush=True)
    else:
        print(f'No LDM stats file found at {stats_path}; '
              'latent statistics will be estimated by the trainer.', flush=True)

    num_params = sum(p.numel() for p in net.parameters())
    num_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    snapshot = {
        'net': net.state_dict(),
        'ema': ema.state_dict(),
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

    summary = {
        'output': str(output_path),
        'experiment': args.experiment,
        'seed': seed,
        'num_params': num_params,
        'num_trainable_params': num_trainable,
        'stats_source': stats_source,
        'size_gb': round(output_path.stat().st_size / 2**30, 3),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
