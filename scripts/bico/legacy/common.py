"""Shared helpers for BiCo-Flow experiment launchers.

These helpers intentionally contain no model math. They only make experiment
launches reproducible: stable experiment paths, shared environment settings,
checkpoint hashing and manifests.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def git_commit() -> str:
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, text=True).strip()
    except Exception:  # pylint: disable=broad-except
        return 'nogit'


def sha256_file(path: os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def base_env() -> dict:
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    # The VAE backbone uses a cached diffusers model. Keep training offline so
    # it never waits on a remote Hugging Face HEAD check.
    env.setdefault('HF_HUB_OFFLINE', '1')
    env.setdefault('TRANSFORMERS_OFFLINE', '1')
    env.setdefault('HF_DATASETS_OFFLINE', '1')
    # infra/launch.py is executed as a script, so Python puts .../infra rather
    # than the repository root on sys.path.
    repo_root = str(REPO_ROOT)
    old_pythonpath = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = repo_root if not old_pythonpath else f'{repo_root}:{old_pythonpath}'
    return env


def run_command(cmd: list[str], env: dict, what: str) -> None:
    print(f'[{utc_now()}] {what}', flush=True)
    print('+ ' + ' '.join(shlex.quote(str(c)) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


def launch_training(experiment: str, desc: str, experiment_dir: Path, steps: int,
                    seed: int, init_ckpt: os.PathLike | None, device: str,
                    extra_overrides: list[str] | None = None) -> None:
    env = base_env()
    env['CUDA_VISIBLE_DEVICES'] = device
    cmd = [
        sys.executable, str(REPO_ROOT / 'infra' / 'launch.py'), experiment,
        f'desc={desc}',
        f'experiment_dir={experiment_dir}',
        'quiet_launch=true',
        'ignore_uncommited_changes=true',
        'wandb.enabled=false',
        f'training.seed={seed}',
        f'training.max_steps={steps}',
    ]
    if init_ckpt is not None:
        cmd.append(f'training.resume.on_start_ckpt_path={init_ckpt}')
    if extra_overrides:
        cmd.extend(extra_overrides)
    run_command(cmd, env, f'Training {desc}')


def init_provenance(init_ckpt: os.PathLike | None) -> dict | None:
    if init_ckpt is None:
        return None
    path = Path(str(init_ckpt) + '.provenance.json')
    if not path.is_file():
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
