#!/usr/bin/env python
"""Summarize completed or running V3 BiCo-Flow experiments.

Only reads experiment_config.yaml, bico_logs/*.jsonl and the output directory.
It does not import training code and does not run on a GPU.

Example:
    python scripts/bico/summarize_v3_runs.py \
        experiments/0005-* experiments/0006-*
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import yaml


def scan_log_health(expert_path: Path, global_path: Path) -> dict[str, Any]:
    """Scan all metric records for finiteness and per-expert K continuity."""
    update_count = 0
    nonfinite_count = 0
    nonfinite_examples: list[dict[str, Any]] = []
    last_k: dict[str, int] = {}
    k_sequence_ok = True
    global_events = 0
    n_sampled_monotonic = True
    last_n = -1

    if expert_path.is_file():
        with open(expert_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                event = json.loads(line)
                if event.get('event') != 'update':
                    continue
                update_count += 1
                name = event.get('expert')
                k = int(event.get('k', 0))
                if name not in last_k:
                    # A fresh record can start at K>0 when it was created by a
                    # G-extension run that resumed from an earlier snapshot.
                    last_k[name] = k
                elif k != last_k[name] + 1:
                    k_sequence_ok = False
                    last_k[name] = k
                else:
                    last_k[name] = k
                for field in ('loss_total', 'loss_tfm', 'loss_tc', 'grad_norm', 'lr', 'alpha'):
                    value = event.get(field)
                    if value is None:
                        continue
                    try:
                        finite = math.isfinite(float(value))
                    except (TypeError, ValueError):
                        finite = False
                    if not finite:
                        nonfinite_count += 1
                        if len(nonfinite_examples) < 5:
                            nonfinite_examples.append({
                                'expert': name, 'k': k, 'field': field, 'value': value,
                            })

    if global_path.is_file():
        with open(global_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                event = json.loads(line)
                if event.get('event') not in ('global', 'run_end'):
                    continue
                global_events += 1
                value = event.get('n_sampled')
                if value is not None:
                    try:
                        n = int(value)
                    except (TypeError, ValueError):
                        n_sampled_monotonic = False
                    else:
                        if n < last_n:
                            n_sampled_monotonic = False
                        last_n = n

    return {
        'update_events': update_count,
        'global_events': global_events,
        'nonfinite_metric_values': nonfinite_count,
        'nonfinite_examples': nonfinite_examples,
        'k_sequence_ok': k_sequence_ok,
        'final_k_from_updates': last_k,
        'n_sampled_monotonic': n_sampled_monotonic,
    }


def read_last_event(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    last = None
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                last = json.loads(line)
    return last


def find_run_end(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    found = None
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            if event.get('event') == 'run_end':
                found = event
    return found


def find_snapshots(output_dir: Path) -> list[Path]:
    if not output_dir.is_dir():
        return []
    snapshots = sorted(
        output_dir.glob('bico-snapshot-*.pt'),
        key=lambda p: int(p.stem.rsplit('-', 1)[-1]) if p.stem.rsplit('-', 1)[-1].isdigit() else -1,
    )
    return snapshots


def load_cfg(experiment_dir: Path) -> dict[str, Any]:
    cfg_path = experiment_dir / 'experiment_config.yaml'
    if not cfg_path.is_file():
        return {}
    with open(cfg_path, 'r', encoding='utf-8') as f:
        try:
            return yaml.safe_load(f) or {}
        except yaml.YAMLError:
            # OmegaConf's tagged values are not always safe-loadable by PyYAML;
            # the log records still carry the execution values.
            return {}


def summarize(experiment_dir: Path) -> dict[str, Any]:
    output = experiment_dir / 'output'
    global_path = output / 'bico_logs' / 'global_metrics.jsonl'
    expert_path = output / 'bico_logs' / 'expert_metrics.jsonl'
    cfg = load_cfg(experiment_dir)
    bico = cfg.get('bico') or {}
    run_end = find_run_end(global_path)
    last_global = read_last_event(global_path)
    last_expert = read_last_event(expert_path)
    event = run_end or last_global or {}
    snapshots = find_snapshots(output)
    latest = output / 'bico-latest.txt'
    latest_text = latest.read_text(encoding='utf-8').strip() if latest.is_file() else None

    routed = event.get('routed') or {}
    discarded = event.get('discarded') or {}
    k = event.get('k') or {}
    buffer_len = event.get('buffer_len') or {}
    p_a = event.get('p_a_actual')
    p_b = event.get('p_b_actual')
    p_a_theory = event.get('p_a_theory')
    n_sampled = event.get('n_sampled')
    # The final run_end carries P_A/P_B, but periodic global records do not.
    # While a run is still active, derive the current route fraction so a
    # summary of a running experiment is still meaningful.
    if p_a is None and n_sampled and 'A' in routed:
        p_a = float(routed['A']) / float(n_sampled)
    if p_b is None and n_sampled and 'B' in routed:
        p_b = float(routed['B']) / float(n_sampled)
    q_diag = event.get('q_diag', bico.get('q_diag'))
    mode = bico.get('mode', 'c1' if 'S' in k else 'c2')

    checks: dict[str, Any] = {}
    if isinstance(p_a, (int, float)) and isinstance(p_a_theory, (int, float)):
        checks['p_a_actual_minus_theory'] = round(float(p_a) - float(p_a_theory), 8)
    if mode == 'dual' or mode == 'c2' or ('A' in k and 'B' in k):
        checks['k_a_neq_k_b'] = k.get('A') != k.get('B')
        if n_sampled is not None and q_diag is not None:
            expected_diag = float(q_diag) * float(n_sampled)
            actual_diag = event.get('diag_routed_B')
            if actual_diag is not None and n_sampled:
                checks['diag_expected_count'] = expected_diag
                checks['diag_routed_B'] = actual_diag
                checks['diag_fraction'] = round(float(actual_diag) / float(n_sampled), 8)
                # The count is binomial around q_diag*N.  The routing code is
                # what enforces every diagonal to B; here we check the sampled
                # boundary fraction is consistent with the configured q.
                checks['diag_fraction_matches_q'] = abs(
                    float(actual_diag) / float(n_sampled) - float(q_diag)
                ) <= 0.01
    if last_expert is not None:
        checks['last_expert_update'] = {
            'expert': last_expert.get('expert'),
            'k': last_expert.get('k'),
            'n_sampled': last_expert.get('n_sampled'),
            'alpha': last_expert.get('alpha'),
            'lr': last_expert.get('lr'),
            'loss_total': last_expert.get('loss_total'),
            'grad_norm': last_expert.get('grad_norm'),
            'ema_beta': last_expert.get('ema_beta'),
            'used_diag': last_expert.get('used_diag'),
        }
    checks['log_health'] = scan_log_health(expert_path, global_path)

    return {
        'experiment_dir': str(experiment_dir),
        'desc': cfg.get('desc'),
        'mode': mode,
        'status': 'complete' if run_end is not None else ('running' if last_global is not None else 'unknown'),
        'target_samples': event.get('target_samples'),
        'n_sampled': n_sampled,
        'global_budget': event.get('global_budget', bico.get('global_budget')),
        'reference_batch': event.get('reference_batch', bico.get('reference_batch')),
        'expert_batch': event.get('expert_batch', bico.get('expert_batch')),
        'tau_train': event.get('tau_train', bico.get('tau_train')),
        'q_diag': q_diag,
        'routed': routed,
        'discarded': discarded,
        'diag_routed_B': event.get('diag_routed_B'),
        'k': k,
        'k_sum': sum(int(v) for v in k.values()) if k else None,
        'p_a_theory': p_a_theory,
        'p_a_actual': p_a,
        'p_b_theory': event.get('p_b_theory'),
        'p_b_actual': p_b,
        'alpha': event.get('alpha'),
        'buffer_len': buffer_len,
        'latest_snapshot': latest_text,
        'latest_file': str(latest) if latest.exists() else None,
        'snapshots': [str(p) for p in snapshots],
        'checkpoint': event.get('checkpoint'),
        'init': event.get('init'),
        'last_global_event': last_global,
        'checks': checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_dirs', nargs='+', type=Path)
    parser.add_argument('--json', action='store_true', help='Print full JSON instead of the summary table.')
    args = parser.parse_args()

    rows = [summarize(path) for path in args.experiment_dirs]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
        return

    header = ['experiment', 'status', 'mode', 'tau', 'N', 'K_A', 'K_B/S', 'P_A', 'theory', 'R_A', 'R_B']
    print('\t'.join(header))
    for row in rows:
        k = row['k'] or {}
        buffer_len = row['buffer_len'] or {}
        print('\t'.join(str(v) for v in [
            Path(row['experiment_dir']).name,
            row['status'],
            row['mode'],
            row['tau_train'],
            row['n_sampled'],
            k.get('A'),
            k.get('B', k.get('S')),
            row['p_a_actual'],
            row['p_a_theory'],
            buffer_len.get('A', buffer_len.get('S')),
            buffer_len.get('B'),
        ]))
    print('\nchecks:')
    for row in rows:
        print(Path(row['experiment_dir']).name, json.dumps(row['checks'], default=str))


if __name__ == '__main__':
    main()
