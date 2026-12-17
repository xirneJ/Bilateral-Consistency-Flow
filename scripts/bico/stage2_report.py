#!/usr/bin/env python
"""Render the V3 Stage-2 comparison report from experiment directories.

Uses the read-only summarizer; no training code and no GPU are required.

Example:
    python scripts/bico/stage2_report.py experiments/0007-* experiments/0008-* \
      experiments/0009-* --out stage2-25k-report.md
"""
from __future__ import annotations

import argparse
import importlib.util
from datetime import datetime
from pathlib import Path


def _load_summarizer():
    path = Path(__file__).with_name('summarize_v3_runs.py')
    spec = importlib.util.spec_from_file_location('summarize_v3_runs', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SUM = _load_summarizer()


def render(rows: list[dict]) -> str:
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines = [
        '# V3 Stage-2 comparison',
        '',
        f'Generated: {now}',
        '',
        'No selection is made by this script; it is a read-only report.',
        '',
        '## Summary',
        '',
        '| Experiment | Status | Mode | tau | N | K_A | K_B/S | P_A actual | P_A theory | R_A | R_B | Boundary |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        k = row.get('k') or {}
        buf = row.get('buffer_len') or {}
        lines.append('| ' + ' | '.join([
            str(Path(row['experiment_dir']).name),
            str(row.get('status')),
            str(row.get('mode')),
            str(row.get('tau_train')),
            str(row.get('n_sampled')),
            str(k.get('A')),
            str(k.get('B', k.get('S'))),
            _fmt(row.get('p_a_actual')),
            _fmt(row.get('p_a_theory')),
            str(buf.get('A', buf.get('S'))),
            str(buf.get('B')),
            str(row.get('diag_routed_B')),
        ]) + ' |')

    for row in rows:
        lines += ['', f"## {Path(row['experiment_dir']).name}", '']
        if not row.get('snapshots'):
            lines.append('- Snapshots: none yet')
        else:
            lines.append(f"- Latest snapshot: `{row.get('latest_snapshot')}`")
            lines.append(f"- Snapshot count: {len(row['snapshots'])}")
        if row.get('checkpoint'):
            lines.append(f"- Final checkpoint: `{row['checkpoint']}`")
        lines.append(f"- Routed: `{row.get('routed')}`")
        lines.append(f"- Discarded: `{row.get('discarded')}`")
        lines.append(f"- Buffer residual: `{row.get('buffer_len')}`")
        lines.append(f"- Initial source: `{row.get('init')}`")
        lines.append(f"- Checks: `{row.get('checks')}`")
        if row.get('status') != 'complete':
            lines.append('- Status is not `complete`; numbers above are provisional.')

    lines += [
        '',
        '## Notes',
        '',
        '- K, N and P_A/P_B come from the V3 trainer logs; boundary is the count routed to B.',
        '- The trainer does not compute FID/FDD.',
        '- Stage-2 25K is a coarse screen; the 100K/200K step requires a new user decision.',
        '',
    ]
    return '\n'.join(lines)


def _fmt(value) -> str:
    if value is None:
        return 'None'
    try:
        return f'{float(value):.6f}'
    except (TypeError, ValueError):
        return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_dirs', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    rows = [SUM.summarize(path) for path in args.experiment_dirs]
    text = render(rows)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding='utf-8')
        print(args.out)
    else:
        print(text)


if __name__ == '__main__':
    main()
