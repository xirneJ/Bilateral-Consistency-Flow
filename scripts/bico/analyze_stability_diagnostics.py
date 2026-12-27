#!/usr/bin/env python
"""Summarize the opt-in BiCo stability diagnostic logs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def mean(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else None


def var(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if len(vals) < 2:
        return 0.0 if vals else None
    m = sum(vals) / len(vals)
    return sum((x - m) ** 2 for x in vals) / len(vals)


def vmax(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return max(vals) if vals else None


def fmt(x, spec='.6g'):
    return 'NA' if x is None else format(float(x), spec)


def quantile(vals, q):
    vals = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not vals:
        return None
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    w = pos - lo
    return vals[lo] * (1 - w) + vals[hi] * w


def aggregate_cos(grads, klo, khi):
    events = [r for r in grads if klo <= int(r.get('k', -1)) <= khi and r.get('cos_matrix')]
    if not events:
        return {'events': 0, 'labels': None, 'pairs': []}
    labels = events[-1].get('group_labels')
    pairs = []
    nlabels = len(events[-1]['cos_matrix'])
    for i in range(nlabels):
        for j in range(i + 1, nlabels):
            vals = [m[i][j] for e in events if (m := e.get('cos_matrix')) is not None and m[i][j] is not None]
            pairs.append({
                'i': i, 'j': j,
                'label_i': labels[i] if labels and i < len(labels) else str(i),
                'label_j': labels[j] if labels and j < len(labels) else str(j),
                'n': len(vals),
                'mean': mean(vals), 'var': var(vals),
                'p05': quantile(vals, 0.05), 'p50': quantile(vals, 0.50), 'p95': quantile(vals, 0.95),
                'P_neg': (sum(1 for v in vals if v < 0) / len(vals)) if vals else None,
            })
    return {'events': len(events), 'labels': labels, 'pairs': pairs}


def aggregate_per_sample(events, klo, khi):
    sel = [r for r in events if klo <= int(r.get('k', -1)) <= khi]
    if not sel:
        return {'events': 0, 'global_q99': None, 'groups': []}
    all_vals = []
    for r in sel:
        for g in r.get('groups', []):
            all_vals.extend(g.get('sample_grad_norms', []))
    q99 = quantile(all_vals, 0.99)
    labels = []
    group_vals = {}
    group_loss = {}
    for r in sel:
        for g in r.get('groups', []):
            label = g.get('label', str(g.get('lo')))
            labels.append(label)
            group_vals.setdefault(label, []).extend(g.get('sample_grad_norms', []))
            group_loss.setdefault(label, []).extend(g.get('sample_loss_tfm', []))
    out = []
    for label in sorted(set(labels)):
        vals = group_vals.get(label, [])
        losses = group_loss.get(label, [])
        nn = len(vals)
        out.append({
            'label': label, 'n': nn,
            'grad_mean': mean(vals), 'grad_var': var(vals),
            'grad_max': vmax(vals),
            'grad_p50': quantile(vals, 0.50), 'grad_p95': quantile(vals, 0.95), 'grad_p99': quantile(vals, 0.99),
            'P_above_global_q99': (sum(1 for v in vals if q99 is not None and v > q99) / nn) if nn and q99 is not None else None,
            'loss_mean': mean(losses),
        })
    return {'events': len(sel), 'global_q99': q99, 'groups': out}


def field_stats(rows, field):
    vals = [r.get(field) for r in rows]
    return {
        'n': len(vals),
        'mean': mean(vals),
        'var': var(vals),
        'max': vmax(vals),
    }


def window(rows, klo, khi):
    return [r for r in rows if r.get('expert') == 'A' and klo <= int(r.get('k', -1)) <= khi]


def summarize_a(rows, klo, khi):
    s = window(rows, klo, khi)
    out = {'klo': klo, 'khi': khi, 'n_updates': len(s)}
    for f in ('grad_norm_pre', 'grad_norm_post', 'update_norm', 'relative_update',
              'ema_raw_diff_norm', 'ema_raw_diff_rel', 'grad_cos_prev_same',
              'grad_cos_prev_other', 'loss_total', 'loss_tfm'):
        out[f] = field_stats(s, f)
    out['clip_active_count'] = sum(bool(r.get('clip_active')) for r in s)
    out['lr_values'] = sorted({round(float(r.get('lr')), 12) for r in s if r.get('lr') is not None})
    return out


def aggregate_dt(updates, grads, klo, khi):
    rows = [r for r in updates if r.get('expert') == 'A' and klo <= int(r.get('k', -1)) <= khi]
    grows = [r for r in grads if r.get('expert') == 'A' and klo <= int(r.get('k', -1)) <= khi]
    bins = {}
    for r in rows:
        for g in r.get('groups', []):
            key = (g.get('lo'), g.get('hi'))
            b = bins.setdefault(key, {'n': 0, 'loss_num': 0.0, 'loss_sq_num': 0.0, 'outlier_num': 0.0, 'loss_var_num': 0.0})
            n = int(g.get('n', 0))
            if n <= 0:
                continue
            m = float(g.get('loss_tfm_mean', 0.0))
            v = float(g.get('loss_tfm_var', 0.0))
            b['n'] += n
            b['loss_num'] += n * m
            b['loss_sq_num'] += n * (v + m * m)
            b['loss_var_num'] += n * v
            b['outlier_num'] += n * float(g.get('loss_tfm_outlier_frac', 0.0))
    for key, b in bins.items():
        n = max(1, b['n'])
        b['loss_tfm_mean'] = b['loss_num'] / n
        b['loss_tfm_var'] = max(0.0, b['loss_sq_num'] / n - b['loss_tfm_mean'] ** 2)
        b['loss_tfm_outlier_frac'] = b['outlier_num'] / n
    grad_bins = {}
    for r in grows:
        for g in r.get('groups', []):
            key = (g.get('lo'), g.get('hi'))
            b = grad_bins.setdefault(key, {'events': 0, 'n': 0, 'contrib': [], 'mean_grad': [], 'ratio': []})
            if g.get('grad_norm_contrib') is None:
                continue
            b['events'] += 1
            b['n'] += int(g.get('n', 0))
            b['contrib'].append(float(g['grad_norm_contrib']))
            b['mean_grad'].append(float(g['grad_norm_mean']))
            if g.get('grad_norm_contrib_ratio') is not None:
                b['ratio'].append(float(g['grad_norm_contrib_ratio']))
    out = []
    for key in sorted(bins, key=lambda x: (x[0], x[1])):
        b = dict(bins[key])
        gb = grad_bins.get(key)
        b['grad_norm_contrib_mean'] = mean(gb['contrib']) if gb else None
        b['grad_norm_contrib_var'] = var(gb['contrib']) if gb else None
        b['grad_norm_contrib_max'] = vmax(gb['contrib']) if gb else None
        b['grad_norm_mean_mean'] = mean(gb['mean_grad']) if gb else None
        b['grad_norm_contrib_ratio_mean'] = mean(gb['ratio']) if gb else None
        b['grad_events'] = gb['events'] if gb else 0
        b['grad_samples'] = gb['n'] if gb else 0
        out.append({'lo': key[0], 'hi': key[1], **b})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--expert-metrics', default=None)
    args = parser.parse_args()
    logs = Path(args.logs)
    updates = read_jsonl(logs / 'diagnostics_updates.jsonl')
    em_path = Path(args.expert_metrics) if args.expert_metrics else logs / 'expert_metrics.jsonl'
    expert_rows = read_jsonl(em_path)
    em = {(r.get('expert'), int(r.get('k', -1))): r for r in expert_rows}
    for r in updates:
        src = em.get((r.get('expert'), int(r.get('k', -1))))
        if src:
            for key in ('loss_total', 'loss_tfm'):
                if r.get(key) is None and src.get(key) is not None:
                    r[key] = src[key]
    dt = read_jsonl(logs / 'diagnostics_dt.jsonl')
    dt_updates = [r for r in dt if r.get('event') == 'dt_update' and r.get('expert') == 'A']
    dt_grads = [r for r in dt if r.get('event') == 'dt_group_grad' and r.get('expert') == 'A']
    dt_per_sample = [r for r in dt if r.get('event') == 'dt_per_sample_grad' and r.get('expert') == 'A']
    A = [r for r in updates if r.get('expert') == 'A']
    B = [r for r in updates if r.get('expert') == 'B']
    a_sel = [r for r in A if 17000 <= int(r.get('k', -1)) <= 21000]
    nlo = min(int(r['n_sampled']) for r in a_sel) if a_sel else None
    nhi = max(int(r['n_sampled']) for r in a_sel) if a_sel else None
    b_sel = [r for r in B if nlo is not None and nlo <= int(r.get('n_sampled', -1)) <= nhi]

    windows = [
        ('pre_17000_18749', 17000, 18749),
        ('spike_18750_19000', 18750, 19000),
        ('post_19001_21000', 19001, 21000),
    ]
    spike_rows = [r for r in A if 17000 <= int(r.get('k', -1)) <= 21000]
    grad_spike = max(spike_rows, key=lambda r: float(r.get('grad_norm_pre') or 0.0)) if spike_rows else None
    loss_spike = max(spike_rows, key=lambda r: float(r.get('loss_tfm') or 0.0)) if spike_rows else None

    summary = {
        'logs': str(logs),
        'n_updates_A': len(A),
        'n_updates_B': len(B),
        'A_k_range': [A[0].get('k'), A[-1].get('k')] if A else None,
        'B_k_range': [B[0].get('k'), B[-1].get('k')] if B else None,
        'A_selected_n_range': [nlo, nhi],
        'gradient_spike_A': grad_spike,
        'loss_spike_A': loss_spike,
        'A_windows': {name: summarize_a(updates, lo, hi) for name, lo, hi in windows},
        'A_vs_B_selected': {
            'A': {f: field_stats(a_sel, f) for f in ('grad_norm_pre', 'grad_norm_post', 'update_norm', 'relative_update', 'ema_raw_diff_norm', 'grad_cos_prev_same', 'grad_cos_prev_other')},
            'B': {f: field_stats(b_sel, f) for f in ('grad_norm_pre', 'grad_norm_post', 'update_norm', 'relative_update', 'ema_raw_diff_norm', 'grad_cos_prev_same', 'grad_cos_prev_other')},
        },
        'A_dt_groups': {name: aggregate_dt(dt_updates, dt_grads, lo, hi) for name, lo, hi in windows},
        'A_dt_group_cosine': {name: aggregate_cos(dt_grads, lo, hi) for name, lo, hi in windows},
        'A_per_sample_gradients': {name: aggregate_per_sample(dt_per_sample, lo, hi) for name, lo, hi in windows},
        'limitations': [
            'dt group gradient norms and cosine matrices from a cadence-limited separate pass (group_every).',
            'Per-sample gradient norms are computed on selected update multiples (per_sample_grad_every), not every update.',
            'Per-dt loss outlier fraction is based on per-sample loss_tfm, while P_above_global_q99 uses per-sample gradient norms.',
            'grad_cos_prev_other compares the current expert gradient with the other expert latest logged gradient, not exactly simultaneous gradients.',
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    # Compact markdown companion.
    md = []
    md.append('# BiCo stability diagnostics')
    md.append('')
    md.append(f'- A K range: {summary["A_k_range"]}')
    md.append(f'- B K range: {summary["B_k_range"]}')
    md.append(f'- selected A n range: {summary["A_selected_n_range"]}')
    md.append('')
    md.append('## A windows')
    md.append('')
    md.append('| window | K | grad mean | grad max | update norm mean | relative update mean | clip active | EMA diff mean | LR |')
    md.append('|---|---|---:|---:|---:|---:|---:|---:|---|')
    for name, _, _ in windows:
        w = summary['A_windows'][name]
        md.append(f"| {name} | {w['klo']}-{w['khi']} | {fmt(w['grad_norm_pre']['mean'])} | {fmt(w['grad_norm_pre']['max'])} | {fmt(w['update_norm']['mean'])} | {fmt(w['relative_update']['mean'])} | {w['clip_active_count']} | {fmt(w['ema_raw_diff_norm']['mean'])} | {w['lr_values']} |")
    md.append('')
    md.append('## A vs B (matched A n-sampled range)')
    md.append('')
    md.append('| expert | grad mean | grad var | rel update mean | cos prev same | cos other |')
    md.append('|---|---:|---:|---:|---:|---:|')
    for e in ('A', 'B'):
        x = summary['A_vs_B_selected'][e]
        md.append(f"| {e} | {fmt(x['grad_norm_pre']['mean'])} | {fmt(x['grad_norm_pre']['var'])} | {fmt(x['relative_update']['mean'])} | {fmt(x['grad_cos_prev_same']['mean'])} | {fmt(x['grad_cos_prev_other']['mean'])} |")
    md.append('')
    md.append('## Cross-dt group gradient cosine')
    md.append('')
    md.append('| window | pair | mean C | P(C<0) | p05 | p95 |')
    md.append('|---|---|---:|---:|---:|---:|')
    for name, _, _ in windows:
        for p in summary['A_dt_group_cosine'][name]['pairs']:
            md.append(f"| {name} | {p['label_i']}-{p['label_j']} | {fmt(p['mean'])} | {fmt(p['P_neg'])} | {fmt(p['p05'])} | {fmt(p['p95'])} |")
    md.append('')
    md.append('## Per-sample gradient norm distribution')
    md.append('')
    md.append('| window | group | n | mean | p99 | P(>global Q99) |')
    md.append('|---|---|---:|---:|---:|---:|')
    for name, _, _ in windows:
        ps = summary['A_per_sample_gradients'][name]
        for g in ps['groups']:
            md.append(f"| {name} | {g['label']} | {g['n']} | {fmt(g['grad_mean'])} | {fmt(g['grad_p99'])} | {fmt(g['P_above_global_q99'])} |")
    md.append('')
    md.append('The full JSON contains the per-dt group tables and spike rows.')
    Path(str(out) + '.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(out), 'md': str(out) + '.md', 'A_k_range': summary['A_k_range'], 'spike': None if grad_spike is None else {'k': grad_spike.get('k'), 'grad': grad_spike.get('grad_norm_pre')}}, indent=2))


if __name__ == '__main__':
    main()
