"""Tests for the V3 run-summary log health scan (no training stack needed)."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    'summarize_v3_runs',
    Path(__file__).resolve().parents[1] / 'scripts' / 'bico' / 'summarize_v3_runs.py',
)
_SUMMARIZE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SUMMARIZE)


def _update(expert: str, k: int, loss: float = 0.9) -> dict:
    return {
        'event': 'update', 'expert': expert, 'k': k, 'n_sampled': k * 256,
        'alpha': 0.0, 'lr': 1e-4, 'loss_total': loss,
        'loss_tfm': loss, 'loss_tc': 0.0, 'grad_norm': 0.1,
        'ema_beta': 0.9, 'used_diag': 0, 'buffer_len': 0,
    }


def _global(n: int) -> dict:
    return {'event': 'global', 'n_sampled': n, 'routed': {'A': n // 8, 'B': n - n // 8}}


class HealthScanTests(unittest.TestCase):
    def _write(self, updates: list[dict], globals_: list[dict]):
        self._tmp = tempfile.TemporaryDirectory(prefix='bico_health_test_')
        root = Path(self._tmp.name)
        expert_path = root / 'expert_metrics.jsonl'
        global_path = root / 'global_metrics.jsonl'
        expert_path.write_text('\n'.join(json.dumps(x) for x in updates), encoding='utf-8')
        global_path.write_text('\n'.join(json.dumps(x) for x in globals_), encoding='utf-8')
        return expert_path, global_path

    def tearDown(self):
        tmp = getattr(self, '_tmp', None)
        if tmp is not None:
            tmp.cleanup()

    def test_valid_log_with_nonzero_first_k(self):
        expert, glob = self._write(
            [_update('A', 100), _update('B', 200), _update('A', 101), _update('B', 201)],
            [_global(100), _global(200)],
        )
        result = _SUMMARIZE.scan_log_health(expert, glob)
        self.assertEqual(result['update_events'], 4)
        self.assertEqual(result['nonfinite_metric_values'], 0)
        self.assertTrue(result['k_sequence_ok'])
        self.assertTrue(result['n_sampled_monotonic'])
        self.assertEqual(result['final_k_from_updates'], {'A': 101, 'B': 201})

    def test_detects_nonfinite_k_gap_and_n_decrease(self):
        expert, glob = self._write(
            [_update('A', 5), _update('A', 7, loss=float('nan'))],
            [_global(20), _global(10)],
        )
        result = _SUMMARIZE.scan_log_health(expert, glob)
        self.assertGreater(result['nonfinite_metric_values'], 0)
        self.assertFalse(result['k_sequence_ok'])
        self.assertFalse(result['n_sampled_monotonic'])


if __name__ == '__main__':
    unittest.main()
