"""Tests for the read-only Stage-2 Markdown report renderer."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    'stage2_report', ROOT / 'scripts' / 'bico' / 'stage2_report.py'
)
_REPORT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_REPORT)


def _row(name: str, status: str, snapshot=None):
    return {
        'experiment_dir': f'/tmp/{name}',
        'status': status,
        'mode': 'dual',
        'tau_train': 0.5,
        'n_sampled': 100,
        'k': {'A': 1, 'B': 2},
        'p_a_actual': 0.125,
        'p_a_theory': 0.125,
        'buffer_len': {'A': 3, 'B': 4},
        'diag_routed_B': 5,
        'routed': {'A': 10, 'B': 90},
        'discarded': {'A': 0, 'B': 0},
        'latest_snapshot': snapshot,
        'snapshots': [snapshot] if snapshot else [],
        'checkpoint': snapshot,
        'init': {'path': 'x'},
        'checks': {'k_a_neq_k_b': True},
    }


class Stage2ReportTests(unittest.TestCase):
    def test_renders_running_row_and_no_auto_selection(self):
        text = _REPORT.render([_row('0007-run', 'running')])
        self.assertIn('0007-run', text)
        self.assertIn('| running |', text)
        self.assertIn('No selection is made by this script', text)
        self.assertIn('Status is not `complete`', text)
        self.assertIn('P_A actual', text)
        self.assertIn('0.125000', text)

    def test_renders_complete_snapshot_information(self):
        text = _REPORT.render([_row('0005-run', 'complete', '/x/snapshot.pt')])
        self.assertIn('Latest snapshot: `/x/snapshot.pt`', text)
        self.assertIn('Final checkpoint: `/x/snapshot.pt`', text)
        self.assertNotIn('Status is not `complete`', text)


if __name__ == '__main__':
    unittest.main()
