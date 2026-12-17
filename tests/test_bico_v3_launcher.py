"""Regression tests for the same-directory V3 resume/extension launcher.

These tests require the full training import stack used by infra/launch.py and
are therefore skipped in a minimal local environment.  They do not start a
training process or touch a GPU.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest

from omegaconf import OmegaConf

try:
    from infra.launch import maybe_update_cfg_with_existing_exp
    _LAUNCH_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - depends on installed extras
    maybe_update_cfg_with_existing_exp = None
    _LAUNCH_IMPORT_ERROR = exc


def _base_config(root: str, budget: float, max_steps: int, print_only: bool = False):
    return OmegaConf.create({
        'cfg_save_path': os.path.join(root, 'experiment_config.yaml'),
        'training_cmd_save_path': os.path.join(root, 'train.sh'),
        'num_nodes': 1,
        'num_gpus': 1,
        'quiet_launch': False,
        'experiment_dir': root,
        'print_only': print_only,
        'training': {'max_steps': max_steps},
        'bico': {
            'enabled': True,
            'global_budget': budget,
            'auto_resume': True,
            'tau_train': 0.5,
            'q_diag': 0.5,
            'mode': 'dual',
            'reference_batch': 256,
            'expert_batch': 256,
        },
    })


@unittest.skipUnless(
    maybe_update_cfg_with_existing_exp is not None,
    f'launcher unavailable: {_LAUNCH_IMPORT_ERROR}',
)
class LauncherResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='bico_launcher_test_')
        self.old_path = os.path.join(self.root, 'experiment_config.yaml')
        self.cmd_path = os.path.join(self.root, 'train.sh')
        OmegaConf.save(_base_config(self.root, 4.0, 100), self.old_path)
        with open(self.cmd_path, 'w', encoding='utf-8') as f:
            f.write('old command')

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_resume_persists_merged_config_and_archives_old(self):
        new_cfg = OmegaConf.create(_base_config(self.root, 8.0, 200))
        merged = maybe_update_cfg_with_existing_exp(new_cfg, False)
        after = OmegaConf.load(self.old_path)
        archived = OmegaConf.load(merged.cfg_save_path)
        self.assertEqual(after.training.max_steps, 200)
        self.assertEqual(after.bico.global_budget, 8.0)
        self.assertEqual(archived.training.max_steps, 100)
        self.assertEqual(archived.bico.global_budget, 4.0)
        self.assertNotEqual(merged.training_cmd_save_path, self.cmd_path)

    def test_print_only_does_not_rewrite_config(self):
        new_cfg = OmegaConf.create(_base_config(self.root, 8.0, 200, print_only=True))
        merged = maybe_update_cfg_with_existing_exp(new_cfg, False)
        after = OmegaConf.load(self.old_path)
        self.assertEqual(after.training.max_steps, 100)
        self.assertEqual(after.bico.global_budget, 4.0)
        self.assertFalse(os.path.exists(merged.cfg_save_path))


if __name__ == '__main__':
    unittest.main()
