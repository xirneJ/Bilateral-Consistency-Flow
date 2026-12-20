"""Static validation of the V3 experiment registry (no training imports)."""
from __future__ import annotations

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_registry(name: str) -> dict:
    with open(ROOT / 'infra' / 'experiments' / name, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bico = load_registry('experiments-bico.yaml')
        cls.official = load_registry('experiments-alphaflow.yaml')
        cls.all = {**cls.official, **cls.bico}

    def test_every_bico_entry_resolves_through_defined_parents(self):
        for name in self.bico:
            seen = set()
            stack = [name]
            while stack:
                current = stack.pop()
                self.assertIn(current, self.all, f'{name}: missing parent {current}')
                self.assertNotIn(current, seen, f'{name}: inheritance cycle at {current}')
                seen.add(current)
                parent = self.all[current].get('_inherit_') if isinstance(self.all[current], dict) else None
                if parent:
                    stack.extend(parent if isinstance(parent, list) else [parent])

    def test_stage2_tau_and_stage4_q_candidates_match_guide(self):
        self.assertEqual(self.bico['bico-v3-c2-t1']['overrides']['bico']['tau_train'], 0.500)
        self.assertEqual(self.bico['bico-v3-c2-t2']['overrides']['bico']['tau_train'], 0.293)
        self.assertEqual(self.bico['bico-v3-c2-t3']['overrides']['bico']['tau_train'], 0.134)
        self.assertEqual(self.bico['bico-v3-c2-tau020']['overrides']['bico']['tau_train'], 0.200)
        self.assertEqual(self.bico['bico-v3-c2-tau024']['overrides']['bico']['tau_train'], 0.240)
        for suffix, q in [('q0', 0.0), ('q025', 0.25), ('q050', 0.50), ('q075', 0.75)]:
            self.assertEqual(self.bico[f'bico-v3-c2-{suffix}']['overrides']['bico']['q_diag'], q)

    def test_stage3_restart_uses_official_sigmoid_course(self):
        alpha = self.bico['bico-v3-c2-alpha-b-restart-400k']['overrides']['loss']['alpha']
        self.assertEqual(alpha['scheduler'], 'sigmoid')
        self.assertEqual(alpha['initial_value'], 1.0)
        self.assertEqual(alpha['end_value'], 0.0)
        self.assertEqual(alpha['change_init_steps'], 0)
        self.assertEqual(alpha['change_end_steps'], 400000)
        self.assertEqual(alpha['gamma'], 25.0)
        self.assertEqual(alpha['clamp_value'], 0.005)

    def test_stage6_and_stage9_entries_exist(self):
        for name in ['bico-v3-c2-lr5e-5', 'bico-v3-c2-lr1e-4', 'bico-v3-c2-lr2e-4',
                     'bico-v3-c2-batch128', 'bico-v3-c2-seed1', 'bico-v3-c2-seed2',
                     'bico-v3-c2-seed3']:
            self.assertIn(name, self.bico)


if __name__ == '__main__':
    unittest.main()
