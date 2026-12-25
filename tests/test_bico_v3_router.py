"""Unit tests for the V3 inference router and raw-time routing."""
from __future__ import annotations

import unittest

import torch

from src.bico.router import BiCoRouter
from src.structs import TensorGroup


class DummyNet(torch.nn.Module):
    def __init__(self, tag: float):
        super().__init__()
        self.tag = float(tag)
        self.calls = []

    def forward(self, x_noised, sigma=None, cond=None, sigma_next=None,
                force_fp32=False, return_extra_output=False, **kwargs):
        n = len(x_noised)
        labels = None if cond is None else cond.label.reshape(-1).tolist()
        self.calls.append({'n': n, 'labels': labels, 'sigma_next': sigma_next, 'kwargs': sorted(kwargs)})
        out = x_noised + self.tag
        if return_extra_output:
            extra = {
                'marker': torch.full((n, 1), self.tag, dtype=x_noised.dtype, device=x_noised.device),
                'none': None,
                'latents': x_noised[:, :1],
            }
            return out, extra
        return out


class RouterTests(unittest.TestCase):
    def test_batch_uniform_uses_one_expert(self):
        a, b = DummyNet(1.0), DummyNet(2.0)
        router = BiCoRouter(a, b, tau_route=0.5)
        router.set_route_times(
            torch.tensor([0.9, 0.8]).reshape(2, 1, 1, 1, 1),
            torch.tensor([0.1, 0.1]).reshape(2, 1, 1, 1, 1),
        )
        out = router(torch.zeros(2, 3, 2, 2, 2), sigma=torch.tensor([0.9, 0.8]).reshape(2, 1, 1, 1, 1))
        self.assertTrue(torch.all(out == 1.0))
        self.assertEqual(router.nfe_a, 1)
        self.assertEqual(router.nfe_b, 0)
        self.assertEqual(router.nfe_total, 1)
        self.assertEqual(len(a.calls), 1)
        self.assertEqual(len(b.calls), 0)

    def test_all_b_routes_to_b(self):
        a, b = DummyNet(1.0), DummyNet(2.0)
        router = BiCoRouter(a, b, tau_route=0.2)
        router.set_route_times(torch.full((2, 1, 1, 1, 1), 0.3), torch.full((2, 1, 1, 1, 1), 0.2))
        out = router(torch.zeros(2, 3, 2, 2, 2))
        self.assertTrue(torch.all(out == 2.0))
        self.assertEqual(router.nfe_counts(), {
            'nfe_a': 0, 'nfe_b': 1, 'nfe_total': 1,
            'sample_nfe_a': 0, 'sample_nfe_b': 2, 'sample_nfe_total': 2,
        })

    def test_mixed_batch_splits_and_recombines(self):
        a, b = DummyNet(1.0), DummyNet(2.0)
        router = BiCoRouter(a, b, tau_route=0.5)
        # delta = [0.8, 0.1], so sample 0 -> A and sample 1 -> B.
        router.set_route_times(
            torch.tensor([0.9, 0.2]).reshape(2, 1, 1, 1, 1),
            torch.tensor([0.1, 0.1]).reshape(2, 1, 1, 1, 1),
        )
        x = torch.zeros(2, 3, 2, 2, 2)
        cond = TensorGroup(label=torch.tensor([0.0, 1.0]).reshape(2, 1))
        out, extra = router(x, sigma=torch.ones(2, 1, 1, 1, 1), cond=cond, return_extra_output=True)
        self.assertEqual(out[0, 0, 0, 0, 0].item(), 1.0)
        self.assertEqual(out[1, 0, 0, 0, 0].item(), 2.0)
        self.assertEqual(extra['marker'].flatten().tolist(), [1.0, 2.0])
        self.assertIsNone(extra['none'])
        self.assertEqual(len(extra['latents']), 2)
        self.assertEqual(router.nfe_a, 1)
        self.assertEqual(router.nfe_b, 1)
        self.assertEqual(router.nfe_total, 2)
        self.assertEqual(router.sample_nfe_a, 1)
        self.assertEqual(router.sample_nfe_b, 1)
        self.assertEqual(a.calls[0]['n'], 1)
        self.assertEqual(b.calls[0]['n'], 1)
        self.assertEqual(a.calls[0]['labels'], [0.0])
        self.assertEqual(b.calls[0]['labels'], [1.0])

    def test_forced_sequence_overrides_raw_route(self):
        a, b = DummyNet(1.0), DummyNet(2.0)
        router = BiCoRouter(a, b, tau_route=0.2)
        router.set_force_expert_sequence('B,A,B')
        x = torch.zeros(2, 3, 2, 2, 2)
        tags = []
        # Step 0 has a long raw interval (> tau) but must still call B.
        # Step 1 has a short raw interval (< tau) but must still call A.
        for step_idx, (t_cur, t_next) in enumerate([(0.9, 0.1), (0.9, 0.85), (0.5, 0.0)]):
            router.set_step_index(step_idx)
            router.set_route_times(
                torch.full((2, 1, 1, 1, 1), t_cur),
                torch.full((2, 1, 1, 1, 1), t_next),
            )
            out = router(x, sigma=torch.full((2, 1, 1, 1, 1), t_cur))
            tags.append(out[0, 0, 0, 0, 0].item())
        self.assertEqual(tags, [2.0, 1.0, 2.0])
        self.assertEqual(router.nfe_counts(), {
            'nfe_a': 1, 'nfe_b': 2, 'nfe_total': 3,
            'sample_nfe_a': 2, 'sample_nfe_b': 4, 'sample_nfe_total': 6,
        })
        self.assertEqual([len(a.calls), len(b.calls)], [1, 2])

    def test_forced_sequence_validation(self):
        router = BiCoRouter(DummyNet(1.0), DummyNet(2.0), tau_route=0.2)
        with self.assertRaises(ValueError):
            router.set_force_expert_sequence('A,X,B')
        router.set_force_expert_sequence('BAB')
        self.assertEqual(router.force_expert_sequence, ('B', 'A', 'B'))
        router.set_force_expert_sequence(None)
        self.assertIsNone(router.force_expert_sequence)

    def test_delegates_model_metadata_to_expert_a(self):
        a, b = DummyNet(1.0), DummyNet(2.0)
        a.cfg = object()
        a.input_shape = (1, 4, 32, 32)
        router = BiCoRouter(a, b, tau_route=0.5)
        self.assertIs(router.cfg, a.cfg)
        self.assertEqual(router.input_shape, a.input_shape)

    def test_sigma_fallback_and_reset(self):
        a, b = DummyNet(1.0), DummyNet(2.0)
        router = BiCoRouter(a, b, tau_route=0.5)
        out = router(
            torch.zeros(1, 3, 2, 2, 2),
            sigma=torch.ones(1, 1, 1, 1, 1),
            sigma_next=torch.zeros(1, 1, 1, 1, 1),
        )
        self.assertTrue(torch.all(out == 1.0))
        router.reset_nfe()
        self.assertEqual(router.nfe_counts(), {
            'nfe_a': 0, 'nfe_b': 0, 'nfe_total': 0,
            'sample_nfe_a': 0, 'sample_nfe_b': 0, 'sample_nfe_total': 0,
        })


if __name__ == '__main__':
    unittest.main()
