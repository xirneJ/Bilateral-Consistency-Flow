"""Lightweight V3 unit tests for sampling, routing, buffers, EMA and data order.

These tests run on CPU and do not train a model.  They are intentionally
limited to the deterministic/structural parts of the V3 contract.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
from torch.utils.data import TensorDataset

from src.bico.assignment import assign_samples
from src.bico.buffers import ExpertBuffer
from src.bico.data_stream import ResumableInfiniteSampler, make_resumable_dataloader
from src.bico.ema import update_ema
from src.bico.sampling import route_by_raw_delta, sample_shared_p0, sample_uniform_shared_p0
from src.structs import EasyDict, TensorGroup


class SamplingTests(unittest.TestCase):
    def test_p0_shapes_and_diag_split(self):
        torch.manual_seed(0)
        t, r, is_diag = sample_uniform_shared_p0(50000, 0.5, 'cpu')
        self.assertEqual(t.shape, (50000,))
        self.assertEqual(r.shape, (50000,))
        self.assertTrue(torch.all(t >= r))
        self.assertTrue(torch.all(t[is_diag] == r[is_diag]))
        self.assertTrue(torch.all(t[~is_diag] > r[~is_diag]))
        self.assertAlmostEqual(float(is_diag.float().mean()), 0.5, delta=0.01)

    def test_p0_dedicated_generator_is_reproducible(self):
        g1 = torch.Generator(device='cpu').manual_seed(123)
        g2 = torch.Generator(device='cpu').manual_seed(123)
        t1, r1, d1 = sample_uniform_shared_p0(1024, 0.5, 'cpu', generator=g1)
        t2, r2, d2 = sample_uniform_shared_p0(1024, 0.5, 'cpu', generator=g2)
        self.assertTrue(torch.equal(t1, t2))
        self.assertTrue(torch.equal(r1, r2))
        self.assertTrue(torch.equal(d1, d2))

    def test_q_one_and_zero_boundaries(self):
        t1, r1, d1 = sample_uniform_shared_p0(4096, 1.0, 'cpu')
        self.assertTrue(bool(d1.all()))
        self.assertTrue(torch.equal(t1, r1))
        t0, r0, d0 = sample_uniform_shared_p0(4096, 0.0, 'cpu')
        self.assertFalse(bool(d0.any()))
        self.assertTrue(bool((t0 > r0).all()))

    def test_official_logit_normal_p0_components(self):
        t, r, diag = sample_shared_p0(
            4096, 0.5, 'cpu',
            diag_distribution='uniform',
            offdiag_distribution='logit_norm_triangle',
        )
        self.assertTrue(bool((t[~diag] > r[~diag]).all()))
        self.assertTrue(bool((t >= 0).all() and (t <= 1).all()))
        t2, r2, diag2 = sample_shared_p0(
            4096, 0.5, 'cpu',
            diag_distribution='logit_norm',
            offdiag_distribution='logit_norm_triangle',
        )
        self.assertTrue(bool((t2[diag2] == r2[diag2]).all()))
        self.assertTrue(bool((t2 >= 0).all() and (t2 <= 1).all()))

    def test_offdiag_group_reweighting_preserves_b_and_a_mass(self):
        n = 300000
        edges = [0.2, 0.4, 0.6, 0.8, 1.0]
        g = torch.Generator(device='cpu').manual_seed(11)
        t0, r0, d0 = sample_shared_p0(
            n, 0.25, 'cpu', generator=g, offdiag_distribution='uniform_triangle',
            offdiag_group_weights=[1.0, 1.0, 1.0, 1.0], offdiag_group_edges=edges,
        )
        g = torch.Generator(device='cpu').manual_seed(12)
        t1, r1, d1 = sample_shared_p0(
            n, 0.25, 'cpu', generator=g, offdiag_distribution='uniform_triangle',
            offdiag_group_weights=[0.5, 1.0, 1.0, 1.0], offdiag_group_edges=edges,
        )
        def stats(t, r, d):
            dt = (t - r)[~d]
            a = dt > edges[0]
            frac_a = float(a.float().mean())
            frac_b_region = float((dt <= edges[0]).float().mean())
            gs = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                gs.append(float(((dt > lo) & (dt <= hi)).sum()) / max(1, int(a.sum())))
            return frac_a, frac_b_region, gs
        fa0, fb0, gs0 = stats(t0, r0, d0)
        fa1, fb1, gs1 = stats(t1, r1, d1)
        self.assertAlmostEqual(fa0, 0.64, delta=0.01)
        self.assertAlmostEqual(fa1, 0.64, delta=0.01)
        self.assertAlmostEqual(fb0, 0.36, delta=0.01)
        self.assertAlmostEqual(fb1, 0.36, delta=0.01)
        for got, want in zip(gs0, [0.4375, 0.3125, 0.1875, 0.0625]):
            self.assertAlmostEqual(got, want, delta=0.01)
        for got, want in zip(gs1, [0.28, 0.40, 0.24, 0.08]):
            self.assertAlmostEqual(got, want, delta=0.01)

    def test_offdiag_group_zero_weight_removes_group(self):
        n = 200000
        edges = [0.2, 0.4, 0.6, 0.8, 1.0]
        g = torch.Generator(device='cpu').manual_seed(13)
        t, r, d = sample_shared_p0(
            n, 0.25, 'cpu', generator=g, offdiag_distribution='uniform_triangle',
            offdiag_group_weights=[1.0, 1.0, 1.0, 0.0], offdiag_group_edges=edges,
        )
        dt = (t - r)[~d]
        a = dt > edges[0]
        self.assertAlmostEqual(float(a.float().mean()), 0.64, delta=0.01)
        self.assertEqual(int(((dt > 0.8) & (dt <= 1.0)).sum()), 0)
        a_count = int(a.sum())
        g1 = float(((dt > 0.2) & (dt <= 0.4)).sum()) / a_count
        g2 = float(((dt > 0.4) & (dt <= 0.6)).sum()) / a_count
        g3 = float(((dt > 0.6) & (dt <= 0.8)).sum()) / a_count
        self.assertAlmostEqual(g1, 0.28 / 0.60, delta=0.01)
        self.assertAlmostEqual(g2, 0.20 / 0.60, delta=0.01)
        self.assertAlmostEqual(g3, 0.12 / 0.60, delta=0.01)

    def test_raw_delta_routing_and_boundary(self):
        t = torch.tensor([0.9, 0.4, 0.2, 0.7])
        r = torch.tensor([0.1, 0.4, 0.2, 0.3])
        a_mask = route_by_raw_delta(t, r, 0.3)
        self.assertEqual(a_mask.tolist(), [True, False, False, True])
        # r=t boundaries always route to B for tau>=0.
        self.assertFalse(bool(a_mask[1:3].any()))
        # alpha is deliberately absent: alpha=0 cannot move (0.9, 0.1) to B.
        self.assertTrue(bool(a_mask[0]))


class BufferTests(unittest.TestCase):
    def test_single_ownership_and_fixed_pop(self):
        torch.manual_seed(1)
        x = torch.randn(6, 1, 4, 8, 8)
        cond = TensorGroup(label=torch.arange(6))
        t = torch.tensor([0.9, 0.8, 0.7, 0.4, 0.2, 0.1])
        r = torch.tensor([0.1, 0.1, 0.1, 0.4, 0.2, 0.1])
        is_diag = (t == r)
        a_mask = route_by_raw_delta(t, r, 0.3)
        b_mask = ~a_mask

        buf_a = ExpertBuffer(capacity=2)
        buf_b = ExpertBuffer(capacity=2)
        buf_a.append(x[a_mask], cond[a_mask], t[a_mask], r[a_mask], is_diag[a_mask])
        buf_b.append(x[b_mask], cond[b_mask], t[b_mask], r[b_mask], is_diag[b_mask])
        self.assertEqual(len(buf_a), 3)
        self.assertEqual(len(buf_b), 3)
        self.assertEqual(set(cond[a_mask].label.tolist()) | set(cond[b_mask].label.tolist()), set(range(6)))
        self.assertEqual(set(cond[a_mask].label.tolist()) & set(cond[b_mask].label.tolist()), set())

        popped = buf_a.pop_batch()
        self.assertIsNotNone(popped)
        self.assertEqual(popped['x'].shape[0], 2)
        self.assertEqual(len(buf_a), 1)
        self.assertEqual(buf_a.used, 2)

        # The second buffer update is independent.
        popped_b = buf_b.pop_batch()
        self.assertEqual(popped_b['x'].shape[0], 2)
        self.assertEqual(buf_a.used, 2)
        self.assertEqual(buf_b.used, 2)

    def test_clear_as_discarded_is_counted(self):
        buf = ExpertBuffer(capacity=4)
        x = torch.randn(2, 1, 2, 2, 2)
        cond = TensorGroup(label=torch.arange(2))
        t = torch.tensor([0.4, 0.2])
        r = torch.tensor([0.4, 0.2])
        is_diag = torch.tensor([True, True])
        buf.append(x, cond, t, r, is_diag)
        self.assertEqual(buf.clear_as_discarded(), 2)
        self.assertEqual(len(buf), 0)
        self.assertEqual(buf.discarded, 2)

    def test_buffer_state_roundtrip(self):
        torch.manual_seed(2)
        buf = ExpertBuffer(capacity=4)
        x = torch.randn(2, 1, 4, 8, 8)
        cond = TensorGroup(label=torch.arange(2))
        t = torch.tensor([0.9, 0.8])
        r = torch.tensor([0.1, 0.2])
        is_diag = torch.tensor([False, False])
        buf.append(x, cond, t, r, is_diag)
        state = buf.state_dict()
        restored = ExpertBuffer.from_state_dict(state, torch.device('cpu'))
        self.assertEqual(len(restored), 2)
        self.assertEqual(restored.assigned, 2)
        self.assertTrue(torch.equal(restored.samples[0].x, x[0:1]))


class AssignmentTests(unittest.TestCase):
    def _state(self):
        return {
            'routed': {'A': 0, 'B': 0, 'S': 0},
            'discarded': {'A': 0, 'B': 0, 'S': 0},
            'diag_routed_B': 0,
        }

    def _inputs(self):
        x = torch.arange(6, dtype=torch.float32).reshape(6, 1, 1, 1)
        cond = TensorGroup(label=torch.arange(6))
        t = torch.tensor([0.9, 0.4, 0.2, 0.7, 0.5, 0.1])
        r = torch.tensor([0.1, 0.4, 0.2, 0.3, 0.5, 0.1])
        return x, cond, t, r, t == r

    @staticmethod
    def _labels(buf):
        return [int(s.cond.label.item()) for s in buf.samples]

    def test_dual_ownership_and_boundary(self):
        x, cond, t, r, is_diag = self._inputs()
        experts = {
            'A': SimpleNamespace(buffer=ExpertBuffer(capacity=8), frozen=False),
            'B': SimpleNamespace(buffer=ExpertBuffer(capacity=8), frozen=False),
        }
        state = self._state()
        assign_samples(experts, state, x, cond, t, r, is_diag, tau_train=0.3, mode='dual')
        self.assertEqual(self._labels(experts['A'].buffer), [0, 3])
        self.assertEqual(self._labels(experts['B'].buffer), [1, 2, 4, 5])
        self.assertEqual(state['routed'], {'A': 2, 'B': 4, 'S': 0})
        self.assertEqual(state['diag_routed_B'], 4)
        self.assertFalse(set(self._labels(experts['A'].buffer)) & set(self._labels(experts['B'].buffer)))

    def test_frozen_expert_discards_without_reassignment(self):
        x, cond, t, r, is_diag = self._inputs()
        experts = {
            'A': SimpleNamespace(buffer=ExpertBuffer(capacity=8), frozen=True),
            'B': SimpleNamespace(buffer=ExpertBuffer(capacity=8), frozen=False),
        }
        state = self._state()
        assign_samples(experts, state, x, cond, t, r, is_diag, tau_train=0.3, mode='dual')
        # A's routed samples are discarded, never copied into B.
        self.assertEqual(len(experts['A'].buffer), 0)
        self.assertEqual(self._labels(experts['B'].buffer), [1, 2, 4, 5])
        self.assertEqual(state['discarded']['A'], 2)
        self.assertEqual(state['discarded']['B'], 0)
        self.assertEqual(state['routed']['A'], 2)
        self.assertEqual(state['diag_routed_B'], 4)

    def test_both_frozen_still_counts_boundaries(self):
        x, cond, t, r, is_diag = self._inputs()
        experts = {
            'A': SimpleNamespace(buffer=ExpertBuffer(capacity=8), frozen=True),
            'B': SimpleNamespace(buffer=ExpertBuffer(capacity=8), frozen=True),
        }
        state = self._state()
        assign_samples(experts, state, x, cond, t, r, is_diag, tau_train=0.3, mode='dual')
        self.assertEqual(len(experts['A'].buffer), 0)
        self.assertEqual(len(experts['B'].buffer), 0)
        self.assertEqual(state['discarded'], {'A': 2, 'B': 4, 'S': 0})
        self.assertEqual(state['diag_routed_B'], 4)

    def test_single_mode_freeze_discards(self):
        x, cond, t, r, is_diag = self._inputs()
        experts = {'S': SimpleNamespace(buffer=ExpertBuffer(capacity=8), frozen=True)}
        state = self._state()
        assign_samples(experts, state, x, cond, t, r, is_diag, tau_train=0.0, mode='single')
        self.assertEqual(len(experts['S'].buffer), 0)
        self.assertEqual(state['routed']['S'], 6)
        self.assertEqual(state['discarded']['S'], 6)


class EmaTests(unittest.TestCase):
    def test_ema_update_does_not_touch_another_expert_ema(self):
        torch.manual_seed(3)
        net_a = torch.nn.Linear(2, 2)
        ema_a = torch.nn.Linear(2, 2)
        net_b = torch.nn.Linear(2, 2)
        ema_b = torch.nn.Linear(2, 2)
        with torch.no_grad():
            for p in [*ema_a.parameters(), *ema_b.parameters()]:
                p.zero_()
        before_b = [p.clone() for p in ema_b.parameters()]
        cfg = EasyDict(model=EasyDict(ema_halflife_steps=10.0, ema_rampup_ratio=None))
        update_ema(cfg, net_a, ema_a, k=5)
        self.assertTrue(any(float(p.detach().abs().sum()) > 0 for p in ema_a.parameters()))
        for p, before in zip(ema_b.parameters(), before_b):
            self.assertTrue(torch.equal(p, before))


class DataOrderTests(unittest.TestCase):
    def test_data_order_resumes_from_count(self):
        n = 20
        s0 = ResumableInfiniteSampler(n, seed=7, start_index=0)
        stream = [next(iter(s0)) for _ in range(1)]  # smoke the iterator exists
        self.assertEqual(len(stream), 1)
        from itertools import islice
        seq = list(islice(iter(ResumableInfiniteSampler(n, seed=7, start_index=0)), 12))
        resumed = list(islice(iter(ResumableInfiniteSampler(n, seed=7, start_index=8)), 4))
        self.assertEqual(resumed, seq[8:12])

    def test_dataloader_builds(self):
        ds = TensorDataset(torch.arange(20))
        loader = make_resumable_dataloader(ds, batch_size=4, seed=7, consumed_samples=0, num_workers=0, pin_memory=False)
        batch = next(iter(loader))
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0].shape, (4,))


if __name__ == '__main__':
    unittest.main()
