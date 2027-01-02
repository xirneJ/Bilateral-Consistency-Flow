"""Contract tests for the V3 expert update (server/training environment).

Importing the trainer pulls the full training stack, so this module skips in a
minimal CPU-only developer environment.  On the training server it exercises
the real `_optimizer_update` on CPU: one expert step must not mutate the other
expert's parameters, EMA, optimizer state, or successful-update counter.
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.bico.buffers import ExpertBuffer
from src.bico.diagnostics import adamw_update_norm, flatten_grads, param_norm
from src.structs import EasyDict, LossPhase, Nets, Optimizers, TensorGroup

try:
    from src.bico.trainer import (
        Expert,
        _alpha_cfg,
        _apply_frozen,
        _freeze_controls,
        _load_latest_snapshot,
        _make_snapshot,
        _optimizer_update,
        _save_snapshot,
    )
    _TRAINER_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - depends on installed extras
    Expert = _optimizer_update = _apply_frozen = _freeze_controls = None
    _make_snapshot = _save_snapshot = _load_latest_snapshot = _alpha_cfg = None
    _TRAINER_IMPORT_ERROR = exc


class _FakeLoss:
    def __call__(self, *, net, x, cond, phase, cur_step, forced_t, forced_t_next, forced_alpha,
                 forced_noise=None, return_noise=False, adaptive_loss_scope='per_sample', target_net=None, imf_tangent=False):
        del cond, phase, cur_step, forced_t, forced_t_next, forced_alpha
        pred = net(x).squeeze(-1)
        total = pred.square()
        out = EasyDict(
            total=total,
            trajectory_FM=total,
            trajectory_consistency=torch.zeros_like(total),
        )
        if return_noise:
            out.noise_unscaled = torch.zeros_like(x) if forced_noise is None else forced_noise
        return out


@unittest.skipUnless(
    Expert is not None,
    f'training stack unavailable: {_TRAINER_IMPORT_ERROR}',
)
class TrainerContractTests(unittest.TestCase):
    def test_per_expert_alpha_schedule_selection(self):
        base = EasyDict(
            scheduler='constant', initial_value=0.0, end_value=0.0,
            change_init_steps=0, change_end_steps=0, gamma=1.0,
            clamp_value=0.0, discrete_training=False, up_clamp_value=None,
        )
        a = EasyDict(base, initial_value=0.005, end_value=0.005)
        b = EasyDict(base, initial_value=0.01, end_value=0.01)
        cfg = EasyDict(loss=EasyDict(alpha=base), bico=EasyDict(alpha_a=a, alpha_b=b))
        self.assertIs(_alpha_cfg(cfg, 'A'), a)
        self.assertIs(_alpha_cfg(cfg, 'B'), b)
        self.assertIs(_alpha_cfg(cfg, 'S'), base)
        cfg.bico.alpha_a = None
        cfg.bico.alpha_b = None
        self.assertIs(_alpha_cfg(cfg, 'A'), base)
        self.assertIs(_alpha_cfg(cfg, 'B'), base)

    def test_update_one_expert_leaves_other_optimizer_ema_and_k_untouched(self):
        torch.manual_seed(123)
        cfg = EasyDict(
            dataset=EasyDict(batch_gpu=4),
            training=EasyDict(grad_nan_to_num=False),
            model=EasyDict(
                grad_clip=EasyDict(norm=None),
                ema_halflife_steps=10.0,
                ema_rampup_ratio=None,
            ),
        )
        device = torch.device('cpu')
        batch = {
            'x': torch.randn(4, 2),
            'cond': TensorGroup(label=torch.arange(4)),
            't': torch.rand(4),
            'r': torch.rand(4),
            'is_diag': torch.tensor([True, False, True, False]),
        }

        net_a = torch.nn.Linear(2, 1)
        net_b = torch.nn.Linear(2, 1)
        ema_a = copy.deepcopy(net_a)
        ema_b = copy.deepcopy(net_b)
        opt_a = torch.optim.Adam(net_a.parameters(), lr=1e-2)
        opt_b = torch.optim.Adam(net_b.parameters(), lr=1e-2)
        exp_a = Expert(
            'A', Nets(net_a, ema_a), Optimizers(opt_a, None, None), ExpertBuffer(capacity=4)
        )
        exp_b = Expert(
            'B', Nets(net_b, ema_b), Optimizers(opt_b, None, None), ExpertBuffer(capacity=4)
        )

        b_net_before = [p.detach().clone() for p in net_b.parameters()]
        b_ema_before = [p.detach().clone() for p in ema_b.parameters()]
        a_net_before = [p.detach().clone() for p in net_a.parameters()]

        stats = _optimizer_update(cfg, exp_a, _FakeLoss(), device, batch, alpha=0.0)

        self.assertEqual(exp_a.k, 1)
        self.assertEqual(exp_b.k, 0)
        self.assertEqual(exp_a.used_diag, 2)
        self.assertEqual(exp_b.used_diag, 0)
        self.assertEqual(stats['diag_used'], 2)
        self.assertTrue(bool(opt_a.state))  # A's optimizer actually stepped.
        self.assertFalse(bool(opt_b.state))  # B's optimizer never stepped.
        self.assertTrue(any(not torch.equal(p, p0) for p, p0 in zip(net_a.parameters(), a_net_before)))
        self.assertTrue(all(torch.equal(p, p0) for p, p0 in zip(net_b.parameters(), b_net_before)))
        self.assertTrue(all(torch.equal(p, p0) for p, p0 in zip(ema_b.parameters(), b_ema_before)))

    def test_adamw_update_norm_matches_actual_parameter_delta(self):
        torch.manual_seed(7)
        net = torch.nn.Linear(5, 3)
        before = [p.detach().clone() for p in net.parameters()]
        opt = torch.optim.AdamW(
            net.parameters(), lr=1e-2, betas=(0.9, 0.95),
            eps=1e-8, weight_decay=0.0,
        )
        loss = net(torch.randn(8, 5)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        actual = math.sqrt(sum(float((p.detach() - b).pow(2).sum()) for p, b in zip(net.parameters(), before)))
        self.assertAlmostEqual(actual, adamw_update_norm(opt), places=5)

    def test_diagnostic_gradient_helpers(self):
        net = torch.nn.Linear(2, 1)
        loss = net(torch.randn(3, 2)).pow(2).sum()
        loss.backward()
        grads = flatten_grads(list(net.parameters()))
        self.assertEqual(grads.ndim, 1)
        self.assertGreater(param_norm(net.parameters()), 0.0)
        self.assertAlmostEqual(float(grads.norm()), math.sqrt(sum(float(p.grad.pow(2).sum()) for p in net.parameters())), places=5)

    def test_freeze_control_file_and_apply_discards_buffer(self):
        with tempfile.TemporaryDirectory(prefix='bico_freeze_test_') as root:
            control = Path(root) / 'bico_freeze.json'
            flags = _freeze_controls(control)
            self.assertEqual(flags, {'A': False, 'B': False, 'single': False})
            self.assertTrue(control.is_file())
            control.write_text(json.dumps({'A': True, 'B': False}), encoding='utf-8')
            flags = _freeze_controls(control)
            self.assertTrue(flags['A'])
            self.assertFalse(flags['B'])

            x = torch.zeros(2, 1, 1, 1)
            cond = TensorGroup(label=torch.arange(2))
            t = torch.tensor([0.4, 0.2])
            r = torch.tensor([0.4, 0.2])
            buf = ExpertBuffer(capacity=4)
            buf.append(x, cond, t, r, t == r)
            experts = {
                'A': SimpleNamespace(buffer=buf, frozen=False),
                'B': SimpleNamespace(buffer=ExpertBuffer(capacity=4), frozen=False),
            }
            event_path = Path(root) / 'events.jsonl'
            cleared = _apply_frozen(experts, flags, event_path, now=123.0)
            self.assertEqual(cleared, {'A': 2})
            self.assertTrue(experts['A'].frozen)
            self.assertEqual(len(experts['A'].buffer), 0)
            self.assertFalse(experts['B'].frozen)
            events = [json.loads(line) for line in event_path.read_text(encoding='utf-8').splitlines() if line]
            self.assertEqual(events[-1]['event'], 'freeze')
            self.assertEqual(events[-1]['discarded_buffer'], 2)
            # A second call must not discard or log the same buffer again.
            self.assertEqual(_apply_frozen(experts, flags, event_path, now=124.0), {})
            again = [json.loads(line) for line in event_path.read_text(encoding='utf-8').splitlines() if line]
            self.assertEqual(len(again), 1)

    def test_snapshot_save_restore_contains_complete_expert_state(self):
        torch.manual_seed(77)
        cfg = EasyDict(
            dataset=EasyDict(batch_gpu=2),
            training=EasyDict(grad_nan_to_num=False),
            model=EasyDict(
                grad_clip=EasyDict(norm=None),
                ema_halflife_steps=10.0,
                ema_rampup_ratio=None,
            ),
            bico=EasyDict(
                mode='dual', q_diag=0.5, tau_train=0.3,
                reference_batch=256, expert_batch=4,
            ),
        )
        batch = {
            'x': torch.randn(4, 2),
            'cond': TensorGroup(label=torch.arange(4)),
            't': torch.rand(4),
            'r': torch.rand(4),
            'is_diag': torch.tensor([True, False, True, False]),
        }
        net_a = torch.nn.Linear(2, 1)
        net_b = torch.nn.Linear(2, 1)
        ema_a = copy.deepcopy(net_a)
        ema_b = copy.deepcopy(net_b)
        opt_a = torch.optim.Adam(net_a.parameters(), lr=1e-2)
        opt_b = torch.optim.Adam(net_b.parameters(), lr=1e-2)
        exp_a = Expert(
            'A', Nets(net_a, ema_a), Optimizers(opt_a, None, None), ExpertBuffer(capacity=4)
        )
        exp_b = Expert(
            'B', Nets(net_b, ema_b), Optimizers(opt_b, None, None), ExpertBuffer(capacity=4)
        )
        _optimizer_update(cfg, exp_a, _FakeLoss(), torch.device('cpu'), batch, alpha=0.0)
        exp_a.buffer.append(batch['x'], batch['cond'], batch['t'], batch['r'], batch['is_diag'])
        exp_b.buffer.append(batch['x'], batch['cond'], batch['t'], batch['r'], batch['is_diag'])

        global_state = {
            'n_sampled': 8,
            'routed': {'A': 2, 'B': 6},
            'discarded': {'A': 0, 'B': 0},
            'diag_routed_B': 2,
        }
        snapshot = _make_snapshot(
            {'A': exp_a, 'B': exp_b}, global_state, cfg,
            target_samples=8, data_consumed=8,
        )
        self.assertEqual(snapshot['bico_version'], 3)
        self.assertEqual(snapshot['mode'], 'dual')
        self.assertEqual(snapshot['data_consumed'], 8)
        self.assertEqual(snapshot['experts']['A']['k'], 1)
        self.assertEqual(snapshot['experts']['B']['k'], 0)
        self.assertTrue(bool(snapshot['experts']['A']['optimizer']['state']))
        self.assertFalse(bool(snapshot['experts']['B']['optimizer']['state']))
        self.assertIn('rng', snapshot)
        self.assertIn('cfg', snapshot)

        with tempfile.TemporaryDirectory(prefix='bico_snapshot_test_') as root:
            output = Path(root) / 'output'
            path = output / 'bico-snapshot-000000008.pt'
            latest = output / 'bico-latest.txt'
            _save_snapshot(path, snapshot, latest)
            loaded_latest = _load_latest_snapshot(output, explicit=None)
            loaded_explicit = _load_latest_snapshot(output, explicit=str(path))
            self.assertIsNotNone(loaded_latest)
            self.assertIsNotNone(loaded_explicit)
            for loaded in (loaded_latest, loaded_explicit):
                self.assertEqual(loaded['data_consumed'], 8)
                self.assertEqual(loaded['experts']['A']['k'], 1)
                self.assertEqual(loaded['experts']['B']['k'], 0)
                self.assertTrue(bool(loaded['experts']['A']['optimizer']['state']))
                self.assertEqual(loaded['experts']['A']['buffer']['capacity'], 4)
                self.assertEqual(len(loaded['experts']['A']['buffer']['samples']), 4)
                self.assertEqual(len(loaded['experts']['B']['buffer']['samples']), 4)
                self.assertEqual(loaded['rng']['torch'].shape, snapshot['rng']['torch'].shape)


if __name__ == '__main__':
    unittest.main()
