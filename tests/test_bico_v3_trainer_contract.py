"""Contract tests for the V3 expert update (server/training environment).

Importing the trainer pulls the full training stack, so this module skips in a
minimal CPU-only developer environment.  On the training server it exercises
the real `_optimizer_update` on CPU: one expert step must not mutate the other
expert's parameters, EMA, optimizer state, or successful-update counter.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.bico.buffers import ExpertBuffer
from src.structs import EasyDict, LossPhase, Nets, Optimizers, TensorGroup

try:
    from src.bico.trainer import (
        Expert,
        _apply_frozen,
        _freeze_controls,
        _optimizer_update,
    )
    _TRAINER_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - depends on installed extras
    Expert = _optimizer_update = _apply_frozen = _freeze_controls = None
    _TRAINER_IMPORT_ERROR = exc


class _FakeLoss:
    def __call__(self, *, net, x, cond, phase, cur_step, forced_t, forced_t_next, forced_alpha):
        del cond, phase, cur_step, forced_t, forced_t_next, forced_alpha
        pred = net(x).squeeze(-1)
        total = pred.square()
        return EasyDict(
            total=total,
            trajectory_FM=total,
            trajectory_consistency=torch.zeros_like(total),
        )


@unittest.skipUnless(
    Expert is not None,
    f'training stack unavailable: {_TRAINER_IMPORT_ERROR}',
)
class TrainerContractTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
