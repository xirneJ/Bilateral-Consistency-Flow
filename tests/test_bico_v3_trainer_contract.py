"""Contract tests for the V3 expert update (server/training environment).

Importing the trainer pulls the full training stack, so this module skips in a
minimal CPU-only developer environment.  On the training server it exercises
the real `_optimizer_update` on CPU: one expert step must not mutate the other
expert's parameters, EMA, optimizer state, or successful-update counter.
"""
from __future__ import annotations

import copy
import unittest

import torch

from src.bico.buffers import ExpertBuffer
from src.structs import EasyDict, LossPhase, Nets, Optimizers, TensorGroup

try:
    from src.bico.trainer import Expert, _optimizer_update
    _TRAINER_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - depends on installed extras
    Expert = _optimizer_update = None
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


if __name__ == '__main__':
    unittest.main()
