# V3 Stage-2 comparison

Generated: 2026-12-20 08:29:28

No selection is made by this script; it is a read-only report.

## Summary

| Experiment | Status | Mode | tau | N | K_A | K_B/S | P_A actual | P_A theory | R_A | R_B | Boundary |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0007-imagenet_folder_dit_v3-stage2-t1-G25000-1fbe8ca-dirty | complete | dual | 0.5 | 6400000 | 3118 | 21881 | 0.124745 | 0.125000 | 158 | 98 | 3199038 |
| 0008-imagenet_folder_dit_v3-stage2-t2-G25000-1fbe8ca | complete | dual | 0.293 | 6400000 | 6245 | 18754 | 0.249822 | 0.249925 | 141 | 115 | 3199038 |
| 0009-imagenet_folder_dit_v3-stage2-t3-G25000-1fbe8ca | complete | dual | 0.134 | 6400000 | 9377 | 15622 | 0.375091 | 0.374978 | 69 | 187 | 3199038 |

## 0007-imagenet_folder_dit_v3-stage2-t1-G25000-1fbe8ca-dirty

- Latest snapshot: `/home/sliu/qiangchen/Bilateral-Consistency-Flow/experiments/0007-imagenet_folder_dit_v3-stage2-t1-G25000-1fbe8ca-dirty/output/bico-snapshot-006400000.pt`
- Snapshot count: 2
- Final checkpoint: `/home/sliu/qiangchen/Bilateral-Consistency-Flow/experiments/0007-imagenet_folder_dit_v3-stage2-t1-G25000-1fbe8ca-dirty/output/bico-snapshot-006400000.pt`
- Routed: `{'A': 798366, 'B': 5601634}`
- Discarded: `{'A': 0, 'B': 0}`
- Buffer residual: `{'A': 158, 'B': 98}`
- Initial source: `{'path': '/data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt', 'sha256': '9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89', 'weight_type': 'raw', 'source_cfg_git_hash': '430b4dc', 'source_cfg_desc': 'alphaflow-sigmoid-latentspace-B-2'}`
- Checks: `{'p_a_actual_minus_theory': -0.00025531, 'k_a_neq_k_b': True, 'diag_expected_count': 3200000.0, 'diag_routed_B': 3199038, 'diag_fraction': 0.49984969, 'diag_fraction_matches_q': True, 'last_expert_update': {'expert': 'B', 'k': 21881, 'n_sampled': 6399888, 'alpha': 0.0, 'lr': 0.0001, 'loss_total': 0.9990317597985268, 'grad_norm': 0.3209324777126312, 'ema_beta': 0.9993666109310276, 'used_diag': 136}, 'log_health': {'update_events': 24999, 'global_events': 782, 'nonfinite_metric_values': 0, 'nonfinite_examples': [], 'k_sequence_ok': True, 'final_k_from_updates': {'B': 21881, 'A': 3118}, 'n_sampled_monotonic': True}}`

## 0008-imagenet_folder_dit_v3-stage2-t2-G25000-1fbe8ca

- Latest snapshot: `/home/sliu/qiangchen/Bilateral-Consistency-Flow/experiments/0008-imagenet_folder_dit_v3-stage2-t2-G25000-1fbe8ca/output/bico-snapshot-006400000.pt`
- Snapshot count: 2
- Final checkpoint: `/home/sliu/qiangchen/Bilateral-Consistency-Flow/experiments/0008-imagenet_folder_dit_v3-stage2-t2-G25000-1fbe8ca/output/bico-snapshot-006400000.pt`
- Routed: `{'A': 1598861, 'B': 4801139}`
- Discarded: `{'A': 0, 'B': 0}`
- Buffer residual: `{'A': 141, 'B': 115}`
- Initial source: `{'path': '/data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt', 'sha256': '9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89', 'weight_type': 'raw', 'source_cfg_git_hash': '430b4dc', 'source_cfg_desc': 'alphaflow-sigmoid-latentspace-B-2'}`
- Checks: `{'p_a_actual_minus_theory': -0.00010247, 'k_a_neq_k_b': True, 'diag_expected_count': 3200000.0, 'diag_routed_B': 3199038, 'diag_fraction': 0.49984969, 'diag_fraction_matches_q': True, 'last_expert_update': {'expert': 'B', 'k': 18754, 'n_sampled': 6399840, 'alpha': 0.0, 'lr': 0.0001, 'loss_total': 0.9989459663629532, 'grad_norm': 0.17535416781902313, 'ema_beta': 0.9992610344552187, 'used_diag': 168}, 'log_health': {'update_events': 24999, 'global_events': 782, 'nonfinite_metric_values': 0, 'nonfinite_examples': [], 'k_sequence_ok': True, 'final_k_from_updates': {'B': 18754, 'A': 6245}, 'n_sampled_monotonic': True}}`

## 0009-imagenet_folder_dit_v3-stage2-t3-G25000-1fbe8ca

- Latest snapshot: `/home/sliu/qiangchen/Bilateral-Consistency-Flow/experiments/0009-imagenet_folder_dit_v3-stage2-t3-G25000-1fbe8ca/output/bico-snapshot-006400000.pt`
- Snapshot count: 2
- Final checkpoint: `/home/sliu/qiangchen/Bilateral-Consistency-Flow/experiments/0009-imagenet_folder_dit_v3-stage2-t3-G25000-1fbe8ca/output/bico-snapshot-006400000.pt`
- Routed: `{'A': 2400581, 'B': 3999419}`
- Discarded: `{'A': 0, 'B': 0}`
- Buffer residual: `{'A': 69, 'B': 187}`
- Initial source: `{'path': '/data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt', 'sha256': '9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89', 'weight_type': 'raw', 'source_cfg_git_hash': '430b4dc', 'source_cfg_desc': 'alphaflow-sigmoid-latentspace-B-2'}`
- Checks: `{'p_a_actual_minus_theory': 0.00011278, 'k_a_neq_k_b': True, 'diag_expected_count': 3200000.0, 'diag_routed_B': 3199038, 'diag_fraction': 0.49984969, 'diag_fraction_matches_q': True, 'last_expert_update': {'expert': 'A', 'k': 9377, 'n_sampled': 6399856, 'alpha': 0.0, 'lr': 9.377062300000489e-05, 'loss_total': 0.9995376355946064, 'grad_norm': 0.833086371421814, 'ema_beta': 0.99852253625328, 'used_diag': 0}, 'log_health': {'update_events': 24999, 'global_events': 782, 'nonfinite_metric_values': 0, 'nonfinite_examples': [], 'k_sequence_ok': True, 'final_k_from_updates': {'B': 15622, 'A': 9377}, 'n_sampled_monotonic': True}}`

## Notes

- K, N and P_A/P_B come from the V3 trainer logs; boundary is the count routed to B.
- The trainer does not compute FID/FDD.
- Stage-2 25K is a coarse screen; the 100K/200K step requires a new user decision.
