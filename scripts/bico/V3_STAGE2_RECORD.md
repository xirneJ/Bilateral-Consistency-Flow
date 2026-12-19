# V3 Stage-2 record: C2 T1/T2/T3 (G=25K)

Status: **T1 and T2 complete; T3 running.**  This file is a running record,
not the final Stage-2 comparison report.

## Queue

Server queue process and script:

```text
process: 1412
script: experiments/bico/_queue/start_stage2_v3_G25000.sh
log:    experiments/bico/_queue/v3-stage2-G25000.log
```

The queue runs, in order:

```bash
env/bin/python infra/launch.py bico-v3-c2-<T> \
  bico.init_checkpoint=/data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt \
  bico.global_budget=25000 \
  bico.checkpoint_every_global_samples=3200000 \
  bico.log_every_global_samples=8192 \
  desc=v3-stage2-<T>-G25000
```

for `T in t1 t2 t3`.  `CUDA_VISIBLE_DEVICES=0`; GPU1 is not used.

| Candidate | `tau_train` | Expected `P_A` | Expected `P_B` | Mode |
|---|---:|---:|---:|---|
| T1 (`bico-v3-c2-t1`) | 0.500 | 0.125 | 0.875 | dual |
| T2 (`bico-v3-c2-t2`) | 0.293 | 0.250 | 0.750 | dual |
| T3 (`bico-v3-c2-t3`) | 0.134 | 0.375 | 0.625 | dual |

Common values: `q_diag=0.5`, `alpha=0`, `reference_batch=256`,
`expert_batch=256`, raw official init, 10K warmup then constant `1e-4`.
Expected `P_A = (1-q_diag)*(1-tau_train)^2` under the Uniform common p0.

## T1 complete

- Experiment directory:
  `experiments/0007-imagenet_folder_dit_v3-stage2-t1-G25000-1fbe8ca-dirty`
- `-dirty` marker: at launch the repository had untracked scratch `outputs/`
  from the generation smoke; the training code copied is commit `1fbe8ca`.
- Final `run_end` (2026-12-18, queue moved to T2 at 14:31):
  - `N_sampled=6,400,000` (G=25,000)
  - `K_A=3118`, `K_B=21881` (sum 24,999; residual buffers 158/98)
  - `P_A=0.1247446875` (theory 0.125)
  - `P_B=0.8752553125` (theory 0.875)
  - `routed`: A=798,366, B=5,601,634
  - `diag_routed_B=3,199,038` (expected 3,200,000)
  - discarded A/B = 0/0
  - final checkpoint:
    `.../0007-.../output/bico-snapshot-006400000.pt`
- Intermediate checkpoint: `bico-snapshot-003200000.pt`.

### T1 analysis

- Routing correctness: `P_A=0.1247447` vs theory `0.125` (about -0.2%, within
  the 6.4M-sample binomial variation); diagonal fraction `0.49985` vs `q_diag=0.5`;
  all 3,199,038 diagonal samples are in B's route; no discards.
- Update accounting: A used `3118*256+158=798,366` samples; B used
  `21881*256+98=5,601,634`; total 6,400,000. K sum 24,999 plus one residual
  batch (A 158/B 98) explains the missing 25,000th update.
- A is the B-heavy case: A receives 12.47% of all samples, about 24.9% of the
  off-diagonal samples; B receives 7.02x as many optimizer updates as A.
- Important optimization caveat: the independent LR schedule leaves A at
  `3.1187e-05` (31.2% of the 10K-step warmup) while B is at the final `1e-4`.
  At G=25K, A remains in warmup for all T1/T2/T3 candidates (expected K_A
  3125/6250/9375); this must be considered when comparing their 25K results.
- Training health: 24,999 updates, zero non-finite metric values, finite
  gradient norms (A mean 0.241, B mean 0.214; no explosion), and stable EMA
  updates. A's TFM/TC component losses are not directly comparable with B's
  because A only receives off-diagonal/high-delta samples and is still early
  in LR warmup.
- No FID/FDD was measured; T1 alone cannot establish generation quality or
  select the Stage-2 threshold. T2/T3 are still required.

## T2 complete

- Experiment directory:
  `experiments/0008-imagenet_folder_dit_v3-stage2-t2-G25000-1fbe8ca`
- Started 2026-12-18 14:31; completed 2026-12-19 08:50 (queue moved to T3 at
  08:50); duration about 18h19m.
- Final `run_end`:
  - `N_sampled=6,400,000` (G=25,000)
  - `K_A=6245`, `K_B=18754` (sum 24,999; residual buffers 141/115)
  - `P_A=0.24982203125` (theory 0.2499245)
  - `P_B=0.75017796875` (theory 0.7500755)
  - `routed`: A=1,598,861, B=4,801,139
  - `diag_routed_B=3,199,038` (expected 3,200,000)
  - discarded A/B = 0/0
  - final checkpoint:
    `.../0008-.../output/bico-snapshot-006400000.pt`
- T2 A received 24.98% of samples and 6245 updates; B received 75.02% and
  18754 updates. A's final LR was 6.245e-5 (62.45% of the 10K warmup), still
  below B's final 1e-4.
- T1/T2 both have the same diagonal count (3,200,000 expected; 3,199,038
  observed), consistent with the shared p0/q_diag; the routing shares match
  theory. No FID/FDD was run.

### T1/T2 comparison

- Both runs have 24,999 updates and one residual batch; total N and global G are
  identical. T1 `K_A/K_B=3118/21881`; T2 `6245/18754`. Doubling A's sample
  share approximately doubles A updates and reduces B updates, while the B/A
  update ratio falls from about 7.02 to 3.00.
- Independent LR explains an important part of the difference: A's final LR is
  `3.1187e-05` in T1 and `6.2454e-05` in T2 (still below the final `1e-4`),
  while B is at `1e-4` in both. The 25K budget is therefore not a fully warmed
  A comparison.
- A's mean `loss_tfm` falls from 1.334 (T1) to 1.216 (T2); B's from 0.974 to
  0.952. A's mean gradient norm rises 0.241 -> 0.279; B's falls 0.214 -> 0.189.
  These are not pure threshold effects: T2's A also receives more updates, a
  higher LR, and a wider/easier set of off-diagonal `t-r` samples; A and B also
  see different sample domains.
- Both runs have zero non-finite values, no discarded samples and correct
  diagonal/route accounting. T1 and T2 are therefore valid engineering runs,
  but they do not establish which threshold has better generation quality.
  T3 and a quality metric (FID/FDD) are still needed.

## T3 current state

- Experiment directory:
  `experiments/0009-imagenet_folder_dit_v3-stage2-t3-G25000-1fbe8ca`
- Started 2026-12-19 08:50; last checked 2026-12-19 15:22.
- Current global: `N_sampled=2,105,344`, `K_A=3079`, `K_B=5144`, about 32.9%
  of 6.4M.
- Current `tau_train=0.134`; `P_A≈0.3744` (theory 0.374978).
- `diag_routed_B=1,053,202`; buffers A/B=53/203; discarded 0/0.
- No checkpoint yet (first at 3,200,000 samples).
- T3 is the last queued run.

## What is still to do

- Let T3 complete; compare all three at the 25K stage using `P_A`, `P_B`, K,
  residuals, boundary counts and the per-expert diagnostics.
- The guide's next budget step (100K comparison for the selected candidate,
  then 200K confirmation) requires a new user decision; do not start it here.
- **User decision (2026-12-17): after T1/T2/T3 complete, stop and report the
  25K summary; do not automatically start G=100K.**  The 100K/200K budgets
  remain pending a new explicit decision.
- One-time scheduled report check: `2026-12-20 18:00 Asia/Shanghai`
  (task `schedule-2056fec1-cdb1-434b-b103-cd664f171236`).  It checks whether
  the three 25K runs have `run_end`, generates the report if complete, reports
  partial/failed state otherwise, and does not start further training.
- No FID/FDD is measured by the trainer.  Any quality comparison must use
  `scripts/bico/evaluate_v3.sh` on a fixed generated set.
