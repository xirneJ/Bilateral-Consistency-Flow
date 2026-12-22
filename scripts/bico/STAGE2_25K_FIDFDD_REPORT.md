# V3 Stage-2 25K FID/FDD quality screen

This is the fixed 10K-sample quality screen requested after the 25K training
runs, with 50K confirmations of leading candidates and a separate NFE=1
one-step check.  It is not the Stage-7 inference search.

## Protocol

- Checkpoints: final `bico-snapshot-006400000.pt` of T1/T2/T3/tau020/tau024.
- `tau_route = tau_train`: 0.5 / 0.293 / 0.134 / 0.20 / 0.24.
- `use_ema=true`.
- NFE=2, fixed custom time grid `[1.0, 0.1, 0.0]`: A handles the 0.9 interval
  and B the 0.1 interval for every candidate.
- 10,000 generated samples per candidate, seeds `0-9999`, batch 32.
- Real reference: independent 50K ImageNet validation folder
  (`imagenet_val_flat`), using the official `scripts/evaluate.py` pipeline.
- Metrics: `fid10k_full` and `dinofid10k_full` (FDD).

Generation completed at 08:55; every candidate reported 10,000 A calls and
10,000 B calls (`per_sample_nfe_a=1`, `per_sample_nfe_b=1`), so both experts
were active.

## Results

| Candidate | FID-10K (50K real) | DINO-FID-10K (FDD) |
|---|---:|---:|
| T1 (`tau=0.500`) | 45.7130 | 910.0688 |
| T2 (`tau=0.293`) | 39.9987 | 863.5517 |
| tau020 (`tau=0.200`) | **39.3861** | **861.0778** |
| tau024 (`tau=0.240`) | 41.5392 | 871.8819 |
| T3 (`tau=0.134`) | 324.0456 | 2620.4613 |

Raw result JSON files are under
`scripts/bico/v3-stage2-25k-results/`.

## T2 50K confirmation

The leading candidate T2 was confirmed with 50,000 generated samples under the
same protocol (`tau_route=0.293`, NFE=2, grid `[1.0,0.1,0.0]`, seeds
`0-49999`, EMA).  Its `bico_nfe.json` reports 50,000 A calls and 50,000 B calls
(per sample 1 A + 1 B).

| Candidate | FID-50K | DINO-FID-50K |
|---|---:|---:|
| T2 (`tau=0.293`) | 37.0960 | 830.9514 |
| tau020 (`tau=0.200`) | **36.1148** | **827.0090** |

The 50K result confirms the 10K ordering: T2's FID improves from 39.9987
(10K) to 37.0960 (50K), and DINO-FID improves from 863.5517 to 830.9514.
T1/T3/tau024 were not run at 50K.  T2 remains the leading 50K-confirmed 25K
candidate.

The new tau020 candidate is the best 10K candidate on both metrics by a small
margin over T2.  Its 50K confirmation completed on 2026-12-21 at 15:59 under
the same protocol (seeds `0-49999`): FID-50K `36.1148`, DINO-FID-50K
`827.0090`, both better than T2's 50K results.  tau020 is therefore the best
25K candidate at both 10K and 50K.

## NFE=1 one-step FID/FDD check

The one-step check uses the same final checkpoints and `tau_route = tau_train`,
but `custom_t_steps=[1.0,0.0]` with `num_steps=1`.  Every candidate reports
10,000 A calls and 0 B calls (per-sample NFE=1), as expected because the single
1.0 interval is above every training threshold.  Seeds are `0-9999`; the real
reference is the same independent 50K validation folder.

| Candidate | FID-1step | DINO-FID-1step | FID-2step (10K) | DINO-FID-2step (10K) |
|---|---:|---:|---:|---:|
| T1 | 41.4933 | 863.0437 | 45.7130 | 910.0688 |
| T2 | 38.5819 | 836.3477 | 39.9987 | 863.5517 |
| tau020 | **38.4218** | 838.5656 | 39.3861 | 861.0778 |
| tau024 | 39.8866 | 844.6356 | 41.5392 | 871.8819 |
| T3 | 318.7819 | 2646.0812 | 324.0456 | 2620.4613 |

- One-step FID is lower than the fixed two-step 10K FID for all five
  candidates; one-step DINO-FID is lower for T1/T2/tau020/tau024 and slightly
  higher for T3.
- One-step FID ranking: tau020, T2, tau024, T1, T3.  One-step DINO-FID ranking:
  T2, tau020, tau024, T1, T3.  The two leading candidates are very close.
- The one-step path calls only A; it cannot assess B's contribution.  The
  better one-step numbers do not by themselves show that one-step generation
  is generally better than the fixed two-step grid.

## Interpretation

- Under the 10K screen, **tau020 is best on both FID and DINO-FID**, narrowly
  ahead of T2; tau024 is third; T1 is fourth; T3 is much worse.
- At 50K, **tau020 leads T2 on both metrics** (FID 36.1148 vs 37.0960;
  DINO-FID 827.0090 vs 830.9514).  The margin is small but consistent across
  both 50K and 10K; T2 is second.  T1, T3 and tau024 were not run at 50K.
- T3 is much worse (about 8.1x T2 FID and 3.0x T2 DINO-FID), despite giving A
  the most training and the highest A learning rate.  T3 also had the highest
  A gradient variance; this quality result is consistent with T3's A being
  less stable / not yet well optimized at 25K.
- This ranking is under one fixed inference grid.  T3 in particular could be
  affected by inference-grid mismatch; the guide's Stage-7 route/time-grid
  search has not been run.  The 25K checkpoints also have A still inside the
  10K LR warmup.
- The 10K screen is coarse.  tau020 and T2 have 50K confirmations; T1, T3 and
  tau024 remain 10K-only.  A Stage-7 inference-grid search has not been run.

## Checkpoint/FID trend plan

The G=100K extensions (currently paused) use
`checkpoint_every_global_samples=3200000` (G=12,500) and retain every snapshot.
The existing 25K snapshots at 3.2M/6.4M samples are kept; if extensions resume
they will add snapshots at 9.6M, 12.8M, 16.0M, 19.2M, 22.4M and 25.6M samples.
The planned trend evaluation uses the same fixed 10K seeds and the same NFE=1
protocol (and optionally the fixed two-step grid) for each retained checkpoint,
so the FID/FDD points are comparable.  This evaluation is done offline
after/at checkpoints to avoid interfering with training.

## Next decisions

The user chose G=100K extensions for tau020 and T2 on 2026-12-21, then at
19:08 changed the plan to short/medium determination first.  The 100K queue
was stopped before its 9.6M checkpoint; no 100K or 200K run is active.

A G=5K p0 short screen at fixed tau=0.20 (control, q025, poff,
q025+poff) completed all four arms by 2026-12-22 06:41.  Its first FID watcher
had a glob bug and produced no FID; a corrected short-FID runner completed at
08:49.  The 25K medium chain started q025 at 08:51 in experiment 0020; the
corrected medium FID watcher waits for the medium queue end.  The partial 0019
q025 25K start was terminated before its first checkpoint.  Remaining options
after the short/medium screen:

1. G=100K extension only for finalists;
2. Stage-7 inference route/time-grid search;
3. stop at 25K/100K.

The FID/FDD evaluation used GPU0 only; no other GPU was touched.
