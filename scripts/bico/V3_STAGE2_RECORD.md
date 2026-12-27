# V3 Stage-2 record: C2 T1/T2/T3 (G=25K)

Status: **T1, T2 and T3 complete.**  The final 25K comparison report is
[STAGE2_25K_REPORT.md](STAGE2_25K_REPORT.md); this file retains the detailed
running record and analysis.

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

## Refinement candidates requested on 2026-12-20

The user asked to keep T1/T2/T3 and add two threshold candidates at `tau_train`
0.20 and 0.24.  They are Stage-2 refinement runs at the same Stage-2 budget
`G=25,000` (not 100K), with the same `q_diag=0.5`, `alpha=0`, raw official
init, `reference_batch/expert_batch=256`, seed 1 and 10K warmup.

| Candidate | config | `tau_train` | Expected `P_A` | Expected `P_B` |
|---|---|---:|---:|---:|
| tau020 | `bico-v3-c2-tau020` | 0.200 | 0.3200 | 0.6800 |
| tau024 | `bico-v3-c2-tau024` | 0.240 | 0.2888 | 0.7112 |

Expected A/B optimizer-update counts at G=25K are 8,000/17,000 and
7,220/17,780 before residual-batch effects; A would still be inside the 10K
warmup.  The two runs use training code commit `1fbe8ca`, exactly matching
T1/T2/T3, while the new registry entries live in the later documentation
commit.  The existing T1/T2/T3 runs remain in the comparison.

The queue started on GPU0 at 2026-12-20 10:11.  `tau020` is
`experiments/0010-imagenet_folder_dit_v3-stage2-tau020-G25000-1fbe8ca-dirty`
(saved config `tau_train: 0.2`).  It completed on 2026-12-21 at 01:06
(duration about 14h55m):

- `N_sampled=6,400,000`, `P_A=0.3199665625` (theory 0.3200),
  `P_B=0.6800334375`;
- `K_A=7999`, `K_B=17000` (sum 24,999; residual buffers 42/214);
- routed A=2,047,786, B=4,352,214; `diag_routed_B=3,199,038`;
- discarded 0/0;
- final checkpoint:
  `.../0010-.../output/bico-snapshot-006400000.pt`;
- training diagnostics (24,999 updates, no non-finite values):
  A mean `loss_tfm=1.1710`, final 1.1185, mean `grad_norm=0.2858`,
  max 1.108, final LR `7.999e-5`; B mean `loss_tfm=0.9461`, final 0.9443,
  mean `grad_norm=0.1704`, max 0.6609, final LR `1e-4`.

`tau024` (`experiments/0011-...-tau024-G25000-1fbe8ca-dirty`) completed on
2026-12-21 at 15:09 (duration about 14h03m):

- `N_sampled=6,400,000`, `P_A=0.28872625` (theory 0.2888),
  `P_B=0.71127375`;
- `K_A=7218`, `K_B=17781` (sum 24,999; residual buffers 40/216);
- routed A=1,847,848, B=4,552,152; `diag_routed_B=3,199,038`;
- discarded 0/0;
- final checkpoint:
  `.../0011-.../output/bico-snapshot-006400000.pt`;
- training diagnostics (24,999 updates, no non-finite values):
  A mean `loss_tfm=1.1897`, final 1.1790, mean `grad_norm=0.2838`,
  max 1.150, final LR `7.218e-5`; B mean `loss_tfm=0.9484`, final 0.9414,
  mean `grad_norm=0.1770`, max 0.6510, final LR `1e-4`.

Local SSH jobs were reset at 2026-12-20 12:11, but the remote training queue
and the post-training watcher survived.  At 15:11 the watcher pulled latest
code and ran the 10K FID/FDD screen; it completed at 15:27.  tau020 is best on
both 10K metrics (FID 39.3861, DINO-FID 861.0778), narrowly ahead of T2
(39.9987 / 863.5517); tau024 is third (41.5392 / 871.8819).  The tau020 50K
confirmation completed at 15:59: FID-50K `36.1148`, DINO-FID-50K `827.0090`,
both better than T2's 50K results.  tau020 is the leading 25K candidate.

A post-training watcher started at 2026-12-20 10:37.  After both new runs
reached `run_end` and the training queue ended, it restored the server to
latest code and ran the same 10K fixed-grid FID/FDD screen for tau020 and
tau024 (seeds 0-9999, independent 50K validation reference).  This is the
established quality screen, not a new training budget and not 100K/200K.

## G=100K extension (tau020 then T2)

On 2026-12-21 the user chose G=100K extensions for tau020 and T2, resuming
from their final 25K `bico-snapshot-006400000.pt` snapshots (global budget
100,000, not a restart).  The extension uses current code `e795f22` and
absolute resume paths.

Two initial attempts need to be noted: 0012 failed because the resume path was
relative to the new experiment directory; 0013 started with an absolute path
but was terminated at about 16:10 so the requested one-step FID screen could
run first.  The final queue started at 16:49:

- `0014` is tau020; its first global log is `N=6,406,144`,
  `K_A=8006/K_B=17017`, continuing the 25K `K_A=7999/K_B=17000`;
- T2 is queued next (new experiment directory 0015 once launched);
- remaining work is 25,600,000 - 6,400,000 = 19,200,000 samples per candidate;
  rough total ETA is 4-4.5 days for both, under normal continuous operation.
- checkpoint cadence is `checkpoint_every_global_samples=3200000` (G=12,500).
  The existing 25K snapshots at 3.2M/6.4M are retained; the 100K extensions
  will retain snapshots at 9.6M, 12.8M, 16.0M, 19.2M, 22.4M and 25.6M samples.
  No snapshot is deleted or overwritten; later fixed-seed 10K one-step and
  two-step FID/FDD can be computed at every retained checkpoint for a
  training trend.

On 2026-12-21 19:08 the user changed the plan: do all short/medium
determinations first and do not advance the existing groups into 100K.  The
100K queue was stopped.  0014's last global log was `N=7,438,336`; it did not
reach the 9.6M checkpoint.  0012/0013/0014 are not continued; no 100K run is
currently active.

## Short p0 screening at G=5,000

With `tau_train` fixed at 0.20 (no boundary change), four short arms were
launched on 2026-12-21 at 19:10 using code `e795f22`:

| Arm | config | q_diag | off-diagonal | P_A / P_B | B off-diag | B diag fraction |
|---|---|---:|---|---:|---:|---:|
| control | `bico-v3-c2` | 0.50 | uniform | 0.320 / 0.680 | 0.180 | 73.5% |
| q025 | `bico-v3-c2-q025` | 0.25 | uniform | 0.481 / 0.519 | 0.270 | 48.0% |
| poff | `bico-v3-c2-poff-logitnorm` | 0.50 | logitnorm triangle | 0.252 / 0.748 | 0.248 | 66.8% |
| q025_poff | `bico-v3-c2-poff-logitnorm` + `bico.q_diag=0.25` | 0.25 | logitnorm triangle | 0.378 / 0.622 | 0.373 | 40.1% |

The P_A/P_B entries are a 1M-sample CPU Monte Carlo of the actual sampler at
fixed tau=0.20.  They already show the tradeoff that the training must test:

- control is A-underweighted and B-diagonal-heavy;
- q025 makes total K nearly equal, but A still gets more non-diagonal samples;
- poff gives A/B almost equal non-diagonal counts, but B total remains 0.748;
- q025_poff gives A/B almost equal non-diagonal counts (0.378 vs 0.373) and
  reduces B's diagonal fraction to 40.1%, but B total is still 0.622.

At G=25K the expected A/B update counts from these probabilities are about
8.0K/17.0K, 12.0K/13.0K, 6.3K/18.7K and 9.4K/15.6K respectively.  Only q025
would put both experts above the 10K warmup by 25K; this is why it is the most
direct arm for testing "equal total training".

All four arms completed, starting from the raw official init with budget
`G=5,000` and the same seed (checkpoint every 3.2M, so only the final at this
budget):

| Arm | Folder | Completed | P_A actual | K_A / K_B | diag routed B | discarded |
|---|---|---|---:|---:|---:|---:|
| control | 0015 | 2026-12-21 22:02 | 0.3194227 | 1597 / 3402 | 640585 | 0/0 |
| q025 | 0016 | 2026-12-22 00:54 | 0.4798977 | 2399 / 2600 | 319774 | 0/0 |
| poff | 0017 | 2026-12-22 03:46 | 0.2512086 | 1256 / 3743 | 640585 | 0/0 |
| q025_poff | 0018 | 2026-12-22 06:41 | 0.3775313 | 1887 / 3112 | 319774 | 0/0 |

These reproduce the Monte-Carlo expectations.  The full 5K screen therefore
shows the intended sample-budget ordering: q025 raises A to 48% of updates,
poff keeps A at 25% while giving B about the same non-diagonal count as A, and
q025_poff gives A about 38% with B only 40% diagonal.  No short FID exists yet.

The original post-short FID watcher had a glob bug: its pattern
`*-v3-short-<label>-...` did not match directories named
`0015-imagenet_folder_dit_v3-short-...` (underscore before `v3`).  At 06:41 it
logged `ERROR no dir` for all four arms and wrote `SHORT_POSTFID_DONE` without
generating FID.  The old medium chain saw that marker and started q025 25K at
06:43 in experiment 0019; that partial run had reached `N=483,328` and had no
checkpoint when it was terminated at 07:50.  The old medium FID watcher had
the same glob bug.

A corrected short-FID runner was launched at 07:51 on GPU0 (glob
`*v3-short-<label>-...`, 10K seeds 0-9999, both NFE=1 and fixed NFE=2).  A new
full 2x2 medium chain (q025 / poff / q025_poff, G=25K; existing tau020 is the
control) and a corrected medium FID watcher wait for its `SHORT_FID_DONE`
marker.  Partial experiment 0019 is not counted as a medium result and will
not be used by the FID watcher (it has no final snapshot).  No 100K training
has been queued.

### Short FID results

The corrected short-FID runner completed at 2026-12-22 08:49:51; the
corrected medium chain then started q025 25K at 08:51 in experiment 0020.
The short FID values (10K seeds 0-9999, independent 50K reference) are:

| Arm | NFE=1 FID | NFE=1 DINO-FID | NFE=2 FID | NFE=2 DINO-FID |
|---|---:|---:|---:|---:|
| control | 38.4058 | 828.0417 | 39.8903 | 859.6255 |
| q025 | 38.0850 | 827.5483 | 39.7115 | 858.9822 |
| poff | 39.1485 | 822.8236 | 39.8194 | 855.3578 |
| q025_poff | 38.8060 | 815.2337 | 39.4830 | 850.7745 |

Observations from the short 5K screen:

- fixed NFE=2 `[1.0, 0.1, 0.0]` is worse than NFE=1 for every arm;
- q025 has the best NFE=1 FID, while q025_poff has the best NFE=1
  DINO-FID and the best NFE=2 FID/DINO;
- poff has good DINO but the worst NFE=1 FID, so the DINO and FID rankings
  disagree at this budget;
- control is worst on NFE=2 FID/DINO and mid-pack on NFE=1 FID, consistent
  with its severe A/B update imbalance.

These are 5K screen results, not the final p0 selection.  The full 25K 2x2
medium comparison is required before choosing p0 or starting 100K.  A
standalone summary is in [SHORT_P0_FIDFDD_REPORT.md](SHORT_P0_FIDFDD_REPORT.md).

## Medium p0 screening at G=25,000

The corrected 25K chain started q025 at 2026-12-22 08:50 in experiment
0020.  It finished at 23:03 with:

- `N=6,400,000`, `P_A=0.47989625`, `K_A=11997 / K_B=13002`;
- `diag_routed_B=1,599,620`, discarded A/B = 0/0;
- both A and B above the 10K-update warmup;
- retained snapshots at 3.2M (15:55) and 6.4M (final);
- final checkpoint:
  `.../0020-.../output/bico-snapshot-006400000.pt`.

Its 25K FID is still pending; the medium FID watcher waits for all three p0
medium arms.  poff 25K finished on 2026-12-23 13:21 in experiment 0021
(directory suffix `-dirty`):

- `N=6,400,000`, `P_A=0.251504375`, `K_A=6287 / K_B=18712`;
- `diag_routed_B=3,199,038`, discarded A/B = 0/0;
- A ended below the 10K warmup, B above;
- retained snapshots at 3.2M (06:12) and 6.4M (final);
- final checkpoint:
  `.../0021-...-dirty/output/bico-snapshot-006400000.pt`.

q025_poff 25K started at 13:21 in experiment 0022 (directory suffix `-dirty`);
it finished at 2026-12-24 03:39 with `N=6,400,000`,
`P_A=0.3774228125`, `K_A=9435 / K_B=15564`, zero discarded samples, and
3.2M/6.4M snapshots.  The 25K medium queue is complete; no 100K run is active.

### Medium p0 final FID and late-A instability

All three medium arms and the five existing 25K arms have both a 6.4M final
FID and a 3.2M trend FID (NFE=1 and NFE=2, 10K fixed seeds; two-step uses the
fixed `[1.0, 0.1, 0.0]` grid).  The medium final results are:

| Arm | NFE=1 FID / DINO | NFE=2 FID / DINO |
|---|---:|---:|
| q025 | 213.3097 / 2466.3197 | 215.1028 / 2415.4768 |
| poff | 38.9883 / 828.6469 | 40.0433 / 862.1751 |
| q025_poff | 80.1241 / 1218.1504 | 79.8482 / 1236.4764 |

For reference, the old tau020 25K final result is NFE=1
`38.4218 / 838.5656` and NFE=2 `39.3861 / 861.0778`.  The new p0 final
results therefore do not beat tau020; q025 and q025_poff collapse at the
6.4M endpoint while poff remains stable.

The 3.2M trend values show that q025 and q025_poff were still good at the
3.2M checkpoint (FID = 38.6622 / 38.9241 at NFE=1) and then degraded by
6.4M (213.3097 / 80.1241).  T3 shows the same pattern (39.2502 at 3.2M ->
324.0456 at 6.4M).  The late training logs explain this:

- q025 A: max grad 14.78 at K=8364, max loss_tfm 2.22 at K=8569, final
  loss_tfm 1.357, final K=11997; B stayed stable.
- q025_poff A: max grad 17.35 at K=8857, max loss_tfm 1.919 at K=8861,
  final loss_tfm 1.250, final K=9435; B stayed stable.
- poff A: max grad 1.064, max loss_tfm 1.160, final K=6287; final
  FID/DINO stayed good.
- q025 final with the raw net (`use_ema=false`) gives NFE=1 FID
  183.8689 and DINO 2264.3048, so the collapse is not only an EMA artifact.

The evidence points to late instability in expert A when its update count
becomes large, not to the p0 sampling probability itself.  Before any 100K
run, the next short/medium test is therefore a lower-LR Stage-6 run:
`q025`, `tau=0.20`, `G=25K`, LR=5e-5, launched 2026-12-24 08:59 in experiment
0023.  The run config was checked to have `q_diag=0.25`, `tau_train=0.2`,
`lr=5e-5`, `final_lr=5e-5`, and `global_budget=25000`.  A trend watcher waits
for the training exit and will evaluate its 3.2M/6.4M checkpoints.  No 100K
run is active.

### Lower-LR q025 result

Experiment 0023 finished at 2026-12-24 23:32 with `N=6,400,000`,
`P_A=0.47989625`, `K_A=11997 / K_B=13002`, zero discarded samples, and
3.2M/6.4M snapshots.  Lowering LR removed the A instability:

- A max grad 0.981, max loss_tfm 1.259, final loss_tfm 1.208 (vs 14.78 /
  2.22 / 1.357 at LR=1e-4);
- B max grad 0.595, final loss_tfm 0.947.

Its FID improved from 3.2M to 6.4M instead of collapsing:

- 3.2M NFE=1 38.2328 / 830.1535; NFE=2 39.7397 / 859.1196;
- 6.4M NFE=1 37.7588 / 828.6140; NFE=2 39.1010 / 853.8005.

The 6.4M result is better than the existing tau020 25K reference
(NFE=1 38.4218 / 838.5656; NFE=2 39.3861 / 861.0778), but this is still a
10K result; 50K confirmation is still needed.  A Stage-7 inference grid was
launched on this final q025 LR=5e-5 checkpoint at 23:53 with ten
configurations at `tau_route=0.20` (six NFE=2 grids and four NFE=3 grids).  No
100K run is active.

## T3 complete

- Experiment directory:
  `experiments/0009-imagenet_folder_dit_v3-stage2-t3-G25000-1fbe8ca`
- Started 2026-12-19 08:50; completed 2026-12-20 03:08; duration about 18h18m.
- Final `run_end`:
  - `N_sampled=6,400,000` (G=25,000)
  - `K_A=9377`, `K_B=15622` (sum 24,999; residual buffers 69/187)
  - `P_A=0.37509078125` (theory 0.374978)
  - `P_B=0.62490921875` (theory 0.625022)
  - `routed`: A=2,400,581, B=3,999,419
  - `diag_routed_B=3,199,038` (expected 3,200,000)
  - discarded A/B = 0/0
  - final checkpoint:
    `.../0009-.../output/bico-snapshot-006400000.pt`
- T3 A's final LR was `9.377e-5` (93.8% of the 10K warmup); B was at `1e-4`.
- T3 A had transient gradient spikes (max `grad_norm=10.023`, clip norm 16;
  A mean 0.389, final 0.833) but all values were finite and the total loss
  stayed stable. B remained lower-variance (mean 0.156, final 0.109).

## Final 25K comparison

| Candidate | `P_A` actual | theory | K_A | K_B | residual A/B | A final LR |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 0.1247447 | 0.125 | 3118 | 21881 | 158/98 | 3.119e-5 |
| T2 | 0.2498220 | 0.2499245 | 6245 | 18754 | 141/115 | 6.245e-5 |
| T3 | 0.3750908 | 0.374978 | 9377 | 15622 | 69/187 | 9.377e-5 |

- All three have the same diagonal count `3,199,038` (shared p0), zero
  discarded samples, 24,999 updates and one residual batch; only the A/B
  allocation changes.
- All A experts are still inside the 10K warmup at 25K; B reaches `1e-4` in
  every candidate. The 25K stage is therefore a coarse screen, not a fair
  fully-warmed A/B comparison.
- A's mean `loss_tfm` falls T1 1.334 -> T2 1.216 -> T3 1.187, while B's falls
  0.974 -> 0.952 -> 0.943. This is consistent with more A updates/LR, but the
  A/B sample domains also change with tau, so the component losses are not a
  pure threshold comparison.
- T3 A has the most training and highest A LR, but also the highest gradient
  variance; T1 is B-heavy, T2 intermediate.  The separate 10K FID/FDD screen
  below selects T2; training metrics alone would not have been sufficient.

## 25K FID/FDD quality screen

After the 25K training runs, the user chose to do a 25K FID/FDD quality
evaluation before deciding on 100K.  Protocol for the quality screen:

- exact final snapshots: `bico-snapshot-006400000.pt` for T1/T2/T3/tau020/tau024;
- `tau_route = tau_train` (0.5 / 0.293 / 0.134 / 0.20 / 0.24);
- `use_ema=true`;
- NFE=2, fixed custom time grid `[1.0, 0.1, 0.0]` (A handles the 0.9 interval,
  B the 0.1 interval for every candidate; both experts are therefore used);
- 10,000 generated samples per candidate, same seeds `0-9999`, batch 32;
- real reference: the independent 50K ImageNet validation folder
  (`imagenet_val_flat`), through the official evaluator;
- metrics: `fid10k_full` and `dinofid10k_full` (FDD); no 100K/200K training.

This is a fixed-grid quality screen, not the final Stage-7 route/time-grid
search.  T2 was subsequently confirmed at 50K.  The 25K A experts are still
in LR warmup, so the FID/FDD comparison must be read with that caveat.

Generation completed on 2026-12-20 at 08:55 for all three candidates; each
output directory contains 10,000 PNGs.  Every candidate's `bico_nfe.json`
reports 10,000 A calls and 10,000 B calls (per sample 1 A + 1 B, total NFE=2),
so the fixed grid does invoke both experts.  FID/FDD evaluation completed at
09:20; results are in
[STAGE2_25K_FIDFDD_REPORT.md](STAGE2_25K_FIDFDD_REPORT.md) and
`scripts/bico/v3-stage2-25k-results/`.

| Candidate | FID-10K | DINO-FID-10K |
|---|---:|---:|
| T1 | 45.7130 | 910.0688 |
| T2 | 39.9987 | 863.5517 |
| tau020 | **39.3861** | **861.0778** |
| tau024 | 41.5392 | 871.8819 |
| T3 | 324.0456 | 2620.4613 |

Under the 10K screen tau020 is best on both metrics, narrowly ahead of T2;
tau024 is third.  The 10K result is coarse, the grid is a fixed screen rather
than a Stage-7 search, and all A experts are still in LR warmup.

T2 50K confirmation (same protocol, seeds 0-49999, 50,000 A and 50,000 B
calls): FID-50K `37.0960`, DINO-FID-50K `830.9514`.
tau020 50K confirmation (same protocol): FID-50K `36.1148`, DINO-FID-50K
`827.0090`, better than T2 on both.  tau020 is the best 50K-confirmed 25K
candidate; T2 is second.  T1/T3/tau024 were not run at 50K.

## NFE=1 one-step FID/FDD

The requested one-step check used `custom_t_steps=[1.0,0.0]`, `num_steps=1`,
`tau_route=tau_train`, EMA and seeds `0-9999`.  All five candidates report
10,000 A calls and 0 B calls (per-sample NFE=1): the single 1.0 interval is
above every training threshold, so only A is called.

| Candidate | FID-1step | DINO-FID-1step |
|---|---:|---:|
| T1 | 41.4933 | 863.0437 |
| T2 | 38.5819 | 836.3477 |
| tau020 | **38.4218** | 838.5656 |
| tau024 | 39.8866 | 844.6356 |
| T3 | 318.7819 | 2646.0812 |

One-step FID is lower than the fixed two-step 10K FID for all five candidates;
one-step DINO-FID is lower for T1/T2/tau020/tau024 and slightly higher for T3.
The leading one-step FID is tau020 (T2 a very close second); T2 leads one-step
DINO-FID.  Because B is not called at NFE=1, these numbers cannot assess B's
contribution.  Full comparison is in
[STAGE2_25K_FIDFDD_REPORT.md](STAGE2_25K_FIDFDD_REPORT.md).

## Planned Stage-7 inference grid (not run yet)

Once the p0 medium runs select a 25K checkpoint, the inference protocol will
be searched on that fixed checkpoint without new training.  The starting grid
for the current `tau_train=0.20` is:

- NFE=1: `[1, 0]` (already measured for the 25K stage-2 checkpoints);
- NFE=2, A then B (`1-t_m>tau`, `t_m<=tau`): `t_m in {0.05, 0.10, 0.15, 0.20}`;
- NFE=2, B then A (`1-t_m<=tau`, `t_m>tau`): `t_m in {0.80, 0.90}`;
  uniform `t_m=0.50` would call A on both intervals and is a diagnostic only;
- NFE=3: `[1, 0.8, 0.2, 0]`, `[1, 0.9, 0.4, 0]`, `[1, 0.6, 0.2, 0]`;
- `tau_route` around the training threshold: `{0.15, 0.18, 0.20, 0.22, 0.25}`.

Every point uses 10K generated samples, seeds `0-9999`, the independent 50K
reference, and NFE_A/NFE_B accounting; if both experts are not called the
point is only a diagnostic.  The winner will be confirmed at 50K.  This is
inference-only and does not start a long training run.

A reusable inference-grid runner is also available:
`scripts/bico/eval_inference_grid.sh SNAPSHOT TAU_ROUTE PREFIX "LABEL:STEPS" ...`.
It infers NFE from the comma count in `STEPS`, writes
`infer-<prefix>-<label>-10k-fidfdd.json` under the standard eval directory,
skips complete entries, and supports `DRY_RUN=1`.  A server-side dry run with
the T2 25K final snapshot and three NFE=2 grids passed; it has not run the GPU
grid yet.

A reusable checkpoint-trend utility is now available:
`scripts/bico/eval_checkpoint_trend.sh EXPERIMENT_DIR TAU_ROUTE [PREFIX] [SNAPSHOT_GLOB]`.
It evaluates every retained `bico-snapshot-*.pt` (NFE=1 and NFE=2, 10K fixed
seeds) and skips already-complete outputs; an optional fourth argument
restricts the snapshot glob (for example `bico-snapshot-003200000.pt`).
`DRY_RUN=1` only prints the planned generations.  It has passed a shell syntax check and a server-side dry run on
a 25K directory with 3.2M and 6.4M snapshots (both with and without the
optional `bico-snapshot-003200000.pt` restriction).  It has not yet been run
on the GPU.

A 3.2M-trend queue is now waiting for the medium FID `MEDIUM_FID_DONE` marker.
It will evaluate the retained 3.2M snapshot (NFE=1 and NFE=2) for the five
existing 25K runs (T1, T2, T3, tau020, tau024) and the three new medium p0
arms.  The 6.4M result already comes from the medium FID watcher, so this
queue is restricted to 3.2M.  No 100K training is active.

### Stage-7 grid result (10K)

The ten-configuration grid on the q025 LR=5e-5 final checkpoint completed at
2026-12-25 01:08.  All values are FID / DINO-FID at 10K:

| Config | Steps | tau_route | FID / DINO |
|---|---|---:|---:|
| n2a05 | `[1.0, 0.05, 0.0]` | 0.20 | 38.8858 / 844.9754 |
| n2a10 | `[1.0, 0.10, 0.0]` | 0.20 | 39.1010 / 853.8005 |
| n2a15 | `[1.0, 0.15, 0.0]` | 0.20 | 38.8661 / 857.5974 |
| n2a20 | `[1.0, 0.20, 0.0]` | 0.20 | 38.2983 / 855.7619 |
| n2b80 | `[1.0, 0.80, 0.0]` | 0.20 | 36.4049 / 809.4586 |
| n2b90 | `[1.0, 0.90, 0.0]` | 0.20 | 36.2295 / 813.2957 |
| n3a | `[1.0, 0.8, 0.2, 0.0]` | 0.20 | 36.1276 / 819.6243 |
| n3b | `[1.0, 0.9, 0.4, 0.0]` | 0.20 | 35.4076 / 816.1721 |
| n3c | `[1.0, 0.6, 0.2, 0.0]` | 0.20 | 35.3637 / 810.6668 |
| **n3d** | **`[1.0, 0.9, 0.5, 0.0]`** | 0.20 | **35.3071 / 801.4371** |

n3d is the best config on both metrics and improves on the NFE=1 baseline
(37.7588 / 828.6140).  A tau_route sweep for n3d at 0.15, 0.18, 0.22 and 0.25
gave identical values (35.3071 / 801.4371), because all intervals still call
B then A in the same pattern.  A 50K confirmation of n3d at tau_route=0.20 was launched on 2026-12-25 09:24
and finished at 09:58:

- FID-50K `31.9498`, DINO-FID-50K `772.0133`.

This is better than the old tau020 50K reference (36.1148 / 827.0090) and is
the selected final candidate: **p0=q025, LR=5e-5, tau_train=0.20,
NFE=3 `[1.0,0.9,0.5,0.0]`, tau_route=0.20**.  The 100K extension from the
q025-LR5e-5 25K snapshot was launched at 2026-12-25 12:26 in experiment 0025
with `G=100,000`, LR=5e-5, q_diag=0.25, tau=0.2, checkpoint every 3.2M.
Its first resumed global log was `N=6,406,144`, K_A=12008 / K_B=13015.  An
initial attempt (0024) failed because the resume checkpoint was passed as a
relative path; 0025 uses the absolute path and is running.  A post-100K trend
watcher waits for its exit marker and will evaluate every retained checkpoint
with one-step and n3d NFE=3 FID.  No 200K run is active.

## 100K final result (quality failed)

The resumed 100K run (0026) completed at 2026-12-27 12:32:
`N=25,600,000`, `P_A=0.4799618359375`, `K_A=47996 / K_B=52003`,
zero discarded samples, and retained snapshots 12.8M, 16.0M, 19.2M, 22.4M,
25.6M.  The 9.6M start and 25K source remain available.

The 100K trend FID/FDD did not improve; it collapsed immediately after 9.6M:

| checkpoint | one1 FID / DINO | n3d FID / DINO |
|---|---:|---:|
| 12.8M | 181.9641 / 2264.9686 | 178.5568 / 2209.7583 |
| 16.0M | 142.7744 / 1876.6152 | 139.8282 / 1875.8142 |
| 19.2M | 139.7138 / 1854.7805 | 137.5813 / 1848.3023 |
| 22.4M | 139.3655 / 1858.7170 | 137.2875 / 1870.3502 |
| 25.6M | 152.1026 / 1971.1684 | 146.7577 / 1955.2534 |

The A expert had the same failure mode again: max grad 9.1618 at K=18815,
max loss_tfm 2.2992 at K=18889, final loss_tfm 1.2715; B stayed stable
(max grad 0.8156, final loss_tfm 0.9362).  For reference, 9.6M had n3d forced
AAB FID 32.1337 / DINO 753.5364 at 10K, while the 25K n3d result was
35.3071 / 801.4371 at 10K and 31.9498 / 772.0133 at 50K.  The 100K endpoint
and post-9.6M checkpoints are not usable candidates.  Do not use 200K on this
run; the best remaining candidate is the 9.6M checkpoint (or the 25K/6.4M
selected checkpoint), subject to 50K confirmation.

The next fix before further long training must address A instability at higher
K: lower LR further, different warmup, or a different A schedule, then repeat a
short/medium stability test.  The 100K trend watcher completed and GPU0 is idle.

## What remains

- **User scope decision (2026-12-23): alpha-factor influence is out of scope;
  all runs use alpha=0 and no Stage-3 alpha screening/restart is planned.**
- The 25K threshold training, FID/FDD screen, one-step check and tau020/T2
  confirmations are complete; the G=5K p0 short screen and its FID are complete.
- The 25K medium p0 screen, medium FID, 3.2M trend and Stage-7 grid are
  complete.  Selected candidate: q025 + LR=5e-5 + NFE=3
  `[1.0,0.9,0.5,0.0]` + tau_route=0.20, with 50K FID 31.9498 / DINO 772.0133.
- The q025 LR=5e-5 100K run resumed as 0026 and completed at 25.6M on
  2026-12-27 12:32, but its FID collapsed after 9.6M; it is not a usable final
  model.  No 200K run is active.
- Remaining: choose between the 9.6M checkpoint and the 25K/6.4M checkpoint,
  run a 50K confirmation for the chosen one, and fix A instability at higher K
  (lower LR, different warmup, or a different A schedule) before any further
  long training.  q0/q0.75 and full-p0 variants remain untested and are not in
  the current critical path.
- The original one-time scheduled check was canceled after T3 completed early;
  it is no longer needed.
