# BiCo-Flow V3 experiment record

Recorded: 2026-12-17 (Asia/Shanghai)

## Source and initialization

- Selected source: `/data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt`.
- It is the converted released official AlphaFlow-B/2 non-CFG final checkpoint:
  `cfg.desc=alphaflow-sigmoid-latentspace-B-2`, `model.precond=alphaflow`,
  `training.max_steps=400000`, alpha sigmoid `0K..400K`, `ratio_fm=0.5`.
  Source cfg `git_hash=430b4dc`; source SHA256
  `9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89`.
- The source contains `net`/`ema`/`cfg` only. It has no optimizer,
  LR-scheduler or training-stat state.
- User decision for V3: A and B use the official **raw net weights**. Each new
  expert EMA is initialized from the same raw weights; the source EMA is not
  loaded. No source optimizer/scheduler/training stats are loaded.
- Alpha: the checkpoint is the final course model. V3 guide §7.1-7.2 fixes the
  first-round common baseline at **alpha=0** for both experts (A0), each with an
  independent K clock. Code check: official `discrete_training=false` means
  `get_ratio` clamps an end value below `clamp_value=0.005` to `0.0`, so 0.0 is
  the literal final value. The earlier user-supplied 0.005 is retained as
  Stage-3 candidate A1 (and .01 as A2), not as the baseline. These constants are
  not a strict restore of a checkpoint scheduler.
- LR scheduler: official 10K warmup followed by `final_lr=1e-4` (constant after
  warmup). A and B have separate optimizers, schedulers and K counters.

## q_diag verification

The official AlphaFlow code has no separate `q_diag` field. In
`src/training/loss.py:AlphaFlowLoss.sample_traj_params`:

- `ratio_fm = get_ratio(...)`
- `batch_size_fm = int(batch_size * ratio_fm)`
- the FM branch sets `t_fm = t_next_fm` and `dt_fm = 0`.

Thus the r=t boundary fraction is controlled by `ratio_fm`; alpha is a
separate schedule and does not choose the boundary fraction. For the official
B/2 non-CFG configuration, `ratio_fm` is constant `0.5`. For batch sizes used by
this project (`batch_gpu=16`, global batch 256), the FM count is exactly half.
First-round V3 therefore uses `q_diag=0.5`. There is no other diagonal-sampling
control in the selected official code.

All diagonal samples (`r=t`, raw delta=0) route to B; V3 shared sampling uses
q_diag=0.5 for both A and B, never different q values per expert. The common p0
stream has a dedicated generator (`p0_seed`); it is independent of the loss
noise/global RNG so changing `tau_train` or update timing cannot change the
future t,r sequence. Data order has a separate resumable seed.

## Boundary and alpha order

Routing uses raw delta `t-r`: A if `t-r > tau_train`, B otherwise. Alpha is
applied only after routing, as the internal scale of the native training target.
The new V3 trainer implements this order.

## Retained constraints from the prior record

- Stage 0 is the released official B/2 checkpoint reference, not a new
  from-scratch 400K training in this project.
- Official README FID values are external references; local results must be
  independently measured.  A V3-wrapper FID/FDD command is available via
  `scripts/bico/evaluate_v3.sh` using `imagenet_val_flat`; a 10K-stage-2
  quality screen is now reported separately.
- C1 and C2 both use the same selected official initialization.
- V3 first-round common p0 is Uniform diagonal + Uniform triangle; C1 is the
  single-network full-range control.
- The training latent dataset has only the 100K train split and no latent
  validation split, so training-time validation metrics are not reported.
  For post-training evaluation, a raw independent ImageNet validation set
  (`imagenet_val_flat`, 50K images) is present; the BGC 5K/30K reference stats
  are also available.
- Stage-3/4 capability metric formulas remain provisional until their math and
  code are verified.
- The first round retains official EMA rampup 0.05; a later separate study may
  change it.
- The prior V2 record was moved to `scripts/bico/legacy/STAGE1_RECORD.md`.

## V3 controls

- C0: official AlphaFlow-B/2 reference (released checkpoint/evaluation; not a
  new from-scratch training).
- C1: one full-size network, full-range training with the same shared p0.
- C2: two complete networks, shared p0, single-sample raw-delta routing, A/B
  independent buffers, optimizers, EMAs, schedulers, alpha clocks, checkpoints.
- First-round p0 is Uniform diagonal (r=t, t~Uniform) plus Uniform-triangle
  off-diagonal (U,V, t=max, r=min), with q_diag=0.5.
- Global equivalent budget G is the training stop unit; N_sampled = G*B_ref.
  No per-expert fixed update count is imposed.

## Stopped previous run

After the V3 guide was received, the previous V2 Stage-1 queue was stopped at
6,102 updates; its queued old "C0" (two full-range networks) never started.
GPU0 was released. That run does not satisfy V3 C2 because it did not use
raw-delta task routing. No new training was launched by the code agent.

## Implementation status

- Added `src/bico/sampling.py`, `buffers.py`, `data_stream.py`, `ema.py` and
  `trainer.py`; added the V3 `bico` config section and experiment entries.
- Added forced-time/alpha inputs to the native `AlphaFlowLoss`.
- Config composition checked locally for `bico-v3-c1`, `bico-v3-c2`,
  `bico-v3-c2-t1` and the official parent.
- Added inference-time `BiCoRouter` (raw t_cur-t_next routing, mixed-batch
  splitting, NFE counters), a V3 snapshot loader, and a V3 branch in
  `scripts/generate.py` that writes `bico_nfe.json`.
- Sixteen lightweight CPU tests pass in `tests/test_bico_v3_core.py` and
  `tests/test_bico_v3_router.py` (sampling/buffer/EMA/data-order,
  logit-normal p0 options, and router/NFE; they do not train a model).
- Added Stage-3 alpha candidate entries (A0=0, A1=.005, A2=.01), the official
  400K sigmoid 1->0 restart entry (experiment B; alternate lengths/start/end
  require explicit experimenter values), Stage-4 q entries (0/.25/.5/.75),
  Stage-5 logit-normal p0 options, Stage-6 LR/batch entries and Stage-9 seed
  entries.  Experiment C's shorter/longer A/B transitions are intentionally
  not fixed without experimenter choices.
- FID/FDD uses the official `scripts/evaluate.py` metrics; FDD is the official
  DINOv2-FID (`dinofid50k_full`) metric.  The Inception and DINOv2 detectors
  are cached in the configured torch cache, CPU smoke tests passed for both
  (Inception 2048-d, DINOv2 1024-d), and `scripts/bico/evaluate_v3.sh` sets
  `TORCH_HOME`/`HF_HOME` from `configs/env/user.yaml`.  A 32-image GPU metric
  smoke completed with random generated images (pipeline check only, not a
  model result).  A 25K 10K-sample FID/FDD quality screen has now been run.
  Under 10K, tau020 is best (FID 39.3861, DINO-FID 861.0778), narrowly ahead
  of T2 (39.9987 / 863.5517); tau024 is third (41.5392 / 871.8819).  T2 was
  confirmed at 50K: FID-50K `37.0960`, DINO-FID-50K `830.9514`.  tau020 was
  then confirmed at 50K with FID-50K `36.1148` and DINO-FID-50K `827.0090`,
  better than T2; tau020 is the best 50K-confirmed 25K candidate and T2 is
  second.  T1/T3 and tau024 were not run at 50K.  See
  [STAGE2_25K_FIDFDD_REPORT.md](STAGE2_25K_FIDFDD_REPORT.md).
- Stage-1 C2 T2 and C1 engineering runs at G=1K completed on GPU0 after
  explicit user authorization.  Results, checkpoint paths, provisional expert
  diagnostics and the NFE=2 router smoke are in
  [V3_STAGE1_RECORD.md](V3_STAGE1_RECORD.md).
- Stage-2 C2 T1/T2/T3 at G=25K were approved by the user and launched on GPU0
  as a queue; T1 completed on 2026-12-18 (K_A=3118, K_B=21881,
  P_A=0.1247447, P_B=0.8752553), T2 completed on 2026-12-19
  (K_A=6245, K_B=18754, P_A=0.2498220, P_B=0.7501780), and T3 completed on
  2026-12-20 (K_A=9377, K_B=15622, P_A=0.3750908, P_B=0.6249092).
  The queue, common controls and detailed record are in
  [V3_STAGE2_RECORD.md](V3_STAGE2_RECORD.md); the generated report is
  [STAGE2_25K_REPORT.md](STAGE2_25K_REPORT.md).
  The user decided that
  after the three 25K runs complete, the assistant must stop and report the
  25K summary; G=100K/200K is not started without a new explicit decision.
  All three routing ratios, diagonal counts and update accounting match
  theory. At 25K the A experts are still in LR warmup (final LRs
  3.119e-5/6.245e-5/9.377e-5 vs B 1e-4); T3 A has the most training but also
  higher gradient variance. The user then chose a 25K quality screen first:
  10K samples per candidate with fixed NFE2 grid `[1.0,0.1,0.0]`, using the
  independent 50K validation reference and FID/FDD; 100K training was not
  started at that point.  The 10K screen completed: FID-10K T1/T2/T3 =
  45.7130/39.9987/324.0456; DINO-FID-10K = 910.0688/863.5517/2620.4613.
  T2 leads both metrics; its 50K confirmation is FID-50K `37.0960` and
  DINO-FID-50K `830.9514`.  On 2026-12-20 the user asked to keep T1/T2/T3 and
  add `tau_train=0.20` and `0.24` refinement candidates at the same Stage-2
  `G=25K` budget; the queue started on GPU0 on 2026-12-20 10:11 with training
  code `1fbe8ca`, matching T1/T2/T3.  `tau020` completed on 2026-12-21 01:06
  (`P_A=0.3199666`, `K_A=7999`, `K_B=17000`); `tau024` completed on
  2026-12-21 15:09 (`P_A=0.28872625`, `K_A=7218`, `K_B=17781`).  The remote
  training queue and the post-training watcher survived the local SSH
  disconnects; the watcher pulled latest code at 15:11 and is running the
  same 10K FID/FDD screen on tau020/tau024; it completed at 15:27 (tau020
  FID 39.3861, tau024 41.5392); the tau020 50K confirmation completed at
  15:59 (FID 36.1148, DINO-FID 827.0090).  The follow-up NFE=1 one-step 10K
  screen (A only, B not called) gave FID T1/T2/tau020/tau024/T3 =
  41.4933/38.5819/38.4218/39.8866/318.7819.  The user then chose G=100K
  extensions for tau020 and T2; the queue started on 2026-12-21 at 16:49
  with tau020 in experiment 0014.  On 19:08 the user changed the plan to
  short/medium determination first; the 100K queue was stopped before the
  9.6M checkpoint, and no 100K run is active.  A G=5K p0 short screen with
  fixed tau=0.20 (control/q025/poff/q025+poff) started at 19:10; all four
  arms completed by 2026-12-22 06:41.  The first post-short FID watcher had a
  glob bug and produced no FID; its premature marker let the old medium chain
  start q025 25K in 0019, which was terminated at 07:50 before a checkpoint.
  A corrected short-FID runner completed at 08:49, and the new 25K medium
  2x2 chain started q025 at 08:51 in experiment 0020.  q025 finished at
  23:03 on 2026-12-22 (`K_A=11997 / K_B=13002`), poff at 13:21 on 2026-12-23
  (`K_A=6287 / K_B=18712`), and q025_poff at 03:39 on 2026-12-24
  (`K_A=9435 / K_B=15564`).  Medium final FID collapsed for q025
  (213.31/215.10) and q025_poff (80.12/79.85), while poff stayed at
  38.99/40.04 and matched tau020, despite all three being near 38.5-38.9 at
  the 3.2M checkpoints.  A's training logs show gradient/loss spikes at
  K~8.3-8.9K for q025 and q025_poff, and the q025 final raw net also gives
  FID 183.87; the collapse is not an EMA artifact.  A lower-LR Stage-6 run
  (q025, LR=5e-5, G=25K) started at 08:59 on 2026-12-24 in experiment 0023; it
  finished at 23:32 with A max grad 0.981 / max loss 1.259 (no instability),
  final 6.4M NFE=1 37.7588/828.6140 and NFE=2 39.1010/853.8005, better than
  the tau020 25K reference.  A Stage-7 inference grid on this final checkpoint
  completed on 2026-12-25 01:08; its best config is NFE=3
  `[1.0, 0.9, 0.5, 0.0]` at 35.3071 / 801.4371 (FID / DINO), with the same
  value across tau_route 0.15-0.25.  Its 50K confirmation completed at 09:58
  with FID-50K 31.9498 / DINO-FID-50K 772.0133.  This is the selected final
  candidate: q025, LR=5e-5, NFE=3 `[1.0,0.9,0.5,0.0]`, tau_route=0.20.
  Short FID: q025 best NFE=1 FID, q025_poff best NFE=2 FID/DINO and NFE=1
  DINO; all NFE=2 results are worse than NFE=1.  The q025 LR=5e-5 100K run
  resumed from 9.6M in experiment 0026 at 00:33 on 2026-12-26 and finished at
  25.6M on 2026-12-27 12:32.  Its FID collapsed after 9.6M (n3d: 12.8M
  178.56/2209.76, 16.0M 139.83/1875.81, 25.6M 146.76/1955.25).  A again
  showed max grad 9.16 / max loss 2.30 at K=18815/18889; the endpoint is not
  usable.  No 200K run is active; the next step is to fix A instability and
  choose/confirm the 9.6M or 25K checkpoint.
- Complete-state resume was smoke-tested on the C2 T2 run (G=4 -> G=5 in a
  fresh experiment directory with `bico.resume_checkpoint`); K_A/K_B and
  buffers continued from the snapshot.  The supported G-extension path is
  documented in `scripts/bico/README.md`.  The launcher now also writes merged
  resume controls (`bico.global_budget`, `training.max_steps`) back to the
  active `experiment_config.yaml`, preserving the previous config under the
  numbered archive; this same-directory extension path was unit-tested with a
  temporary config pair.
- `scripts/bico/summarize_v3_runs.py` was tested on Stage-1 C2/C1 and on the
  running Stage-2 T1; it reports run status, K_A/K_B, P_A, residuals, contract
  checks, non-finite metric values, per-expert K continuity and monotonic
  `n_sampled` without touching a GPU.  Stage-2 T1's scan at about one hour
  showed 1,230 update records, zero non-finite metric values, a valid K
  sequence and monotonic N.  Synthetic-log tests cover both a healthy
  resumed-style record and detection of NaN, K gaps and decreasing N.
  `scripts/bico/stage2_report.py` renders the read-only Markdown comparison for
  the 25K stop/report decision.
- The routing/assignment step was factored into `src/bico/assignment.py` and
  the trainer now calls it.  New CPU tests exercise raw-delta ownership and
  frozen-expert discard/no-reassignment directly against that function.
- A trainer-contract test runs the real `_optimizer_update` on CPU and verifies
  that updating expert A leaves expert B's parameters, EMA, optimizer state and
  K unchanged.  It passes on the training server (skipped where the full
  training imports are unavailable).
- Launcher regression tests run the new same-directory resume persistence path
  against a temporary experiment config and pass on the training server,
  including the `print_only` no-side-effect case.
- The trainer-contract suite also exercises the external freeze control file
  and `_apply_frozen`: a freeze marks the expert frozen, clears/discards its
  buffered samples once, and logs the event.  A further server test round-trips
  a real `_make_snapshot` through `_save_snapshot`/`_load_latest_snapshot` and
  checks both experts' optimizer state, K, buffers and RNG.  A per-expert alpha
  selection test caught and fixed a single-control bug: `_alpha_cfg('S')`
  previously fell back to `alpha_a`; C1 now uses the common `loss.alpha`.
  The suite is now 37 tests, including synthetic-log tests for the summary
  health scan, static validation of every BICO entry's inheritance chain and
  Stage-2/3/4/6/9 values, regression checks for the FID/FDD wrapper's
  independent validation dataset and generated-dataset `src_val=null` fix, and
  tests for the read-only Stage-2 Markdown report.
