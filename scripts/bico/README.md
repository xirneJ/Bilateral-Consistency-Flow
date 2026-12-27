# BiCo-Flow V3

V3 is the current experiment definition. It supersedes the V2 two-independent-
full-range-trainer pipeline. The implementation is in `src/bico/` and is
activated only by `bico.enabled=true`; the official single-network trainer is
unchanged when the flag is false.

**Decision record:** [V3_RECORD.md](V3_RECORD.md) records the source checkpoint,
raw-weight selection, q_diag verification and alpha decision. Historical V2
artifacts are kept under [legacy/](legacy/).

## V3 training contract implemented here

1. One common p0(t,r) stream:
   - q_diag=0.5, verified from the official B/2 non-CFG `ratio_fm=0.5`;
   - diagonal: r=t, t~Uniform(0,1);
   - off-diagonal: U,V~Uniform(0,1), t=max(U,V), r=min(U,V).
   The common p0 has a dedicated `p0_seed` generator, independent of loss-noise
   RNG, so different `tau_train` values share the same t,r sample stream.
2. Raw-delta routing: A if `t-r > tau_train`, B otherwise. Alpha never affects
   routing. All diagonal r=t samples route to B.
3. One independent buffer per expert. A sample is appended to exactly one
   buffer and is never copied/reassigned to the other expert.
4. Each buffer update uses the fixed effective batch (`bico.expert_batch=256`)
   and evaluates the native AlphaFlow loss with forced (t,r,alpha).
5. A/B have independent model parameters, Optimizer, EMA, LR scheduler, alpha
   clock and successful-update count K.
6. The training stop unit is the global equivalent budget G:
   `N_sampled = G * bico.reference_batch`. It is not a per-expert update count.
7. The V3 freeze file is an external control interface. After freezing, samples
   assigned to that expert are discarded and counted; they are not reassigned.
   This code does not choose saturation thresholds.

Source choices for the current run:

- `init_weight_type: raw`; A/B start from the same official raw net weights and
  each new EMA starts from those weights. No source optimizer/scheduler/stats
  are loaded.
- The checkpoint is the official final B/2 non-CFG 400K model. Per V3 guide
  §7.1-7.2, the first-round common baseline is alpha=0 for both experts (A0);
  each expert advances its own clock. The earlier 0.005 choice is retained as
  Stage-3 candidate A1; A2 is 0.01. The accompanying record documents why.
- LR: official 10K warmup followed by constant final_lr=1e-4.
- EMA half-life 6931 with official rampup 0.05 retained from the previous
  record; the code does not silently change it.

## Training entry points (code agent runs only with explicit authorization)

The existing official launcher is reused. The V3 experiments are registered in
`infra/experiments/experiments-bico.yaml`; the `bico` config section is in
`configs/bico.yaml`.

```bash
# C1: single full-range network on the same V3 p0. Run from the repo root with
# the training environment. G and the init checkpoint must be supplied by you.
python infra/launch.py bico-v3-c1 \
  bico.init_checkpoint=/path/to/alphaflow-B-2-finetune-init.pt \
  bico.global_budget=5000

# C2: dual-network shared-sampling BiCo-Flow. tau_train is required and is a
# research parameter; it is not chosen by the code.
python infra/launch.py bico-v3-c2 \
  bico.init_checkpoint=/path/to/alphaflow-B-2-finetune-init.pt \
  bico.global_budget=5000 \
  bico.tau_train=0.293

# V3 Stage-2 threshold candidates:
# bico-v3-c2-t1 (0.500), bico-v3-c2-t2 (0.293), bico-v3-c2-t3 (0.134).
```

`bico-v3-c2` and the T1/T2/T3 entries leave `bico.global_budget` and
`bico.tau_train` for explicit user overrides. `bico-v3-c1` leaves G for
override. The code agent must not start these commands as part of code work.

Optional defaults are in `configs/bico.yaml`, including
`auto_resume: true`, `checkpoint_every_global_samples: null`,
`log_every_global_samples: 4096`, and the external freeze file
`${output_dir}/bico_freeze.json`.

## Outputs

```text
experiment_dir/
  output/
    bico_freeze.json
    bico-latest.txt
    bico-snapshot-<N_sampled>.pt
    bico_logs/
      expert_metrics.jsonl
      global_metrics.jsonl
      events.jsonl
```

The snapshot stores each expert's net, EMA, optimizer, LR scheduler, K, used
diagonal count and buffer, plus global counters, RNG state and consumed data
count. Resume reconstructs the data order from the consumed sample count and
restores RNG and buffers. DataLoader worker processes are recreated; arbitrary
randomness inside dataset workers is not captured. This is a complete
training-state checkpoint, not a claim of bit-identical distributed resume.

### Resume and extending G

A new V3 snapshot restores each expert's net/EMA/optimizer/scheduler/K,
buffers, the global routing counters, RNG state and consumed-data position.
For an interruption resume in the same experiment directory, `auto_resume`
loads `bico-latest.txt`.

To extend the global-equivalent budget G (the V3 Stage-8 use case), use a fresh
experiment directory with an explicit snapshot from the previous run:

```bash
python infra/launch.py bico-v3-c2-t2 \
  bico.resume_checkpoint=/path/to/previous/output/bico-snapshot-000256000.pt \
  bico.global_budget=25000 \
  desc=v3-stage2-t2-extend-G25000
```

The trainer validates mode/q_diag/tau_train/reference_batch/expert_batch against
the snapshot.  The old snapshot's `bico-latest.txt` is not used from the new
directory; the explicit checkpoint path is authoritative.  The new experiment
keeps the same K_A/K_B continuation (no reset), which was smoke-tested with a
C2 G=4 -> G=5 resume.  The V3 trainer itself supports this complete-state
resume.

The launcher now persists merged resume controls (including `bico.global_budget`
and `training.max_steps`) into the `experiment_config.yaml` that Hydra starts,
while preserving the previous config under the next numbered filename.  A
same-directory G extension is therefore supported; the fresh-directory explicit
resume above remains the recommended way to keep each extension stage as a
separate experiment record.

The trainer is intentionally single-process/single-GPU in this implementation.
It asserts `num_gpus=1`; it does not implement DDP or multi-rank buffer
coordination.

## V3 inference router

A V3 combined snapshot includes the full experiment cfg (new snapshots only),
both expert states and the routing control. The official generation entrypoint
has a V3 branch:

```bash
# Run from the repo root with the generation environment. This command is for
# the user; the code agent does not run generation as part of code work.
torchrun --max-restarts=0 --standalone --nproc-per-node=1 scripts/generate.py \
  bico_inference.enabled=true \
  bico_inference.snapshot_path=/path/to/bico-snapshot-000001000.pt \
  bico_inference.tau_route=0.5 \
  bico_inference.use_ema=true \
  output_dir=/path/to/generated/ \
  seeds=0-49999 batch_size=32 \
  sampling=recflow sampling.sigma_noise=1 sampling.num_steps=2 \
  sampling.enable_trajectory_sampling=true
```

- In dual mode the loader builds A and B and wraps them in `BiCoRouter`;
  C1's single-expert snapshot is used directly.
- The router uses the **raw** interval `t_cur - t_next` set by
  `run_reverse_diffusion`, not `sigma_next` (which is zero under consistency
  sampling). A if `t_cur - t_next > tau_route`, otherwise B.
- It supports batch-uniform grids and mixed-time batches (split, call both,
  recombine outputs and extra outputs).
- `bico_nfe.json` in `output_dir` records `nfe_a`/`nfe_b` (actual expert forward
  calls), `sample_nfe_a`/`sample_nfe_b` (summed per-sample assignments) and
  per-sample NFE values. For multi-rank runs the file is written by rank 0;
  counts are rank-local. The generation grid is uniform in this implementation.

## Stage configuration map

- Stage 2: `bico-v3-c2-t1` (tau=0.500), `t2` (0.293), `t3` (0.134).
- Stage 3: `bico-v3-c2-alpha-a0` (alpha=0 baseline), `a1` (0.005), `a2` (0.01),
  and the official-course restart entry `bico-v3-c2-alpha-b-restart-400k`
  (sigmoid 1->0 over 400K; alternate lengths/start/end remain explicit
  experimenter choices).
- Stage 4: `bico-v3-c2-q0`, `q025`, `q050`, `q075`.
- Stage 5: `bico-v3-c2-poff-logitnorm` (diagonal stays Uniform) and
  `bico-v3-c2-p0-logitnorm` (full official logit-normal base).
- Stage 3/4/5 entries leave `tau_train` to be supplied from the selected
  Stage-2 candidate; the runner does not choose it.
- Stage 6: `bico-v3-c2-lr5e-5`, `lr1e-4`, `lr2e-4`, and
  `bico-v3-c2-batch128` (only if the baseline is unstable or resource-constrained).
- Stage 7: `bico_inference` branch in `scripts/generate.py` with
  `bico_inference.snapshot_path`, `tau_route`, and `use_ema`.
- Stage 9: `bico-v3-c2-seed1`, `seed2`, `seed3`; the selected alpha/q/tau and
  budget must still be supplied.

FID/FDD evaluation reuses the official generated-sample evaluator.  The
official `evaluate.yaml` metrics include `fid50k_full` and
`dinofid50k_full` (the DINOv2-FID/FDD metric), plus FCD.  Generation writes
the output images and `bico_nfe.json`.

An independent raw ImageNet validation set is available on the server at
`${env.folder_datasets_path}/imagenet_val_flat` (50,000 images).  The BGC
reference statistics are also present (`bgc-dev-5k` and `bgc-final-30k`
under `dataset_stats_dir`), but the V3 wrapper evaluates against the full
independent 50K validation folder rather than the latent train set:

```bash
# FID and DINOv2-FID/FDD for 50K generated images
bash scripts/bico/evaluate_v3.sh \
  /path/to/generated/ /path/to/results/fid_fdd.json \
  '[fid50k_full,dinofid50k_full]'

# For the 10K coarse stage use fid10k_full/dinofid10k_full instead.
```

`evaluate_v3.sh` runs the official `scripts/evaluate.py`, sets the real
dataset to `imagenet_val_flat`, sets the generated dataset to the supplied
directory, and computes/caches detector statistics under
`dataset_stats_dir`.  The 100K latent training set is not used as the real
reference.  No V3 FID/FDD number is claimed until this command is run with a
fixed 10K/50K generated set.

FDD (`dinofid50k_full`) requires the DINOv2 ViT-L/14 detector.  The source
code and weights are present in the configured cache
(`${env.cache_dir}/torch/hub/facebookresearch_dinov2_main` and
`.../hub/checkpoints/dinov2_vitl14_pretrain.pth`, SHA256
`d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`, size
1,217,586,395 bytes).  `evaluate_v3.sh` reads `cache_dir` from
`configs/env/user.yaml` and sets `TORCH_HOME`/`HF_HOME` accordingly.  CPU
detector smoke tests succeeded for both features: Inception returned 2048-d
features and DINOv2 returned 1024-d features.  Both FID and FDD are ready once
10K/50K generated images are available.

An end-to-end metric smoke was run with 32 real validation images and 32 random
generated images on GPU0 (while Stage 2 trained; no training state touched):

- `fid32_32 = 437.2197529452922`
- `dinofid32_32 = 4238.41915864104`

The smoke is a pipeline check only (random images, not model samples).  It also
caught and fixed a wrapper bug: the generated-dataset config inherited the
default ImageNet `src_val`; the wrapper now sets `gen_dataset.src_val=null`.
The smoke result is recorded at
`experiments/bico/v3-stage1-diagnostics/fid-fdd-32-smoke.json`.

## Summarizing runs

`scripts/bico/summarize_v3_runs.py` reads `experiment_config.yaml`,
`bico_logs/global_metrics.jsonl`, `bico_logs/expert_metrics.jsonl` and the
snapshot directory without importing training code or using a GPU:

```bash
python scripts/bico/summarize_v3_runs.py experiments/0005-* experiments/0006-*
```

It reports status, mode, tau, N, K_A/K_B, P_A and residual buffers, and check
fields such as `k_a_neq_k_b`, the sampled diagonal fraction vs q_diag, and the
last expert update.  Running (not yet `run_end`) experiments are shown with
`status=running`.  It also scans all metric records for non-finite losses /
gradients / learning rates, per-expert K continuity (first K may be non-zero in
a G-extension record), and monotonic `n_sampled`.

The Markdown report used for the Stage-2 25K decision is generated by:

```bash
python scripts/bico/stage2_report.py experiments/0007-* experiments/0008-* \
  experiments/0009-* --out stage2-25k-report.md
```

It is read-only and includes K, P_A/P_B, boundary samples, residuals and
snapshot paths.  It does not choose a winner.

## Stage-2 25K result

The approved Stage-2 queue (C2 T1/T2/T3 at G=25K) is complete.  The generated
comparison is [STAGE2_25K_REPORT.md](STAGE2_25K_REPORT.md); detailed reasoning,
checks and the T1/T2/T3 comparison are in
[V3_STAGE2_RECORD.md](V3_STAGE2_RECORD.md).  The 25K A experts were still inside
LR warmup; the training comparison alone is a coarse screen, not a final
quality decision.

The follow-up 10K FID/FDD screen is
[STAGE2_25K_FIDFDD_REPORT.md](STAGE2_25K_FIDFDD_REPORT.md): using 10K samples
per candidate, fixed NFE2 grid `[1.0,0.1,0.0]`, and the independent 50K val
reference, tau020 leads both 10K metrics (FID 39.3861; DINO-FID 861.0778)
narrowly ahead of T2 (39.9987; 863.5517); tau024 is third (41.5392; 871.8819),
T1 is fourth (45.7130; 910.0688) and T3 is much worse (324.0456; 2620.4613).
tau020 has the best 50K confirmation (FID-50K 36.1148; DINO-FID-50K 827.0090),
ahead of T2 (37.0960; 830.9514).  T1/T3/tau024 were not run at 50K.

Two further Stage-2 refinement candidates, `bico-v3-c2-tau020` (tau 0.20) and
`bico-v3-c2-tau024` (tau 0.24), were requested on 2026-12-20.  They keep
T1/T2/T3 and use the same `G=25K` budget and training code `1fbe8ca` as the
original three runs.  `tau020` completed on 2026-12-21 01:06
(`P_A=0.3199666`, `K_A=7999`, `K_B=17000`); `tau024` completed on 2026-12-21
15:09 (`P_A=0.28872625`, `K_A=7218`, `K_B=17781`).  The remote queue and
post-training watcher survived local SSH disconnects; the watcher pulled
latest code at 15:11; the 10K FID/FDD screen completed at 15:27.  The tau020
50K confirmation completed at 15:59 (FID-50K 36.1148; DINO-FID-50K 827.0090).

The NFE=1 one-step 10K check (A only; B not called) gave FID
41.4933/38.5819/38.4218/39.8866/318.7819 for T1/T2/tau020/tau024/T3.
On 2026-12-21 the user chose G=100K extensions for tau020 and T2; the
post-one-step resume queue started at 16:49 with tau020 in experiment 0014.
At 19:08 the user changed to short/medium determination first; the 100K
queue was stopped before its 9.6M checkpoint.  A G=5K p0 short screen with
fixed tau=0.20 (control/q025/poff/q025+poff) started at 19:10 and all four
arms completed by 2026-12-22 06:41.  Its first FID watcher had a glob bug and
produced no FID; a corrected short-FID runner completed at 08:49.  The 25K
medium queue started q025 at 08:51 in experiment 0020; q025 finished at 23:03
on 2026-12-22 with `K_A=11997 / K_B=13002`; poff finished at 13:21 on
2026-12-23 with `K_A=6287 / K_B=18712`; q025_poff finished at 03:39 on
2026-12-24 with `K_A=9435 / K_B=15564`.  The medium final FID collapsed for
q025 (213.31/215.10) and q025_poff (80.12/79.85), while poff stayed at
38.99/40.04; all three were near 38.5-38.9 at 3.2M.  A shows gradient/loss
spikes at K~8.3-8.9K, and q025 final raw net also gives FID 183.87.  A
lower-LR Stage-6 run (q025, LR=5e-5, G=25K) started at 08:59 on 2026-12-24 in
0023; it finished at 23:32 with stable A (max grad 0.981, max loss 1.259) and
6.4M FID 37.7588/39.1010, better than the tau020 25K reference.  A Stage-7
inference grid on this checkpoint completed on 2026-12-25 01:08; its best
config is NFE=3 `[1.0,0.9,0.5,0.0]` at 35.3071/801.4371 (FID/DINO), with the
same value across tau_route 0.15-0.25.  Its 50K confirmation completed at 09:58
with FID-50K 31.9498 / DINO-FID-50K 772.0133, selecting q025 + LR=5e-5 +
NFE=3 `[1.0,0.9,0.5,0.0]` + tau_route=0.20.  The 100K run resumed from 9.6M
in 0026 at 00:33 on 2026-12-26 and completed at 25.6M on 2026-12-27 12:32,
but its FID collapsed immediately after 9.6M (n3d 12.8M 178.56/2209.76,
16.0M 139.83/1875.81, 25.6M 146.76/1955.25).  A again showed max grad 9.16 /
max loss 2.30 at K=18815/18889.  The 100K endpoint is not usable; no 200K run
is active.  The next step is to fix A instability and confirm the 9.6M or 25K
checkpoint.  The prematurely started partial 0019 medium run was terminated
before its first checkpoint.

### Checkpoint FID/FDD trend utility

`scripts/bico/eval_checkpoint_trend.sh EXPERIMENT_DIR TAU_ROUTE [PREFIX] [SNAPSHOT_GLOB]`
evaluates every retained `bico-snapshot-*.pt` under the experiment's `output`
directory with fixed-seed NFE=1 and NFE=2 10K FID/FDD.  An optional fourth
argument restricts the snapshot glob (for example
`bico-snapshot-003200000.pt`).  It skips checkpoints
whose JSON and 10K images already exist, writes trend JSONs under
`experiments/bico/v3-stage2-25k-eval/trend-<prefix>-<snapshot>-<NFE>step-10k-fidfdd.json`,
and can be dry-run with `DRY_RUN=1`.  A dry run on a 25K directory with two
retained snapshots (3.2M and 6.4M) listed all four planned generations; a
second dry run with `bico-snapshot-003200000.pt` listed only the 3.2M pair.
A trend queue waits for the medium FID marker and will evaluate the 3.2M
snapshot for the five existing 25K runs and the three medium p0 arms.

### Inference-grid runner

`scripts/bico/eval_inference_grid.sh SNAPSHOT TAU_ROUTE PREFIX "LABEL:STEPS" ...`
runs an arbitrary list of custom time grids on one fixed snapshot with 10K
fixed seeds.  For example:
`"a05:[1.0,0.05,0.0]"` and `"b80:[1.0,0.80,0.0]"`.  It writes
`infer-<prefix>-<label>-10k-fidfdd.json`, skips complete entries, and supports
`DRY_RUN=1`.  It passed a server-side dry run with the T2 25K final snapshot
and three grids; the GPU grid has not been run yet.

## Stage-1 engineering result

The completed G=1K C2-T2 and C1 engineering runs, checkpoint/log locations,
provisional capability/gradient diagnostics and NFE=2 inference smoke are
recorded in [V3_STAGE1_RECORD.md](V3_STAGE1_RECORD.md).

## What is not implemented yet

- A measured V3 FID/FDD result with an independent real evaluation set.
- Multi-seed formal evaluation and checkpoint pairing.
- Full Stage-2..Stage-9 result claims.  Stage-1 C1/C2 runs use the code above;
  later stages must be selected by the experimenter under the V3 budgets.
- Multi-GPU/DDP training.  The trainer is single-process/single-GPU.

## Lightweight tests

The V3 tests are in `tests/test_bico_v3_core.py`,
`tests/test_bico_v3_router.py`, `tests/test_bico_v3_trainer_contract.py`,
`tests/test_bico_v3_launcher.py`, `tests/test_bico_v3_summarize.py`,
`tests/test_bico_v3_registry.py`, `tests/test_bico_v3_eval_wrapper.py` and
`tests/test_bico_v3_stage2_report.py`; they run on CPU:

```bash
python -m unittest tests.test_bico_v3_core tests.test_bico_v3_router \
  tests.test_bico_v3_trainer_contract tests.test_bico_v3_launcher \
  tests.test_bico_v3_summarize tests.test_bico_v3_registry \
  tests.test_bico_v3_eval_wrapper tests.test_bico_v3_stage2_report
```

The registry test statically validates every BICO entry's inheritance chain and
the Stage-2/3/4/6/9 fixed values without importing training code.  The eval
wrapper test guards the independent-val dataset, the generated-dataset
`src_val=null` fix and the configured detector cache paths.  The report test
checks the read-only Stage-2 Markdown table, snapshot fields and explicit
"no selection" wording.

The trainer-contract and launcher tests import the full training stack and are
skipped in a minimal local developer environment; on the training server they
run the real `_optimizer_update` and the real resume-config persistence path.
The trainer tests verify that one expert's step leaves the other expert's
parameters, EMA, optimizer state and K untouched; that per-expert alpha
selection uses `alpha_a`/`alpha_b` for A/B and the common `loss.alpha` for the
single C1 control; that the freeze control file marks an expert frozen,
discards only its buffered samples once, and logs the event; and that
`_make_snapshot`/`_save_snapshot`/`_load_latest_snapshot` round-trip both
experts' net, EMA, optimizer, K, buffers and RNG state plus the global
counters and consumed-data count.  The launcher tests verify that merged
resume controls are written to the active config, the old config is archived,
and `print_only` remains side-effect free.

They cover p0 shape/diagonal split, raw-delta routing, all-boundary-to-B,
single-buffer ownership, frozen-expert discard/no-reassignment (the actual
`src/bico/assignment.py` used by the trainer), buffer state round-trip,
independent EMA update, resumable deterministic data order, uniform/mixed
inference routing, raw-time
fallback, output/extra-output recombination and NFE counters. They do not train
a model.
