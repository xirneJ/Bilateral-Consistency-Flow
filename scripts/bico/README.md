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
- The checkpoint is the official final B/2 non-CFG 400K model. The user-directed
  first-round alpha start is 0.005 for both experts; each expert advances its
  own clock. The accompanying record notes the distinction between this
  reconstruction and the literal `get_ratio` endpoint of the official code.
- LR: official 10K warmup followed by constant final_lr=1e-4.
- EMA half-life 6931 with official rampup 0.05 retained from the previous
  record; the code does not silently change it.

## Training entry points (for the user; not launched by the agent)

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

## What is not implemented yet

- FID/FDD evaluation and all Stage-2..Stage-9 search/qualification scripts.
  The T1/T2/T3 config entries exist, but no result claim is made.
- Multi-seed formal evaluation and checkpoint pairing.
- A full GPU end-to-end Stage-1 engineering run. The code agent did not launch
  formal training. The old V2 queue was stopped; the old full-range single run
  reached K=6,102 and is not a V3 C1/C2 result.

## Lightweight tests

The V3 core tests are in `tests/test_bico_v3_core.py` and
`tests/test_bico_v3_router.py`; they run on CPU:

```bash
python -m unittest tests.test_bico_v3_core tests.test_bico_v3_router
```

They cover p0 shape/diagonal split, raw-delta routing, all-boundary-to-B,
single-buffer ownership, buffer state round-trip, independent EMA update,
resumable deterministic data order, uniform/mixed inference routing, raw-time
fallback, output/extra-output recombination and NFE counters. They do not train
a model.
