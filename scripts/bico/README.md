# BiCo-Flow paired training

BiCo-Flow's two experts are trained as two **independent** official AlphaFlow
trainer runs. Each run has its own parameters, optimizer and EMA, while both
runs start from one shared init snapshot and use the same seed, data loader,
time-sampling distribution, backbone and optimizer. This is the training
setup described in the BiCo-Flow experiment guide; the inference-time router
is a later stage and is not implemented here yet.

## Files

- `make_init.py` — creates the shared init snapshot in the standard AlphaFlow
  snapshot format. If `experiments/bico/_shared/ldm_stats.pt` exists (or
  `--stats-from-ckpt` is passed), the latent normalization buffers are copied
  from it so both networks use the same normalization as the baseline.
- `run_pair.py` — creates/reuses the shared init snapshot and launches network
  A then network B (sequentially) in stable experiment directories.
- `../../infra/experiments/experiments-bico.yaml` — registry entries for the
  original schedule (`bico-orig`) and the network A/B schedule candidates
  (`bico-A1`…`bico-A3`, `bico-B1`…`bico-B3`).

## Server usage

Run from the repository root with the project environment
(`env/bin/python`, which is symlinked to the existing training environment on
the server):

```bash
# stage 1: both networks use the original schedule (C0)
env/bin/python scripts/bico/run_pair.py --pair C0 --steps 20000 --device 0

# stage 2: first target-specialization candidate (E1 = A1 + B1)
env/bin/python scripts/bico/run_pair.py --pair E1 --steps 20000 --device 0
```

`--device` is passed as `CUDA_VISIBLE_DEVICES` for both sequential runs.
Only one network is trained at a time, so the same card is reused; the other
card is never touched. Use `--only A` / `--only B` to launch one expert.

A run can be continued by invoking the same command with a larger `--steps`
value. The launcher finds the latest whole-state snapshot and resumes from it.
Use a new `--name` for a genuinely new experiment; the manifest records the
pair's exact experiment names, seed, init snapshot and run directories.

## Output layout

```text
experiments/bico/<name>/
  manifest.json
  network_A/
    experiment_config.yaml
    output/
      metrics.jsonl
      snapshot-*.pt
      log.txt
  network_B/
    ...
```

`metrics.jsonl` contains one record per successful optimizer update:
`global_step`, `samples`, `elapsed_seconds`, `alpha`, `ratio_fm`, `losses`,
`grad_norm`, `ema_beta`, `lr` and GPU memory. The two JSONL files can be joined
on `global_step`.

## Stage-3 capability evaluation

`eval_capability.py` evaluates one expert on a fixed clean-latent/noise batch and
reports, for each interval length `delta_t`:

- direction cosine `cos(u_hat, v)`
- interval displacement error `||(t-r)u_hat - (x_t-x_r)|| / (||x_t-x_r||+eps)`
- split consistency error for a midpoint split, using the same network to
  generate the intermediate state

Use the same `--batch-cache` file for both experts so the results are directly
comparable; the cache is created on first use. EMA weights are used by default;
pass `--use-net` to evaluate the raw network weights. FID is produced by the
separate sampling/metric pipeline, not by this script.

```bash
env/bin/python scripts/bico/eval_capability.py \
  --ckpt experiments/bico/C0/network_A/output/snapshot-00020000.pt \
  --out experiments/bico/C0/network_A/eval_capability_20k.json \
  --batch-cache experiments/bico/_shared/eval_batch.pt \
  --device 0
```

## Stage-2 TFM/TC gradient diagnostics

`eval_component_grads.py` computes, on one fixed eval batch and fixed random
draw, the gradient norms of the two unweighted diagnostics returned by
`AlphaFlowLoss` (`trajectory_FM` and `trajectory_consistency`), the norm of
their sum, and the cosine between the two full gradient vectors. It also
records the loss values, alpha and ratio_fm at the chosen schedule step.

```bash
env/bin/python scripts/bico/eval_component_grads.py \
  --ckpt experiments/bico/E1/network_A/output/snapshot-00100000.pt \
  --out experiments/bico/E1/network_A/grads_100k.json \
  --batch-cache experiments/bico/_shared/eval_batch.pt \
  --device 0 --step 100000
```

These are diagnostics, not a separately optimized TFM/TC training objective:
the trainer optimizes the adaptive MeanFlow loss. Use the same seed, cache and
step when comparing checkpoints or networks.

## Pair-level evaluation

`eval_pair.py` runs the capability and component-gradient diagnostics for both
network A and network B at one common checkpoint step, using the same batch
cache, and writes a side-by-side `pair_summary.json` plus the individual JSON
reports under `experiments/bico/<pair>/evals/stepNNNNNNNN/`. The default device
is CPU so evaluation can run without taking the training GPU:

```bash
env/bin/python scripts/bico/eval_pair.py --pair-name C0 --step 20000 --device cpu
```

Use `--no-grads` or `--no-capability` to skip one part. The summary includes
per-`delta_t` A/B differences, component-gradient comparisons, and the last
training-metrics record at or before the selected step. FID is still produced
by the separate sampling/metric pipeline.

## Verified implementation notes

- `AlphaFlowLoss` samples `t`, `r` and the mean-flow step `dt = alpha * (t-r)`;
  `loss_total` is the adaptive MeanFlow objective. `loss_tfm` and `loss_tc`
  are the decomposition diagnostics, not a separately optimized TFM/TC loss.
  `loss_tc` is signed and can be numerically small or negative; compare its
  gradient contribution, not just its scalar value.
- `alpha` is not a direct loss weight: it scales the MF interval `dt`. The
  schedule is evaluated against each network's own successful optimizer
  updates (the `cur_step` coordinate).
- For the first round, following the guide, all three time samplers (FM `t`,
  MF `t`, MF `t_next`) are configured as Uniform on `[0, 1]`; the original
  `minmax` pairing of the two MF samples is retained. `ratio_fm=0.5`.
- The latent normalization buffers are copied from the existing AlphaFlow-X
  baseline checkpoint into the shared init snapshot, so A/B and the baseline
  use identical latent statistics.

## Important notes

- The current implementation uses one GPU and sequential A/B runs. With
  `batch_size=256` and `batch_gpu=16`, each optimizer update accumulates 16
  micro-batches; the global batch per update matches the baseline.
- The guide's 20k runs are engineering/plumbing checks. Because all candidate
  schedules are still close to `alpha=1` at 20k, meaningful capability
  separation is expected only at longer horizons (roughly 100k+ for the
  proposed schedules).
- The official trainer's checkpoint contains a whole-state snapshot. The
  guide's split `model.pt`/`optimizer.pt`/`ema.pt`/`scheduler.pt` layout is not
  produced; use the standard snapshots for now.
- Strict RNG/data-iterator restoration on resume is not yet implemented in the
  upstream trainer. Both A and B are always resumed from the same completed
  step with the same seed, so they remain aligned to each other, but a resumed
  run is not byte-identical to an uninterrupted run.
