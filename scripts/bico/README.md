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
