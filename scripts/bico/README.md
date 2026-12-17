# BiCo-Flow experiments

**Stage-1 experiment record:** [STAGE1_RECORD.md](STAGE1_RECORD.md) · [STAGE1_RECORD.json](STAGE1_RECORD.json).

BiCo-Flow is a dual-network model built on the official AlphaFlow code. Its two
experts A and B have independent parameters, optimizers, learning-rate
schedulers and EMAs, but share one selected official AlphaFlow initialization
and the same data order, time-sampling configuration, backbone and optimizer.
The two experts are trained by two independent official trainer invocations, not
by a custom dual-network trainer. In the first round both experts use a
controlled Uniform time distribution; this is a BiCo-Flow experimental choice,
not a claim about the official AlphaFlow sampler.

## Official facts verified from code

The following was checked against the official code in this repository and the
embedded configuration of the released AlphaFlow-B/2 checkpoint.

- Base official code commit: `b0fef77` (official AlphaFlow release).
- Model/config: official `alphaflow-sigmoid-latentspace-B-2`, target
  `src.training.networks.LatentDiffusion`, DiT-B/2 (12 blocks, 768 hidden,
  12 heads), tokenizer resolution `[1, 2, 2]`, time patch `1`; prediction
  parameterization `precond: alphaflow` (velocity), label dropout `0.0`.
  This is not AlphaFlow-X/AFX.
- Official time sampling (not a BiCo default): `time_sampling_fm`,
  `distrib_t_t_next_mf.time_sampling_mf_t` and
  `...time_sampling_mf_t_next` all use `logit_norm` with `location=-0.4`,
  `scale=1.0`; the MF pairing is `minmax`; `ratio_fm` is constant `0.5`.
  The released B/2 checkpoint's embedded `cfg` confirms these values. The
  Batch/NFE config is `num_steps: 1`, trajectory and consistency sampling
  enabled/disabled respectively for evaluation sampling.
- Alpha schedule: sigmoid from `1.0` to `0` over successful updates
  `0..400000`, `gamma=25.0`, `clamp_value=0.005`.
- Official optimizer: `torch.optim.Adam`, `betas=(0.9, 0.95)`,
  `weight_decay=0.0`, `lr=1e-4`; composite scheduler has 10,000 warmup steps
  and `final_lr=1e-4`.
- Official EMA: enabled, half-life 6,931 steps, rampup ratio `0.05` (the
  trainer emits a warning noting this rampup when fine-tuning from a
  checkpoint; the original official value is kept in the controlled config).
- Official training budget: 400,000 updates; official Global Batch 256 with
  `batch_gpu=32` and 8 GPUs in the released config.
- The official repository's model table reports α-Flow-B/2 FID 40.2 at NFE=1
  and 37.1 at NFE=2 (FDD 781.0 and 775.0). These are external reference values
  from the released checkpoint, not a locally reproduced Stage-0 FID yet.

Actual code detail relevant to the alpha control: in `AlphaFlowLoss.forward`,
`alpha` scales the MF interval as `dt_mf = alpha * (t_mf - t_next_mf)`. It is
also used as `weight_d = alpha` for the discrete-MF subdivision of the
adaptive loss weight (`weight = weight_d / (loss_unscaled.detach() + eps)`),
while FM/continuous samples have weight 1. `loss_total` is the adaptive
mean-flow squared-error objective; `trajectory_FM` and
`trajectory_consistency` are returned diagnostic decomposition terms, not a
separately optimized TFM/TC loss. Do not describe alpha as only a time-span
scale or as a direct multiplier of the whole total loss without checking this
code.

## Initialization

The common initialization is the released official AlphaFlow-B/2 velocity
checkpoint, converted to `net`/`ema` weights:

- server source: `/data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt`;
- source checkpoint embedded `cfg.git_hash`: `430b4dc`;
- the source is an original AlphaFlow velocity model (`precond: alphaflow`),
  not AlphaFlow-X and not AFX 0025;
- source SHA256:
  `9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89`.

`prepare_init_from_official.py` verifies the source model/sampling
configuration against the selected official config and writes a standard
training snapshot with this repository's current official config plus a
step-0 training state. It records the source path, source hash, source cfg git
hash, source model fields and our code commit in
`<output>.provenance.json`. Both experts and the matched single-network control
must use this same wrapper file and the same seed.

## Registry entries

- `bico-official` — Stage-0 reference config. Inherits the official
  `alphaflow-sigmoid-latentspace-B-2`; keeps the actual official
  logit-normal sampling. Do not apply BiCo's Uniform override to this entry.
- `bico-base` — BiCo-Flow first-round controlled Uniform base. All A/B
  schedule candidates inherit this entry.
- `bico-orig` — Stage-1 baseline (both experts use the original alpha
  schedule and Uniform sampling).
- `bico-A1`…`bico-A3`, `bico-B1`…`bico-B3` — Stage-2 alpha-schedule
  candidates. A/B are labels only; no directional capability is assumed before
  Stage-3 measurement.

The common overrides use `num_gpus=1`, `batch_size=256`, `batch_gpu=16`, so one
GPU accumulates 16 micro-batches per update (Global Batch 256). With two
available cards the same Global Batch would use 8 accumulation rounds. The
latent validation split is absent in the selected data directory, so
`src_val=null` and training-time validation/FID metrics are disabled; evaluate
saved checkpoints offline.

## Server usage

Run from the repository root with `env/bin/python` while `env` points at the
training environment:

```bash
# 1. Convert and verify the selected official initialization.
env/bin/python scripts/bico/prepare_init_from_official.py \
  --source /data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt \
  --experiment bico-official \
  --output experiments/bico/_shared/init-alphaflow-B-2-official.pt

# 2. Stage 1 mandatory single-network Uniform control.
env/bin/python scripts/bico/run_single.py \
  --experiment bico-orig \
  --name stage1-single-uniform \
  --init-ckpt experiments/bico/_shared/init-alphaflow-B-2-official.pt \
  --init-source-commit 430b4dc \
  --steps 400000 --device 0

# 3. Stage 1 matched dual-network Uniform C0 (same init and seed).
env/bin/python scripts/bico/run_pair.py --pair C0 \
  --init-ckpt experiments/bico/_shared/init-alphaflow-B-2-official.pt \
  --init-source-commit 430b4dc \
  --steps 400000 --device 0

# 4. Stage 2 candidate pair, e.g. E1 = A1 + B1.
env/bin/python scripts/bico/run_pair.py --pair E1 \
  --init-ckpt experiments/bico/_shared/init-alphaflow-B-2-official.pt \
  --init-source-commit 430b4dc \
  --steps 20000 --device 0
```

`run_pair.py` trains A then B sequentially on the same card. Use `--only A` or
`--only B` to run one expert at a time. Re-running the same command with a
larger `--steps` resumes from the latest whole-state snapshot; use a new
`--name` for a genuinely different experiment. The manifest records the exact
experiments, seed, initialization, hash and run directories.

The `--init-source-commit` value comes from the source checkpoint's embedded
`cfg.git_hash`. When no provenance file is available, the manifest still
records the initialization path and SHA256.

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

A single-network run uses `experiments/bico/<name>/single/` (with
`single/output/`) instead of `network_A`/`network_B`. `metrics.jsonl` contains one record per successful
optimizer update with `global_step`, samples, elapsed time, alpha, ratio_fm,
losses, gradient norm, EMA beta, learning rate and GPU memory. The A/B JSONL
files can be joined on `global_step`.

`freqs.snapshot_steps: [20000]` keeps the 20k engineering checkpoint
permanently; periodic snapshots are saved every 100k updates and the final
checkpoint is saved at completion. The rolling `snapshot_latest` file is for
crash recovery.

## Stage-3 evaluation (provisional)

`eval_capability.py` implements candidate formulas `cos(u_hat, v)` (direction)
and an interval-displacement error and a two-step split consistency error. It
is still provisional: before using these as capability evidence, the output
parameterization, time direction and trajectory definition must be verified
against the selected original AlphaFlow model. `eval_component_grads.py`
computes TFM/TC diagnostic gradient norms using the official loss; it is not a
separate training objective. `eval_pair.py` only orchestrates these drafts.
FID is produced by a separate sampling/metric pipeline.

## Important limits

- Current executed jobs use one GPU only; the other card is not touched.
- Training-time metrics are disabled because the latent validation split is
  not present. Checkpoints must be evaluated offline against the official
  protocol.
- The upstream trainer saves the model, EMA, optimizer, LR scheduler,
  dataloader state (when supported) and training stats in each whole-state
  snapshot, but does not yet save/restore Python/NumPy/Torch CPU/CUDA RNG state.
  Strict bit-identical resume with RNG restoration is therefore not yet
  implemented; do not claim it as byte-exact until that is added.
- The source checkpoint's embedded config points to `/lssd/alphaflow`; training
  uses this repository's current config, and the wrapper stores the current
  config. Stage-0 reference evaluation should use the wrapper (official
  sampling) rather than the raw source checkpoint's stale paths.
