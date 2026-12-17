# BiCo-Flow V3 Stage-1 engineering record

Run date: 2026-12-17 (Asia/Shanghai)
Server: `lab-4090` (100.88.110.125), repo
`/home/sliu/qiangchen/Bilateral-Consistency-Flow`.

All runs used source raw weights from
`/data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt`
(SHA256 `9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89`
and source cfg `git_hash=430b4dc`, `desc=alphaflow-sigmoid-latentspace-B-2`).
GPU0 only, shared with the existing low-memory PID 4047523; GPU1 was not
touched.  The queue used code committed at the start of each launch; the C2
run was launched at commit `5d34948`, the C1 run later in the same queue used
the then-current main repo `126c510`.  The difference is the optional p0
extension and diagnostics; the training defaults (Uniform p0, alpha=0,
official raw init, official 10K-warmup LR, q_diag=0.5, seed=1, B=256) are
unchanged.

## C2 T2, G=1000

- C2 T2 threshold: `tau_train=0.293`, `q_diag=0.5`.
- Target: `N_sampled = G * B_ref = 256,000`; actual final `N=256,000`.
- Final `K_A=249`, `K_B=750`, `K_A+K_B=999`.  The missing one relative to G is
  the two residual buffers: `R_A=29`, `R_B=227`, `R_A+R_B=256`.
- Final `N_A=63,773`, `N_B=192,227`; `P_A=0.249113`, `P_B=0.750887`
  (theoretical `P_A=0.2499245`, `P_B=0.7500755`).
- B received `128,023` boundary r=t samples.  No samples were discarded.
- Final alpha: A=0, B=0 (A0 baseline; checkpoint is the completed official
  alpha-Flow course).
- Run directory:
  `experiments/0005-imagenet_folder_dit_v3-stage1-c2-t2-G1000-5d34948`
- Final checkpoint:
  `.../output/bico-snapshot-000256000.pt` (5.2 GB).  Intermediate checkpoint:
  `.../output/bico-snapshot-000128000.pt` (5.2 GB).
- Training started loading at 17:04:16 and final checkpoint was logged at
  17:53:50; wall time about 49.5 min (including a 128K checkpoint save).
- Logs: `.../output/bico_logs/{expert_metrics,global_metrics,events}.jsonl`.

## C1, G=1000

- Single full-range network; all samples enter the single buffer; no routing.
- Final `K_S=1000`, `N=256,000`, buffer residual 0, no discarded samples.
- Same q_diag=0.5, alpha=0, raw init, LR and data seed as C2.
- Run directory:
  `experiments/0006-imagenet_folder_dit_v3-stage1-c1-G1000-126c510`
- Final checkpoint:
  `.../output/bico-snapshot-000256000.pt` (2.6 GB).  Intermediate checkpoint:
  `.../output/bico-snapshot-000128000.pt` (2.6 GB).
- Training started at 17:54:16 and final checkpoint was logged at 18:35:17;
  wall time about 41 min.
- Logs: `.../output/bico_logs/{expert_metrics,global_metrics,events}.jsonl`.

Stage-1 total wall time for both runs: about 1 h 31 min on GPU0.

## Provisional expert diagnostics (G=1K checkpoints)

These use the provisional formulas in
`scripts/bico/eval_capability_v3.py` and
`scripts/bico/eval_component_grads_v3.py`; they are diagnostics, not V3 final
capacity claims.  All use the same fixed 16-sample latent/noise batch
(`experiments/bico/v3-stage1-diagnostics/eval_batch.pt`), EMA weights, seed
1234.  Capability values below are for delta_t 0.05/0.30/0.90.

| expert | K | cos(0.05/0.30/0.90) | E_I(0.05/0.30/0.90) | E_C(0.05/0.30/0.90) |
|---|---:|---|---|---|
| C2-A | 249 | .7425/.7116/.5321 | .6583/.6901/.8435 | .0343/1.1413/10.1232 |
| C2-B | 750 | .7422/.7102/.5303 | .6587/.6915/.8463 | .0354/1.1884/10.5925 |
| C1-S | 1000 | .7421/.7106/.5253 | .6587/.6912/.8490 | .0343/1.1976/10.8029 |

Gradient diagnostics (native loss sampling at the expert K; alpha=0):

| expert | grad_norm_TFM | grad_norm_TC | grad_cosine_TFM_TC |
|---|---:|---:|---:|
| C2-A | 1.2630 | 6.8332 | -0.5338 |
| C2-B | 1.3472 | 5.8378 | -0.5953 |
| C1-S | 1.3301 | 8.6385 | -0.3998 |

Artifacts are under `experiments/bico/v3-stage1-diagnostics/`.

## Inference smoke (router/NFE)

Using the C2 final checkpoint, a 2-sample NFE=2 grid `[1, 0.6, 0]` with
`tau_route=0.5`, consistency sampling enabled and seeds `0-1` ran through the
V3 `scripts/generate.py` branch.  Both experts were actually invoked:

```json
{"nfe_a": 2, "nfe_b": 2, "nfe_total": 4,
 "sample_nfe_a": 2, "sample_nfe_b": 2, "sample_nfe_total": 4,
 "samples_this_rank": 2,
 "per_sample_nfe_a": 1.0, "per_sample_nfe_b": 1.0, "per_sample_nfe_total": 2.0}
```

Output: `experiments/bico/v3-stage1-diagnostics/gen-c2-nfe2/`.

## Not yet measured

- FID/FDD.  An independent raw ImageNet validation set is available at
  `/data/qiangchen/BAF/data/imagenet_val_flat` (50K), and the official
  evaluator (`fid50k_full`/`dinofid50k_full`) is wired through
  `scripts/bico/evaluate_v3.sh`.  No independent V3 10K/50K generation and
  evaluation has been run yet.  The 100K latent train data is not used as the
  real reference.  Both detectors are now cached: Inception and DINOv2
  ViT-L/14, with the DINO weights at
  `${env.cache_dir}/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth`
  (SHA256 `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`).
  CPU detector smoke tests produced the expected feature shapes: Inception
  (2048-d) and DINOv2 (1024-d).  A 32-image GPU metric smoke (32 real val
  images + 32 random generated images, no training state touched) completed:
  `fid32_32=437.2197529452922`, `dinofid32_32=4238.41915864104`; this is a
  pipeline check, not a model-quality result.  It caught a wrapper bug in the
  generated dataset's inherited `src_val`; the wrapper now sets
  `gen_dataset.src_val=null`.
- Stage-2 search (`G=25K` for T1/T2/T3), Stage-3 alpha search, Stage-4 q
  search, Stage-5 p_off comparison, Stage-6 optimizer search, Stage-7 route/grid
  search and Stage-8/9 final multi-seed experiments are not run.
