# V3 Stage-2 25K FID/FDD quality screen

This is the fixed 10K-sample quality screen requested after the 25K training
runs.  It is not the Stage-7 inference search and is not a 50K confirmation.

## Protocol

- Checkpoints: final `bico-snapshot-006400000.pt` of T1/T2/T3.
- `tau_route = tau_train`: 0.5 / 0.293 / 0.134.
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
| T2 (`tau=0.293`) | **39.9987** | **863.5517** |
| T3 (`tau=0.134`) | 324.0456 | 2620.4613 |

Raw result JSON files are under
`scripts/bico/v3-stage2-25k-results/`.

## Interpretation

- Under this fixed quality screen, **T2 is best on both FID and DINO-FID**.
- T1 is close but worse (FID about 14% higher; DINO-FID about 5% higher).
- T3 is much worse (about 8.1x T2 FID and 3.0x T2 DINO-FID), despite giving A
  the most training and the highest A learning rate.  T3 also had the highest
  A gradient variance; this quality result is consistent with T3's A being
  less stable / not yet well optimized at 25K.
- This ranking is under one fixed inference grid.  T3 in particular could be
  affected by inference-grid mismatch; the guide's Stage-7 route/time-grid
  search has not been run.  The 25K checkpoints also have A still inside the
  10K LR warmup.
- The 10K screen is coarse.  A 50K confirmation of the leading candidate(s)
  and/or a Stage-7 inference-grid search is required before treating this as
  the final quality ranking.

## Next decisions

No 100K/200K training was started.  Possible next steps:

1. 50K FID/FDD confirmation for T2 (and optionally T1);
2. Stage-7 inference route/time-grid search around T2;
3. G=100K training for T2 (and possibly T1);
4. stop at 25K.

The FID/FDD evaluation used GPU0 only; no other GPU was touched.
