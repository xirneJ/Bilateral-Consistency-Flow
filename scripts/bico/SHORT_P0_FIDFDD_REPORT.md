# G=5K p0 short-screen FID/FDD report

Date: 2026-12-22

## Scope

The short screen fixes `tau_train=0.20` and varies only the shared-p0 settings
(`q_diag` and the non-diagonal distribution).  All four arms start from the raw
official init, use the same seed, run `G=5,000` (1,280,000 samples), and come
from code `e795f22`.  The FID protocol is:

- exact final snapshots `bico-snapshot-001280000.pt`;
- `tau_route=0.20`, `use_ema=true`;
- 10,000 generated samples, seeds `0-9999`, batch 32;
- independent 50K ImageNet validation reference;
- NFE=1 with `custom_t_steps=[1.0, 0.0]` (A-only);
- NFE=2 with fixed `custom_t_steps=[1.0, 0.1, 0.0]` (A then B).

## Training results

| Arm | config | P_A actual | K_A / K_B | B diag routed | discarded |
|---|---|---:|---:|---:|---:|
| control | q=.50, uniform | 0.3194227 | 1597 / 3402 | 640585 | 0/0 |
| q025 | q=.25, uniform | 0.4798977 | 2399 / 2600 | 319774 | 0/0 |
| poff | q=.50, logitnorm | 0.2512086 | 1256 / 3743 | 640585 | 0/0 |
| q025_poff | q=.25, logitnorm | 0.3775313 | 1887 / 3112 | 319774 | 0/0 |

All four finished with zero discarded samples.  The measured P_A values match
the 1M-sample Monte Carlo expectations.  All K_A values are far below the
10K-update warmup; this is a short screen, not a warmed A/B comparison.

## FID/FDD results

| Arm | NFE=1 FID | NFE=1 DINO-FID | NFE=2 FID | NFE=2 DINO-FID |
|---|---:|---:|---:|---:|
| control | 38.4058 | 828.0417 | 39.8903 | 859.6255 |
| q025 | **38.0850** | 827.5483 | 39.7115 | 858.9822 |
| poff | 39.1485 | 822.8236 | 39.8194 | 855.3578 |
| q025_poff | 38.8060 | **815.2337** | **39.4830** | **850.7745** |

Ranking summary:

- NFE=1 FID: q025 < control < q025_poff < poff.
- NFE=1 DINO-FID: q025_poff < poff < q025 < control.
- NFE=2 FID: q025_poff < q025 < poff < control.
- NFE=2 DINO-FID: q025_poff < poff < q025 < control.

Every arm has a worse NFE=2 FID than its NFE=1 FID under the fixed
`[1.0, 0.1, 0.0]` grid.  q025 wins the NFE=1 FID metric; q025_poff wins
NFE=1 DINO-FID and both NFE=2 metrics.  poff has good DINO-FID but the
worst NFE=1 FID.  control is worst on NFE=2 FID/DINO but not on NFE=1 FID.

## Interpretation and limits

- The short results support q025 and q025_poff as the two strongest candidates
  for medium confirmation, but the FID/DINO rankings disagree; no final p0
  choice is made from 5K data.
- NFE=2 is not automatically better.  The fixed two-step grid gives every arm
  a step where B receives a 0.1 interval; the Stage-7 route/time grid search is
  still required before selecting the final inference protocol.
- Short training is far below warmup; a 5K quality difference is noisy and may
  not persist at 25K/100K.
- The full 25K 2x2 medium comparison (q025, poff, q025_poff plus existing
  tau020 control) is running; q025 25K is in experiment 0020.  The medium FID
  watcher waits for the full 25K queue.  No 100K/200K run is active.

## FID files

- `experiments/bico/v3-stage2-25k-eval/short-control-1step-10k-fidfdd.json`
- `experiments/bico/v3-stage2-25k-eval/short-control-2step-10k-fidfdd.json`
- `experiments/bico/v3-stage2-25k-eval/short-q025-1step-10k-fidfdd.json`
- `experiments/bico/v3-stage2-25k-eval/short-q025-2step-10k-fidfdd.json`
- `experiments/bico/v3-stage2-25k-eval/short-poff-1step-10k-fidfdd.json`
- `experiments/bico/v3-stage2-25k-eval/short-poff-2step-10k-fidfdd.json`
- `experiments/bico/v3-stage2-25k-eval/short-q025_poff-1step-10k-fidfdd.json`
- `experiments/bico/v3-stage2-25k-eval/short-q025_poff-2step-10k-fidfdd.json`
