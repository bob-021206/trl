# Qwen3-0.6B prefix caching follow-up

The follow-up extends the [initial 96-step run](tech2-qwen3-0.6b.md) and the [fixed W1 replay](tech2-fixed-replay.md). It uses Qwen3-0.6B BF16 with LoRA rank 8 on one RTX 5060 Laptop GPU (8151 MiB), with vLLM 0.32.0. The additional jobs ran serially on commit `94a84f9a`, which records the resolved KV cache size.

## Tool rounds with fixed work

Each replay used a 256-token system block, a 256-token tool suffix, four trajectories per step, and 16 generated tokens per request. Each arm ran 24 steps with four warmup steps. Reference transcripts and a constant reward kept the training work fixed. The K=2 row comes from the earlier [replay](tech2-fixed-replay.md).

| Required tool calls | Median step, APC off | Median step, APC on | Step reduction | Engine generation per step, off → on | Follow-up cache hit rate, APC on |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2.229 s | 1.963 s | 11.9% | 610 → 373 ms | 81.3% |
| 4 | 4.423 s | 3.872 s | 12.5% | 1,396 → 673 ms | 86.4% |
| 8 | 11.337 s | 8.537 s | 24.7% | 4,342 → 1,411 ms | 91.2% |

At K=4 and K=8, all 20 measured steps matched the decode count and per-request prompt lengths across conditions. APC on was faster in all 20 aligned steps at each chain length. The resolved engine capacity at the same 0.30 configuration was 7,552 KV token slots with APC off and 9,088 with APC on in both cells. These measurements describe the full effect of toggling APC at the same configured memory fraction, including the resulting capacity difference.

## Natural rollouts across seeds

The K=2 conditions ran 96 optimizer steps per seed, with the first five excluded. They used the same 32 held-out examples, chain-following reward weight 1.0, learning rate `3e-5`, and memory fraction 0.30. Seed 0 comes from the original pilot. Seed 1 ran APC on first, and seeds 0 and 2 ran APC off first.

| Seed | Median step, off → on | Step change | Generated tokens, off → on | Token change | Fully followed in training, off → on |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.243 → 3.425 s | +5.6% | 32,192 → 38,105 | +18.4% | 71.7% → 74.7% |
| 1 | 3.876 → 3.433 s | −11.4% | 37,596 → 37,992 | +1.1% | 77.2% → 68.4% |
| 2 | 4.044 → 3.200 s | −20.9% | 43,113 → 26,456 | −38.6% | 67.6% → 57.1% |

All six arms completed 32 of 32 held-out tool chains and answered 0 of 32 correctly. Only 1, 1, and 4 of the 91 measured steps matched per-turn prompt and generation work in seeds 0, 1, and 2. The natural runs describe end-to-end outcomes with different sampled trajectories. The controlled replay quantifies the latency reduction at fixed work. The held-out accuracy floor leaves answer quality unresolved.

## KV capacity at K=8

Each capacity run used APC on and the same four-trajectory replay. The comparison used the eight common measured steps numbered 5 through 12. Per-request prompt lengths and generated-token counts matched across all three settings. The 0.30 row reuses that window from the K=8 replay pair.

| Configured vLLM fraction | Resolved KV token slots | Follow-up cache hit rate | Median engine generation | Median full step | Sampled device peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.27 | 6,864 | 91.2% | 1.656 s | 10.074 s | 3.89 GiB |
| 0.30 | 9,088 | 91.2% | 1.413 s | 8.528 s | 4.13 GiB |
| 0.36 | 13,552 | 91.2% | 1.677 s | 10.103 s | 4.61 GiB |

All three reused exactly 395,344 of 433,478 follow-up tokens. The 0.30 setting had the lowest observed median in this window. Each setting ran once, so variation in latency across budgets needs replication before deriving a tuning rule. As a sensitivity check, APC on at 0.27 still completed the same eight steps in a lower median than the 0.30 APC-off reference (10.074 s versus 11.302 s), with fewer resolved KV slots (6,864 versus 7,552).

## Records

The local run directory is `HPML_WORK/profiling/runs/tech2-0.6b-followup/`. It contains all ten completed jobs, `run-index.tsv`, the exact launch commands, per-turn cache counters, NVML samples, pair audits, the capacity audit, and the three-panel figure. The four natural runs each saved a final adapter. `run-case.sh`, `run-natural.sh`, and `run-remaining.sh` document the execution order and options. `audit-pair.py` and `audit-budget.py` reproduce the comparisons from their run directories.

The [parameterized profiling entry points](../README.md#tech-2-long-run-pair) remain available for the 4B checkpoint on a larger GPU.
