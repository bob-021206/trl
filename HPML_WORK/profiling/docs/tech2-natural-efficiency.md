# Natural long-chain GRPO efficiency on Qwen3-0.6B

The [fixed replays](tech2-0.6b-followup.md) kept generation work constant. This experiment measures the number of actual tool chains the trainer completes per minute when the policy samples its own tool calls and continues to update.

## Setup

- Qwen3-0.6B BF16, LoRA rank 8 with alpha 16, one RTX 5060 Laptop GPU (8151 MiB), vLLM 0.32.0, and configured vLLM memory fraction 0.30.
- W1 K=4 and K=8 with a 256-token system block and 256-token tool suffix. Each cell has 512 generated examples, 32 held out, and the same split for both variants and seeds in that cell.
- APC off and APC on both use rollout-level engine sleep. Each arm runs 64 actual GRPO steps, samples with temperature 1.0, excludes the first six steps from timing, and uses answer and chain-following rewards with equal weights.
- Each arm starts from the same cache-off K=2 seed-0 LoRA adapter with fresh optimizer state. The source adapter SHA-256 is `f65eae7a0a7a1f6d2656dd1d9cd136a6f85e790c9a680289afbbea73f714794f`.
- The cache-off run goes first at seed 0. The cache-on run goes first at seed 1. All GPU jobs run serially.

The primary metric counts trajectories that successfully followed the whole required tool chain, divided by the sum of measured optimizer-step durations. It includes the rollout and training work in those steps. It excludes setup, warmup, held-out evaluation, and adapter saving. Generated tokens per second and median step latency help explain throughput changes. Held-out chain completion and answer accuracy are reported separately.

## Natural rollout results

Each row compares one cache-off run to its cache-on partner. Each arm contributed 58 measured steps and 232 sampled trajectories.

| W1 chain | Seed | Full chains, off → on | Chains/min, off → on | Throughput change | Median step, off → on | Generated tokens, off → on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 220 → 219 | 30.90 → 34.30 | +11.0% | 7.365 → 6.517 s | 38,762 → 38,564 |
| 4 | 1 | 220 → 224 | 29.95 → 35.04 | +17.0% | 7.435 → 6.495 s | 38,980 → 38,598 |
| 8 | 0 | 218 → 220 | 12.67 → 15.62 | +23.3% | 17.907 → 14.666 s | 68,473 → 73,053 |
| 8 | 1 | 218 → 214 | 13.19 → 15.86 | +20.3% | 17.120 → 13.781 s | 64,003 → 63,872 |

All four pairs completed more full chains per minute with APC and had lower median and p95 step times. Median steps fell by 11.5%–12.6% at K=4 and by 18.1%–19.5% at K=8. Generated-token throughput was 10.9%–30.3% higher. The two K=4 pairs and K=8 seed 1 differed by less than 1% in total generated tokens. At K=8 seed 0, APC generated 6.7% more tokens while still raising full-chain throughput by 23.3%. The matching fixed-work comparisons show 12.5% and 24.7% lower median step time at K=4 and K=8, respectively.

All eight jobs resolved 9,088 KV token slots with the same configured memory budget and sampled device peaks of 4.13–4.14 GiB. APC hit 80.7%–81.8% of follow-up prompt tokens at K=4 and 86.4%–87.2% at K=8. At K=8, median cumulative vLLM generation time per step fell from 6.830 to 3.625 s at seed 0 and from 6.395 to 3.100 s at seed 1. Every measured rollout reached at least one follow-up generation and matched the expected engine lifecycle. The runs recorded 8–15 nonzero-gradient steps per arm, so this was training from a shared starting policy with continuing updates.

## Held-out quality

| W1 chain | Seed | Full chains out of 32, off → on | Correct final answers out of 32, off → on |
| ---: | ---: | ---: | ---: |
| 4 | 0 | 32 → 32 | 0 → 0 |
| 4 | 1 | 32 → 31 | 0 → 0 |
| 8 | 0 | 29 → 30 | 1 → 0 |
| 8 | 1 | 29 → 30 | 0 → 0 |

These runs establish a training-throughput gain for the tested 0.6B W1 settings. With two paired seeds per chain length, the effect sizes are descriptive. Answer accuracy was near zero in both conditions, so the runs cannot establish time to a target accuracy or answer-quality equivalence.

## Reproduce

From the repo root, generate and validate the K=4 and K=8 cells with the [data environment](../README.md#environment-and-shared-settings). Use the cache-off K=2 seed-0 checkpoint from the [96-step run](../README.md#tech-2-long-run-pair) as `INITIAL_ADAPTER`. Set `RUNS` to a new output directory.

```bash
INITIAL_ADAPTER=HPML_WORK/profiling/runs/tech2-0.6b-k2-long-s0/awake/final_model
RUNS=HPML_WORK/profiling/runs/tech2-natural-efficiency-repeat

for k in 4 8; do
  cell="HPML_WORK/data_prepare/out/w1/K${k}_L256_P256"
  if [[ ! -f "$cell/meta.json" ]]; then
    .venv-hpml/bin/python HPML_WORK/data_prepare/w1_generate.py \
      --K "$k" --L-obs 256 --P 256 --num-samples 512 --seed 0
  fi
  .venv-hpml/bin/python HPML_WORK/data_prepare/w1_check.py "$cell"

  for seed in 0 1; do
    variants=(awake awake_cache)
    if [[ "$seed" == 1 ]]; then
      variants=(awake_cache awake)
    fi
    for variant in "${variants[@]}"; do
      .venv-issue7429/bin/python -u -m HPML_WORK.profiling.run \
        --config HPML_WORK/profiling/configs/smoke.json \
        --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
        --initial-adapter "$INITIAL_ADAPTER" --cell "$cell" \
        --variant "$variant" --seed "$seed" --max-steps 64 --warmup-steps 6 \
        --eval-samples 32 --followed-weight 1.0 --learning-rate 3e-5 \
        --vllm-gpu-memory-utilization 0.30 --save-adapter \
        --output "$RUNS/k${k}-s${seed}-${variant}"
    done
  done
done
```

For a Qwen3-4B comparison, set its model ID and revision, use a matching Qwen3-4B LoRA checkpoint for both variants, and select a memory budget on a GPU that can fit the workload. The results here are from Qwen3-0.6B.

The benchmark source was `15fbd1acd247c394419184da11b0ea4ec8ab339b`. All eight jobs exited successfully. The logs preserve the CUDA allocator message observed during teardown after results and adapters had been written. The [local run directory](../runs/tech2-0.6b-natural-long-chains) contains the exact commands, logs, configs, raw performance events, memory samples, held-out results, final adapters, and pair audits. See the [comparison CSV](../runs/tech2-0.6b-natural-long-chains/efficiency-comparison.csv) and [figure](../runs/tech2-0.6b-natural-long-chains/efficiency.png).
