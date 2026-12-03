# KV capacity and prefix caching in natural K=8 GRPO training

The [fixed-work pressure sweep](tech2-abc-cache-pressure.md#kv-cache-pressure) found that 5,632 KV token slots reduced peak GPU memory by 0.37 GiB while preserving step time with 16 generated tokens per request. This experiment crosses capacity with APC on/off and measures the same trade-off when the policy samples tool calls and updates its weights.

## Setup

- Qwen3-0.6B BF16 with rank-8 LoRA, single-GPU vLLM colocation on an RTX 5060 Laptop GPU (8,151 MiB), and vLLM 0.32.0. Both APC conditions keep the engine awake during a rollout and use level-2 sleep after it.
- W1 `K8_L256_P256`. Each arm uses the same trained K=2 seed-0 APC-off LoRA and fresh optimizer state. The dataset and held-out prompts are shared. Temperature is 1.0, learning rate is `3e-5`, and the chain-following and answer-reward weights are both 1.0.
- Each arm runs 32 optimizer steps and evaluates 32 held-out prompts. The first four training steps are warmup. The 28 measured steps provide 112 sampled trajectories per arm. Seeds 0 and 1 use reversed execution order.
- `--vllm-kv-cache-blocks` pins 352 or 568 blocks of 16 tokens each, equal to 5,632 and 9,088 allocated slots. The configured vLLM memory fraction stays at 0.30. Each APC comparison has the same resolved capacity.

Complete chains per minute divides the number of complete sampled tool chains by the sum of measured optimizer-step durations. This window includes generation, tool execution, scoring, and optimizer work. NVML peaks are sampled within the same window. Capacity counter differences cover the entire measured training window and exclude the held-out phase and whole-cache resets.

## Results

| Seed | KV slots | APC | Complete chains/min | Median full step | P95 full step | Sampled peak | Follow-up hit rate | Evictions | Preemptions |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 9,088 | Off | 15.72 | 14.06 s | 14.81 s | 4.13 GiB | 0% | 0 | 0 |
| 0 | 9,088 | On | 14.59 | 14.31 s | 15.39 s | 4.13 GiB | 84.2% | 1,390 | 1 |
| 0 | 5,632 | Off | 14.83 | 14.98 s | 15.82 s | 3.76 GiB | 0% | 0 | 3 |
| 0 | 5,632 | On | 17.38 | 12.37 s | 13.75 s | 3.76 GiB | 72.6% | 18,338 | 6 |
| 1 | 9,088 | Off | 14.77 | 15.03 s | 16.80 s | 4.13 GiB | 0% | 0 | 0 |
| 1 | 9,088 | On | 16.35 | 14.04 s | 16.03 s | 4.13 GiB | 87.5% | 342 | 1 |
| 1 | 5,632 | Off | 15.22 | 15.25 s | 15.70 s | 3.76 GiB | 0% | 0 | 5 |
| 1 | 5,632 | On | 18.18 | 12.82 s | 15.61 s | 3.76 GiB | 82.6% | 9,118 | 7 |

With APC enabled, the smaller pool saved 0.37 GiB in both seeds. Follow-up hit rate fell by 11.5 and 4.9 percentage points, and request preemptions rose from 1 to 6 and from 1 to 7. The median rollout stayed within 0.7% at each seed. Measured full-chain throughput rose by 19.1% and 11.2%. Most of the full-step time gap came from lower policy log-probability and backward timings in the smaller-pool runs. The policies generated different sampled trajectories, so these diagnostics give limited evidence that the smaller KV pool itself speeds up whole steps.

At fixed KV capacity, APC reduced median rollout latency by 33.6%–44.4% across all four matched pairs. At 5,632 slots, full-chain throughput improved by 17.1% and 19.5%, with median full steps 17.4% and 15.9% shorter. The p95 improvements were 13.1% and 0.6%. The sampled outputs were 8.7% and 8.2% shorter in total. At 9,088 slots, full-chain throughput changed by −7.2% and +10.7%. At seed 0 the rollout was faster, but policy-log-probability and backward time per step increased from 7.56 to 9.20 s combined, and the run completed 95 chains instead of 102.

With APC off, decreasing capacity caused three and five request preemptions, with none at 9,088 slots. The two observed throughput changes were −5.6% and +3.0%. With APC on, allocating 5,632 slots preserved the measured rollout median with lower peak memory and more eviction and preemption events. These are descriptive effects for the two sampled training seeds.

All eight saved LoRA checkpoints differ from the common starting weights. Held-out runs completed 27–30 of 32 tool chains and answered 0 of 32 correctly in each arm. The experiment measures tool-chain efficiency. The answer metric remains at the floor for the tested policy.

## Reproduce

Benchmark source was `cec75833878de5ae60ff7d4eb37a7ffc3e8159c2`. Use the [prepared environment](../README.md#environment-and-shared-settings), the K=8 dataset from the [natural long-run experiment](tech2-natural-efficiency.md#reproduce), and the same K=2 adapter. Run this matrix serially from the repo root with a new output directory.

```bash
RUNS=HPML_WORK/profiling/runs/tech2-natural-capacity-repeat
INITIAL_ADAPTER=HPML_WORK/profiling/runs/tech2-0.6b-k2-long-s0/awake/final_model

for seed in 0 1; do
  order=(568:awake 352:awake 352:awake_cache 568:awake_cache)
  if [[ "$seed" == 1 ]]; then
    order=(568:awake_cache 352:awake_cache 352:awake 568:awake)
  fi
  for cell in "${order[@]}"; do
    blocks="${cell%:*}"
    variant="${cell#*:}"
    .venv-issue7429/bin/python -u -m HPML_WORK.profiling.run \
      --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
      --initial-adapter "$INITIAL_ADAPTER" --cell HPML_WORK/data_prepare/out/w1/K8_L256_P256 \
      --variant "$variant" --seed "$seed" --max-steps 32 --warmup-steps 4 \
      --eval-samples 32 --followed-weight 1.0 --learning-rate 3e-5 \
      --vllm-gpu-memory-utilization 0.30 --vllm-kv-cache-blocks "$blocks" \
      --save-adapter --output "$RUNS/s${seed}-b${blocks}-${variant}"
  done
done
```

The [local run directory](../runs/tech2-0.6b-natural-capacity) contains the exact launch commands, software and source manifests, profiler events, memory samples, held-out results, final weights, and paired audits. See the [comparison CSV](../runs/tech2-0.6b-natural-capacity/natural-capacity-results.csv) and [figure](../runs/tech2-0.6b-natural-capacity/natural-capacity.png).
