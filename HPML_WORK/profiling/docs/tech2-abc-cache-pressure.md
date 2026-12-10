# Matched GRPO stages and KV cache pressure on Qwen3-0.6B

These experiments measure the effect of rollout-level engine residency and prefix caching on naturally generated W1 tool chains. A fixed-work replay then measures the effect of reducing the allocated KV cache.

## Matched A/B/C training

| Stage | vLLM sleep policy | Automatic prefix caching | TRL source |
| --- | --- | --- | --- |
| A | Level-2 sleep after each generation turn | Off | `trl/` from `abcdd497` |
| B | Level-2 sleep after the rollout | Off | `6f947171` |
| C | Level-2 sleep after the rollout | On | `6f947171` |

The detached baseline commit `fa5949bc7ab3324960e153a4f182fd4f71723420` overlays the pre-Tech-1 `trl/` tree on `6f947171`. The three arms use byte-identical benchmark and data code. They share a Qwen3-0.6B BF16 model, LoRA rank 8, the same trained [K=2 cache-off adapter](tech2-qwen3-0.6b.md), the same W1 `K4_L256_P256` data and split, and one RTX 5060 Laptop GPU with vLLM 0.32.0. Each run starts with fresh optimizer state and uses natural sampling at temperature 1.0. The order is A/B/C at seed 0 and C/B/A at seed 1. Each arm runs 64 actual GRPO steps, with 58 steps after warmup and 32 held-out prompts. See the [shared-adapter protocol](tech2-natural-efficiency.md) for training hyperparameters and the throughput definition.

| Seed | Complete chains/min A → B → C | Median step A → B → C | Throughput gain A → B | Throughput gain B → C | Throughput gain A → C |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 28.30 → 32.78 → 39.27 | 7.882 → 6.823 → 5.879 s | +15.8% | +19.8% | +38.8% |
| 1 | 26.19 → 29.81 → 35.89 | 8.768 → 7.663 → 6.207 s | +13.8% | +20.4% | +37.1% |

- **A → B.** Weight synchronization and engine sleep fell from 5.03–5.10 to one per step. Mean exclusive synchronization time fell from 0.969 to 0.199 s at seed 0 and from 0.864 to 0.171 s at seed 1. The median full step fell by 12.6%–13.4%.
- **B → C.** Cache hits covered 81.2%–81.7% of follow-up prompt tokens. Mean vLLM generation time per step fell from 2.343 to 1.432 s and from 2.743 to 1.641 s. The median full step fell by 13.8%–19.0%, with generated-token totals changing by −0.5% and +1.3%. Generation timing combines prefill and decoding.
- **A → C.** The median full step fell by 25.4%–29.2%, and the median rollout fell from 3.782 to 1.721 s and from 4.072 to 1.891 s. All six runs had 9,088 allocated KV token slots and sampled device-memory peaks of 4.13–4.14 GiB.

Held-out tool-chain completion was 31–32 of 32, and final-answer accuracy was 0–1 of 32. Mean training reward ranged from 0.967 to 0.982 and includes the chain-following reward. The answer-accuracy floor leaves task-quality preservation unresolved. The two seed comparisons give descriptive efficiency estimates for the tested workload.

## KV cache pressure

The W1 `K8_L256_P256` replay uses Stage C with one block budget per engine. It holds prompt lengths, request order, generated-token count, and the training work constant. Each condition runs twice in reversed order. A run has 12 steps with 4 warmup steps, 4 trajectories per step, and 16 forced generated tokens per request. The vLLM memory fraction is 0.30 throughout and `--vllm-kv-cache-blocks` fixes the actual block count. The counters record real removals of cached blocks and request preemptions in the vLLM V1 scheduler throughout measured training. Whole-cache resets at weight sync are outside the eviction count.

| Blocks | Allocated KV token slots | Follow-up hit rate | Cached-block removals per run | Request preemptions per run | Median step, repeat 0 / 1 | Sampled peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 568 | 9,088 | 91.2% | 0 | 0 | 10.545 / 10.561 s | 4.13 GiB |
| 352 | 5,632 | 91.2% | 0 | 0 | 10.546 / 10.550 s | 3.76 GiB |
| 224 | 3,584 | 84.1% | 2,920 | 0 | 11.112 / 11.106 s | 3.54 GiB |

The two larger budgets cached the same 395,344 follow-up tokens out of 433,478. The medium budget reduced the sampled device peak by 0.37 GiB and had similar measured step times. At 3,584 slots, hit loss started at follow-up turn 6. The last follow-up turn dropped from 94.7% to 72.3% cache hits and median step time increased by 5.2%–5.4% across the repeats. Both repeats reported the same hit counts and eviction counts. The short-decode runs observed zero request preemptions.

### Request preemption with longer decoding

A second fixed-work comparison forced 288 generated tokens per request and measured three steps after two warmup steps. Each budget used the same per-request input lengths and generated 31,104 tokens in the measured window.

| Blocks | Allocated KV token slots | Follow-up hit rate | Cached-block removals | Request preemptions | Median step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 568 | 9,088 | 91.6% | 1,141 | 0 | 34.499 s |
| 336 | 5,376 | 91.6% | 1,919 | 23 | 36.152 s |

Reducing capacity produced 23 preemption events and a 4.8% higher median step in this diagnostic pair. Follow-up hit rate reflects cached tokens at the requests' initial prefill. The scheduler counter also captures interrupted requests that resume later. The probe ran once per setting, so the latency delta describes this pair. [Long-decode CSV](results/tech2/w1-k8-preemption.csv)

## Reproduce

Review the [A/B/C CSV](results/tech2/w1-abc.csv), [A/B/C figure](assets/tech2-w1-abc.png), [pressure CSV](results/tech2/w1-k8-kv-pressure.csv), and [pressure figure](assets/tech2-w1-kv-pressure.png).

From the repository root, first prepare the [training environment](../README.md#environment-and-shared-settings), the [K=4 cell](tech2-natural-efficiency.md#reproduce), and the [K=2 adapter](../README.md#recreate-the-k2-pilot-and-warm-start-adapter). Use a fresh run directory and execute the arms serially.

```bash
REPO=$(pwd)
RUNS="$REPO/HPML_WORK/profiling/runs/tech2-abc-repeat"
CELL="$REPO/HPML_WORK/data_prepare/out/w1/K4_L256_P256"
ADAPTER="$REPO/HPML_WORK/profiling/runs/tech2-0.6b-k2-long-s0/awake/final_model"

mkdir -p "$RUNS"
git worktree add --detach "$RUNS/awake-source" 6f947171
git worktree add --detach "$RUNS/baseline-source" 6f947171
git -C "$RUNS/baseline-source" restore --source=abcdd497 --worktree -- trl

for seed in 0 1; do
  variants=(baseline awake awake_cache)
  if [[ "$seed" == 1 ]]; then variants=(awake_cache awake baseline); fi
  for variant in "${variants[@]}"; do
    source_dir="$RUNS/awake-source"
    if [[ "$variant" == baseline ]]; then source_dir="$RUNS/baseline-source"; fi
    (
      cd "$source_dir"
      PYTHONPATH="$source_dir" "$REPO/.venv-issue7429/bin/python" -u -m HPML_WORK.profiling.run \
        --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
        --initial-adapter "$ADAPTER" --cell "$CELL" \
        --variant "$variant" --seed "$seed" --max-steps 64 --warmup-steps 6 \
        --eval-samples 32 --followed-weight 1.0 --learning-rate 3e-5 \
        --vllm-gpu-memory-utilization 0.30 --save-adapter \
        --output "$RUNS/s${seed}-${variant}"
    )
  done
done
```

For the pressure experiment, use `9bab1148` and run from the repo root. Run these serially on the same GPU.

```bash
RUNS=HPML_WORK/profiling/runs/tech2-cache-pressure-repeat
for repeat in 0 1; do
  budgets=(568 352 224)
  if [[ "$repeat" == 1 ]]; then budgets=(224 352 568); fi
  for blocks in "${budgets[@]}"; do
    .venv-issue7429/bin/python -u -m HPML_WORK.profiling.run \
      --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
      --cell HPML_WORK/data_prepare/out/w1/K8_L256_P256 \
      --variant awake_cache --seed 0 --max-steps 12 --warmup-steps 4 \
      --eval-samples 0 --train-samples 64 --replay-generated-tokens 16 \
      --vllm-gpu-memory-utilization 0.30 --vllm-kv-cache-blocks "$blocks" \
      --output "$RUNS/b${blocks}-r${repeat}"
  done
done
```

To repeat the longer decode probe, use block counts `568 336`, `--max-steps 5 --warmup-steps 2 --replay-generated-tokens 288`, and fresh output directories.
