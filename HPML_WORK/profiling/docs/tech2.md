# Tech 2 experiment results

Tech 2 uses vLLM Automatic Prefix Caching (APC) with the existing TRL rollout-level sleep policy. Stage A sleeps after each generation turn with APC off. Stage B sleeps after the rollout with APC off. Stage C keeps the same rollout-level sleep policy and enables APC.

In TRL, Tech 2 adds native `GRPOConfig.vllm_enable_prefix_caching` / `VLLMGeneration(enable_prefix_caching=...)` control for colocated vLLM and accumulates per-rollout prefix cache statistics (`vllm/prefix_cache_hit_rate`, `vllm/prefix_cache_cached_tokens`, and `vllm/prefix_cache_followup_hit_rate`) in `GRPOTrainer`. Unit tests live in [`tests/test_vllm_prefix_caching.py`](../../../tests/test_vllm_prefix_caching.py).

The results below use Qwen3-0.6B BF16, rank-8 LoRA, vLLM 0.32.0, and one RTX 5060 Laptop GPU. Complete chains per minute counts correctly ordered tool chains per minute of measured training, including rollout, reward, and optimizer work. Warmup, setup, and held-out evaluation are outside the timing window. [Numeric results for all arms](tech2-results.csv)

| Experiment | Result |
| --- | --- |
| W1 singleton replay | With fixed inputs, cross-turn reuse saved a median **11.1%** of generation time across 24 pairs. A real LoRA weight synchronization changed a warm prompt from 960 cached tokens to zero. Its new token IDs and logprobs exactly matched the cold-cache reference. |
| W1 fixed-work training steps | Median step time at K=2, 4, and 8 fell by **11.9%, 12.5%, and 24.7%**. The original K=4/8 fixed replays held configured memory fraction constant and resolved different KV capacities across APC settings. |
| W1 natural K=4, matched A/B/C | Two seeds each ran 64 steps per arm. A → B cut weight syncs from about five to one per step. B → C raised complete-chain throughput by **19.8%–20.4%**. A → C throughput rose **37.1%–38.8%**. All arms used 9,088 KV slots and about 4.13–4.14 GiB peak device memory. |
| W1 natural K=4/8, 64-step APC pairs | Four pairs at 9,088 KV slots showed **11.0%–23.3%** higher full-chain throughput with APC. |
| W1 K=8, fixed KV pressure | 5,632 slots preserved step time and saved **0.37 GiB** versus 9,088. At 3,584 slots the hit rate fell **91.2% → 84.1%**, with 2,920 block evictions per measured run. The 288-token probe observed **23 preemptions** at 5,376 slots versus zero at 9,088. |
| W1 K=8, natural training at two capacities | APC shortened median rollout time by **33.6%–44.4%** across four pairs. Full-chain throughput rose **17.1%–19.5%** at 5,632 slots, and changed **−7.2% / +10.7%** at 9,088 slots. With APC enabled, 5,632 slots saved **0.37 GiB** with similar median rollout time, and increased preemptions from one to six or seven per measured run. |
| W2 K2_top1, natural retrieval pilot | Both 16-step arms completed **35/56** measured training chains. APC cut median full-step time **6.889 → 5.119 s** and raised throughput **23.78 → 29.80 chains/min (+25.3%)**. Follow-up hit rate was **79.7%** and generated tokens fell **6.4%**. |

[Exact weight-freshness audit](tech2-weight-freshness.json) · [W1 A/B/C figure](assets/tech2-w1-abc.png) · [W1 KV pressure figure](assets/tech2-w1-kv-pressure.png)

The natural runs sampled different trajectories. The W2 pilot used one seed, and its hit rate includes any sharing within a batch. W1 held-out accuracy was 0–1/32 in the paired long runs, and W2 reported 2/32 versus 3/32 correct. The performance results cover the tested workloads. Answer-quality preservation and GSM8K remain open.

## Reproduce

Run from the repository root after [setup](../README.md#environment-and-shared-settings), with one visible GPU and fresh output directories.

```bash
REPO=$(pwd)
RUNS="$REPO/HPML_WORK/profiling/runs/tech2-repeat"
MODEL=Qwen/Qwen3-0.6B
REV=c1899de289a04d12100db370d81485cdf75e47ca
ADAPTER="$RUNS/k2-s0-awake/final_model"

for k in 2 4 8; do
  cell="HPML_WORK/data_prepare/out/w1/K${k}_L256_P256"
  if [[ ! -f "$cell/meta.json" ]]; then
    .venv-hpml/bin/python HPML_WORK/data_prepare/w1_generate.py \
      --K "$k" --L-obs 256 --P 256 --num-samples 512 --seed 0
  fi
  .venv-hpml/bin/python HPML_WORK/data_prepare/w1_check.py "$cell"
done

profile() {
  "$REPO/.venv-issue7429/bin/python" -u -m HPML_WORK.profiling.run \
    --model "$MODEL" --revision "$REV" --vllm-gpu-memory-utilization 0.30 "$@"
}

# K=2 pilot and warm-start adapters. Use seeds 1 and 2 for the additional pairs.
for variant in awake awake_cache; do
  profile --variant "$variant" --seed 0 --cell HPML_WORK/data_prepare/out/w1/K2_L256_P256 \
    --max-steps 96 --warmup-steps 5 --eval-samples 32 --followed-weight 1 --learning-rate 3e-5 \
    --save-adapter --output "$RUNS/k2-s0-$variant"
done

# Fixed singleton generation and weight freshness check.
.venv-issue7429/bin/python -m HPML_WORK.profiling.prefix_replay \
  --model "$MODEL" --revision "$REV" --gpu-memory-utilization 0.30 \
  --adapter "$RUNS/k2-s0-awake_cache/final_model" --cell HPML_WORK/data_prepare/out/w1/K2_L256_P256 \
  --pairs 24 --warmup 4 --generated-tokens 16 --output "$RUNS/singleton"

# Fixed full-step replay and natural B/C long runs.
for k in 2 4 8; do
  cell="HPML_WORK/data_prepare/out/w1/K${k}_L256_P256"
  for variant in awake awake_cache; do
    profile --variant "$variant" --cell "$cell" --max-steps 24 --warmup-steps 4 \
      --train-samples 64 --eval-samples 0 --replay-generated-tokens 16 \
      --output "$RUNS/fixed-k$k-$variant"
  done
done
for k in 4 8; do
  for seed in 0 1; do
    variants=(awake awake_cache)
    if [[ "$seed" == 1 ]]; then variants=(awake_cache awake); fi
    for variant in "${variants[@]}"; do
      profile --variant "$variant" --seed "$seed" --initial-adapter "$ADAPTER" \
        --cell "HPML_WORK/data_prepare/out/w1/K${k}_L256_P256" \
        --max-steps 64 --warmup-steps 6 --eval-samples 32 --followed-weight 1 \
        --learning-rate 3e-5 --save-adapter --output "$RUNS/k$k-s$seed-$variant"
    done
  done
done
```

For matched A/B/C, use detached worktrees at `6f947171`. In the Stage A worktree, restore `trl/` from `abcdd497` to use the old sleep policy. Run the same 64-step K=4 command above there with `--variant baseline`, and run B/C in the awake worktree. Pass absolute paths for data, adapter, and outputs. Stage A's original source revision is recorded as a detached overlay in the CSV. Regenerating the pilot adapter uses the same protocol and can yield different weights when sampling or the runtime changes.

For the K=8 pressure sweep, use the fixed-step command with APC on, 12 steps, four warmup steps, and `--vllm-kv-cache-blocks 568`, `352`, or `224`. Run each budget twice in reverse order. The longer decode probe uses blocks 568/336, `--replay-generated-tokens 288 --max-steps 5 --warmup-steps 2`. The natural capacity comparison uses the natural K=8 command with 32 steps, four warmup steps, and blocks 352/568 crossed with APC off/on for both seeds.

```bash
# W2 retrieval pilot. Generate the knowledge base and cell if absent.
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_kb.py
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_generate.py --K 2 --top-k 1 --num-samples 512 --seed 0
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_check.py HPML_WORK/data_prepare/out/w2/K2_top1
for variant in awake_cache awake; do
  profile --config HPML_WORK/profiling/configs/w2.json --variant "$variant" --seed 0 \
    --max-steps 16 --warmup-steps 2 --eval-samples 32 --followed-weight 1 --learning-rate 3e-5 \
    --vllm-kv-cache-blocks 568 --save-adapter --output "$RUNS/w2-$variant"
done
```
