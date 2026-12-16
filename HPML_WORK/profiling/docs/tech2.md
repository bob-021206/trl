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

[Exact weight-freshness audit](tech2-weight-freshness.json) · [W1 A/B/C figure](assets/tech2-w1-abc.png) · [W1 KV pressure figure](assets/tech2-w1-kv-pressure.png) · [Qwen3-1.7B L4 W1–W3 breakdown](assets/tech2-1.7b-l4-breakdown.png)

## Qwen3-1.7B on NVIDIA L4 (24 GB): W1 / W2 / W3 and long context

We ran six workloads across three stages with Qwen3-1.7B (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), BF16, rank-8 LoRA, vLLM 0.32.0 (CUDA 13.0), a 0.45 vLLM memory fraction, seed 0 and 32 held-out prompts per workload. Stage A used TRL `abcdd497`. Stages B and C and the shared benchmark harness used `65b3cc33`. All 18 runs passed with zero lifecycle mismatches and ~13.94–14.36 GiB peak device memory.

| Workload | Stage | Syncs / rollout | Step p50 (s) | Rollout p50 (s) | Chains / min | Follow-up hit | Held-out acc (n=32) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 `K4_L256_P256` | A / B / **C** | 5.00 / 1.00 / **1.00** | 10.866 / 7.631 / **6.582** | 7.056 / 3.693 / **2.652** | 20.86 / 30.05 / **34.62** | 0% / 0% / **87.0%** | 0.0% / 0.0% / 0.0% |
| W1 `K8_L256_P256` | A / B / **C** | 9.00 / 1.00 / **1.00** | 22.742 / 16.326 / **12.885** | 14.524 / 8.054 / **4.635** | 10.62 / 14.85 / **18.83** | 0% / 0% / **91.7%** | 0.0% / 0.0% / 0.0% |
| W1 `K4_L1024_P256` | A / B / **C** | 5.00 / 1.00 / **1.00** | 27.088 / 23.511 / **19.942** | 9.743 / 6.300 / **3.299** | 8.88 / 10.29 / **11.96** | 0% / 0% / **82.4%** | 0.0% / 0.0% / 0.0% |
| W2 `K3_top1` | A / B / **C** | 4.00 / 1.00 / **1.00** | 9.731 / 7.275 / **6.324** | 5.934 / 3.481 / **2.550** | 15.06 / 20.12 / **22.26** | 0% / 0% / **85.3%** | 25.0% / 25.0% / **28.1%** |
| W2 `K3_top3` | A / B / **C** | 4.00 / 1.00 / **1.00** | 16.545 / 14.363 / **12.439** | 6.932 / 4.484 / **2.808** | 5.73 / 5.78 / **7.24** | 0% / 0% / **79.4%** | 0.0% / 0.0% / 0.0% |
| W3 `K2_top3` (MuSiQue) | A / B / **C** | 2.23 / 1.00 / **1.00** | 5.342 / 4.595 / **4.290** | 2.620 / 1.792 / **1.605** | 5.57 / 7.52 / **8.15** | 0% / 0% / **72.2%** | 12.5% / 15.6% / **15.6%** |

- **Phase times.** Across six workloads, mean generation time (`engine_generate`) fell by **18.2%–54.4%** from B to C. Training time sums `policy_logprob`, `loss_forward` and `backward`. The largest within-workload difference across A/B/C was **0.393 s** on W1 K4 L1024 (15.341 / 15.181 / 14.949 s). On W1 K8, combined sync, wake and sleep time fell from 7.36 to 0.70 s from A to B.
- **Scaling with chain and context length:** On W1 K=8 (identical 7,872 generated tokens across A, B, and C), A → C achieved **1.76×** full-step speedup (**3.13×** rollout, **+77.3%** chain throughput). On long-context cells (`W1 K4_L1024` and `W2 K3_top3`), pure APC sped up rollouts by **1.91×** and **1.60×** (**1.18×** and **1.15×** full-step as training compute takes a larger share).
- **Answer quality.** Stage C matched Stage B on five workloads and answered one additional W2 top1 question correctly. With 32 prompts per setting and several zero scores, these runs cannot establish equivalent quality.

[Phase data](tech2-phases.csv) gives mean exclusive host seconds per measured step from `summary.json`. The table above reports medians. Join on `run` with [benchmark results](tech2-results.csv) for syncs, generation calls and lifecycle mismatches. Blank fields indicate unavailable measurements.

Stage A for W1 K4 L1024 and W2 top3 ran on a different L4. These cross-device comparisons have different comparison keys. Recomputing the keys after replacing the UUID in `gpu_inventory` with `GPU-REDACTED` gives identical keys within each workload. The CSV preserves both keys and a hash of the device UUID.

- [Original Stage A telemetry](tech2-gpu.csv) covers those two runs. NVML sampled every 500 ms during steps 3–12. Weighting step means by sample count gives 95.54% and 93.48%, respectively.
- [Separate utilization runs](tech2-utilization.csv) cover six same-device A/B/C groups (U01–U18). Each row summarizes device-wide samples during measured steps. Each console logged a CUDA invalid argument at `cumem_allocator.cpp:249` after printing metrics, despite exit code 0 and no lifecycle mismatches. The cause remains unresolved. The timing table above uses the original benchmarks.
- [W1 K8 turn data](tech2-turns.csv) reports median engine time and token totals across ten steps. Call 9 generates the final answer.
- [Profiler data](tech2-profiling.csv) separates P01–P03 (W1 K8), P04–P05 (W2 top3), P06–P07 (W3), and P08–P09 (W1 K4 L1024 full and adaptive). Compare `engine_generate_kernel_sum_ms` within traces and use unprofiled benchmarks for step times.

![Qwen3-1.7B L4 W1-W3 breakdown](assets/tech2-1.7b-l4-breakdown.png)

The natural runs sampled different trajectories, and each L4 cell currently uses one seed (holding `vllm_gpu_memory_utilization=0.45` fixed, which resolved to 55,504 or 59,360 KV slots across arms). Multi-seed L4 repeats, 4B scaling (on ≥40 GB GPUs), and additional KV pressure settings remain for the next iteration.

## Rollout micro-batching on Qwen3-1.7B (L4)

Both suites used 16 trajectories per rollout, seed 0 and no held-out evaluation. In the seven static runs (six measured steps each), no evictions or preemptions occurred. At 0.28 memory utilization, full batch and static auto had different capacities (20,256 and 24,112 slots). Completed chains/min fell from 21.92 to 19.53 on W1 K8 and from 12.89 to 12.32 on W1 K4 L1024.

The adaptive suite fixed capacity at 16,384 KV slots. Each pair compares full batch → adaptive with APC enabled. G is generations per prompt. Timings cover five measured steps per run after three warmups.

| Workload | Adaptive batch sizes | Evictions | Preemptions | Median step (s) | Completed chains/min |
| --- | --- | ---: | ---: | ---: | ---: |
| W1 K4 L1024, G=2 | 16→8→4→2→1 | 20,499 → 6,113 | 5 → 0 | 82.17 → 101.14 | 11.57 → 9.72 |
| W2 K3 top3, G=2 | 16→8→4→2 | 1,433 → 933 | 0 → 0 | 45.72 → 53.16 | 5.52 → 4.58 |
| W1 K4 L1024, G=8 | 16 | 0 → 0 | 0 → 0 | 75.34 → 75.31 | 12.75 → 12.75 |

At G=2, adaptive scheduling reduced evictions but increased rollout time. Fixed batches of four also eliminated W1 preemptions at 82.56 s/step. At G=8, adaptive kept all 16 trajectories together while static auto split them into pairs (87.74 s/step). Generated token counts varied across runs. These short trials do not establish a general throughput gain.

[Batch sizes by step](tech2-adaptive-steps.csv) include the three warmups. The table collapses consecutive repeats. The first three W1 adaptive sizes (16, 8, 4) occurred during warmup.

Across five measured W1 K4 L1024 steps at G=2, full, fixed-four and adaptive used 26, 100 and 360 generation calls respectively for 80 trajectories each. See `generation_calls` in the `l4_adaptive_kv` rows. P08 and P09 were separate six-step profiler runs.

The [CSV](tech2-results.csv) includes all 17 batching runs. Adaptive rows use the benchmark log and HTML reports. The memory fraction was absent from these records, so that field is blank. Run [static](../run_colab_planb_kv_microbatch.sh) and [adaptive](../run_colab_adaptive_kv.sh) suites separately using the source revisions recorded in the CSV.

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
# W2 retrieval pilot (0.6B). Generate the knowledge base and cell if absent.
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_kb.py
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_generate.py --K 2 --top-k 1 --num-samples 512 --seed 0
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_check.py HPML_WORK/data_prepare/out/w2/K2_top1
for variant in awake_cache awake; do
  profile --config HPML_WORK/profiling/configs/w2.json --variant "$variant" --seed 0 \
    --max-steps 16 --warmup-steps 2 --eval-samples 32 --followed-weight 1 --learning-rate 3e-5 \
    --vllm-kv-cache-blocks 568 --save-adapter --output "$RUNS/w2-$variant"
done

# Qwen3-1.7B W1 / W2 / W3 + long-context suite on 24 GB Linux GPU (e.g., Colab L4):
WORKDIR=/content/l4-repro DRIVE_BACKUP_DIR=/content/drive/MyDrive/l4-repro \
  MODEL_SIZE=1.7b RUN_LONG_CONTEXT=1 BENCHMARK_COMMIT=65b3cc3361e4730b8bd971357830f727e92c92a3 \
  bash HPML_WORK/profiling/run_colab_4b_w1_w3.sh
```

Use a fresh work directory on one L4. The runner uses the pinned harness and a separate Stage A worktree. With long context enabled it runs and plots all three stages for all six workloads, including W1 K8, W1 K4 L1024 and W2 K3 top3. Reusing a directory skips completed arms and can mix devices after a runtime change.

To rebuild the published figure from the CSVs, run `python HPML_WORK/profiling/plot_tech2_l4.py` with Matplotlib installed. It also prints the maximum training-time spread and the range of generation-time savings.
