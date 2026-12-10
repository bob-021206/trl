# W2 two-hop retrieval pilot on Qwen3-0.6B

W2 tests whether the prefix-caching measurements extend to a tool that retrieves a document. The `K2_top1` workload asks the policy to search for two target entities in order, one result per search. The dataset checker verified the reference retrieval and answers for all 512 generated rows. The BM25 knowledge base has 5,000 entities, and the model context limit is 1,408 tokens in this cell.

## Setup

Both runs use Qwen3-0.6B BF16 with a fresh rank-8 LoRA, one RTX 5060 Laptop GPU, vLLM 0.32.0, and 9,088 allocated KV token slots. They share seed 0, the same data and evaluation split, and equal weights on the exact-answer and ordered-hop rewards. The model samples its own tool calls at temperature 1.0. Each arm runs 16 GRPO steps with two warmup steps and 32 held-out evaluations. APC on ran first. Both variants keep the engine awake across the turns of one rollout.

An ordered chain counts as complete after both correct entities are queried. The model may issue extra searches. Complete chains per minute uses the wall time for the 14 measured training steps. Follow-up cache hit rate includes any prefix shared by requests in the same generation batch.

## Results

| Metric | APC off | APC on |
| --- | ---: | ---: |
| Median rollout time | 2.431 s | 1.604 s |
| Median full training step | 6.889 s | 5.119 s |
| Complete tool chains | 35/56 | 35/56 |
| Complete chains per training minute | 23.78 | 29.80 |
| Actual searches per training trajectory | 2.39 | 2.32 |
| Generated tokens | 3,856 | 3,611 |
| Follow-up prompt tokens cached | 0/99,236 | 73,456/92,119 (79.7%) |
| Engine evictions / preemptions | 0 / 0 | 0 / 0 |
| Sampled device peak | 5.49 GiB | 5.45 GiB |
| Held-out complete chains | 25/32 | 21/32 |
| Held-out correct answers | 2/32 | 3/32 |

With APC enabled, median rollout time fell 34.0%, the median full step fell 25.7%, and complete-chain throughput rose 25.3%. Both arms reached follow-up generation in all measured steps and had six measured steps with nonzero gradients. Both arms had zero tool errors. The on run generated 6.4% fewer tokens. The sample had zero singleton follow-up calls with APC enabled, so the hit rate measures aggregate reuse. Peak memory is whole-device NVML usage and includes desktop allocations. This one-seed pilot shows a throughput gain on the sampled W2 workload. Held-out results remain too sparse to assess answer-quality preservation.

## Reproduce

Use the prepared environment and the profiling code at `2bbc2c49`. From the project root, generate and validate the W2 cell if it is missing. Set `RUNS` to a new path for each repetition.

```bash
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_kb.py
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_generate.py --K 2 --top-k 1 --num-samples 512 --seed 0
.venv-hpml/bin/python HPML_WORK/data_prepare/w2_check.py HPML_WORK/data_prepare/out/w2/K2_top1

RUNS=HPML_WORK/profiling/runs/tech2-w2-k2-top1-repeat
for variant in awake_cache awake; do
  .venv-issue7429/bin/python -u -m HPML_WORK.profiling.run \
    --config HPML_WORK/profiling/configs/w2.json \
    --variant "$variant" --seed 0 --max-steps 16 --warmup-steps 2 \
    --eval-samples 32 --followed-weight 1.0 --learning-rate 3e-5 \
    --vllm-kv-cache-blocks 568 --save-adapter --output "$RUNS/$variant"
done
```

The [local run directory](../runs/tech2-w2-k2-top1) contains the data-validation log, launch commands, manifests, profiling events, cache counters, and saved adapters. [Comparison audit](../runs/tech2-w2-k2-top1/comparison.json)
