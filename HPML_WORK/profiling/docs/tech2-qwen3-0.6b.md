# Qwen3-0.6B prefix caching pilot

Both variants completed 96 GRPO steps on the same RTX 5060 Laptop GPU (8151 MiB). Each ran W1 `K2_L256_P256` with four trajectories per rollout, BF16, LoRA rank 8, learning rate `3e-5`, and vLLM memory fraction `0.30`. The reward combined answer correctness and chain progress with equal weight. The runs used seed 0 and the same split of 512 examples, with 32 held out. Metrics below exclude the first five steps.

| Metric | Awake, cache off | Awake, cache on |
| --- | ---: | ---: |
| Measured steps | 91 | 91 |
| Median optimizer step | 3.243 s | 3.425 s |
| Median rollout plus cleanup | 1.220 s | 1.252 s |
| Generated tokens | 32,192 | 38,105 |
| Generated tokens per training-step second | 111.1 | 120.1 |
| Sampled device peak | 3.97 GiB | 4.13 GiB |
| All prompt tokens served from cache | 0 / 644,069 | 472,448 / 671,152 |
| Follow-up prompt tokens served from cache | 0 / 500,075 | 379,264 / 527,158 |
| Singleton follow-up prompt tokens served from cache | 0 / 9,031 | 23,280 / 27,936 |
| Training trajectories completing the chain | 261 / 364 | 272 / 364 |
| Training trajectories with a correct answer | 5 / 364 | 6 / 364 |
| Training tool calls / errors | 647 / 17 | 703 / 59 |
| Held-out chains completed | 32 / 32 | 32 / 32 |
| Held-out answers correct | 0 / 32 | 0 / 32 |

All 29 singleton follow-up calls in the cache-on run reported hits. In every case the cached token count exceeded the longest initial prompt in the same rollout. Each call had one request, so these hits demonstrate reuse of history across generation calls. Both variants acknowledged all 91 measured cache resets and saved adapters with nonzero LoRA B tensors. A controlled comparison against a cold engine with updated weights remains open.

The cache-on run generated 18.4% more tokens and had a 5.6% longer median optimizer step. Only one pair of aligned steps matched request, prompt-token, and generated-token counts on every turn. This pilot demonstrates cross-turn reuse. Estimating the latency benefit requires matched generation work and repeated runs. Both models followed the held-out tool chains, while answer accuracy remained at zero in this split.

The [fixed replay follow-up](tech2-fixed-replay.md) measured controlled generation and full-step latency and checked a live policy update against a cold cache.

## Reproduction

- Source revision `830c0b6979eae9726f87bef37b4f15d514204e6d`, branch `feat/mingjng`
- Python 3.13.11, PyTorch 2.13.0+cu130, vLLM 0.32.0, Transformers 5.19.0, PEFT 0.21.2
- Dataset SHA-256 `82819d2eb9eef1b80016f82525f76ea0c83032f48710dab1ca543a0e8835b583`
- Split SHA-256 `a822bec3f9d60c7760c3342f56a4e67b2c9cfa0d251d38fcc0697f1123a046e7`
- Matched-run comparison key `49a3bb2f418818fb`

The [reproduction commands](../README.md#recreate-the-k2-pilot-and-warm-start-adapter) generate the K=2 workload and run both variants, saving the final adapters. The [paired audit](results/tech2/w1-k2-pilot.json) records the rollout and training measurements from the original experiment.

Use the [same B/C entry point](../README.md#recreate-the-k2-pilot-and-warm-start-adapter) with the pinned Qwen3-4B revision and a memory budget checked on the target GPU. The 4B arguments passed the CLI dry-run. This pilot executed the 0.6B configuration.
