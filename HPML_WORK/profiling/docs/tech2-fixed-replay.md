# Tech 2 fixed-workload replay on Qwen3-0.6B

The [96-step pilot](tech2-qwen3-0.6b.md) established cross-turn KV reuse and produced different generation workloads in the two runs. The follow-up held the generation workload fixed on the same RTX 5060 Laptop GPU, vLLM 0.32.0, and W1 `K2_L256_P256` cell.

## Singleton generation

Twenty-four measured W1 examples each used one request on each of three turns. Both conditions received identical input token IDs and produced exactly 16 tokens per turn. Reference tool histories determined the next request. The run alternated condition order and excluded four warmup pairs. The cold control cleared the cache before each timed call. The reuse condition retained it between calls. Cache reset calls were outside the timing window.

| Metric | Cold each turn | Reuse across turns |
| --- | ---: | ---: |
| Median three-turn generation | 315.10 ms | 280.03 ms |
| Follow-up prompt tokens cached | 0 / 39,673 | 25,344 / 39,673 |

The paired median saving was 34.83 ms (11.1%). Reuse was faster in 24 of 24 measured pairs. The first-turn medians were 93.69 and 93.53 ms. The savings accumulated on the two follow-up turns.

## Weight update with a live cache

The same awake engine served a 971-token prompt under the initial adapter. Repeating the prompt hit 960 tokens. Loading the trained 96-step adapter changed the output, and the production TRL `sync_weights()` path was used without sleeping the engine. The first post-sync request reported zero cached tokens. Its 16 token IDs and selected-token log probabilities exactly matched the same updated engine after an explicit cache clear. This check covers one prompt and one real adapter transition.

## Full GRPO step

The cache-off and cache-on conditions ran 24 steps each, with the first four excluded. Each step used four trajectories with their reference texts fixed across conditions through three vLLM calls. Both runs generated 3,840 tokens during the 20 measured steps. The audit found identical per-request prompt-length sequences at every aligned step. Each arm executed one weight sync and two backward passes per measured step, with one optimizer call.

| Metric | APC off | APC on |
| --- | ---: | ---: |
| Median full step | 2.229 s | 1.963 s |
| Median total vLLM generation per step | 610 ms | 373 ms |
| Median rollout plus cleanup | 891 ms | 658 ms |
| Follow-up prompt tokens cached | 0 / 132,232 | 107,520 / 132,232 |
| Sampled device peak | 4.13 GiB | 4.13 GiB |

The difference between the step medians was 266 ms (11.9%). All 20 aligned steps were faster in the APC-on run. The median of the 20 per-step percentage reductions was 9.9%. The singleton experiment isolates cross-turn reuse. The batched experiment measures APC with both inter-turn and within-batch sharing.

The full-step replay keeps the policy fixed with a constant reward and uses teacher-forced reference transcripts with importance-sampling correction disabled. Its results apply to controlled timing with real forward, backward, and optimizer work. End-to-end gains and answer quality with naturally generated trajectories need separate measurement.

## Reproduction

The singleton replay used commit `22aa584e`. The full-step pair used `ad36f517` and matched-run key `b8769c1a6397eab4`. The result files include [singleton timing](results/tech2/w1-singleton-timing.json), [weight synchronization and cold-reference outputs](results/tech2/w1-weight-freshness.json), and the [K=2 full-step audit](results/tech2/w1-k2-fixed-step.json).

The [fixed W1 commands](../README.md#fixed-w1-replay) accept a model, revision, and GPU memory fraction. The Qwen3-4B full-step arguments passed a configuration dry-run. The singleton weight check on 4B takes a trained adapter for the 4B checkpoint.
