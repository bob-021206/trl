# HPML Contributions: What We Changed Relative to Upstream TRL

This repository is a fork of [huggingface/trl](https://github.com/huggingface/trl). It keeps the upstream directory layout, so this file lists exactly which code is ours.

- **Fork point:** upstream commit [`e29597af`](https://github.com/huggingface/trl/commit/e29597af) ("Filter zero-advantage groups in AsyncGRPO (#7609)", 2026-10-28). Everything before it is upstream TRL.
- **Full diff of our work:** [`e29597af...main`](https://github.com/bob-021206/trl/compare/e29597af...main)
- **Size:** 13 files changed in `trl/` and `tests/` (+1,252 / -68 lines), 89 new files under [`HPML_WORK/`](HPML_WORK/) (+9,191 lines), and 7 files at the repository root (submission README, requirements, packaging and ignore rules).

Everything else in the repository (the rest of `trl/`, `tests/`, `docs/`, `examples/`, `scripts/`, `docker/` and so on) is unchanged upstream TRL.

---

## 1. Changes to the TRL library (`trl/`, `tests/`)

### Tech 1: keep colocated vLLM awake for a whole rollout (PR #1, Binyan Sun)

In upstream TRL, `VLLMGeneration.generate()` puts colocated vLLM to sleep (level 2, which discards the weights) at the end of **every** call. A multi-turn tool-calling rollout calls `generate()` once per turn, so the policy weights are reloaded and the engine re-slept K+1 times per rollout, even though the weights only change at the optimizer step. We moved sleeping out of `generate()` and into a new `sleep()` method that the trainers call once, after the rollout is finished.

| File | Change |
| --- | --- |
| [`trl/generation/vllm_generation.py`](trl/generation/vllm_generation.py) | `generate()` no longer sleeps. New `sleep()` method. New `_kv_cache_sleeping` flag so `generate()` only wakes the KV cache when it is asleep, and `sync_weights()` only wakes the weights when they are asleep. |
| [`trl/trainer/grpo_trainer.py`](trl/trainer/grpo_trainer.py) | Call `vllm_generation.sleep()` once after `_generate()` returns, before scoring and training. |
| [`trl/trainer/rloo_trainer.py`](trl/trainer/rloo_trainer.py), [`trl/trainer/distillation_trainer.py`](trl/trainer/distillation_trainer.py) | Same one-call `sleep()` after the rollout. |
| [`trl/experimental/gold/gold_trainer.py`](trl/experimental/gold/gold_trainer.py), [`iw_opd/iw_opd_trainer.py`](trl/experimental/iw_opd/iw_opd_trainer.py), [`sdft/sdft_trainer.py`](trl/experimental/sdft/sdft_trainer.py), [`sdpo/sdpo_trainer.py`](trl/experimental/sdpo/sdpo_trainer.py) | Call `sleep()` after generation, so trainers that share `VLLMGeneration` keep the upstream memory behavior. |
| [`tests/test_vllm_sleep.py`](tests/test_vllm_sleep.py) (new) | 11 tests: one sync and one sleep per rollout, updated weights pushed on the next rollout, discarded weights reloaded, `sleep()` is a no-op when already asleep, without sleep mode, or in server mode, and RLOO and distillation sleep before scoring. |
| [`tests/test_grpo_trainer.py`](tests/test_grpo_trainer.py), [`tests/experimental/test_gold_trainer.py`](tests/experimental/test_gold_trainer.py) | Updated mocks for the new `sleep()` method. Asserts that a two-turn rollout sleeps once per step. |

### Tech 2: vLLM prefix caching across turns, with metrics (PR #3, Mingjing Yi)

Each turn's prompt is the previous turn's prompt plus one tool result. Without prefix caching, vLLM recomputes the whole conversation prefix on every turn.

| File | Change |
| --- | --- |
| [`trl/trainer/grpo_config.py`](trl/trainer/grpo_config.py) | New `vllm_enable_prefix_caching` option (`None` keeps vLLM's default; `True`/`False` forces it in colocate mode). |
| [`trl/generation/vllm_generation.py`](trl/generation/vllm_generation.py) | Forward the flag to the colocated `LLM`. Collect per-request cached-token counts (`reset_prefix_cache_stats()`, `get_prefix_cache_stats()`). Attach lightweight hooks to the vLLM V1 scheduler and block pool to count KV evictions and preemptions. |
| [`trl/trainer/grpo_trainer.py`](trl/trainer/grpo_trainer.py) | Log per-rollout metrics: `vllm/prefix_cache_hit_rate`, `vllm/prefix_cache_cached_tokens`, `vllm/prefix_cache_followup_hit_rate`, `vllm/kv_evictions`, `vllm/kv_preemptions`. Reset the stats at each weight sync. |
| [`tests/test_vllm_prefix_caching.py`](tests/test_vllm_prefix_caching.py) (new) | Default and explicit flag forwarding, multi-turn cache metrics and reset on weight sync, and safe handling of missing cache counts. |

### KV-aware rollout micro-batching (exploratory, PR #3, Mingjing Yi)

When many long trajectories run at once they can exceed the KV cache and cause evictions and preemptions. We added an option to run the rollout in depth-first micro-batches. Each micro-batch finishes all of its tool turns before the next one starts, and there is still only one weight sync and one sleep per rollout.

| File | Change |
| --- | --- |
| [`trl/trainer/grpo_config.py`](trl/trainer/grpo_config.py) | New `vllm_rollout_micro_batch_size` (`None` = full batch, an integer = fixed size, `"auto"` = static sizing from the KV budget, `"adaptive"` = step down only when evictions or preemptions are observed), `vllm_rollout_kv_budget_utilization`, `vllm_rollout_eviction_threshold`, with validation. |
| [`trl/trainer/grpo_trainer.py`](trl/trainer/grpo_trainer.py) | `_resolve_rollout_micro_batch_size()`, `_update_adaptive_rollout_micro_batch_size()`, the depth-first micro-batched tool loop, and the `vllm/rollout_micro_batch_size` metric. |
| [`tests/test_vllm_prefix_caching.py`](tests/test_vllm_prefix_caching.py) | Config validation, `"auto"` sizing, the adaptive controller driven by KV telemetry, and micro-batching with stateful environments. |

### Repository root

- [`README.md`](README.md): replaced with the HPML submission README. The original TRL README is kept unchanged as [`README_TRL.md`](README_TRL.md).
- [`HPML_CONTRIBUTION.md`](HPML_CONTRIBUTION.md): this file.
- [`requirements.txt`](requirements.txt): pinned GPU environment used for the reported L4 results (PyTorch 2.13.0, vLLM 0.32.0, Transformers 5.19.0, PEFT 0.21.2), with this fork installed in editable mode.
- [`deliverables/`](deliverables/): final report and presentation.
- [`pyproject.toml`](pyproject.toml): allow `print` (Ruff `T201`) in `HPML_WORK/**.py` experiment scripts.
- [`.gitignore`](.gitignore): ignore local virtual environments and downloaded `models/`.

---

## 2. New experiment code (`HPML_WORK/`)

Nothing in `HPML_WORK/` exists upstream. All of it is ours.

| Directory | What it contains | Author (PR) |
| --- | --- | --- |
| [`HPML_WORK/linux/`](HPML_WORK/linux/), [`windows/`](HPML_WORK/windows/), [`shared/`](HPML_WORK/shared/) | Environment setup for Linux and Windows, the GRPO training benchmark (`train_grpo_benchmark.py`), the live vLLM benchmark, the Insomnia Slurm job, Qwen3 model download, and benchmark plots | Yuyun Zhou (#2) |
| [`HPML_WORK/data_prepare/`](HPML_WORK/data_prepare/) | Generators, tool environments, rewards and checks for the W1 chain-arithmetic, W2 multi-hop retrieval and W3 MuSiQue workloads | Yidan Wang (#2) |
| [`HPML_WORK/profiling/`](HPML_WORK/profiling/) | Profiling harness: phase instrumentation, memory tracking, PyTorch profiler and Nsight capture, run matrix, summaries and plots | Ann Zhang (#2) |
| [`HPML_WORK/benchmark_7428/`](HPML_WORK/benchmark_7428/) | Multi-turn benchmark for Tech 1, with correctness and live runs, aggregation and plots | Binyan Sun (#1) |
| [`HPML_WORK/profiling/`](HPML_WORK/profiling/) (Tech 2 additions): `prefix_replay.py`, `run_colab_*.sh`, `plot_tech2_l4.py`, [`docs/tech2.md`](HPML_WORK/profiling/docs/tech2.md) and its CSVs and figures, and the headline config [`configs/l4_w1_k8_1.7b.json`](HPML_WORK/profiling/configs/l4_w1_k8_1.7b.json) | Prefix-replay benchmark, KV-pressure and micro-batching experiments, L4 Stage A/B/C results and their write-up | Mingjing Yi (#3, #4, #5, `final-submission`) |

---

## 3. Pull request history

All work was merged into `main` of this fork through pull requests.

| PR | Branch | Author | Content |
| --- | --- | --- | --- |
| [#2](https://github.com/bob-021206/trl/pull/2) | `ann` | Yuyun Zhou, Yidan Wang, Ann Zhang | Environment and benchmark scripts, W1/W2/W3 datasets, profiling harness |
| [#1](https://github.com/bob-021206/trl/pull/1) | `binyan/issue-7428-fix` | Binyan Sun | Tech 1: one weight sync and one sleep per rollout, its tests, and the multi-turn benchmark |
| [#3](https://github.com/bob-021206/trl/pull/3) | `feat/mingjng` | Mingjing Yi | Tech 2: prefix caching flag and metrics, KV-aware micro-batching, and the main benchmark results |
| [#4](https://github.com/bob-021206/trl/pull/4) | `feat/mingjng-l4-results` | Mingjing Yi | Remaining L4 Stage A benchmarks, batching trials and profiling data |
| [#5](https://github.com/bob-021206/trl/pull/5) | `feat/mingjng-l4-evidence` | Mingjing Yi | Corrected L4 phase ranges and reproduced all six Stage A/B/C comparisons |
| [#6](https://github.com/bob-021206/trl/pull/6) | `final-submission` | All members | Submission README and this file, pinned `requirements.txt`, headline L4 config, `deliverables/`, run-script branch fixes, and contribution statements |

For the measured results of each change, see the main [README](README.md) and [`HPML_WORK/profiling/docs/tech2.md`](HPML_WORK/profiling/docs/tech2.md).
