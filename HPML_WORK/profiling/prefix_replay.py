"""Replay fixed W1 prefixes and verify cache invalidation on a real colocated TRL engine."""

import argparse
import hashlib
import json
import statistics
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

from HPML_WORK.data_prepare.common import Lengths
from HPML_WORK.data_prepare.w1_env import ChainArithmeticEnv, reference_trace

from .recorder import write_json
from .summarize import write_table


def make_trace(lengths, row):
    prefixes = [lengths.prompt_ids(row["prompt"])]
    trace = reference_trace(**row)
    mask = []
    for assistant, tool in zip(trace[:-1:2], trace[1::2], strict=True):
        arguments = assistant["tool_calls"][0]["function"]["arguments"]
        emitted = lengths.generated_ids(assistant["content"], arguments)
        observation = lengths.tool_suffix_ids(tool["content"])
        prefixes.append(prefixes[-1] + emitted + observation)
        mask.extend([1] * len(emitted) + [0] * len(observation))
    final_tokens = lengths.generated_ids(trace[-1]["content"])
    completion = prefixes[-1][len(prefixes[0]) :] + final_tokens
    return prefixes, completion, mask + [1] * len(final_tokens)


def fixed_w1_rollout(dataset, model, revision, generated_tokens, max_model_length):
    lengths = Lengths(model, [ChainArithmeticEnv.get_op], revision=revision)
    examples = {row["prompt"][-1]["content"]: make_trace(lengths, row) for row in dataset}
    longest = max(len(prefixes[-1]) for prefixes, _, _ in examples.values())
    if longest + generated_tokens > max_model_length:
        raise ValueError("Fixed generations exceed the workload's context budget")

    def rollout(prompts, trainer):
        batch = [examples[prompt[-1]["content"]] for prompt in prompts]
        turns = zip(*(prefixes for prefixes, _, _ in batch), strict=True)
        for turn in turns:
            _, completions, _, _ = trainer.vllm_generation.generate(
                list(turn), images=None, num_generations=trainer.num_generations
            )
            if any(len(completion) != generated_tokens for completion in completions):
                raise RuntimeError("Generation length differed from the fixed replay budget")
        # Teacher-forced transcripts hold the training tensors fixed across cache modes.
        return {
            "prompt_ids": [prefixes[0] for prefixes, _, _ in batch],
            "completion_ids": [completion for _, completion, _ in batch],
            "env_mask": [mask for _, _, mask in batch],
            "logprobs": None,
        }

    return rollout


def replay_reward(completions, **kwargs):
    """Keep the policy fixed while running forward, backward, and optimizer work."""
    return [0.0] * len(completions)


def invalidate(engine):
    if not engine.reset_prefix_cache():
        raise RuntimeError("vLLM refused to reset its prefix cache")


def output_signature(request):
    completion = request.outputs[0]
    return {
        "token_ids": list(completion.token_ids),
        "logprobs": [
            candidates[token].logprob
            for token, candidates in zip(completion.token_ids, completion.logprobs, strict=True)
        ],
    }


def verify_update(generation, model, new_weights, prompt, generate):
    engine = generation.llm
    invalidate(engine)
    old, _ = generate(prompt)
    old_warm, _ = generate(prompt)
    if old.num_cached_tokens != 0 or old_warm.num_cached_tokens <= 0:
        raise RuntimeError("Expected the old policy's first request to be cold and its second request to hit")

    from peft import set_peft_model_state_dict

    load_result = set_peft_model_state_dict(model, new_weights)
    if load_result.unexpected_keys or any(".lora_" in key for key in load_result.missing_keys):
        raise RuntimeError(f"Adapter did not load cleanly: {load_result}")
    # Keep the engine awake to exercise sync_weights() clearing an otherwise live cache.
    generation.sync_weights()
    updated, _ = generate(prompt)
    invalidate(engine)
    reference, _ = generate(prompt)
    old_signature, updated_signature, reference_signature = map(output_signature, (old, updated, reference))
    passed = (
        old_signature != updated_signature
        and updated.num_cached_tokens == reference.num_cached_tokens == 0
        and updated_signature == reference_signature
    )
    return {
        "passed": passed,
        "prompt_tokens": len(prompt),
        "old_cold_cached_tokens": old.num_cached_tokens,
        "old_warm_cached_tokens": old_warm.num_cached_tokens,
        "post_sync_cached_tokens": updated.num_cached_tokens,
        "explicit_cold_reference_cached_tokens": reference.num_cached_tokens,
        "old_policy": old_signature,
        "synced_policy": updated_signature,
        "cold_reference": reference_signature,
    }


def time_replays(engine, generate, prefixes_by_sample, warmup):
    rows = []
    pairs = []
    for index, prefixes in enumerate(prefixes_by_sample):
        # Alternate order so each condition runs first for half the measured pairs.
        order = ("cold", "reuse") if index % 2 == 0 else ("reuse", "cold")
        totals = dict.fromkeys(order, 0.0)
        for condition in order:
            invalidate(engine)
            for turn, prefix in enumerate(prefixes):
                if turn and condition == "cold":
                    invalidate(engine)
                result, milliseconds = generate(prefix)
                hits = result.num_cached_tokens
                if hits is None or not 0 <= hits <= len(prefix):
                    raise RuntimeError("vLLM did not return a valid cache count")
                if (condition == "cold" or turn == 0) and hits != 0:
                    raise RuntimeError("Cold request returned unexpected cache hits")
                if condition == "reuse" and turn > 0 and hits == 0:
                    raise RuntimeError("Expected the follow-up request to reuse cached history")
                rows.append(
                    dict(
                        sample=index,
                        condition=condition,
                        turn=turn,
                        warmup=index < warmup,
                        prompt_tokens=len(prefix),
                        generated_tokens=len(result.outputs[0].token_ids),
                        cached_tokens=hits,
                        generation_ms=milliseconds,
                    )
                )
                totals[condition] += milliseconds
        if index >= warmup:
            pairs.append({"sample": index, "cold_ms": totals["cold"], "reuse_ms": totals["reuse"]})

    measured = [row for row in rows if not row["warmup"]]
    followups = [row for row in measured if row["condition"] == "reuse" and row["turn"] > 0]
    medians = {f"{name}_median_ms": statistics.median(pair[f"{name}_ms"] for pair in pairs) for name in order}
    summary = {
        "paired_rollouts": len(pairs),
        **medians,
        "median_paired_savings_ms": statistics.median(pair["cold_ms"] - pair["reuse_ms"] for pair in pairs),
        "median_paired_savings_fraction": statistics.median(
            (pair["cold_ms"] - pair["reuse_ms"]) / pair["cold_ms"] for pair in pairs
        ),
        "cached_followup_tokens": sum(row["cached_tokens"] for row in followups),
        "followup_prompt_tokens": sum(row["prompt_tokens"] for row in followups),
    }
    return rows, pairs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--cell", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--generated-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or args.warmup < 0 or args.generated_tokens < 1:
        parser.error("Use a positive even pair count, nonnegative warmup, and positive generation length")

    import torch
    from accelerate import Accelerator
    from datasets import load_from_disk
    from peft import PeftConfig, get_peft_model
    from peft.utils.save_and_load import load_peft_weights
    from transformers import AutoModelForCausalLM, set_seed
    from vllm import SamplingParams

    import trl.generation.vllm_generation as backend

    from .run import command, package_versions

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "config": {key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()},
        "commit": command("git", "rev-parse", "HEAD"),
        "packages": package_versions(),
        "gpu": torch.cuda.get_device_name(0),
    }
    manifest_path = args.output / "manifest.json"
    write_json(manifest_path, manifest)
    try:
        set_seed(0)
        adapter_config = PeftConfig.from_pretrained(args.adapter)
        if adapter_config.base_model_name_or_path != args.model:
            raise ValueError("The adapter must have been trained with the specified base model")
        data = load_from_disk(str(args.cell))
        meta = json.loads((args.cell / "meta.json").read_text())
        sample_count = args.warmup + args.pairs
        lengths = Lengths(args.model, [ChainArithmeticEnv.get_op], revision=args.revision)
        prefixes = [make_trace(lengths, data[index])[0] for index in range(sample_count)]
        manifest["input_sha256"] = hashlib.sha256(json.dumps(prefixes).encode()).hexdigest()
        manifest["dataset_sha256"] = meta["sha256"]
        manifest["adapter_sha256"] = hashlib.sha256(
            (args.adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
        model_length = meta["grpo_config"]["vllm_max_model_length"]
        if max(len(prefixes_in_sample[-1]) for prefixes_in_sample in prefixes) + args.generated_tokens > model_length:
            raise ValueError("The fixed completion length exceeds the replay context budget")

        accelerator = Accelerator()
        base = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16)
        model = get_peft_model(base, adapter_config).to(accelerator.device).eval()
        llm_factory = partial(
            backend.LLM, enable_prefix_caching=True, revision=args.revision, tokenizer_revision=args.revision
        )
        with patch.object(backend, "LLM", llm_factory):
            generation = backend.VLLMGeneration(
                model,
                accelerator,
                lengths.tokenizer,
                max_model_length=model_length,
                max_num_seqs=4,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enable_sleep_mode=True,
                temperature=0,
                max_completion_length=1,
            )
        # The first TRL generation loads the initial adapter and wakes the whole engine.
        generation.generate([prefixes[0][0]], images=None, num_generations=1)
        engine = generation.llm
        sampling = SamplingParams(
            temperature=0,
            max_tokens=args.generated_tokens,
            min_tokens=args.generated_tokens,
            ignore_eos=True,
            logprobs=0,
        )

        def generate(prefix):
            torch.cuda.synchronize()
            started = time.perf_counter()
            (out,) = engine.generate([{"prompt_token_ids": prefix}], sampling_params=sampling, use_tqdm=False)
            torch.cuda.synchronize()
            milliseconds = (time.perf_counter() - started) * 1000
            if out.prompt_token_ids != prefix or len(out.outputs[0].token_ids) != args.generated_tokens:
                raise RuntimeError("The engine did not execute the fixed generation workload")
            return out, milliseconds

        weights = load_peft_weights(args.adapter, device="cpu")
        freshness = verify_update(generation, model, weights, prefixes[0][-1], generate)
        write_json(args.output / "weight-freshness.json", freshness)
        if not freshness["passed"]:
            raise RuntimeError("Cache freshness guard failed; inspect weight-freshness.json")
        rows, pairs, timings = time_replays(engine, generate, prefixes, args.warmup)
        write_table(args.output / "turns.csv", rows)
        write_table(args.output / "pairs.csv", pairs)
        write_json(args.output / "timings.json", timings)
        generation.sleep()
        manifest["status"] = "complete"
        print(json.dumps(timings, indent=2))
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
