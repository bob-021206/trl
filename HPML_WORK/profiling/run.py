"""Profile and evaluate Yidan's real W1/W2/W3 workloads with the existing GRPO tool loop."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from .capture import make_ranges, measurement_callback, memory_history, profiler_context
from .instrumentation import count_cache_pressure, instrument, validate_lifecycle
from .memory import MemorySampler, write_csv
from .recorder import Recorder, write_json
from .workloads import load_workload


ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {"baseline": False, "baseline_cache": True, "awake": False, "awake_cache": True}
DEFAULTS = dict(
    mode="benchmark",
    timing_mode="throughput",
    eval_samples=16,
    eval_batch_size=2,
    split_seed=1729,
    train_samples=0,
    demo_samples=2,
    profile_wait=1,
    profile_warmup=1,
    profile_active=2,
    with_stack=False,
    memory_snapshot=False,
    cuda_events=False,
    memory_sampling_ms=100,
    nvml_uuid=None,
    followed_weight=0.0,
    temperature=1.0,
    save_adapter=False,
    initial_adapter=None,
    replay_generated_tokens=0,
    vllm_kv_cache_blocks=None,
    vllm_rollout_micro_batch_size=None,
    vllm_rollout_kv_budget_utilization=0.85,
    vllm_rollout_eviction_threshold=0.25,
    count_cache_pressure=False,
)


def command(*args):
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def package_versions():
    names = (
        "torch",
        "vllm",
        "transformers",
        "trl",
        "peft",
        "accelerate",
        "datasets",
        "tokenizers",
        "numpy",
        "bm25s",
        "nvidia-ml-py",
        "matplotlib",
    )
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def validate_config(config):
    for key, value in DEFAULTS.items():
        config.setdefault(key, value)
    if config["variant"] not in VARIANTS or config["mode"] not in ("benchmark", "profile", "nsight"):
        raise ValueError("Unknown variant or capture mode")
    if config["timing_mode"] not in ("throughput", "diagnostic"):
        raise ValueError("timing_mode must be throughput or diagnostic")
    if not 0 <= config["warmup_steps"] < config["max_steps"]:
        raise ValueError("Require 0 <= warmup_steps < max_steps")
    for key in (
        "max_steps",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "eval_batch_size",
        "profile_warmup",
        "profile_active",
    ):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in (
        "warmup_steps",
        "lora_r",
        "eval_samples",
        "train_samples",
        "demo_samples",
        "profile_wait",
        "memory_sampling_ms",
        "replay_generated_tokens",
    ):
        if not isinstance(config[key], int) or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    generations = config["num_generations"]
    batch = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    if not isinstance(generations, int) or generations < 2 or batch % generations:
        raise ValueError("Generation batch must be divisible by num_generations >= 2")
    if not config.get("revision"):
        raise ValueError("Pin the model revision, including for a local snapshot")
    if not 0 < config["vllm_gpu_memory_utilization"] < 1:
        raise ValueError("Invalid vLLM memory fraction")
    blocks = config["vllm_kv_cache_blocks"]
    if blocks is not None and (type(blocks) is not int or blocks < 1):
        raise ValueError("The vLLM KV cache block override must be a positive integer")
    mb = config["vllm_rollout_micro_batch_size"]
    if mb is not None and mb not in ("auto", "adaptive") and (type(mb) is not int or mb < 1):
        raise ValueError("vllm_rollout_micro_batch_size must be None, 'auto', 'adaptive', or a positive integer")
    if not (0 < config["vllm_rollout_kv_budget_utilization"] <= 1):
        raise ValueError("vllm_rollout_kv_budget_utilization must be in (0, 1]")
    if config["vllm_rollout_eviction_threshold"] < 0:
        raise ValueError("vllm_rollout_eviction_threshold must be nonnegative")
    if config["temperature"] <= 0:
        raise ValueError("Training temperature must be positive")
    if Path(config["cell"]).parent.name not in ("w1", "w2", "w3"):
        raise ValueError("Expected a generated W1/W2/W3 cell directory")
    if config["replay_generated_tokens"] and (Path(config["cell"]).parent.name != "w1" or config["eval_samples"]):
        raise ValueError("Fixed replay takes a W1 cell and requires --eval-samples 0")
    if config["initial_adapter"] and not config["lora_r"]:
        raise ValueError("Loading an initial adapter requires a positive LoRA rank")
    if config["mode"] == "profile":
        required = sum(config[k] for k in ("warmup_steps", "profile_wait", "profile_warmup", "profile_active"))
        if config["max_steps"] < required:
            raise ValueError(f"Profiler schedule needs at least {required} optimizer steps")
    if config["memory_snapshot"] and config["mode"] == "benchmark":
        raise ValueError("Memory history adds overhead; use --mode profile or nsight for snapshots")


def _parse_micro_batch_size(value):
    if value in ("auto", "adaptive"):
        return value
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("vllm-rollout-micro-batch-size must be 'auto', 'adaptive', or a positive int")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "HPML_WORK/profiling/configs/smoke.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Validate config without importing GPU dependencies")
    parser.add_argument("--plots", action="store_true", help="Generate per-run figures and HTML demo report")
    for name in ("cell", "model", "revision", "nvml-uuid", "initial-adapter"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--mode", choices=("benchmark", "profile", "nsight"))
    parser.add_argument("--timing-mode", choices=("throughput", "diagnostic"))
    for name in (
        "seed",
        "max-steps",
        "warmup-steps",
        "eval-samples",
        "eval-batch-size",
        "split-seed",
        "train-samples",
        "demo-samples",
        "profile-wait",
        "profile-warmup",
        "profile-active",
        "memory-sampling-ms",
        "lora-r",
        "num-generations",
        "per-device-train-batch-size",
        "gradient-accumulation-steps",
        "replay-generated-tokens",
        "vllm-kv-cache-blocks",
    ):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--vllm-rollout-micro-batch-size", type=_parse_micro_batch_size)
    for name in (
        "learning-rate",
        "vllm-gpu-memory-utilization",
        "vllm-rollout-kv-budget-utilization",
        "vllm-rollout-eviction-threshold",
        "followed-weight",
        "temperature",
    ):
        parser.add_argument(f"--{name}", type=float)
    for name in ("with-stack", "memory-snapshot", "cuda-events", "save-adapter", "count-cache-pressure"):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    for key, value in vars(args).items():
        if key not in ("config", "output", "dry_run", "plots") and value is not None:
            config[key] = value
    validate_config(config)
    return args, config


def run_experiment(config, output):
    if platform.system() != "Linux":
        raise RuntimeError("Real runs require Linux and a CUDA GPU; use --dry-run or the CPU tests on this machine")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This harness currently supports one GPU and one training process")
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        schema_version=2,
        kind="gpu_replay" if config["replay_generated_tokens"] else "gpu_training",
        status="running",
        config=config,
        started_unix_ns=time.time_ns(),
        platform=platform.platform(),
        python=sys.version,
        torch_profile=config["mode"] == "profile",
        nvtx=config["mode"] == "nsight",
        cache_metrics={
            "source": "vLLM RequestOutput.num_cached_tokens",
            "prefill_tokens": None,
            "hit_tokens": None,
            "query_tokens": None,
            "evictions": None,
            "preemptions": None,
        },
    )
    recorder, sampler = None, None
    allocator_samples, demos = [], []
    write_json(output / "manifest.json", manifest)
    try:
        import torch
        from peft import LoraConfig
        from transformers import TrainerCallback, set_seed

        import trl.generation.vllm_generation as backend
        from trl import GRPOConfig, GRPOTrainer

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one allocated CUDA GPU with CUDA_VISIBLE_DEVICES")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("These configs use BF16; select a BF16-capable GPU")
        if ROOT not in Path(backend.__file__).resolve().parents:
            raise RuntimeError("Imported TRL is not this checkout; run pip install -e . --no-deps")
        validate_lifecycle(backend.VLLMGeneration, config["variant"])
        recorder = Recorder(
            output / "events.jsonl",
            ranges=make_ranges(torch, config["mode"]),
            synchronize=torch.cuda.synchronize if config["timing_mode"] == "diagnostic" else None,
        )
        recorder.phase = "setup"
        manifest.update(
            git_commit=command("git", "rev-parse", "HEAD"),
            git_status=command("git", "status", "--porcelain"),
            packages=package_versions(),
            gpu=torch.cuda.get_device_name(0),
            cuda_runtime=torch.version.cuda,
            gpu_inventory=command("nvidia-smi", "--query-gpu=uuid,name,memory.total,driver_version", "--format=csv"),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            clock_origin_unix_ns=recorder.origin_unix_ns,
        )
        source = output / "harness-source"
        source.mkdir()
        manifest["harness_hashes"] = {}
        for path in sorted(Path(__file__).parent.glob("*.py")):
            shutil.copyfile(path, source / path.name)
            manifest["harness_hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (output / "source.patch").write_text(command("git", "diff", "HEAD", "--", "trl", "HPML_WORK/data_prepare"))
        (output / "pip-freeze.txt").write_text(command(sys.executable, "-m", "pip", "freeze") + "\n")

        cell = (ROOT / config["cell"]).resolve()
        train, evaluation, factory, rewards, meta, split, demos = load_workload(cell, config, recorder)
        rollout = None
        reward_weights = [1.0, config["followed_weight"]]
        replay_tokens = config["replay_generated_tokens"]
        if replay_tokens:
            from .prefix_replay import fixed_w1_rollout, replay_reward

            rollout = fixed_w1_rollout(
                train, config["model"], config["revision"], replay_tokens, meta["grpo_config"]["vllm_max_model_length"]
            )
            factory = None
            rewards = [replay_reward]
            reward_weights = [1.0]
        manifest.update(
            data_meta=meta, split_sha256=hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
        )
        write_json(output / "split.json", split)
        set_seed(config["seed"])
        adapter_weights = None
        if config["initial_adapter"]:
            from peft import PeftConfig
            from peft.utils.save_and_load import load_peft_weights

            adapter = ROOT / config["initial_adapter"]
            adapter_config = PeftConfig.from_pretrained(adapter)
            expected = (config["model"], config["lora_r"], 2 * config["lora_r"])
            if (adapter_config.base_model_name_or_path, adapter_config.r, adapter_config.lora_alpha) != expected:
                raise ValueError("The initial adapter must match the model, LoRA rank and LoRA alpha")
            manifest["initial_adapter_sha256"] = hashlib.sha256(
                (adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            adapter_weights = load_peft_weights(adapter, device="cpu")
        profiler_ref = [None]
        blocks = config["vllm_kv_cache_blocks"]
        track_cache_pressure = blocks is not None or bool(config["count_cache_pressure"])

        def cache_snapshot():
            return pressure_counts.copy()

        callback = measurement_callback(
            torch,
            TrainerCallback,
            recorder,
            config,
            profiler_ref,
            allocator_samples,
            cache_snapshot=cache_snapshot if track_cache_pressure else None,
        )
        original_llm = backend.LLM
        grpo_fields = getattr(GRPOConfig, "__dataclass_fields__", {})
        supports_prefix_caching_arg = "vllm_enable_prefix_caching" in grpo_fields
        supports_micro_batch_arg = "vllm_rollout_micro_batch_size" in grpo_fields

        def configured_llm(*llm_args, **llm_kwargs):
            # Experimental controls only; the checked-out TRL source owns the sleep lifecycle
            # and (when supported) the prefix caching config.
            llm_kwargs.update(
                seed=config["seed"],
                revision=config["revision"],
                tokenizer_revision=config["revision"],
            )
            if not supports_prefix_caching_arg:
                llm_kwargs["enable_prefix_caching"] = VARIANTS[config["variant"]]
            if blocks is not None:
                llm_kwargs["num_gpu_blocks_override"] = blocks
            return original_llm(*llm_args, **llm_kwargs)

        grpo_prefix_caching_kwargs = (
            {"vllm_enable_prefix_caching": VARIANTS[config["variant"]]} if supports_prefix_caching_arg else {}
        )
        if config["vllm_rollout_micro_batch_size"] is not None:
            if not supports_micro_batch_arg:
                raise RuntimeError("This TRL checkout does not support vllm_rollout_micro_batch_size")
            grpo_prefix_caching_kwargs["vllm_rollout_micro_batch_size"] = config["vllm_rollout_micro_batch_size"]
            grpo_prefix_caching_kwargs["vllm_rollout_kv_budget_utilization"] = config[
                "vllm_rollout_kv_budget_utilization"
            ]
            if "vllm_rollout_eviction_threshold" in grpo_fields:
                grpo_prefix_caching_kwargs["vllm_rollout_eviction_threshold"] = config[
                    "vllm_rollout_eviction_threshold"
                ]

        with patch.object(backend, "LLM", configured_llm):
            trainer = GRPOTrainer(
                model=config["model"],
                train_dataset=train,
                eval_dataset=evaluation if len(evaluation) else None,
                environment_factory=factory,
                reward_funcs=rewards,
                rollout_func=rollout,
                peft_config=LoraConfig(
                    r=config["lora_r"],
                    lora_alpha=2 * config["lora_r"],
                    target_modules="all-linear",
                    task_type="CAUSAL_LM",
                )
                if config["lora_r"]
                else None,
                args=GRPOConfig(
                    output_dir=str(output / "trainer"),
                    max_steps=config["max_steps"],
                    per_device_train_batch_size=config["per_device_train_batch_size"],
                    gradient_accumulation_steps=config["gradient_accumulation_steps"],
                    steps_per_generation=config["gradient_accumulation_steps"],
                    num_iterations=1,
                    num_generations=config["num_generations"],
                    num_generations_eval=1,
                    per_device_eval_batch_size=config["eval_batch_size"],
                    learning_rate=config["learning_rate"],
                    seed=config["seed"],
                    data_seed=config["seed"],
                    temperature=config["temperature"],
                    bf16=True,
                    gradient_checkpointing=True,
                    reward_weights=reward_weights,
                    model_init_kwargs={"revision": config["revision"], "dtype": torch.bfloat16},
                    use_vllm=True,
                    vllm_importance_sampling_correction=rollout is None,
                    vllm_mode="colocate",
                    vllm_enable_sleep_mode=True,
                    vllm_gpu_memory_utilization=config["vllm_gpu_memory_utilization"],
                    **grpo_prefix_caching_kwargs,
                    generation_kwargs=(
                        {
                            "temperature": 0,
                            "min_tokens": replay_tokens,
                            "max_tokens": replay_tokens,
                            "ignore_eos": True,
                        }
                        if replay_tokens
                        else None
                    ),
                    chat_template_kwargs={"enable_thinking": False},
                    remove_unused_columns=False,
                    logging_steps=1,
                    save_strategy="no",
                    report_to="none",
                    **meta["grpo_config"],
                ),
                callbacks=[callback],
            )
        if adapter_weights is not None:
            from peft import set_peft_model_state_dict

            loaded = set_peft_model_state_dict(trainer.model, adapter_weights)
            if loaded.unexpected_keys or any(".lora_" in key for key in loaded.missing_keys):
                raise RuntimeError(f"The initial LoRA adapter did not load cleanly: {loaded}")
            del adapter_weights
        cache_config = trainer.vllm_generation.llm.llm_engine.vllm_config.cache_config
        actual_cache = cache_config.enable_prefix_caching
        if actual_cache != VARIANTS[config["variant"]]:
            raise RuntimeError("Resolved prefix cache setting differs from the requested variant")
        if blocks is not None and cache_config.num_gpu_blocks != blocks:
            raise RuntimeError("Resolved KV capacity differs from the requested block override")
        manifest.update(
            resolved_prefix_caching=actual_cache,
            resolved_kv_cache={
                "gpu_blocks": cache_config.num_gpu_blocks,
                "block_size_tokens": cache_config.block_size,
            },
            resolved_grpo_config=json.loads(json.dumps(trainer.args.to_dict(), default=str)),
            tokenizer={
                "name_or_path": trainer._tokenizer.name_or_path,
                "commit": trainer._tokenizer.init_kwargs.get("_commit_hash"),
                "chat_template_sha256": hashlib.sha256(str(trainer._tokenizer.chat_template).encode()).hexdigest(),
            },
        )
        write_json(output / "manifest.json", manifest)
        sampler = MemorySampler(torch, recorder, config["memory_sampling_ms"], config["nvml_uuid"])
        recorder.phase = "train"
        sampler.start()
        pressure_context = (
            count_cache_pressure(trainer.vllm_generation.llm) if track_cache_pressure else nullcontext()
        )
        with pressure_context as pressure_counts, instrument(trainer, recorder):
            with memory_history(torch, config, output), profiler_context(torch, config, output) as prof:
                profiler_ref[0] = prof
                with recorder.span("train_loop"):
                    trainer.train()
                    torch.cuda.synchronize()
            profiler_ref[0] = None
            if track_cache_pressure:
                before, after = callback.cache_stats_before, cache_snapshot()
                counts = {key: after[key] - before[key] for key in after}
                manifest["cache_metrics"].update(counts)
                manifest["cache_metrics"]["pressure_source"] = (
                    "vLLM V1 block pool and scheduler; excludes cache resets"
                )
                write_json(output / "vllm-cache-stats.json", {"before": before, "after": after, "measured": counts})
            if len(evaluation):
                recorder.phase = "eval"
                recorder.step = None
                torch.cuda.synchronize()
                with recorder.span("evaluation"):
                    metrics = trainer.evaluate()
                    torch.cuda.synchronize()
                write_json(output / "eval-trainer-metrics.json", metrics)
            recorder.phase = "save"
            if config["save_adapter"]:
                trainer.save_model(str(output / "final_model"))
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        if recorder:
            recorder.close_open(exc)
        raise
    finally:
        if sampler:
            sampler.stop()
            manifest["nvml"] = sampler.status
            write_csv(output / "memory.csv", sampler.rows)
        write_csv(output / "allocator_memory.csv", allocator_samples)
        write_json(output / "demo-trajectories.json", demos)
        if recorder:
            recorder.flush()
        manifest["finished_unix_ns"] = time.time_ns()
        write_json(output / "manifest.json", manifest)
        print(f"Artifacts ({manifest['status']}): {output}")
    from .summarize import summarize_run

    summary = summarize_run(output)
    print(json.dumps(summary, indent=2))
    return output


def main():
    args, config = parse_args()
    if args.dry_run:
        print(json.dumps({"config": config, "prefix_caching": VARIANTS[config["variant"]]}, indent=2))
        return
    output = (args.output or ROOT / "HPML_WORK/profiling/runs" / f"{config['variant']}-{time.time_ns()}").resolve()
    run_experiment(config, output)
    if args.plots:
        from .plot import plot_run

        plot_run(output)


if __name__ == "__main__":
    main()
