# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from trl import GRPOConfig, GRPOTrainer


def _make_tiny_model_and_tokenizer():
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "hello": 3, "world": 4, "a": 5, "b": 6, "c": 7}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    config = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = Qwen2ForCausalLM(config)
    model.name_or_path = "tiny-qwen2-local"
    return model, tokenizer


def _varied_reward(completions, **kwargs):
    return [float(i) for i in range(len(completions))]


def _make_multiturn_rollout(turn_prompts):
    def rollout_func(prompts, trainer):
        for prompt_ids in turn_prompts:
            trainer.vllm_generation.generate(prompt_ids, images=None, num_generations=1)
        batch_size = len(prompts)
        return {
            "prompt_ids": [[3, 4]] * batch_size,
            "completion_ids": [[5 + i, 1] for i in range(batch_size)],
            "logprobs": [[-0.1, -0.1]] * batch_size,
        }

    return rollout_func


@patch.dict(os.environ, {"TRL_EXPERIMENTAL_SILENCE": "1"})
class TestVLLMPrefixCaching(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _make_trainer(self, llm_class, rollout_func=None, max_steps=1, **config_kwargs):
        model, tokenizer = _make_tiny_model_and_tokenizer()
        dataset = Dataset.from_dict({"prompt": ["hello world", "hello a", "hello b", "hello c"]})
        cfg = dict(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            use_vllm=True,
            vllm_mode="colocate",
            vllm_enable_sleep_mode=True,
            per_device_train_batch_size=2,
            num_generations=2,
            max_steps=max_steps,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            use_cpu=True,
        )
        cfg.update(config_kwargs)
        with (
            patch("trl.generation.vllm_generation.is_vllm_available", return_value=True),
            patch("trl.generation.vllm_generation.LLM", llm_class, create=True),
            patch("trl.generation.vllm_generation.SamplingParams", MagicMock(), create=True),
        ):
            trainer = GRPOTrainer(
                model=model,
                processing_class=tokenizer,
                reward_funcs=_varied_reward,
                args=GRPOConfig(**cfg),
                train_dataset=dataset,
                rollout_func=rollout_func,
            )
        return trainer

    def test_default_omits_enable_prefix_caching_kwarg(self):
        llm_class = MagicMock()
        self._make_trainer(llm_class)

        llm_class.assert_called_once()
        self.assertNotIn("enable_prefix_caching", llm_class.call_args.kwargs)

    def test_explicit_prefix_caching_flags_are_forwarded(self):
        for flag in (True, False):
            with self.subTest(vllm_enable_prefix_caching=flag):
                llm_class = MagicMock()
                self._make_trainer(llm_class, vllm_enable_prefix_caching=flag)

                llm_class.assert_called_once()
                self.assertIs(llm_class.call_args.kwargs["enable_prefix_caching"], flag)

    def test_multiturn_prefix_cache_metrics_and_weight_sync_reset(self):
        llm_class = MagicMock()
        llm = llm_class.return_value
        calls = []

        # Turn 0 has 0 cached tokens over 4 prompt tokens; turn 1 reuses 6 of 8 prompt tokens.
        turn_cached = [0, 6]
        turn_index = {"value": 0}

        def fake_generate(prompts, sampling_params, use_tqdm):
            calls.append("generate")
            cached_per_req = turn_cached[turn_index["value"] % len(turn_cached)]
            turn_index["value"] += 1
            return [
                SimpleNamespace(
                    prompt_token_ids=prompt["prompt_token_ids"],
                    num_cached_tokens=cached_per_req,
                    outputs=[SimpleNamespace(token_ids=[5, 1], logprobs=None)],
                )
                for prompt in prompts
            ]

        llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights.side_effect = (
            lambda named_params: calls.append("load_weights") if (not calls or calls[-1] != "load_weights") else None
        )
        llm.reset_prefix_cache.side_effect = lambda: calls.append("reset_prefix_cache")
        llm.generate.side_effect = fake_generate
        llm.sleep.side_effect = lambda level: calls.append(f"sleep:{level}")
        llm.wake_up.side_effect = lambda tags: calls.append(f"wake_up:{tags[0]}")
        llm.llm_engine.model_config.max_model_len = 128

        rollout_func = _make_multiturn_rollout(
            turn_prompts=[
                [[3, 4, 5, 6]],  # turn 0: 4 prompt tokens, 0 cached
                [[3, 4, 5, 6, 7, 3, 4, 5]],  # turn 1: 8 prompt tokens, 6 cached
            ]
        )
        trainer = self._make_trainer(
            llm_class, rollout_func=rollout_func, vllm_enable_prefix_caching=True, max_steps=2
        )
        calls.clear()

        with patch("trl.generation.vllm_generation.SamplingParams", MagicMock(), create=True):
            trainer.train()

        # Each step syncs weights, resets prefix cache, generates 2 turns while awake, then sleeps before training.
        one_step = [
            "wake_up:weights",
            "load_weights",
            "reset_prefix_cache",
            "wake_up:kv_cache",
            "generate",
            "generate",
            "sleep:2",
        ]
        self.assertEqual(calls, one_step * 2)

        # Stats are accumulated per rollout and reset at the start of the next rollout.
        stats = trainer.vllm_generation.get_prefix_cache_stats()
        self.assertEqual(stats["turns"], 2)
        self.assertEqual(stats["prompt_tokens"], 12)
        self.assertEqual(stats["cached_tokens"], 6)
        self.assertAlmostEqual(stats["hit_rate"], 0.5)
        self.assertEqual(stats["followup_prompt_tokens"], 8)
        self.assertEqual(stats["followup_cached_tokens"], 6)
        self.assertAlmostEqual(stats["followup_hit_rate"], 0.75)

        step_logs = [entry for entry in trainer.state.log_history if "vllm/prefix_cache_hit_rate" in entry]
        self.assertEqual(len(step_logs), 2)
        for entry in step_logs:
            self.assertAlmostEqual(entry["vllm/prefix_cache_hit_rate"], 0.5)
            self.assertAlmostEqual(entry["vllm/prefix_cache_cached_tokens"], 6.0)
            self.assertAlmostEqual(entry["vllm/prefix_cache_followup_hit_rate"], 0.75)

    def test_missing_cached_tokens_is_ignored_safely(self):
        llm_class = MagicMock()
        llm = llm_class.return_value
        llm.generate.side_effect = lambda prompts, sampling_params, use_tqdm: [
            MagicMock(
                prompt_token_ids=prompt["prompt_token_ids"],
                outputs=[MagicMock(token_ids=[5, 1], logprobs=None)],
            )
            for prompt in prompts
        ]

        rollout_func = _make_multiturn_rollout(turn_prompts=[[[3, 4]]])
        trainer = self._make_trainer(llm_class, rollout_func=rollout_func, vllm_enable_prefix_caching=False)

        with patch("trl.generation.vllm_generation.SamplingParams", MagicMock(), create=True):
            trainer.train()

        stats = trainer.vllm_generation.get_prefix_cache_stats()
        self.assertEqual(stats["prompt_tokens"], 0)
        self.assertEqual(stats["cached_tokens"], 0)
        self.assertIsNone(stats["hit_rate"])
        self.assertIsNone(stats["followup_hit_rate"])
        self.assertNotIn("vllm/prefix_cache_hit_rate", trainer._metrics["train"])

    def test_rollout_micro_batch_config_validation(self):
        for bad_value in ("invalid", 0, -2, True):
            with self.subTest(bad_value=bad_value), self.assertRaises(ValueError):
                GRPOConfig(output_dir=self.tmp_dir, vllm_rollout_micro_batch_size=bad_value)
        for bad_util in (0.0, -0.1, 1.5):
            with self.subTest(bad_util=bad_util), self.assertRaises(ValueError):
                GRPOConfig(output_dir=self.tmp_dir, vllm_rollout_kv_budget_utilization=bad_util)
        with self.assertRaises(ValueError):
            GRPOConfig(output_dir=self.tmp_dir, vllm_rollout_eviction_threshold=-0.1)

    def test_vllm_kv_pressure_telemetry_and_adaptive_controller(self):
        class FakeBlockPool:
            def _maybe_evict_cached_block(self, should_evict=True):
                return bool(should_evict)

        class FakeScheduler:
            def __init__(self):
                self.kv_cache_manager = SimpleNamespace(block_pool=FakeBlockPool())

            def _preempt_request(self, req_id):
                return req_id

        fake_scheduler = FakeScheduler()
        llm_class = MagicMock()
        llm = llm_class.return_value
        llm.llm_engine.engine_core.engine_core.scheduler = fake_scheduler
        llm.llm_engine.vllm_config.cache_config = SimpleNamespace(num_gpu_blocks=1000, block_size=16)

        trainer = self._make_trainer(
            llm_class,
            vllm_rollout_micro_batch_size="adaptive",
            vllm_rollout_eviction_threshold=0.25,
        )
        trainer.tools = [lambda x: x]

        # 1) Telemetry hooks count evictions and preemptions cleanly per rollout.
        self.assertTrue(trainer.vllm_generation._kv_pressure_hooks_attached)
        trainer.vllm_generation.reset_prefix_cache_stats()
        fake_scheduler.kv_cache_manager.block_pool._maybe_evict_cached_block(True)
        fake_scheduler.kv_cache_manager.block_pool._maybe_evict_cached_block(False)
        fake_scheduler.kv_cache_manager.block_pool._maybe_evict_cached_block(True)
        fake_scheduler._preempt_request("req-1")
        stats = trainer.vllm_generation.get_prefix_cache_stats()
        self.assertEqual(stats["evictions"], 2)
        self.assertEqual(stats["preemptions"], 1)

        trainer.vllm_generation.reset_prefix_cache_stats()
        stats_after_reset = trainer.vllm_generation.get_prefix_cache_stats()
        self.assertEqual(stats_after_reset["evictions"], 0)
        self.assertEqual(stats_after_reset["preemptions"], 0)

        # 2) Uncongested regime (high sharing): starts at full batch 16 and stays at 16 (zero slowdown).
        prompts_16 = [[3] * 10 for _ in range(16)]
        m0 = trainer._resolve_rollout_micro_batch_size(prompts_16, num_generations=8)
        self.assertEqual(m0, 16)
        m1 = trainer._update_adaptive_rollout_micro_batch_size(m0, num_generations=8, evictions=0, preemptions=0)
        self.assertEqual(m1, 16)

        # 3) Overflow regime (B=16, G=2): preemption drops 16 -> 8, heavy eviction drops 8 -> 4, then holds at 4.
        trainer._adaptive_rollout_micro_batch_size = None
        m = trainer._resolve_rollout_micro_batch_size(prompts_16, num_generations=2)
        self.assertEqual(m, 16)
        m = trainer._update_adaptive_rollout_micro_batch_size(m, num_generations=2, evictions=100, preemptions=3)
        self.assertEqual(m, 8)
        m = trainer._update_adaptive_rollout_micro_batch_size(m, num_generations=2, evictions=400, preemptions=0)
        self.assertEqual(m, 4)
        m = trainer._update_adaptive_rollout_micro_batch_size(m, num_generations=2, evictions=50, preemptions=0)
        self.assertEqual(m, 4)
        self.assertEqual(trainer._resolve_rollout_micro_batch_size(prompts_16, num_generations=2), 4)

    def test_auto_rollout_micro_batch_sizing(self):
        llm_class = MagicMock()
        llm = llm_class.return_value
        llm.llm_engine.model_config.max_model_len = 8192
        trainer = self._make_trainer(
            llm_class,
            vllm_rollout_micro_batch_size="auto",
            vllm_rollout_kv_budget_utilization=0.85,
            max_completion_length=4000,
        )
        trainer.tools = [lambda x: x]
        prompts_16 = [[3] * 600 for _ in range(16)]  # est_seq_len = 4600

        # Large KV pool (96,000 slots -> 81,600 budget -> 17 concurrent >= 16): full batch, zero splitting.
        llm.llm_engine.vllm_config.cache_config = SimpleNamespace(num_gpu_blocks=6000, block_size=16)
        self.assertEqual(trainer._resolve_rollout_micro_batch_size(prompts_16, num_generations=8), 16)

        # Tight KV pool (24,000 slots -> 20,400 budget -> 4 concurrent, divisor of 8 -> 4).
        llm.llm_engine.vllm_config.cache_config = SimpleNamespace(num_gpu_blocks=1500, block_size=16)
        self.assertEqual(trainer._resolve_rollout_micro_batch_size(prompts_16, num_generations=8), 4)

        # Tighter KV pool (20,000 slots -> 17,000 budget -> 3 concurrent, largest divisor of 8 <= 3 -> 2).
        llm.llm_engine.vllm_config.cache_config = SimpleNamespace(num_gpu_blocks=1250, block_size=16)
        self.assertEqual(trainer._resolve_rollout_micro_batch_size(prompts_16, num_generations=8), 2)

        # Medium pool where max_concurrent >= num_generations (48,000 slots -> 40,800 budget -> 8 concurrent).
        llm.llm_engine.vllm_config.cache_config = SimpleNamespace(num_gpu_blocks=3000, block_size=16)
        self.assertEqual(trainer._resolve_rollout_micro_batch_size(prompts_16, num_generations=8), 8)

    def test_depth_first_rollout_micro_batching_with_stateful_envs(self):
        llm_class = MagicMock()
        llm = llm_class.return_value
        calls = []
        gen_batch_sizes = []
        env_calls = []

        def make_env_tool(env_id):
            def ping(value: str = "ok") -> str:
                env_calls.append(env_id)
                return f"pong:{env_id}:{value}"

            return ping

        def fake_generate(prompts, sampling_params, use_tqdm):
            calls.append(f"generate:{len(prompts)}")
            gen_batch_sizes.append(len(prompts))
            return [
                SimpleNamespace(
                    prompt_token_ids=prompt["prompt_token_ids"],
                    num_cached_tokens=2 if len(prompt["prompt_token_ids"]) > 2 else 0,
                    outputs=[
                        SimpleNamespace(
                            token_ids=[5, 1],
                            logprobs=[
                                {5: SimpleNamespace(logprob=-0.1, rank=1)},
                                {1: SimpleNamespace(logprob=-0.1, rank=1)},
                            ],
                        )
                    ],
                )
                for prompt in prompts
            ]

        llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights.side_effect = (
            lambda named_params: calls.append("load_weights") if (not calls or calls[-1] != "load_weights") else None
        )
        llm.reset_prefix_cache.side_effect = lambda: calls.append("reset_prefix_cache")
        llm.generate.side_effect = fake_generate
        llm.sleep.side_effect = lambda level: calls.append(f"sleep:{level}")
        llm.wake_up.side_effect = lambda tags: calls.append(f"wake_up:{tags[0]}")
        llm.llm_engine.model_config.max_model_len = 128

        trainer = self._make_trainer(
            llm_class,
            vllm_enable_prefix_caching=True,
            vllm_rollout_micro_batch_size=2,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            steps_per_generation=2,
            num_generations=2,
            max_steps=1,
        )
        # Simulate 4 conversational trajectories with independent per-trajectory stateful tool bindings.
        trainer.tools = [make_env_tool(-1)]
        trainer._sync_tool_dicts = [{"ping": make_env_tool(i)} for i in range(4)]
        trainer._async_tool_dicts = [{} for _ in range(4)]
        trainer._tokenize_prompts = lambda prompts: ([[3, 4] for _ in prompts], None, {})
        trainer._get_tool_suffix_ids = lambda tool_msgs: [6]

        # Turn 0 of each micro-batch emits a tool call; turn 1 returns final text.
        decode_turn = {"calls": 0}

        def fake_decode(prompts_slice, prompt_ids_slice, completion_ids_slice):
            decode_turn["calls"] += 1
            return [
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"type": "function", "function": {"name": "ping", "arguments": {}}}],
                    }
                ]
                for _ in completion_ids_slice
            ]

        trainer._decode_completions = fake_decode
        calls.clear()

        prompts = [[{"role": "user", "content": f"q{i}"}] for i in range(4)]
        with (
            patch("trl.generation.vllm_generation.SamplingParams", MagicMock(), create=True),
            patch(
                "trl.trainer.grpo_trainer.parse_response",
                side_effect=lambda *args, **kwargs: {"role": "assistant", "content": "done"},
            ),
        ):
            prompt_ids, completion_ids, tool_mask, completions, logprobs, _, _, _ = trainer._generate(prompts)
            trainer.vllm_generation.sleep()

        # Sync once, run micro-batch 0 (2 turns) then micro-batch 1 (2 turns), sleep once.
        self.assertEqual(
            calls,
            [
                "wake_up:weights",
                "load_weights",
                "reset_prefix_cache",
                "wake_up:kv_cache",
                "generate:2",
                "generate:2",
                "generate:2",
                "generate:2",
                "sleep:2",
            ],
        )
        self.assertEqual(max(gen_batch_sizes), 2)
        # Stateful tool environments stay aligned with trajectory indices 0, 1 (MB0) then 2, 3 (MB1).
        self.assertEqual(env_calls, [0, 1, 2, 3])
        self.assertEqual(len(prompt_ids), 4)
        self.assertEqual(len(completion_ids), 4)
        self.assertEqual(len(tool_mask), 4)
        self.assertEqual(len(logprobs), 4)
        self.assertEqual(len(trainer._sync_tool_dicts), 4)
        self.assertEqual(trainer._metrics["train"]["vllm/rollout_micro_batch_size"], [2.0])


if __name__ == "__main__":
    unittest.main()
