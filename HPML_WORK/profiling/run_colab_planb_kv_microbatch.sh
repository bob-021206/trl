#!/usr/bin/env bash
set -euo pipefail

# Plan B (Option B / Tech 2b) benchmark on Colab L4 (24 GB) with Qwen3-1.7B.
# Triggers real KV cache pressure using production-scale GRPO group/batch (B=16, G=8)
# under a tight KV budget (vllm_gpu_memory_utilization=0.28, ~24k slots) vs full-batch APC (m=16),
# fixed micro-batch (m=4), and KV-aware auto micro-batching (auto), plus a high-VRAM (0.45) reference.
# Safe to re-run: completed runs (with summary.json) are skipped automatically.

REPO_URL="${REPO_URL:-https://github.com/bob-021206/trl.git}"
BRANCH="${BRANCH:-main}"
WORKDIR="${WORKDIR:-/content}"
REPO="$WORKDIR/trl"
RUNS_DIR="${RUNS_DIR:-$WORKDIR/hpml_1.7b_planb_runs}"
DRIVE_BACKUP_DIR="${DRIVE_BACKUP_DIR:-/content/drive/MyDrive/hpml_1.7b_planb_results}"

MODEL="Qwen/Qwen3-1.7B"
MODEL_REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SEED="${SEED:-0}"
TIGHT_MEM_UTIL="${TIGHT_MEM_UTIL:-0.28}"
REF_MEM_UTIL="${REF_MEM_UTIL:-0.45}"
MAX_STEPS="${MAX_STEPS:-8}"
WARMUP_STEPS="${WARMUP_STEPS:-2}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false

echo "=== [0/4] GPU Check & Sync Branch ($BRANCH) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [ ! -d "$REPO/.git" ]; then
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO"
else
    git -C "$REPO" fetch origin "$BRANCH"
    git -C "$REPO" checkout "$BRANCH"
    git -C "$REPO" pull --ff-only origin "$BRANCH"
fi

TRAIN_PY="$REPO/.venv-train/bin/python"
DATA_PY="$REPO/.venv-data/bin/python"

if [ ! -x "$TRAIN_PY" ] || [ ! -x "$DATA_PY" ]; then
    echo "Existing venvs not found under $REPO; bootstrapping via uv..."
    if ! command -v uv >/dev/null 2>&1; then
        python3 -m pip install -q uv
    fi
    CUDA_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
    if [ ! -x "$TRAIN_PY" ]; then
        uv venv --python 3.12 "$REPO/.venv-train"
        case "$CUDA_VER" in
            13.*) uv pip install --python "$TRAIN_PY" "vllm==0.32.0" ;;
            12.9)
                uv pip install --python "$TRAIN_PY" "torch==2.13.0" --index-url "https://download.pytorch.org/whl/cu129"
                uv pip install --python "$TRAIN_PY" \
                    "https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
                    --extra-index-url "https://download.pytorch.org/whl/cu129"
                ;;
            *) uv pip install --python "$TRAIN_PY" "vllm>=0.8.5" ;;
        esac
        uv pip install --python "$TRAIN_PY" -e "$REPO[peft]"
        uv pip install --python "$TRAIN_PY" \
            "transformers==5.19.0" "peft==0.21.2" "bm25s==0.3.16" \
            -r "$REPO/HPML_WORK/profiling/requirements.txt"
    fi
    if [ ! -x "$DATA_PY" ]; then
        uv venv --python 3.12 "$REPO/.venv-data"
        uv pip install --python "$DATA_PY" -r "$REPO/HPML_WORK/data_prepare/requirements.txt"
    fi
fi

"$TRAIN_PY" -c '
import torch, vllm, trl
from trl import GRPOConfig
assert "vllm_rollout_micro_batch_size" in GRPOConfig.__dataclass_fields__, "Need TRL with KV-aware rollout micro-batching (PR #3+)"
print("Verified TRL:", trl.__file__, "| GPU:", torch.cuda.get_device_name(0), "| vLLM:", vllm.__version__)
'

echo "=== [1/4] Ensure W1 K4_L1024 and W1 K8_L256 Datasets Exist ==="
cd "$REPO"
W1_K4_LONG="$REPO/HPML_WORK/data_prepare/out/w1/K4_L1024_P256"
W1_K8="$REPO/HPML_WORK/data_prepare/out/w1/K8_L256_P256"

if [ ! -f "$W1_K4_LONG/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w1_generate.py --K 4 --L-obs 1024 --P 256 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w1_check.py "$W1_K4_LONG"
fi
if [ ! -f "$W1_K8/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w1_generate.py --K 8 --L-obs 256 --P 256 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w1_check.py "$W1_K8"
fi

echo "=== [2/4] Run Plan B KV-Pressure Micro-Batching Suite (B=16, G=8) ==="
mkdir -p "$RUNS_DIR"

backup_results() {
    if [ -d "/content/drive/MyDrive" ]; then
        mkdir -p "$DRIVE_BACKUP_DIR"
        rsync -a --exclude='trainer/' "$RUNS_DIR/" "$DRIVE_BACKUP_DIR/" || true
    fi
}

run_planb_arm() {
    local cell="$1"
    local mem_util="$2"
    local mb_arg="$3"   # "none" | "auto" | integer
    local out_dir="$4"

    if [ -f "$out_dir/summary.json" ]; then
        echo "[SKIP] Already completed: $out_dir"
        return 0
    fi
    rm -rf "$out_dir"

    local extra_args=()
    if [ "$mb_arg" != "none" ]; then
        extra_args+=(--vllm-rollout-micro-batch-size "$mb_arg")
    fi

    echo ">>> Running $(basename "$out_dir") | cell=$(basename "$cell") | mem=${mem_util} | mb=${mb_arg}"
    PYTHONPATH="$REPO" "$TRAIN_PY" -u -m HPML_WORK.profiling.run \
        --config "$REPO/HPML_WORK/profiling/configs/smoke.json" \
        --variant awake_cache \
        --cell "$cell" \
        --model "$MODEL" \
        --revision "$MODEL_REV" \
        --vllm-gpu-memory-utilization "$mem_util" \
        --per-device-train-batch-size 2 \
        --gradient-accumulation-steps 8 \
        --num-generations 8 \
        --seed "$SEED" \
        --max-steps "$MAX_STEPS" \
        --warmup-steps "$WARMUP_STEPS" \
        --eval-samples 0 \
        --count-cache-pressure \
        --mode benchmark \
        --plots \
        "${extra_args[@]}" \
        --output "$out_dir"
    backup_results
}

# Suite 1: W1 K4_L1024_P256 (B=16, G=8, ~73.6k concurrent KV demand)
run_planb_arm "$W1_K4_LONG" "$TIGHT_MEM_UTIL" "none" "$RUNS_DIR/w1-k4-l1024-b16-u28-full"
run_planb_arm "$W1_K4_LONG" "$TIGHT_MEM_UTIL" "4"    "$RUNS_DIR/w1-k4-l1024-b16-u28-mb4"
run_planb_arm "$W1_K4_LONG" "$TIGHT_MEM_UTIL" "auto" "$RUNS_DIR/w1-k4-l1024-b16-u28-auto"
run_planb_arm "$W1_K4_LONG" "$REF_MEM_UTIL"   "none" "$RUNS_DIR/w1-k4-l1024-b16-u45-full"

# Suite 2: W1 K8_L256_P256 (B=16, G=8, ~44.8k concurrent KV demand)
run_planb_arm "$W1_K8" "$TIGHT_MEM_UTIL" "none" "$RUNS_DIR/w1-k8-b16-u28-full"
run_planb_arm "$W1_K8" "$TIGHT_MEM_UTIL" "4"    "$RUNS_DIR/w1-k8-b16-u28-mb4"
run_planb_arm "$W1_K8" "$TIGHT_MEM_UTIL" "auto" "$RUNS_DIR/w1-k8-b16-u28-auto"

echo "=== [3/4] Plan B Summary Table ==="
"$TRAIN_PY" - "$RUNS_DIR" <<'PY'
import json, sys
from pathlib import Path

runs_dir = Path(sys.argv[1])
hdr = (
    f"| {'Run':<28} | {'KVSlots':>7} | {'MB':>4} | {'Evict':>7} | {'Preempt':>7} | "
    f"{'Hit%':>5} | {'Roll(s)':>7} | {'Step(s)':>7} | {'Ch/m':>6} | {'Peak':>5} |"
)
print(hdr)
print("|" + "|".join(["-" * 30, "-" * 9, "-" * 6, "-" * 9, "-" * 9, "-" * 7, "-" * 9, "-" * 9, "-" * 8, "-" * 7]) + "|")
for p in sorted(runs_dir.glob("*/summary.json")):
    name = p.parent.name
    d = json.loads(p.read_text())
    m = json.loads((p.parent / "manifest.json").read_text())
    s = d["summary"]
    kv = m.get("resolved_kv_cache") or {}
    slots = (kv.get("gpu_blocks") or 0) * (kv.get("block_size_tokens") or 0)
    mb_logs = [row.get("vllm/rollout_micro_batch_size") for row in d.get("trainer_logs", []) if "vllm/rollout_micro_batch_size" in row]
    mb_str = str(int(mb_logs[-1])) if mb_logs else "full"
    stats_p = p.parent / "vllm-cache-stats.json"
    cm = json.loads(stats_p.read_text()).get("measured", {}) if stats_p.exists() else {}
    evict = cm.get("evictions", "-")
    preempt = cm.get("preemptions", "-")
    hit = (s.get("cache_hit_rate") or 0.0) * 100.0
    roll_s = s["rollout_median_ms"] / 1000.0
    step_s = s["step_median_ms"] / 1000.0
    cpm = s.get("completed_tool_chains_per_min") or 0.0
    peak = s["device_peak_used_bytes"] / (1024**3)
    print(f"| {name:<28} | {slots:>7} | {mb_str:>4} | {str(evict):>7} | {str(preempt):>7} | {hit:>5.1f} | {roll_s:>7.3f} | {step_s:>7.3f} | {cpm:>6.2f} | {peak:>5.2f} |")
PY

echo "=== [4/4] Archive & Backup ==="
ARCHIVE="$WORKDIR/hpml_1.7b_planb_results.tar.gz"
tar -czf "$ARCHIVE" --exclude='trainer' -C "$WORKDIR" "$(basename "$RUNS_DIR")"
backup_results
if [ -d "/content/drive/MyDrive" ]; then
    cp "$ARCHIVE" "$DRIVE_BACKUP_DIR/"
fi
echo "DONE! Archive saved at: $ARCHIVE"
