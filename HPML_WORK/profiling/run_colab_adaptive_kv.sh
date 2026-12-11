#!/usr/bin/env bash
set -euo pipefail

# Fail-Exposure + Telemetry-Driven Adaptive Rollout Micro-Batching Benchmark (Qwen3-1.7B, L4 24 GB).
# Fixed KV pool: 1,024 blocks = 16,384 token slots across ALL arms (zero slot-count drift).
#
# Scenario 1 (Real Physical Overflow, W1 K4_L1024, B=16, G=2 -> 8 unique prompts ~36.8k KV > 16.4k slots):
#   full (m=16) vs mb4 (m=4) vs adaptive (closed-loop) vs apc-off (Stage B)
# Scenario 2 (Real Diverse Retrieval Overflow, W2 K3_top3, B=16, G=2 -> 8 unique prompts > 16.4k slots):
#   full (m=16) vs mb4 (m=4) vs adaptive (closed-loop)
# Scenario 3 (High-Sharing Control, W1 K4_L1024, B=16, G=8 -> 2 unique prompts ~9.2k KV < 16.4k slots):
#   full (m=16) vs static auto (over-splits!) vs adaptive (stays at m=16, zero overhead!)

REPO_URL="${REPO_URL:-https://github.com/bob-021206/trl.git}"
BRANCH="${BRANCH:-feat/mingjng}"
WORKDIR="${WORKDIR:-/content}"
REPO="$WORKDIR/trl"
RUNS_DIR="${RUNS_DIR:-$WORKDIR/hpml_1.7b_adaptive_runs}"
DRIVE_BACKUP_DIR="${DRIVE_BACKUP_DIR:-/content/drive/MyDrive/hpml_1.7b_adaptive_results}"

MODEL="Qwen/Qwen3-1.7B"
MODEL_REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SEED="${SEED:-0}"
MEM_UTIL="${MEM_UTIL:-0.28}"
KV_BLOCKS="${KV_BLOCKS:-1024}"   # 1,024 * 16 = 16,384 token slots
MAX_STEPS="${MAX_STEPS:-8}"
WARMUP_STEPS="${WARMUP_STEPS:-3}"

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
cfg = GRPOConfig(output_dir="/tmp/trl_check", vllm_rollout_micro_batch_size="adaptive")
assert cfg.vllm_rollout_micro_batch_size == "adaptive"
print("Verified adaptive TRL:", trl.__file__, "| GPU:", torch.cuda.get_device_name(0), "| vLLM:", vllm.__version__)
'

echo "=== [1/4] Ensure W1 K4_L1024 and W2 K3_top3 Datasets Exist ==="
cd "$REPO"
W1_K4_LONG="$REPO/HPML_WORK/data_prepare/out/w1/K4_L1024_P256"
W2_K3_T3="$REPO/HPML_WORK/data_prepare/out/w2/K3_top3"

if [ ! -f "$W1_K4_LONG/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w1_generate.py --K 4 --L-obs 1024 --P 256 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w1_check.py "$W1_K4_LONG"
fi
if [ ! -f "$REPO/HPML_WORK/data_prepare/out/w2/kb/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w2_kb.py
fi
if [ ! -f "$W2_K3_T3/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w2_generate.py --K 3 --top-k 3 --P 512 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w2_check.py "$W2_K3_T3"
fi

echo "=== [2/4] Run Fail-Exposure & Adaptive Micro-Batching Suite (KV=${KV_BLOCKS} blocks) ==="
mkdir -p "$RUNS_DIR"

backup_results() {
    if [ -d "/content/drive/MyDrive" ]; then
        mkdir -p "$DRIVE_BACKUP_DIR"
        rsync -a --exclude='trainer/' "$RUNS_DIR/" "$DRIVE_BACKUP_DIR/" || true
    fi
}

run_arm() {
    local config="$1"
    local cell="$2"
    local variant="$3"    # awake | awake_cache
    local num_gen="$4"    # 2 | 8
    local mb_arg="$5"     # none | 4 | auto | adaptive
    local out_dir="$6"

    if [ -f "$out_dir/summary.json" ]; then
        echo "[SKIP] Already completed: $out_dir"
        return 0
    fi
    rm -rf "$out_dir"

    local extra_args=()
    if [ "$mb_arg" != "none" ]; then
        extra_args+=(--vllm-rollout-micro-batch-size "$mb_arg")
    fi

    echo ">>> Running $(basename "$out_dir") | cell=$(basename "$cell") | G=${num_gen} | variant=${variant} | mb=${mb_arg}"
    PYTHONPATH="$REPO" "$TRAIN_PY" -u -m HPML_WORK.profiling.run \
        --config "$REPO/$config" \
        --variant "$variant" \
        --cell "$cell" \
        --model "$MODEL" \
        --revision "$MODEL_REV" \
        --vllm-gpu-memory-utilization "$MEM_UTIL" \
        --vllm-kv-cache-blocks "$KV_BLOCKS" \
        --per-device-train-batch-size 2 \
        --gradient-accumulation-steps 8 \
        --num-generations "$num_gen" \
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

# Scenario 1: Real Physical KV Overflow — W1 K4_L1024, B=16, G=2 (8 unique prompts ~36.8k > 16.4k slots)
run_arm "HPML_WORK/profiling/configs/smoke.json" "$W1_K4_LONG" "awake_cache" 2 "none"     "$RUNS_DIR/s1-w1-k4l1024-b16g2-full"
run_arm "HPML_WORK/profiling/configs/smoke.json" "$W1_K4_LONG" "awake_cache" 2 "4"        "$RUNS_DIR/s1-w1-k4l1024-b16g2-mb4"
run_arm "HPML_WORK/profiling/configs/smoke.json" "$W1_K4_LONG" "awake_cache" 2 "adaptive" "$RUNS_DIR/s1-w1-k4l1024-b16g2-adaptive"
run_arm "HPML_WORK/profiling/configs/smoke.json" "$W1_K4_LONG" "awake"       2 "none"     "$RUNS_DIR/s1-w1-k4l1024-b16g2-apc-off"

# Scenario 2: Diverse Retrieval Overflow — W2 K3_top3, B=16, G=2 (8 unique prompts > 16.4k slots)
run_arm "HPML_WORK/profiling/configs/w2.json" "$W2_K3_T3" "awake_cache" 2 "none"     "$RUNS_DIR/s2-w2-k3t3-b16g2-full"
run_arm "HPML_WORK/profiling/configs/w2.json" "$W2_K3_T3" "awake_cache" 2 "4"        "$RUNS_DIR/s2-w2-k3t3-b16g2-mb4"
run_arm "HPML_WORK/profiling/configs/w2.json" "$W2_K3_T3" "awake_cache" 2 "adaptive" "$RUNS_DIR/s2-w2-k3t3-b16g2-adaptive"

# Scenario 3: High-Sharing Control — W1 K4_L1024, B=16, G=8 (2 unique prompts ~9.2k < 16.4k slots)
run_arm "HPML_WORK/profiling/configs/smoke.json" "$W1_K4_LONG" "awake_cache" 8 "none"     "$RUNS_DIR/s3-w1-k4l1024-b16g8-full"
run_arm "HPML_WORK/profiling/configs/smoke.json" "$W1_K4_LONG" "awake_cache" 8 "auto"     "$RUNS_DIR/s3-w1-k4l1024-b16g8-static-auto"
run_arm "HPML_WORK/profiling/configs/smoke.json" "$W1_K4_LONG" "awake_cache" 8 "adaptive" "$RUNS_DIR/s3-w1-k4l1024-b16g8-adaptive"

echo "=== [3/4] Summary Table (with Adaptive MB Trajectory) ==="
"$TRAIN_PY" - "$RUNS_DIR" <<'PY'
import json, sys
from pathlib import Path

runs_dir = Path(sys.argv[1])
hdr = (
    f"| {'Run':<34} | {'Slots':>6} | {'MB trace':<12} | {'Evict':>7} | {'Preempt':>7} | "
    f"{'AllHit%':>7} | {'FuHit%':>6} | {'Roll(s)':>7} | {'Step(s)':>7} | {'Peak':>5} |"
)
print(hdr)
print("|" + "|".join(["-" * 36, "-" * 8, "-" * 14, "-" * 9, "-" * 9, "-" * 9, "-" * 8, "-" * 9, "-" * 9, "-" * 7]) + "|")
for p in sorted(runs_dir.glob("*/summary.json")):
    name = p.parent.name
    d = json.loads(p.read_text())
    m = json.loads((p.parent / "manifest.json").read_text())
    s = d["summary"]
    kv = m.get("resolved_kv_cache") or {}
    slots = (kv.get("gpu_blocks") or 0) * (kv.get("block_size_tokens") or 0)
    mb_seq = [int(row["vllm/rollout_micro_batch_size"]) for row in d.get("trainer_logs", []) if "vllm/rollout_micro_batch_size" in row]
    if mb_seq:
        dedup = [mb_seq[0]]
        for x in mb_seq[1:]:
            if x != dedup[-1]:
                dedup.append(x)
        mb_str = "->".join(map(str, dedup))
    else:
        mb_str = "full(16)"
    stats_p = p.parent / "vllm-cache-stats.json"
    cm = json.loads(stats_p.read_text()).get("measured", {}) if stats_p.exists() else {}
    evict = cm.get("evictions", "-")
    preempt = cm.get("preemptions", "-")
    all_hit = (s.get("cache_hit_rate") or 0.0) * 100.0
    fu_hit = (s.get("followup_cache_hit_rate") or 0.0) * 100.0
    roll_s = s["rollout_median_ms"] / 1000.0
    step_s = s["step_median_ms"] / 1000.0
    peak = s["device_peak_used_bytes"] / (1024**3)
    print(f"| {name:<34} | {slots:>6} | {mb_str:<12} | {str(evict):>7} | {str(preempt):>7} | {all_hit:>7.1f} | {fu_hit:>6.1f} | {roll_s:>7.3f} | {step_s:>7.3f} | {peak:>5.2f} |")
PY

echo "=== [4/4] Archive & Backup ==="
ARCHIVE="$WORKDIR/hpml_1.7b_adaptive_results.tar.gz"
tar -czf "$ARCHIVE" --exclude='trainer' -C "$WORKDIR" "$(basename "$RUNS_DIR")"
backup_results
if [ -d "/content/drive/MyDrive" ]; then
    cp "$ARCHIVE" "$DRIVE_BACKUP_DIR/"
fi
echo "DONE! Archive saved at: $ARCHIVE"
