#!/usr/bin/env bash
set -euo pipefail

# One-shot Colab GPU runner for W1, W2, and W3 (Stage A / B / C).
# Auto-selects Qwen3-1.7B on 24 GB GPUs (L4 / 4090) and Qwen3-4B on >=36 GB GPUs (A100 / A6000).
# Override with MODEL_SIZE=1.7b or MODEL_SIZE=4b.
# Safe to re-run: completed runs (with summary.json) are skipped automatically.

REPO_URL="${REPO_URL:-https://github.com/bob-021206/trl.git}"
BRANCH="${BRANCH:-feat/mingjng}"
STAGE_A_COMMIT="${STAGE_A_COMMIT:-abcdd49786d8409235151f5b391b15a05e14f122}"
WORKDIR="${WORKDIR:-/content}"
REPO="$WORKDIR/trl"
STAGE_A_REPO="$WORKDIR/trl-stageA"
MODEL_SIZE="${MODEL_SIZE:-auto}"
SEED="${SEED:-0}"
EVAL_SAMPLES="${EVAL_SAMPLES:-32}"
RUN_LONG_CONTEXT="${RUN_LONG_CONTEXT:-0}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false

echo "=== [0/5] GPU & Disk Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "$WORKDIR"

VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
CUDA_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"

if [ "$MODEL_SIZE" = "auto" ]; then
    if [ "$VRAM_MIB" -ge 36000 ]; then
        MODEL_SIZE="4b"
    else
        MODEL_SIZE="1.7b"
    fi
fi

case "$MODEL_SIZE" in
    4b|4B)
        MODEL="Qwen/Qwen3-4B"
        MODEL_REV="1cfa9a7208912126459214e8b04321603b3df60c"
        MODEL_TAG="4b"
        ;;
    1.7b|1.7B)
        MODEL="Qwen/Qwen3-1.7B"
        MODEL_REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
        MODEL_TAG="1.7b"
        ;;
    *)
        echo "Unsupported MODEL_SIZE='$MODEL_SIZE' (expected auto, 1.7b, or 4b)" >&2
        exit 1
        ;;
esac

RUNS_DIR="${RUNS_DIR:-$WORKDIR/hpml_${MODEL_TAG}_runs}"
DRIVE_BACKUP_DIR="${DRIVE_BACKUP_DIR:-/content/drive/MyDrive/hpml_${MODEL_TAG}_results}"

if [ -z "${VLLM_MEM_UTIL:-}" ]; then
    if [ "$VRAM_MIB" -ge 70000 ]; then
        VLLM_MEM_UTIL="0.50"
    else
        VLLM_MEM_UTIL="0.45"
    fi
fi
echo "Detected VRAM=${VRAM_MIB} MiB, Driver CUDA=${CUDA_VER} -> model=${MODEL} (${MODEL_REV}), vllm_gpu_memory_utilization=${VLLM_MEM_UTIL}"

echo "=== [1/5] Clone Repo & Stage-A Pre-Tech-1 Worktree ==="
if [ ! -d "$REPO/.git" ]; then
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO"
else
    git -C "$REPO" fetch origin "$BRANCH"
    git -C "$REPO" checkout "$BRANCH"
    git -C "$REPO" pull --ff-only origin "$BRANCH"
fi
git -C "$REPO" fetch origin main

if [ ! -d "$STAGE_A_REPO/.git" ] && [ ! -f "$STAGE_A_REPO/.git" ]; then
    git -C "$REPO" worktree add --detach "$STAGE_A_REPO" "$STAGE_A_COMMIT"
fi
# Sync the current profiling harness into Stage-A worktree while keeping pre-Tech-1 trl/ untouched.
rm -rf "$STAGE_A_REPO/HPML_WORK/profiling"
cp -a "$REPO/HPML_WORK/profiling" "$STAGE_A_REPO/HPML_WORK/profiling"

echo "=== [2/5] Setup Isolated Train & Data Virtual Environments ==="
if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install -q uv
fi

TRAIN_VENV="$REPO/.venv-train"
DATA_VENV="$REPO/.venv-data"
TRAIN_PY="$TRAIN_VENV/bin/python"
DATA_PY="$DATA_VENV/bin/python"

if [ ! -x "$TRAIN_PY" ]; then
    uv venv --python 3.12 "$TRAIN_VENV"
    case "$CUDA_VER" in
        13.*)
            echo "Installing vllm==0.32.0 for CUDA 13.x..."
            uv pip install --python "$TRAIN_PY" "vllm==0.32.0"
            ;;
        12.9)
            echo "Installing PyTorch 2.13.0 + vLLM 0.32.0 for CUDA 12.9..."
            uv pip install --python "$TRAIN_PY" "torch==2.13.0" --index-url "https://download.pytorch.org/whl/cu129"
            uv pip install --python "$TRAIN_PY" \
                "https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
                --extra-index-url "https://download.pytorch.org/whl/cu129"
            ;;
        *)
            echo "Driver CUDA ${CUDA_VER} < 12.9; installing compatible vllm from PyPI..."
            uv pip install --python "$TRAIN_PY" "vllm>=0.8.5"
            ;;
    esac
    uv pip install --python "$TRAIN_PY" -e "$REPO[peft]"
    uv pip install --python "$TRAIN_PY" \
        "transformers==5.19.0" "peft==0.21.2" "bm25s==0.3.16" \
        -r "$REPO/HPML_WORK/profiling/requirements.txt"
fi

# Verify both Stage-B/C (feat/mingjng) and Stage-A (abcdd497) import paths cleanly.
"$TRAIN_PY" -c '
import torch, vllm, trl
assert torch.cuda.is_available(), "CUDA not available"
print("GPU:", torch.cuda.get_device_name(0), "| torch:", torch.__version__, "| vllm:", vllm.__version__)
print("Stage B/C trl:", trl.__file__)
'
PYTHONPATH="$STAGE_A_REPO" "$TRAIN_PY" -c "
import trl
assert trl.__file__.startswith('$STAGE_A_REPO/'), f'Expected Stage-A trl, got {trl.__file__}'
print('Stage A trl:', trl.__file__)
"

if [ ! -x "$DATA_PY" ]; then
    uv venv --python 3.12 "$DATA_VENV"
    uv pip install --python "$DATA_PY" -r "$REPO/HPML_WORK/data_prepare/requirements.txt"
fi

echo "=== [3/5] Generate & Verify W1 / W2 / W3 Datasets ==="
cd "$REPO"
W1_K4="$REPO/HPML_WORK/data_prepare/out/w1/K4_L256_P256"
W1_K8="$REPO/HPML_WORK/data_prepare/out/w1/K8_L256_P256"
W1_K4_LONG="$REPO/HPML_WORK/data_prepare/out/w1/K4_L1024_P256"
W2_K3_T1="$REPO/HPML_WORK/data_prepare/out/w2/K3_top1"
W2_K3_T3="$REPO/HPML_WORK/data_prepare/out/w2/K3_top3"
W3_K2_T3="$REPO/HPML_WORK/data_prepare/out/w3/K2_top3"

if [ ! -f "$W1_K4/meta.json" ] || [ ! -f "$W1_K8/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w1_generate.py --K 4 8 --L-obs 256 --P 256 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w1_check.py "$W1_K4" "$W1_K8"
fi
if [ "$RUN_LONG_CONTEXT" = "1" ] && [ ! -f "$W1_K4_LONG/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w1_generate.py --K 4 --L-obs 1024 --P 256 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w1_check.py "$W1_K4_LONG"
fi

if [ ! -f "$REPO/HPML_WORK/data_prepare/out/w2/kb/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w2_kb.py
fi
if [ ! -f "$W2_K3_T1/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w2_generate.py --K 3 --top-k 1 --P 512 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w2_check.py "$W2_K3_T1"
fi
if [ "$RUN_LONG_CONTEXT" = "1" ] && [ ! -f "$W2_K3_T3/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w2_generate.py --K 3 --top-k 3 --P 512 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w2_check.py "$W2_K3_T3"
fi

if [ ! -f "$W3_K2_T3/meta.json" ]; then
    "$DATA_PY" HPML_WORK/data_prepare/w3_generate.py --K 2 --top-k 3 --P 512 --num-samples 512 --seed 0
    "$DATA_PY" HPML_WORK/data_prepare/w3_check.py "$W3_K2_T3"
fi

echo "=== [4/5] Run ${MODEL} W1 / W2 / W3 Benchmarks ==="
mkdir -p "$RUNS_DIR"

backup_results() {
    if [ -d "/content/drive/MyDrive" ]; then
        mkdir -p "$DRIVE_BACKUP_DIR"
        rsync -a --exclude='trainer/' "$RUNS_DIR/" "$DRIVE_BACKUP_DIR/" || true
    fi
}

run_arm() {
    local stage="$1"      # A | B | C
    local config="$2"
    local cell="$3"
    local max_steps="$4"
    local warmup_steps="$5"
    local out_dir="$6"

    if [ -f "$out_dir/summary.json" ]; then
        echo "[SKIP] Already completed: $out_dir"
        return 0
    fi
    rm -rf "$out_dir"

    local variant src_repo
    case "$stage" in
        A) variant="baseline";    src_repo="$STAGE_A_REPO" ;;
        B) variant="awake";       src_repo="$REPO" ;;
        C) variant="awake_cache"; src_repo="$REPO" ;;
        *) echo "Unknown stage: $stage" >&2; exit 1 ;;
    esac

    echo ">>> Running Stage $stage ($variant) on $(basename "$cell") -> $out_dir"
    (
        cd "$src_repo"
        PYTHONPATH="$src_repo" "$TRAIN_PY" -u -m HPML_WORK.profiling.run \
            --config "$REPO/$config" \
            --variant "$variant" \
            --cell "$cell" \
            --model "$MODEL" \
            --revision "$MODEL_REV" \
            --vllm-gpu-memory-utilization "$VLLM_MEM_UTIL" \
            --seed "$SEED" \
            --max-steps "$max_steps" \
            --warmup-steps "$warmup_steps" \
            --eval-samples "$EVAL_SAMPLES" \
            --mode benchmark \
            --plots \
            --output "$out_dir"
    )
    backup_results
}

# 1) W1 K4_L256_P256: matched A / B / C
for s in A B C; do
    run_arm "$s" "HPML_WORK/profiling/configs/smoke.json" "$W1_K4" 16 3 "$RUNS_DIR/w1-k4-${MODEL_TAG}-s${SEED}-${s}"
done
"$TRAIN_PY" -m HPML_WORK.profiling.plot \
    "$RUNS_DIR/w1-k4-${MODEL_TAG}-s${SEED}-A" "$RUNS_DIR/w1-k4-${MODEL_TAG}-s${SEED}-B" "$RUNS_DIR/w1-k4-${MODEL_TAG}-s${SEED}-C" \
    --output-dir "$RUNS_DIR/compare-w1-k4-${MODEL_TAG}-s${SEED}"

# 2) W1 K8_L256_P256: B vs C (longer tool chain)
for s in B C; do
    run_arm "$s" "HPML_WORK/profiling/configs/smoke.json" "$W1_K8" 12 2 "$RUNS_DIR/w1-k8-${MODEL_TAG}-s${SEED}-${s}"
done
"$TRAIN_PY" -m HPML_WORK.profiling.plot \
    "$RUNS_DIR/w1-k8-${MODEL_TAG}-s${SEED}-B" "$RUNS_DIR/w1-k8-${MODEL_TAG}-s${SEED}-C" \
    --output-dir "$RUNS_DIR/compare-w1-k8-${MODEL_TAG}-s${SEED}"

# 3) W2 K3_top1: matched A / B / C (aligned with PR #1 W2 cell)
for s in A B C; do
    run_arm "$s" "HPML_WORK/profiling/configs/w2.json" "$W2_K3_T1" 16 3 "$RUNS_DIR/w2-k3-top1-${MODEL_TAG}-s${SEED}-${s}"
done
"$TRAIN_PY" -m HPML_WORK.profiling.plot \
    "$RUNS_DIR/w2-k3-top1-${MODEL_TAG}-s${SEED}-A" "$RUNS_DIR/w2-k3-top1-${MODEL_TAG}-s${SEED}-B" "$RUNS_DIR/w2-k3-top1-${MODEL_TAG}-s${SEED}-C" \
    --output-dir "$RUNS_DIR/compare-w2-k3-top1-${MODEL_TAG}-s${SEED}"

# 4) W3 MuSiQue K2_top3: matched A / B / C (real-world multi-hop QA)
for s in A B C; do
    run_arm "$s" "HPML_WORK/profiling/configs/w3.json" "$W3_K2_T3" 16 3 "$RUNS_DIR/w3-k2-top3-${MODEL_TAG}-s${SEED}-${s}"
done
"$TRAIN_PY" -m HPML_WORK.profiling.plot \
    "$RUNS_DIR/w3-k2-top3-${MODEL_TAG}-s${SEED}-A" "$RUNS_DIR/w3-k2-top3-${MODEL_TAG}-s${SEED}-B" "$RUNS_DIR/w3-k2-top3-${MODEL_TAG}-s${SEED}-C" \
    --output-dir "$RUNS_DIR/compare-w3-k2-top3-${MODEL_TAG}-s${SEED}"

# Optional long-context sweep (set RUN_LONG_CONTEXT=1)
if [ "$RUN_LONG_CONTEXT" = "1" ]; then
    for s in B C; do
        run_arm "$s" "HPML_WORK/profiling/configs/smoke.json" "$W1_K4_LONG" 12 2 "$RUNS_DIR/w1-k4-l1024-${MODEL_TAG}-s${SEED}-${s}"
        run_arm "$s" "HPML_WORK/profiling/configs/w2.json" "$W2_K3_T3" 12 2 "$RUNS_DIR/w2-k3-top3-${MODEL_TAG}-s${SEED}-${s}"
    done
    "$TRAIN_PY" -m HPML_WORK.profiling.plot \
        "$RUNS_DIR/w1-k4-l1024-${MODEL_TAG}-s${SEED}-B" "$RUNS_DIR/w1-k4-l1024-${MODEL_TAG}-s${SEED}-C" \
        --output-dir "$RUNS_DIR/compare-w1-k4-l1024-${MODEL_TAG}-s${SEED}"
    "$TRAIN_PY" -m HPML_WORK.profiling.plot \
        "$RUNS_DIR/w2-k3-top3-${MODEL_TAG}-s${SEED}-B" "$RUNS_DIR/w2-k3-top3-${MODEL_TAG}-s${SEED}-C" \
        --output-dir "$RUNS_DIR/compare-w2-k3-top3-${MODEL_TAG}-s${SEED}"
fi

echo "=== [5/5] Summary Table & Archive ==="
"$TRAIN_PY" - "$RUNS_DIR" <<'PY'
import json, sys
from pathlib import Path

runs_dir = Path(sys.argv[1])
header = f"| {'Run':<24} | {'Syncs':>5} | {'Step p50(s)':>11} | {'Roll p50(s)':>11} | {'Chains/m':>8} | {'Hit%':>6} | {'Peak GiB':>8} | {'Heldout Acc':>11} |"
print(header)
print("|" + "|".join(["-" * 26, "-" * 7, "-" * 13, "-" * 13, "-" * 10, "-" * 8, "-" * 10, "-" * 13]) + "|")
for summary_path in sorted(runs_dir.glob("*/summary.json")):
    s = json.loads(summary_path.read_text()).get("summary", {})
    name = summary_path.parent.name
    syncs = s.get("syncs_per_rollout")
    step_s = s["step_median_ms"] / 1000.0 if s.get("step_median_ms") is not None else None
    roll_s = s["rollout_median_ms"] / 1000.0 if s.get("rollout_median_ms") is not None else None
    cpm = s.get("completed_tool_chains_per_min")
    hit = s["followup_cache_hit_rate"] * 100.0 if s.get("followup_cache_hit_rate") is not None else None
    peak = s["device_peak_used_bytes"] / (1024 ** 3) if s.get("device_peak_used_bytes") is not None else None
    acc = s.get("heldout_accuracy")
    n_eval = s.get("heldout_samples")
    acc_str = f"{acc*100:.1f}% (n={n_eval})" if isinstance(acc, (int, float)) and n_eval else "-"
    fmt = lambda v, d=2: f"{v:.{d}f}" if isinstance(v, (int, float)) else "-"
    print(f"| {name:<24} | {fmt(syncs, 2):>5} | {fmt(step_s, 3):>11} | {fmt(roll_s, 3):>11} | {fmt(cpm, 2):>8} | {fmt(hit, 1):>6} | {fmt(peak, 2):>8} | {acc_str:>11} |")
PY

ARCHIVE="$WORKDIR/hpml_${MODEL_TAG}_w1_w2_w3_results.tar.gz"
tar -czf "$ARCHIVE" --exclude='trainer' -C "$WORKDIR" "$(basename "$RUNS_DIR")"
backup_results
if [ -d "/content/drive/MyDrive" ]; then
    cp "$ARCHIVE" "$DRIVE_BACKUP_DIR/"
fi
echo "DONE! Archive saved at: $ARCHIVE"
