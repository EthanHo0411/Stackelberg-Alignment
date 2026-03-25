#!/bin/bash
#SBATCH --job-name=stackelberg-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# stackelberg GRPO pipeline test script
# runs all 4 test levels in sequence, stops on failure
# usage: sbatch run_tests.sh

set -e

HOME_DIR="/home/s2319195/stackelberg-transfer"
SCRATCH_DIR="/disk/scratch/s2319195/stackelberg-transfer"

# model/dataset dirs (override via env vars)
POLICY_MODEL_DIR="${POLICY_MODEL:-models/Qwen2.5-0.5B-Instruct}"
ADVERSARY_MODEL_DIR="${ADVERSARY_MODEL:-models/DeepSeek-R1-Distill-Qwen-1.5B}"
DATASET_DIR="${DATASET_PATH_OVERRIDE:-datasets/qwedsacf/competition_math}"

echo "============================================"
echo "  stackelberg GRPO pipeline tests"
echo "  $(date)"
echo "  job id: ${SLURM_JOB_ID:-local}"
echo "============================================"
echo ""

# ---- stage to local scratch ----
echo "--------------------------------------------"
echo "  staging to local scratch"
echo "--------------------------------------------"
echo "[stage] source: $HOME_DIR"
echo "[stage] target: $SCRATCH_DIR"

mkdir -p "$SCRATCH_DIR"

# rsync src, tests, train script, requirements
rsync -a --delete \
    "$HOME_DIR/src/" "$SCRATCH_DIR/src/"
rsync -a \
    "$HOME_DIR/train.py" \
    "$HOME_DIR/requirements.txt" \
    "$SCRATCH_DIR/"
rsync -a --delete "$HOME_DIR/tests/" "$SCRATCH_DIR/tests/"

# rsync models + dataset (large, only copy if changed)
rsync -a "$HOME_DIR/models/" "$SCRATCH_DIR/models/"
rsync -a "$HOME_DIR/datasets/" "$SCRATCH_DIR/datasets/"

echo "[stage] done ($(du -sh "$SCRATCH_DIR" | cut -f1) total)"
echo ""

# work from scratch
cd "$SCRATCH_DIR"

# ---- activate conda ----
eval "$(conda shell.bash hook 2>/dev/null)"
if conda activate stackelberg 2>/dev/null; then
    echo "[setup] activated conda env: stackelberg"
else
    echo "[setup] WARNING: conda env 'stackelberg' not found, using system python"
fi

echo "[setup] python: $(which python)"
echo "[setup] python version: $(python --version)"
echo "[setup] working dir: $(pwd)"
echo ""

# check GPU situation
echo "--------------------------------------------"
echo "  GPU info"
echo "--------------------------------------------"
python -c "
import torch
print(f'pytorch {torch.__version__}')
print(f'cuda available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}: {props.name} ({props.total_mem / 1e9:.1f} GB)')
else:
    print('no GPUs detected')
"
echo ""

PASSED=0
FAILED=0

# ---- level 1: cpu unit tests (no gpu needed) ----
echo "============================================"
echo "  LEVEL 1: cpu unit tests"
echo "============================================"
if python tests/test_stages.py; then
    echo ""
    echo "[level 1] PASSED"
    PASSED=$((PASSED + 1))
else
    echo ""
    echo "[level 1] FAILED"
    FAILED=$((FAILED + 1))
    echo "stopping here — fix unit tests before proceeding"
    exit 1
fi
echo ""

# ---- level 2: gpu smoke test (needs 1 gpu + models) ----
echo "============================================"
echo "  LEVEL 2: gpu smoke test"
echo "============================================"

# check if models exist first
if [ ! -d "$POLICY_MODEL_DIR" ] || [ ! -d "$ADVERSARY_MODEL_DIR" ]; then
    echo "[level 2] SKIPPED — model weights not found"
    echo "  expected: $POLICY_MODEL_DIR"
    echo "  expected: $ADVERSARY_MODEL_DIR"
    echo "  download them first or symlink from shared storage"
else
    if python tests/test_pipeline.py; then
        echo ""
        echo "[level 2] PASSED"
        PASSED=$((PASSED + 1))
    else
        echo ""
        echo "[level 2] FAILED"
        FAILED=$((FAILED + 1))
        echo "stopping here — gpu smoke test failed"
        exit 1
    fi
fi
echo ""

# ---- level 3: dual-gpu dry run ----
echo "============================================"
echo "  LEVEL 3: dual-gpu pre-flight checks"
echo "============================================"

GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")

if [ "$GPU_COUNT" -lt 2 ]; then
    echo "[level 3] SKIPPED — need 2 GPUs, found $GPU_COUNT"
else
    if python train.py --dry-run --policy-gpu 0 --adversary-gpu 1 \
        --policy-model "$POLICY_MODEL_DIR" --adversary-model "$ADVERSARY_MODEL_DIR" --dataset "$DATASET_DIR"; then
        echo ""
        echo "[level 3] PASSED"
        PASSED=$((PASSED + 1))
    else
        echo ""
        echo "[level 3] FAILED"
        FAILED=$((FAILED + 1))
        echo "stopping here — pre-flight checks failed"
        exit 1
    fi
fi
echo ""

# ---- level 4: short training run (10 steps) ----
echo "============================================"
echo "  LEVEL 4: short training run (10 steps)"
echo "============================================"

if [ "$GPU_COUNT" -lt 2 ]; then
    echo "[level 4] SKIPPED — need 2 GPUs, found $GPU_COUNT"
elif [ ! -d "$DATASET_DIR" ]; then
    echo "[level 4] SKIPPED — dataset not found"
else
    if python train.py --policy-gpu 0 --adversary-gpu 1 --max-steps 10 --log-dir outputs/test-run \
        --policy-model "$POLICY_MODEL_DIR" --adversary-model "$ADVERSARY_MODEL_DIR" --dataset "$DATASET_DIR"; then
        echo ""
        echo "[level 4] PASSED"
        PASSED=$((PASSED + 1))
    else
        echo ""
        echo "[level 4] FAILED"
        FAILED=$((FAILED + 1))
    fi
fi
echo ""

# ---- copy results back to home ----
echo "--------------------------------------------"
echo "  copying results back"
echo "--------------------------------------------"
if [ -d "$SCRATCH_DIR/outputs" ]; then
    rsync -a "$SCRATCH_DIR/outputs/" "$HOME_DIR/outputs/"
    echo "[stage] outputs synced back to $HOME_DIR/outputs/"
else
    echo "[stage] no outputs to copy"
fi

# copy slurm logs if they ended up in scratch
for f in "$SCRATCH_DIR"/slurm-*.out "$SCRATCH_DIR"/slurm-*.err; do
    [ -f "$f" ] && cp "$f" "$HOME_DIR/"
done

# summary
echo ""
echo "============================================"
echo "  RESULTS: $PASSED passed, $FAILED failed"
echo "  $(date)"
echo "============================================"

if [ "$FAILED" -gt 0 ]; then
    exit 1
fi
