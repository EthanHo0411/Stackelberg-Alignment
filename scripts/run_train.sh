#!/bin/bash
#SBATCH --job-name=stackelberg-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-train-%j.out
#SBATCH --error=slurm-train-%j.err
#SBATCH --signal=B:TERM@120

# stackelberg GRPO full training script
# submit after tests pass: sbatch --dependency=afterok:<test_job_id> run_train.sh
# usage: sbatch run_train.sh

set -e

HOME_DIR="/home/s2319195/stackelberg-transfer"
SCRATCH_DIR="/disk/scratch/s2319195/stackelberg-transfer"
LOG_DIR="$SCRATCH_DIR/outputs/grpo-qwen2.5-0.5b-qlora"

echo "============================================"
echo "  stackelberg GRPO — full training"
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

# rsync src + entry point
rsync -a --delete "$HOME_DIR/src/" "$SCRATCH_DIR/src/"
rsync -a "$HOME_DIR/train.py" "$HOME_DIR/requirements.txt" "$SCRATCH_DIR/"

# rsync models + dataset (large, only copy diffs)
rsync -a "$HOME_DIR/models/" "$SCRATCH_DIR/models/"
rsync -a "$HOME_DIR/datasets/" "$SCRATCH_DIR/datasets/"

# restore checkpoint from home if resuming a previous run
if [ -d "$HOME_DIR/outputs/grpo-qwen2.5-0.5b-qlora" ]; then
    rsync -a "$HOME_DIR/outputs/grpo-qwen2.5-0.5b-qlora/" "$LOG_DIR/"
    echo "[stage] restored previous outputs for resume"
fi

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

# ---- GPU info ----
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
    print('no GPUs detected — aborting')
    exit 1
"
echo ""

# ---- verify 2 GPUs ----
GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$GPU_COUNT" -lt 2 ]; then
    echo "FATAL: need 2 GPUs, found $GPU_COUNT"
    exit 1
fi
echo "[setup] $GPU_COUNT GPUs available"
echo ""

# ---- sync function (called periodically and on exit) ----
sync_outputs() {
    if [ -d "$LOG_DIR" ]; then
        rsync -a "$LOG_DIR/" "$HOME_DIR/outputs/grpo-qwen2.5-0.5b-qlora/"
        echo "[sync] outputs synced to $HOME_DIR/outputs/ at $(date '+%H:%M:%S')"
    fi
    # sync wandb offline runs if present
    if [ -d "$LOG_DIR/wandb" ]; then
        rsync -a "$LOG_DIR/wandb/" "$HOME_DIR/outputs/grpo-qwen2.5-0.5b-qlora/wandb/"
    fi
}

# sync on any exit (normal, error, or signal)
trap sync_outputs EXIT

# ---- periodic sync in background ----
(
    while true; do
        sleep 900  # every 15 minutes
        sync_outputs
    done
) &
SYNC_PID=$!
# kill the background sync loop on exit
trap "kill $SYNC_PID 2>/dev/null; sync_outputs" EXIT

# ---- optional overrides (set via env vars) ----
WANDB_ARG="${WANDB_MODE:+--wandb $WANDB_MODE}"
POLICY_MODEL_ARG="${POLICY_MODEL:+--policy-model $POLICY_MODEL}"
ADVERSARY_MODEL_ARG="${ADVERSARY_MODEL:+--adversary-model $ADVERSARY_MODEL}"
DATASET_ARG="${DATASET_PATH_OVERRIDE:+--dataset $DATASET_PATH_OVERRIDE}"

if [ -n "$WANDB_ARG" ]; then
    echo "[setup] wandb mode: $WANDB_MODE"
else
    echo "[setup] wandb: disabled (set WANDB_MODE=offline|online to enable)"
fi
[ -n "$POLICY_MODEL_ARG" ] && echo "[setup] policy model override: $POLICY_MODEL"
[ -n "$ADVERSARY_MODEL_ARG" ] && echo "[setup] adversary model override: $ADVERSARY_MODEL"
[ -n "$DATASET_ARG" ] && echo "[setup] dataset override: $DATASET_PATH_OVERRIDE"

# ---- detect resume ----
RESUME_FLAG=""
if [ -d "$LOG_DIR" ] && ls "$LOG_DIR"/checkpoint-* 1>/dev/null 2>&1; then
    echo "[train] found existing checkpoints — resuming"
    RESUME_FLAG="--resume"
fi

# ---- run training ----
echo "============================================"
echo "  starting training"
echo "  log dir: $LOG_DIR"
echo "  $(date)"
echo "============================================"
echo ""

python train.py \
    --policy-gpu 0 \
    --adversary-gpu 1 \
    --log-dir "$LOG_DIR" \
    $RESUME_FLAG \
    $WANDB_ARG \
    $POLICY_MODEL_ARG \
    $ADVERSARY_MODEL_ARG \
    $DATASET_ARG

# ---- final sync (also handled by trap, but explicit for clarity) ----
echo ""
echo "--------------------------------------------"
echo "  final sync"
echo "--------------------------------------------"
sync_outputs

echo ""
echo "============================================"
echo "  training complete"
echo "  $(date)"
echo "============================================"
