#!/bin/bash
set -eo pipefail

SCRATCH="/disk/scratch/s2319195/stackelberg-split"
SOCKET="$SCRATCH/adversary.sock"
LOG_DIR="$SCRATCH/outputs/split-run"
HOME_DIR="/home/s2319195/stackelberg-transfer"

mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Split trainer on $(hostname) at $(date)"
echo "=========================================="

source ~/miniconda3/bin/activate
conda activate stackelberg

source /home/htang2/toolchain-20251006/toolchain.rc

python -c "import torch; assert torch.cuda.is_available(), 'No GPU'; print(f'GPU: {torch.cuda.get_device_name(0)}')"

# Poll for adversary socket
echo "Waiting for adversary socket: $SOCKET"
MAX_WAIT=600
ELAPSED=0
while [ ! -S "$SOCKET" ]; do
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    if [ $ELAPSED -ge $MAX_WAIT ]; then
        echo "ERROR: adversary socket not found after ${MAX_WAIT}s"
        exit 1
    fi
    echo "  waiting... (${ELAPSED}s)"
done
echo "Socket found after ${ELAPSED}s. Waiting 5s for server readiness..."
sleep 5

# Sync outputs back
sync_outputs() {
    if [ -d "$LOG_DIR" ]; then
        mkdir -p "$HOME_DIR/outputs/split-run"
        rsync -a "$LOG_DIR/" "$HOME_DIR/outputs/split-run/" 2>/dev/null || true
        echo "[sync] $(date '+%H:%M:%S')"
    fi
}
trap sync_outputs EXIT
( while true; do sleep 900; sync_outputs; done ) &
SYNC_PID=$!
trap "kill $SYNC_PID 2>/dev/null; sync_outputs" EXIT

# Optional overrides
WANDB_ARG="${WANDB_MODE:+--wandb $WANDB_MODE}"
POLICY_MODEL_ARG="${POLICY_MODEL:+--policy-model $POLICY_MODEL}"
DATASET_ARG="${DATASET_PATH_OVERRIDE:+--dataset $DATASET_PATH_OVERRIDE}"

echo "Starting training at $(date)"
cd "$SCRATCH"
python train.py \
    --policy-gpu 0 \
    --adversary-socket "$SOCKET" \
    --log-dir "$LOG_DIR" \
    $WANDB_ARG \
    $POLICY_MODEL_ARG \
    $DATASET_ARG
