#!/bin/bash
set -eo pipefail

SCRATCH="/disk/scratch/s2319195/stackelberg-split"
SOCKET="$SCRATCH/adversary.sock"

echo "=========================================="
echo "Adversary server on $(hostname) at $(date)"
echo "Socket: $SOCKET"
echo "=========================================="

# Remove stale socket
rm -f "$SOCKET"

# Activate env
source ~/miniconda3/bin/activate
conda activate stackelberg
echo "Conda: $CONDA_DEFAULT_ENV"

source /home/htang2/toolchain-20251006/toolchain.rc
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"

python -c "import torch; assert torch.cuda.is_available(), 'No GPU'; print(f'GPU: {torch.cuda.get_device_name(0)}')"

echo "Starting adversary server..."
python "$SCRATCH/src/adversary_server.py" \
    --model_path "$SCRATCH/models/DeepSeek-R1-Distill-Qwen-1.5B" \
    --socket_file "$SOCKET"
