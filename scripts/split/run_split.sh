#!/bin/bash
# Usage: bash scripts/split/run_split.sh <nodelist>
set -euo pipefail

NODE="${1:?Usage: bash scripts/split/run_split.sh <nodelist>}"
DIR="$(cd "$(dirname "$0")" && pwd)"
HOME_DIR="/home/s2319195/stackelberg-transfer"

mkdir -p "$HOME_DIR/logs/split"

# Setup job — copies files to scratch + runs CPU tests on the compute node
# If tests fail, setup exits non-zero and downstream jobs won't start (afterok) — no GPU, just copies files
SETUP=$(sbatch --parsable -p Teaching --nodelist=$NODE --cpus-per-task=1 --mem=4G --time=00:30:00 \
    --output="$HOME_DIR/logs/split/setup_%j.log" --error="$HOME_DIR/logs/split/setup_%j.err" \
    "$DIR/setup_scratch.sh")
echo "Setup job:     $SETUP"

# Adversary server — 1 GPU, long-running
ADV=$(sbatch --parsable -p Teaching --nodelist=$NODE --gres=gpu:1 --cpus-per-task=2 --mem=20G --time=20:00:00 \
    --dependency=afterok:$SETUP \
    --output="$HOME_DIR/logs/split/adv_%j.log" --error="$HOME_DIR/logs/split/adv_%j.err" \
    "$DIR/adversary_server.sh")
echo "Adversary job: $ADV"

# Training job — 1 GPU, starts when adversary has STARTED (not finished)
TRAIN=$(sbatch --parsable -p Teaching --nodelist=$NODE --gres=gpu:1 --cpus-per-task=2 --mem=20G --time=10:00:00 \
    --dependency=after:$ADV \
    --output="$HOME_DIR/logs/split/train_%j.log" --error="$HOME_DIR/logs/split/train_%j.err" \
    "$DIR/train_split.sh")
echo "Train job:     $TRAIN"

echo ""
echo "=== All submitted ==="
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f $HOME_DIR/logs/split/adv_${ADV}.log"
echo "  tail -f $HOME_DIR/logs/split/train_${TRAIN}.log"
echo "Cancel all:"
echo "  scancel $SETUP $ADV $TRAIN"
