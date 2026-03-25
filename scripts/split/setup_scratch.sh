#!/bin/bash
set -eo pipefail

SRC="/home/s2319195/stackelberg-transfer"
DEST="/disk/scratch/s2319195/stackelberg-split"

echo "=== Setup scratch on $(hostname) at $(date) ==="
echo "Source: $SRC"
echo "Dest:   $DEST"

rm -rf "$DEST"
mkdir -p "$DEST/logs" "$DEST/outputs"

# Copy source code
rsync -a --delete "$SRC/src/" "$DEST/src/"
rsync -a --delete "$SRC/tests/" "$DEST/tests/"
rsync -a "$SRC/train.py" "$SRC/requirements.txt" "$DEST/"

# Copy models + dataset (large)
rsync -a "$SRC/models/" "$DEST/models/"
rsync -a "$SRC/datasets/" "$DEST/datasets/"

echo "=== Files staged ==="
du -sh "$DEST"
echo ""

# ---- Run CPU tests on the copied files ----
echo "=== Running CPU tests ==="

source ~/miniconda3/bin/activate
conda activate stackelberg

cd "$DEST"
if python tests/test_stages.py; then
    echo ""
    echo "=== CPU tests PASSED ==="
else
    echo ""
    echo "=== CPU tests FAILED — aborting ==="
    exit 1
fi
