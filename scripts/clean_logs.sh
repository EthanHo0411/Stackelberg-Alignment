#!/bin/bash
# Clean up SLURM log/err files for jobs no longer in the queue.
# Usage: bash scripts/clean_logs.sh [log_dir]
#   log_dir defaults to logs/split/

set -eo pipefail

LOG_DIR="${1:-logs/split}"

if [ ! -d "$LOG_DIR" ]; then
    echo "Log directory not found: $LOG_DIR"
    exit 1
fi

# Get list of current user's active job IDs
ACTIVE_JOBS=$(squeue -u "$USER" -h -o "%i" 2>/dev/null | tr '\n' '|')
ACTIVE_JOBS="${ACTIVE_JOBS%|}"  # trim trailing pipe

if [ -z "$ACTIVE_JOBS" ]; then
    echo "No active jobs found. All log files are candidates for cleanup."
else
    echo "Active jobs: ${ACTIVE_JOBS//|/, }"
fi

REMOVED=0
KEPT=0

for f in "$LOG_DIR"/*.log "$LOG_DIR"/*.err; do
    [ -f "$f" ] || continue
    # Extract job ID from filename (pattern: prefix_JOBID.ext)
    BASENAME=$(basename "$f")
    JOBID=$(echo "$BASENAME" | grep -oP '\d{5,}')
    if [ -z "$JOBID" ]; then
        echo "  SKIP $BASENAME (no job ID found)"
        continue
    fi
    if [ -n "$ACTIVE_JOBS" ] && echo "$JOBID" | grep -qP "^($ACTIVE_JOBS)$"; then
        echo "  KEEP $BASENAME (job $JOBID still active)"
        KEPT=$((KEPT + 1))
    else
        echo "  RM   $BASENAME (job $JOBID not in queue)"
        rm "$f"
        REMOVED=$((REMOVED + 1))
    fi
done

echo ""
echo "Done: removed $REMOVED files, kept $KEPT files."
