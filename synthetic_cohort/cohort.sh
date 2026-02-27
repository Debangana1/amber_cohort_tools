#!/bin/bash
# run_cohort.sh
# Usage examples:
#   bash run_cohort.sh
#   bash run_cohort.sh 200 123
#
# This runs your synthetic cohort script (the one that writes cohort_runs/)
# and logs stdout/stderr to a timestamped file.

set -euo pipefail

N="${1:-100}"          # number of synthetic runs
SEED="${2:-42}"        # RNG seed

SCRIPT="syn_cohort.py"

# Optional: set PYTHONPATH to the folder that CONTAINS the amber/ directory
# (uncomment + edit if amber isn't installed in your environment)
# export PYTHONPATH="/path/to/parent_of_amber:${PYTHONPATH:-}"

# Make a logs folder
mkdir -p logs

TS="$(date +%Y%m%d_%H%M%S)"
LOG="logs/cohort_${TS}.log"

echo "Running cohort:"
echo "  script: $SCRIPT"
echo "  N:      $N"
echo "  seed:   $SEED"
echo "  log:    $LOG"
echo

# Run and save full output
module load python/3.13.5
python "$SCRIPT" --N "$N" --seed "$SEED" |& tee "$LOG"

echo
echo "Done. See $LOG"
