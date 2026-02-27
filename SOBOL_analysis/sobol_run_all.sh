#!/bin/bash
RUN_DIR="sobol_runs"

for d in ${RUN_DIR}/run_*; do
  if [ -f "${d}/job.sh" ]; then
    echo "Submitting ${d}/job.sh"
    (cd "$d" && sbatch job.sh)
  fi
done
