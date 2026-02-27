#!/bin/bash
#SBATCH --job-name=de_shellwise
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --mail-type=FAIL

echo "Job started on: $(date)"
echo "Running on node: $(hostname)"
echo "SLURM job id: $SLURM_JOB_ID"
echo "Using $SLURM_CPUS_PER_TASK CPU cores"

# --- modules ---
module load python/3.13.5

# --- go to submit directory ---
cd "$SLURM_SUBMIT_DIR" || exit 1

# --- make output folders ---
mkdir -p logs

# --- prevent numpy/mkl/openblas oversubscribing threads (BIG speed win) ---
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# --- optional: use node-local scratch for heavy output (recommended) ---
# If your code writes lots of files, this speeds up I/O a lot.
SCRATCH_BASE="${SLURM_TMPDIR:-/tmp}"
RUNS_ROOT_SCRATCH="${SCRATCH_BASE}/diff_runs_${SLURM_JOB_ID}"
mkdir -p "$RUNS_ROOT_SCRATCH"

echo "Using runs_root on scratch: $RUNS_ROOT_SCRATCH"

# --- run ---
# bo_diff.py should be the corrected script that accepts --workers and --runs_root
# Adjust maxiter/popsize as needed.
srun -n 1 -c "$SLURM_CPUS_PER_TASK" \
  python -u bo_diff.py \
    --workers "$SLURM_CPUS_PER_TASK" \
    --runs_root "$RUNS_ROOT_SCRATCH" \
    --maxiter 30 \
    --popsize 12 \
    --seed 42 \
    --sanity_check_r

# --- copy results back to submit dir (keep job outputs) ---
DEST="diff_runs_job_${SLURM_JOB_ID}"
mkdir -p "$DEST"
cp -r "$RUNS_ROOT_SCRATCH"/* "$DEST"/ 2>/dev/null || true

echo "Copied results to: $DEST"
echo "Job finished on: $(date)"
