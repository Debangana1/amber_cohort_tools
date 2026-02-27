#!/bin/bash
#SBATCH --job-name=amber_cohort
#SBATCH --output=logs/cohort_%A_%a.out
#SBATCH --error=logs/cohort_%A_%a.err
#SBATCH --array=0-999%200
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=4G

# Adjust module for your cluster
module load python/3.13.5

# Prevent oversubscription if numpy/BLAS tries to use threads
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs

echo "Job $SLURM_ARRAY_JOB_ID, Task $SLURM_ARRAY_TASK_ID"
echo "Running in $(pwd)"

# Run one simulation for this index
python cohort_parallel.py --i ${SLURM_ARRAY_TASK_ID} --total 1000 --seed 42 --micro_min 1 --micro_max 12 --w_min 0.01 --w_max 3.0
