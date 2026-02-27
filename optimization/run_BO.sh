#!/bin/bash
#SBATCH --job-name=bayes_opt
#SBATCH --output=bayes_opt_%j.out
#SBATCH --error=bayes_opt_%j.err
#SBATCH --partition=normal         # or shared-cpu / bigmem depending on cluster
#SBATCH --cpus-per-task=8          # adjust based on simulation requirements
#SBATCH --time=120:00:00            # walltime (24 hours here)
#SBATCH --mail-type=ALL            # optional email notifications

echo "Job started on: $(date)"
echo "Running on node: $(hostname)"
echo "Using $SLURM_CPUS_PER_TASK CPU cores"

# Load Python if needed (adjust to your cluster module system)
# module load python/3.13.5   # example, check with `module avail`
module load python/3.13.5
# Go to the directory where you submitted the job
cd $SLURM_SUBMIT_DIR

# Run the Bayesian Optimization script
python BO.py

echo "Job finished on: $(date)"
