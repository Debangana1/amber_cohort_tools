#!/bin/bash
#SBATCH --job-name=sobol_analysis
#SBATCH --output=sobol_analysis.out
#SBATCH --error=sobol_analysis.err
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00

# Optional: Load Python if needed
# module load python/3.13.5

# Print some info
echo "Running Sobol post-analysis on $(hostname)"
echo "Starting at $(date)"

# Run your Python script
python sobol_analysis.py

echo "Finished at $(date)"
