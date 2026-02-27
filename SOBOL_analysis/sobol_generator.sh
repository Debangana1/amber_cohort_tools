#!/bin/bash
#SBATCH --job-name=sobol_generator
#SBATCH --output=sobol_generator.out
#SBATCH --error=sobol_generator.err
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00

module purge
# Load Python 3.13 or your default Python module (adjust if needed)
module load python/3.13.5

# Navigate to the script directory (replace with your actual path if needed)
cd $SLURM_SUBMIT_DIR

# Run your script
python para_sobol.py
