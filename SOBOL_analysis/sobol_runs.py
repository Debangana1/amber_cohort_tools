import os
import shutil
import numpy as np
from SALib.sample import saltelli

# initialization of parameters
param_ranges = {
    "splitting_rate_vasculature": [0.05, 0.2],
    "micro_steps": [2, 10],
    "radius_decrease_exponent": [0.005, 0.02],
    "weight_pressure": [0.01, 3.0],
    "growth_step_stop_threshold": [0.01, 0.03],
    "new_vessels_per_hour": [0.00008, 0.0005],
    "vegf_scalar_threshold": [0.00001, 0.001],
    "weight_direction": [0.05, 2.0],
    "weight_vegf": [0.1, 2.0],
}
param_names = list(param_ranges.keys())
bounds = [param_ranges[p] for p in param_names]

problem = {
    "num_vars": len(param_names),
    "names": param_names,
    "bounds": bounds
}

N = 64  # sample size
samples = saltelli.sample(problem, N, calc_second_order=True)  # 1280 samples


# setting up the path
BASE_CONFIG = "CONFIG_vasculature_irrad_main.txt"
EXAMPLE_SCRIPT = "example.py"
AMBER_FOLDER = "amber"
OUTPUT_DIR = "sobol_runs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# output path
for i, sample in enumerate(samples):
    run_dir = os.path.join(OUTPUT_DIR, f"run_{i:04d}")
    os.makedirs(run_dir, exist_ok=True)

    # Copy simulation files
    shutil.copy(EXAMPLE_SCRIPT, os.path.join(run_dir, EXAMPLE_SCRIPT))
    if os.path.exists(AMBER_FOLDER):
        shutil.copytree(AMBER_FOLDER, os.path.join(run_dir, AMBER_FOLDER), dirs_exist_ok=True)
    if os.path.exists("dummy.csv"):
        shutil.copy("dummy.csv", os.path.join(run_dir, "dummy.csv"))

    # Write CONFIG file to every folder
    with open(BASE_CONFIG, "r") as f:
        lines = f.readlines()
    with open(os.path.join(run_dir, "CONFIG_ABC.txt"), "w") as f:
        for line in lines:
            written = False
            for j, p in enumerate(param_names):
                key = p.lower().replace(" ", "_")
                if key in line:
                    val = sample[j]
                    f.write(f"{key}: {int(val)}\n" if p == "micro_steps" else f"{key}: {val:.6f}\n")
                    written = True
                    break
            if not written:
                f.write(line)

    # Write SLURM job script to each folder
    with open(os.path.join(run_dir, "job.sh"), "w") as f:
        f.write(f"""#!/bin/bash
#SBATCH --job-name=amber_{i}
#SBATCH --output=log.out
#SBATCH --error=log.err
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00

module purge
# Load your environment here
# e.g. module load Anaconda3 && source activate amberenv

cd $SLURM_SUBMIT_DIR
python {EXAMPLE_SCRIPT} CONFIG_ABC
""")

print("All simulation folders and job scripts are prepared.")
