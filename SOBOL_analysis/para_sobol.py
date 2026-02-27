
# Save this file as para_sobol.py
# It generates run directories with CONFIG_ABC.txt and job.sh in each

import os
import shutil
import numpy as np
from SALib.sample import saltelli

# --- PARAMETERS ---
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

N = 64  # Will generate ~1280 samples
samples = saltelli.sample(problem, N, calc_second_order=True)
print(f"🔧 Preparing {len(samples)} SLURM jobs...")

BASE_CONFIG = "CONFIG_vasculature_irrad_main.txt"
EXAMPLE_SCRIPT = "example.py"
AMBER_FOLDER = "amber"
DUMMY_CSV = "dummy.csv"
OUTPUT_DIR = "sobol_runs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

for i, sample in enumerate(samples):
    run_dir = os.path.join(OUTPUT_DIR, f"run_{i:04d}")
    os.makedirs(run_dir, exist_ok=True)

    shutil.copy(EXAMPLE_SCRIPT, os.path.join(run_dir, EXAMPLE_SCRIPT))
    shutil.copy(BASE_CONFIG, os.path.join(run_dir, "CONFIG_ABC.txt"))
    if os.path.exists(AMBER_FOLDER):
        shutil.copytree(AMBER_FOLDER, os.path.join(run_dir, AMBER_FOLDER), dirs_exist_ok=True)
    if os.path.exists(DUMMY_CSV):
        shutil.copy(DUMMY_CSV, os.path.join(run_dir, "dummy.csv"))

    # Overwrite parameters in CONFIG_ABC.txt
    config_path = os.path.join(run_dir, "CONFIG_ABC.txt")
    with open(config_path, "r") as f:
        lines = f.readlines()
    with open(config_path, "w") as f:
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

    # Create job.sh for SLURM
    job_script = os.path.join(run_dir, "job.sh")
    with open(job_script, "w") as f:
        f.write(f"""#!/bin/bash
#SBATCH --job-name=amber_{i}
#SBATCH --output=log.out
#SBATCH --error=log.err
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00

cd $SLURM_SUBMIT_DIR

/apps/lib-osver/python/3.13.5/bin/python {EXAMPLE_SCRIPT} CONFIG_ABC
""")
