# run_sample.py
import sys
import os
import shutil
import subprocess
import numpy as np
import glob

# Setting
SIM_SCRIPT = "example.py"
EXPERIMENTAL_CSV = "shellwise_skeleton_density_T000939_U000190_v.csv"
CONFIG_TEMPLATE = "CONFIG_vasculature_irrad_main.txt"
RUN_DIR = "runs"
OUT_DIR = "DataOutput/shellwise_density"
os.makedirs(RUN_DIR, exist_ok=True)

# 
i = int(sys.argv[1])
np.random.seed(i)  # for reproducibility per job

# Paramter sampling
split = np.random.uniform(1, 200)
vegf = np.random.uniform(0.1, 5)
growth = np.random.uniform(0.01, 0.05)
micro = np.random.uniform(1, 5)

# running directory
run_dir = f"{RUN_DIR}/sample_{i:03d}"
os.makedirs(run_dir, exist_ok=True)
config_i = os.path.join(run_dir, f"CONFIG_ABC_{i:03d}.txt")
shutil.copy(CONFIG_TEMPLATE, config_i)

# Modify config file
with open(config_i, "r") as f:
    lines = f.readlines()
with open(config_i, "w") as f:
    for line in lines:
        line = line.replace("splitting_rate_vasculature = 20", f"splitting_rate_vasculature = {split:.3f}")
        line = line.replace("weight_vegf = 1.0", f"weight_vegf = {vegf:.3f}")
        line = line.replace("growth_speed = 0.01", f"growth_speed = {growth:.3f}")
        line = line.replace("micro_steps = 3", f"micro_steps = {int(micro)}")
        f.write(line)

# Run simulation
try:
    subprocess.run(["python", SIM_SCRIPT, config_i], cwd=run_dir, timeout=300)

    sim_csv = os.path.join(run_dir, "DataOutput/shellwise_density/shellwise_vessel_density_t336.csv")
    if not os.path.exists(sim_csv):
        raise RuntimeError("No simulation output")

    exp = np.loadtxt(EXPERIMENTAL_CSV, delimiter=",", skiprows=1)[:, 1]
    sim = np.loadtxt(sim_csv, delimiter=",", skiprows=1)[:, 1]

    # Pad/trim
    if len(sim) < len(exp): sim = np.pad(sim, (0, len(exp) - len(sim)))
    if len(sim) > len(exp): sim = sim[:len(exp)]

    loss = np.linalg.norm(sim - exp)

    with open(os.path.join(run_dir, "loss.txt"), "w") as f:
        f.write(f"{loss:.4f}\n")
        f.write(f"{split:.4f},{vegf:.4f},{growth:.4f},{int(micro)}\n")

except Exception as e:
    with open(os.path.join(run_dir, "loss.txt"), "w") as f:
        f.write("inf\n")
        f.write("error,error,error,error\n")
