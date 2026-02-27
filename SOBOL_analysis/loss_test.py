import os
import shutil
import numpy as np
import subprocess
import pandas as pd

# file to every path
BASE_CONFIG = "CONFIG_vasculature_irrad_main.txt"
PARAM_FILE = "para_range.txt"
EXAMPLE_SCRIPT = "example.py"
AMBER_FOLDER = "amber"
EXP_CSV = "/Users/debangana/Documents/opti_sept2/shellwise_skeleton_density_T000939_U000190_v.csv"
OUTPUT_DIR = "sweep_configs"
NUM_POINTS = 5

# load experimental data
exp = np.loadtxt(EXP_CSV, delimiter=",", skiprows=1)
exp_r, exp_y = exp[:, 0], exp[:, 1]
exp_y_n = exp_y / np.max(exp_y) if np.max(exp_y) > 0 else exp_y

# parameter bounds
param_ranges = {
    "splitting_rate_vasculature": [0.05, 0.2],
    "micro_steps": [2, 10],
    "radius_decrease_exponent": [0.005, 0.02],
    "weight_pressure": [0.01, 3.0],
    "growth_step_stop_threshold": [0.01, 0.03],
    "new_vessels_per_hour": [0.00008, 0.0005],
    "vegf_scalar_threshold": [0.00001, 0.001],
    "weight_direction": [0.05, 2.0],
    "weight_vegf": [0.1, 2.0]
}

fixed_values = {p: np.mean(b) for p, b in param_ranges.items()}

os.makedirs(OUTPUT_DIR, exist_ok=True)
summary_rows = []

# mail loop
for param_name, (low, high) in param_ranges.items():
    values = np.linspace(low, high, NUM_POINTS)

    for idx, val in enumerate(values):
        folder_name = f"{param_name.replace(' ', '_')}_{idx:02d}"
        run_dir = os.path.join(OUTPUT_DIR, folder_name)
        os.makedirs(run_dir, exist_ok=True)

        # copying simulation files
        shutil.copy(EXAMPLE_SCRIPT, os.path.join(run_dir, EXAMPLE_SCRIPT))
        if os.path.exists(AMBER_FOLDER):
            shutil.copytree(AMBER_FOLDER, os.path.join(run_dir, AMBER_FOLDER), dirs_exist_ok=True)
        # copy the dummy file
        DUMMY_CSV = "dummy.csv"
        if os.path.exists(DUMMY_CSV):
            shutil.copy(DUMMY_CSV, os.path.join(run_dir, "dummy.csv"))
        else:
            print(f"⚠️ Warning: '{DUMMY_CSV}' not found in the main directory.")

        # Generate config
        config_path_txt = os.path.join(run_dir, "CONFIG_ABC.txt")
        config_name = "CONFIG_ABC"  # Passed to example.py (no .txt)
        with open(BASE_CONFIG, "r") as f:
            lines = f.readlines()
        with open(config_path_txt, "w") as f:
            for line in lines:
                written = False
                for p in param_ranges:
                    key = p.lower().replace(" ", "_")
                    if key in line:
                        val_to_use = val if p == param_name else fixed_values[p]
                
                        # Only "micro_steps" is written as int
                        if p == "micro_steps":
                            f.write(f"{key}: {int(val_to_use)}\n")
                        else:
                            f.write(f"{key}: {val_to_use:.6f}\n")
                
                        written = True
                        break
                if not written:
                    f.write(line)

        # Run simulation
        try:
            result = subprocess.run(["python", EXAMPLE_SCRIPT, config_name],
                                    cwd=run_dir,
                                    capture_output=True,
                                    text=True)

            sim_csvs = []
            dataout_dir = os.path.join(run_dir, "DataOutput/shellwise_density")
            if os.path.exists(dataout_dir):
                sim_csvs = sorted([os.path.join(dataout_dir, f) for f in os.listdir(dataout_dir) if f.endswith(".csv")])

            if not sim_csvs:
                raise RuntimeError("No simulation CSV found")

            sim_data = np.loadtxt(sim_csvs[-1], delimiter=",", skiprows=1)
            r_sim, y_sim = sim_data[:, 0], sim_data[:, 1]
            y_sim_interp = np.interp(exp_r, r_sim, y_sim, left=0, right=0)
            y_sim_n = y_sim_interp / np.max(y_sim_interp) if np.max(y_sim_interp) > 0 else y_sim_interp

            # Compute loss
            loss = float(np.linalg.norm(y_sim_n - exp_y_n))
            summary_rows.append([param_name, val, loss])
            print(f"{folder_name} → {param_name}={val:.3f}, loss={loss:.4f}")

        except Exception as e:
            print(f"xxxxxx {folder_name} failed: {e}")
            summary_rows.append([param_name, val, float('inf')])

# saving in data file
summary_df = pd.DataFrame(summary_rows, columns=["parameter", "value", "loss"])
summary_df.to_csv(os.path.join(OUTPUT_DIR, "loss_summary.csv"), index=False)

