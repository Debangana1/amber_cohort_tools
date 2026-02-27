import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from SALib.analyze import sobol

# the 9 parameters that we are tuning
param_names = [
    "splitting_rate_vasculature", "micro_steps", "radius_decrease_exponent",
    "weight_pressure", "growth_step_stop_threshold", "new_vessels_per_hour",
    "vegf_scalar_threshold", "weight_direction", "weight_vegf"
]

# For Sobol analyze, only names and num_vars are needed (bounds not required here)
problem = {
    "num_vars": len(param_names),
    "names": param_names
}

#EXPT data
EXP_CSV = "shellwise_skeleton_density_T000939_U000190_v.csv"
exp = np.loadtxt(EXP_CSV, delimiter=",", skiprows=1)
exp_r, exp_y = exp[:, 0], exp[:, 1]
exp_y_n = exp_y / np.max(exp_y) if np.max(exp_y) > 0 else exp_y

# Loop fop the simulation run
results = []

# number of runs = number of folders created earlier
NUM_RUNS = len([d for d in os.listdir("sobol_runs") if d.startswith("run_")])

for i in range(NUM_RUNS):
    run_dir = f"sobol_runs/run_{i:04d}"
    config_file = os.path.join(run_dir, "CONFIG_ABC.txt")

    # --- read params from CONFIG ---
    run_params = {}
    with open(config_file, "r") as f:
        for line in f:
            for p in param_names:
                if line.lower().startswith(p.lower()):
                    val = float(line.split(":")[1].strip())
                    run_params[p] = val

    # --- calculate loss from sim output ---
    try:
        sim_dir = os.path.join(run_dir, "DataOutput/shellwise_density")
        sim_csvs = sorted([os.path.join(sim_dir, f) for f in os.listdir(sim_dir) if f.endswith(".csv")])
        if not sim_csvs:
            raise RuntimeError("Missing simulation CSV")

        sim = np.loadtxt(sim_csvs[-1], delimiter=",", skiprows=1)
        r_sim, y_sim = sim[:, 0], sim[:, 1]

        # interpolate to match experimental r-values
        y_sim_interp = np.interp(exp_r, r_sim, y_sim, left=0, right=0)
        y_sim_n = y_sim_interp / np.max(y_sim_interp) if np.max(y_sim_interp) > 0 else y_sim_interp

        loss = float(np.linalg.norm(y_sim_n - exp_y_n))
    except Exception as e:
        print(f"Run {i} failed: {e}")
        loss = np.nan

    # --- store results (params + loss) ---
    row = [run_params.get(p, np.nan) for p in param_names] + [loss]
    results.append(row)


results_df = pd.DataFrame(results, columns=param_names + ["loss"])
results_df.to_csv("sobol_loss_results.csv", index=False)


# sensitivity analyisi

valid = ~np.isnan(results_df["loss"])
sobol_result = sobol.analyze(problem, results_df["loss"][valid].values, calc_second_order=True)

# save S1, ST indices
sens_df = pd.DataFrame({
    "Parameter": param_names,
    "S1": sobol_result["S1"],
    "S1_conf": sobol_result["S1_conf"],
    "ST": sobol_result["ST"],
    "ST_conf": sobol_result["ST_conf"]
})
sens_df.to_csv("sobol_sensitivity.csv", index=False)

# plot pairwise S2
plt.figure(figsize=(10, 8))
s2_df = pd.DataFrame(sobol_result["S2"], index=param_names, columns=param_names)
sns.heatmap(s2_df, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Second-Order Sobol Indices (S2)")
plt.tight_layout()
plt.savefig("sobol_s2_matrix.png")
plt.close()