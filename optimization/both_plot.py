import pandas as pd
import matplotlib.pyplot as plt

# Load CSV files and convert to numeric
exp_df = pd.read_csv("week0_placebo/shellwise_skeleton_density_T000939_U000190_v.csv")
sim_df = pd.read_csv("bo_runs/run_040/DataOutput/shellwise_density/shellwise_vessel_density_t356.csv")

# Ensure numeric conversion
exp_df = exp_df.apply(pd.to_numeric, errors='coerce')
sim_df = sim_df.apply(pd.to_numeric, errors='coerce')

# Drop rows with NaN
exp_df = exp_df.dropna()
sim_df = sim_df.dropna()

# Extract columns
exp_r, exp_density = exp_df.iloc[:, 0], exp_df.iloc[:, 1]
sim_r, sim_density = sim_df.iloc[:, 0], sim_df.iloc[:, 1]

# Normalize
exp_density_norm = exp_density / exp_density.max()
sim_density_norm = sim_density / sim_density.max()

# Plot
plt.figure(figsize=(8, 5))
plt.plot(exp_r, exp_density_norm, 'o-', label="Experimental")
plt.plot(sim_r, sim_density_norm, 's--', label="Simulation ")
plt.xlim(0,5)
plt.xlabel("Radial Distance from COM(mm)")
plt.ylabel("Normalized Density")
plt.title("Normalized Shellwise Density (Baseline-week 0-placebo)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("normalized_shellwise_density_comparison_oct13_45bo.png", dpi=300)
plt.show()

