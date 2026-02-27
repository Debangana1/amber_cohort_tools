import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# ---- loading the loss summary file--------
df = pd.read_csv("loss_summary.csv")  # Make sure this file is in the same directory

# ----------------------
parameter_names = df['parameter'].unique()

# Store correlation results with bootstrap error
correlation_results = []

for param in parameter_names:
    subset = df[df['parameter'] == param]
    values = subset['value'].values
    losses = subset['loss'].values

    if len(values) > 1 and len(set(values)) > 1:
        corr, _ = pearsonr(values, losses)

        # Bootstrap to estimate standard deviation of correlation
        boot_corrs = []
        for _ in range(1000):  # number of bootstrap samples
            indices = np.random.choice(len(values), size=len(values), replace=True)
            sample_corr, _ = pearsonr(values[indices], losses[indices])
            boot_corrs.append(sample_corr)

        std_err = np.std(boot_corrs)
        correlation_results.append((param, corr, std_err))

# --- Sort by absolute correlation value----
correlation_results.sort(key=lambda x: abs(x[1]), reverse=True)

# ----- Print Ranked Correlations ------
print("\n Pearson Correlation of Parameters with Loss:")
for param, corr, err in correlation_results:
    print(f"{param:35s} → Correlation: {corr:+.4f} ± {err:.4f}")

# === Plot with error bars ===
params = [x[0] for x in correlation_results]
corrs = [x[1] for x in correlation_results]
errors = [x[2] for x in correlation_results]

plt.figure(figsize=(10, 5))
bars = plt.bar(params, corrs, yerr=errors, capsize=5, color='skyblue', edgecolor='black')
plt.axhline(0, color='gray', linestyle='--')
plt.xticks(rotation=45, ha='right')
plt.ylabel("Pearson Correlation with Loss")
plt.title("Correlation of Parameters with Loss (with Error Bars)")
plt.tight_layout()
plt.savefig("correlation_with_loss_errorbars.png")
plt.show()
