import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load your Sobol results
df = pd.read_csv("sobol_sensitivity.csv")

# Sort by total order (ST) to highlight most important
df_sorted = df.sort_values("ST", ascending=False)

# Plot S1 and ST as side-by-side bars
plt.figure(figsize=(10, 6))
bar_width = 0.4
x = range(len(df_sorted))

#plt.bar(x, df_sorted["S1"], width=bar_width, label="First Order (S1)")
plt.bar([i + bar_width for i in x], df_sorted["ST"], width=bar_width, label="Total Order (ST)")

#plt.xticks([i + bar_width / 2 for i in x], df_sorted["Parameter"], rotation=45, ha='right')
#plt.ylabel("Sobol Index")
#plt.title("First-Order and Total-Order Sobol Indices")
#plt.legend()
#plt.tight_layout()
#plt.savefig("sobol_S1_ST_bars.png")
#plt.show()

plt.xticks([i + bar_width / 2 for i in x], df_sorted["Parameter"], color='darkblue', rotation=45, ha='right')
plt.ylabel("Sobol Index")
plt.title("Total-Order Sobol Indices")
plt.legend()
plt.tight_layout()
plt.savefig("sobol_ST_bars.png")
plt.show()

# Prepare heatmap table
#df_table = df[["Parameter", "S1", "ST"]].set_index("Parameter")
df_table = df[["Parameter","ST"]].set_index("Parameter")
plt.figure(figsize=(8, 4))
sns.heatmap(df_table, annot=True, cmap="YlGnBu", fmt=".2f", cbar=True)
plt.title("Sobol ST Indices Heatmap")
plt.tight_layout()
plt.savefig("sobol_ST_heatmap.png")
plt.show()
