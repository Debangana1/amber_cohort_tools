analyze_synthetic_cohort.py

Generates the following from your cohort folder produced by the synthetic cohort script:

A) Cohort overview
   - Histograms of parameters
   - Pairwise scatter of parameters

B) Cohort envelopes for time evolution
   - Median + 5–95% band for tumor_size, tumor_size_free, number_vessels, necrotic fraction (if available), etc.

C) Cohort envelopes for shellwise vessel density
   - Median + 5–95% band vs radius (with interpolation onto a common radius grid)

D) Representative virtual tumors panel
   - Selects 8 runs: median-like + extremes (tumor size/vessels/necrosis) and shows:
       - the combined plot PNG (from process.py)
       - shellwise curve for each selected run

E) Parameter to phenotype mapping
   - Scatter of parameters colored by final phenotypes (final tumor volume, final vessels, final necrotic frac)

Expected cohort structure (default):
cohort_runs/
  params.csv
  cohort_manifest.jsonl
  y_t/run_000/time_evolution.csv
  shellwise/run_000/<shellwise*.csv>
  plots/run_000_Combined_plots_tumor_evolution.png
  runs/run_000/... (raw)

Usage:
python analyze_synthetic_cohort.py --cohort_root cohort_runs

python analyze_synthetic_cohort.py --cohort_root cohort_runs --shellwise_pattern "*.csv" --time_csv_name time_evolution.csv
