# Synthetic Cohort Generation + Analysis (AMBER)

This repository contains scripts to (1) generate a **synthetic cohort** of AMBER tumor–vasculature simulations by sampling model parameters from fitted lognormal distributions, (2) run AMBER per-sample, and (3) summarize/analyze cohort outputs (time series + shellwise density + representative runs).

The focus is on **reproducible cohort creation**: every run stores its sampled parameters, config, logs, and collected outputs in a standardized folder structure.

---



### Cohort generation
- `syn_cohort.py`  
  Runs **N simulations sequentially** and writes:
  - `cohort_runs/cohort_mani.jsonl` (one JSON record per run)
  - `cohort_runs/params.csv` (tabular parameters + status)
  - `cohort_runs/runs/run_XXX/` (per-run folder containing configs, logs, and collected results)

- `cohort_parallel.py`  
  Runs **a single simulation index** `--i` (designed for SLURM job arrays / parallel execution) and writes:
  - `cohort_runs/mani_parts/run_XXX.json` (one JSON file per run)
  - `cohort_runs/mani_parts/run_XXX.params.json` (per-run params record)
  - `cohort_runs/runs/run_XXX/` (per-run folder)

- `merge_cohort_parallel.py`  
  Merges `cohort_runs/mani_parts/run_*.json` into:
  - `cohort_runs/cohort_mani.jsonl`
  - `cohort_runs/params.csv`

### Post-processing / analysis
- `analyse_cohort.py`  
  Reads `cohort_runs/params.csv` + per-run outputs and produces cohort-level summary figures under:
  - `cohort_runs/summary_figures/`
    - `A_overview/` parameter histograms + pairwise scatter
    - `B_time_envelopes/` median + quantile envelopes for time metrics
    - `C_shellwise_envelopes/` shellwise density envelopes + sample curves
    - `D_representatives/` a panel of representative “virtual tumors”
    - `E_param_pheno_mapping/` phenotypes table + parameter→phenotype maps

- `params_from_cohort_mani.py`  
  Convenience script to regenerate `params.csv` from `cohort_mani.jsonl` (useful if the CSV is missing).

- `make3Dtumor.py`  
  Builds a 3D visualization (scatter-style) based on the final tumor size per run:
  - outputs an image like `final_tumor_size_3D.png`
  - can optionally filter to only successful runs (`--only_ok`)

### Helper shell script
- `cohort.sh`  
  A convenience wrapper to run `syn_cohort.py` and log output to `logs/` (see “Quickstart”). :contentReference[oaicite:0]{index=0}

---

## Requirements

### Python
Recommended: Python 3.9 (or a cluster module as configured on your system).  
Core dependencies:
- numpy
- pandas
- matplotlib
- scipy (used in `syn_cohort.py` for truncated lognormal sampling)

### AMBER code + example entrypoint
These scripts assume each run folder contains:
- `example.py` (the simulation driver, copied per run)
- `amber/` package directory (symlinked into each run)

and that `example.py` can be executed as:
```bash
python example.py CONFIG_SYNTH.txt
