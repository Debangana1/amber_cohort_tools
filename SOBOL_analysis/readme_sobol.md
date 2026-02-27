# AMBER Parameter Sensitivity + Loss-Based Screening (Sobol + Sweeps + SLURM)

This folder contains a reproducible workflow to:
1) **Generate parameter samples** (Sobol / Saltelli) and create per-run folders,
2) **Run AMBER simulations** (typically on SLURM as many independent jobs),
3) **Compute a loss** comparing simulated shellwise vessel density to experimental data,
4) **Perform global sensitivity analysis** (Sobol indices) and/or simpler screening (1D sweeps + Pearson correlations).

The workflow is designed for AMBER runs that produce:
`DataOutput/shellwise_density/*.csv` per run, and an experimental reference CSV of shellwise skeleton/vessel density.

---

## Repository contents

### Sobol sampling + run-folder generation
- `para_sobol.py`  
  Generates a Sobol/Saltelli sample set using **SALib**, and creates:
  - `sobol_runs/run_XXXX/`
  - `CONFIG_ABC.txt` inside each run folder (a modified copy of `CONFIG_vasculature_irrad_main.txt`)
  - `job.sh` inside each run folder (SLURM script to run `example.py CONFIG_ABC`)

- `sobol_runs.py`  
  .

### Submitting runs on SLURM
- `sobol_generator.sh`  
- `sobol_run_all.sh`  

### Sobol post-analysis (loss + Sobol indices)
- `sobol_analyse.py`  
  Post-processes all completed runs under `sobol_runs/`:
  - reads parameters back from each run’s `CONFIG_ABC.txt`
  - loads the latest `DataOutput/shellwise_density/*.csv`
  - computes a **loss** vs experimental curve (L2 norm of normalized curves after interpolation)
  - writes:
    - `sobol_loss_results.csv`
    - `sobol_sensitivity.csv` (S1, ST + confidence)
    - `sobol_s2_matrix.png` (second-order index heatmap)

- `run_sobol_analysis.sh`  
  

### One-at-a-time sweep + correlation screening
- `loss_test.py`  
  Performs a **1D sweep**: varies one parameter at a time across `NUM_POINTS`, keeps others fixed at midpoint bounds, runs AMBER, computes loss vs experimental, and saves:
  - `sweep_configs/loss_summary.csv`

- `corre_loss.py`  
  Reads `loss_summary.csv`, computes **Pearson correlation** (parameter value vs loss) for each parameter, estimates uncertainty via bootstrapping, prints a ranking, and saves:
  - `correlation_with_loss_errorbars.png`

### Random-sampling optimizer jobs (SLURM-style)
- `optimizer_four_slurm.py`  
  Runs one job index `i`, samples 4 parameters randomly, modifies a config, runs AMBER, and writes:
  - `runs/sample_XXX/loss.txt` containing loss and the sampled parameter values.