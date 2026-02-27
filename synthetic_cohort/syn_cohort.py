#!/usr/bin/env python3
import os, shutil, subprocess, json, glob
import numpy as np
import pandas as pd
from scipy.stats import lognorm

# ---- calling main AMBER files
CONFIG_TEMPLATE  = "CONFIG_vasculature_irrad_main.txt"
SIM_SCRIPT       = "example.py"
AMBER_DIRNAME    = "amber"
EXTRA_FILES      = ["dummy.csv"]         
RUNS_ROOT        = "cohort_runs"

# AMBER/process.py writes outputs
TIME_NPY_KEYS = [
    "times.npy",
    "number_tumor_cells.npy",
    "number_cycling_cells.npy",
    "number_quiescent_cells.npy",
    "number_necrotic_cells.npy",
    "tumor_size.npy",
    "tumor_size_free.npy",
    "number_vessels.npy",
]
COMBINED_PLOT_REL = os.path.join("Plots", "Combined_plots_tumor_evolution.png")
SHELLWISE_DIR_REL = os.path.join("DataOutput", "shellwise_density")

#
# Lognormally fitted data
DATA = {
    "Experiment": ["E1","E2","E3","E4","E5","E6","E7"],
    "Micro_steps": [5, 10, 9, 9, 4, 8, 3],
    "Weight_Direction": [1.773344, 1.58953899, 1.19133833, 0.1456732, 1.226125, 1.728087, 0.612389],
    "Weight_VEGF": [1.492652, 0.198764, 1.909328, 0.620381, 0.691314, 0.53739415, 0.28621397],
}
DF = pd.DataFrame(DATA)

def fit_lognormal_mu_sigma(values):
    #mu, sigma for LogNormal where ln(X) ~ Normal(mu, sigma^2)
    v = np.asarray(values, dtype=float)
    if np.any(v <= 0):
        raise ValueError("Lognormal fit requires values > 0.")
    lv = np.log(v)
    mu = float(np.mean(lv))
    sigma = float(np.std(lv, ddof=1))
    return mu, sigma

# Fit 
MICRO_MU, MICRO_SIG = fit_lognormal_mu_sigma(DF["Micro_steps"].values)
WD_MU,    WD_SIG    = fit_lognormal_mu_sigma(DF["Weight_Direction"].values)
WVEGF_MU, WVEGF_SIG = fit_lognormal_mu_sigma(DF["Weight_VEGF"].values)


# Sampling from the lognormal distributions
# ----------------------------
def _trunc_lognormal_ppf(rng, mu, sigma, low, high):
    """
    Sample from LogNormal(mu, sigma) truncated to [low, high] using inverse-CDF.
    mu, sigma are the parameters of the underlying normal in log-space.
    """
    dist = lognorm(s=sigma, scale=np.exp(mu))
    Fa, Fb = dist.cdf(low), dist.cdf(high)
    u = rng.uniform(Fa, Fb)  # uniform over truncated mass
    return float(dist.ppf(u))


    ######Draw random numbers from truncated lognormal 
        #micro ~ LogNormal(MICRO_MU, MICRO_SIG) 
        #wd    ~ LogNormal(WD_MU,    WD_SIG)   
       # wvegf ~ LogNormal(WVEGF_MU, WVEGF_SIG) 
    
def sample_theta(rng,
                 micro_min=1, micro_max=12,
                 w_min=0.01, w_max=3.0):
    
    micro_cont = _trunc_lognormal_ppf(rng, MICRO_MU, MICRO_SIG, micro_min, micro_max)
    micro = int(np.rint(micro_cont))  # round to nearest int
    micro = int(np.clip(micro, micro_min, micro_max))  

    wd = _trunc_lognormal_ppf(rng, WD_MU, WD_SIG, w_min, w_max)
    wvegf = _trunc_lognormal_ppf(rng, WVEGF_MU, WVEGF_SIG, w_min, w_max)

    return micro, float(wd), float(wvegf)



# Write config 

def write_config_from_template(template_path, out_txt_path, micro_steps, weight_direction, weight_vegf):
    with open(template_path, "r") as f:
        lines = f.readlines()

    with open(out_txt_path, "w") as f:
        for line in lines:
            key_written = False
            if "micro_steps:" in line:
                f.write(f"micro_steps: {int(micro_steps)}\n")
                key_written = True
            elif "weight_direction:" in line:
                f.write(f"weight_direction: {float(weight_direction):.6f}\n")
                key_written = True
            elif "weight_vegf:" in line:
                f.write(f"weight_vegf: {float(weight_vegf):.6f}\n")
                key_written = True

            if not key_written:
                f.write(line)


# Run one simulation per folder
# ----------------------------
def run_one_sim(run_dir, micro_steps, weight_direction, weight_vegf):
    os.makedirs(run_dir, exist_ok=True)

    # copy runner script
    shutil.copy(SIM_SCRIPT, os.path.join(run_dir, SIM_SCRIPT))

    # symlink amber
    amber_link_path = os.path.join(run_dir, AMBER_DIRNAME)
    if os.path.islink(amber_link_path) or os.path.exists(amber_link_path):
        os.unlink(amber_link_path) if os.path.islink(amber_link_path) else shutil.rmtree(amber_link_path)
    os.symlink(os.path.abspath(AMBER_DIRNAME), amber_link_path)

    for fname in EXTRA_FILES:
        if os.path.exists(fname):
            shutil.copy(fname, os.path.join(run_dir, os.path.basename(fname)))

    # config naming convention (example.py expects the basename)
    config_basename = "CONFIG_SYNTH"
    config_txt_path = os.path.join(run_dir, config_basename + ".txt")
    write_config_from_template(
        CONFIG_TEMPLATE, config_txt_path,
        micro_steps=micro_steps,
        weight_direction=weight_direction,
        weight_vegf=weight_vegf
    )

    # run
    proc = subprocess.run(
        ["python", SIM_SCRIPT, config_basename],
        cwd=run_dir, capture_output=True, text=True
    )

    # logs
    with open(os.path.join(run_dir, "stdout.txt"), "w") as f: f.write(proc.stdout)
    with open(os.path.join(run_dir, "stderr.txt"), "w") as f: f.write(proc.stderr)

    return proc.returncode


# Collect cohort outputs from process.py outputs
# Copies the time evolution arrays saved by process.py into cohort output
#Also writes a single CSV time-series
def collect_time_outputs(run_dir, out_dir):
    
    src_data = os.path.join(run_dir, "DataOutput")
    os.makedirs(out_dir, exist_ok=True)

    # copy .npy files if present
    copied = []
    series = {}
    for key in TIME_NPY_KEYS:
        src = os.path.join(src_data, key)
        if os.path.exists(src):
            dst = os.path.join(out_dir, key)
            shutil.copy2(src, dst)
            copied.append(dst)
            series[key.replace(".npy","")] = np.load(src)

    # build a tidy CSV if we have times + at least one metric
    if "times" in series and len(series) >= 2:
        df = pd.DataFrame({
            "time_h": series.get("times", []),
            "number_tumor_cells": series.get("number_tumor_cells", [np.nan]*len(series["times"])),
            "number_cycling_cells": series.get("number_cycling_cells", [np.nan]*len(series["times"])),
            "number_quiescent_cells": series.get("number_quiescent_cells", [np.nan]*len(series["times"])),
            "number_necrotic_cells": series.get("number_necrotic_cells", [np.nan]*len(series["times"])),
            "tumor_size": series.get("tumor_size", [np.nan]*len(series["times"])),
            "tumor_size_free": series.get("tumor_size_free", [np.nan]*len(series["times"])),
            "number_vessels": series.get("number_vessels", [np.nan]*len(series["times"])),
        })
        csv_path = os.path.join(out_dir, "time_evolution.csv")
        df.to_csv(csv_path, index=False)
        return copied, csv_path

    return copied, None

def collect_combined_plot(run_dir, out_png_path):
    src = os.path.join(run_dir, COMBINED_PLOT_REL)
    if os.path.exists(src):
        os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
        shutil.copy2(src, out_png_path)
        return out_png_path
    return None

#Copies latest shellwise density CSV into cohort output.
# DataOutput/shellwise_density/shellwise_vessel_density_t*.csv
def collect_shellwise(run_dir, out_dir):
    
    src_dir = os.path.join(run_dir, SHELLWISE_DIR_REL)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(src_dir):
        return None, None

    csvs = sorted(glob.glob(os.path.join(src_dir, "*.csv")))
    if not csvs:
        return None, None

    latest_csv = csvs[-1]
    dst_csv = os.path.join(out_dir, os.path.basename(latest_csv))
    shutil.copy2(latest_csv, dst_csv)

    
    # (process.py uses shellwise_density_plot_t{int(t)}.png)
    pngs = sorted(glob.glob(os.path.join(src_dir, "*.png")))
    dst_png = None
    if pngs:
        latest_png = pngs[-1]
        dst_png = os.path.join(out_dir, os.path.basename(latest_png))
        shutil.copy2(latest_png, dst_png)

    return dst_csv, dst_png

# ----------------------------
# main loop for building synthetic cohort
# ----------------------------
def main(N=200, seed=42,
         micro_min=1, micro_max=12,
         w_min=0.01, w_max=3.0):

    os.makedirs(RUNS_ROOT, exist_ok=True)
    runs_dir = os.path.join(RUNS_ROOT, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    cohort_time_dir = os.path.join(RUNS_ROOT, "y_t")
    cohort_shell_dir = os.path.join(RUNS_ROOT, "shellwise")
    cohort_plot_dir = os.path.join(RUNS_ROOT, "plots")
    os.makedirs(cohort_time_dir, exist_ok=True)
    os.makedirs(cohort_shell_dir, exist_ok=True)
    os.makedirs(cohort_plot_dir, exist_ok=True)

    mani_path = os.path.join(RUNS_ROOT, "cohort_mani.jsonl")
    params_path = os.path.join(RUNS_ROOT, "params.csv")

    
    if os.path.exists(mani_path):
        os.remove(mani_path)

    rng = np.random.default_rng(seed)
    rows = []

    print("Lognormal fit parameters (from E1–E7):")
    print(f"  micro_steps:      mu={MICRO_MU:.4f}, sigma={MICRO_SIG:.4f}")
    print(f"  weight_direction: mu={WD_MU:.4f},    sigma={WD_SIG:.4f}")
    print(f"  weight_vegf:      mu={WVEGF_MU:.4f}, sigma={WVEGF_SIG:.4f}")
    print("Sampling uses rng.lognormal(mean=mu, sigma=sigma) (random draws), then clipping.\n")

    for i in range(N):
        run_id = f"run_{i:03d}"
        run_dir = os.path.join(runs_dir, run_id)

        micro, wd, wvegf = sample_theta(
            rng,
            micro_min=micro_min, micro_max=micro_max,
            w_min=w_min, w_max=w_max
        )

        theta = {"micro_steps": int(micro), "weight_direction": float(wd), "weight_vegf": float(wvegf)}

        # run
        rc = run_one_sim(run_dir, micro, wd, wvegf)

        record = {
            "run": i,
            "run_id": run_id,
            "run_dir": run_dir,
            "theta": theta,
            "returncode": rc,
            "status": "ok" if rc == 0 else "failed",
        }

        # collect outputs if success
        if rc == 0:
            # y(t)
            yt_out_dir = os.path.join(cohort_time_dir, run_id)
            copied_npy, yt_csv = collect_time_outputs(run_dir, yt_out_dir)
            record["y_t_npy"] = copied_npy
            record["y_t_csv"] = yt_csv

            # combined plot (time evolution figure from process.py)
            plot_dst = os.path.join(cohort_plot_dir, f"{run_id}_Combined_plots_tumor_evolution.png")
            record["combined_plot"] = collect_combined_plot(run_dir, plot_dst)

            # shellwise density
            shell_out_dir = os.path.join(cohort_shell_dir, run_id)
            shell_csv, shell_png = collect_shellwise(run_dir, shell_out_dir)
            record["shellwise_csv"] = shell_csv
            record["shellwise_png"] = shell_png

        # write result summary line
        with open(mani_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        rows.append({"run": i, "run_id": run_id, **theta, "status": record["status"]})

        print(f"[{i+1}/{N}] {run_id}: {record['status']}  micro={micro}  wd={wd:.3f}  vegf={wvegf:.3f}")

    pd.DataFrame(rows).to_csv(params_path, index=False)

    

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--micro_min", type=int, default=1)
    p.add_argument("--micro_max", type=int, default=12)
    p.add_argument("--w_min", type=float, default=0.01)
    p.add_argument("--w_max", type=float, default=3.0)   # set 5.0 if you want to allow up to 5
    args = p.parse_args()

    main(
        N=args.N, seed=args.seed,
        micro_min=args.micro_min, micro_max=args.micro_max,
        w_min=args.w_min, w_max=args.w_max
    )
