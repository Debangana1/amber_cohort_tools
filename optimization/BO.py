#!/usr/bin/env python3
import os, shutil, subprocess, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args
import argparse  

# --------------------
parser = argparse.ArgumentParser()
parser.add_argument("--n_jobs", type=int, default=1, help="Number of parallel simulations")
args = parser.parse_args()

# files path ======
EXPERIMENTAL_CSV = "week0_placebo/shellwise_skeleton_density_T000939_U000190_v.csv"  # simultation data
CONFIG_TEMPLATE  = "CONFIG_vasculature_irrad_main.txt"                      
SIM_SCRIPT       = "example.py"                                        
AMBER_DIRNAME    = "amber"                                             
EXTRA_FILES      = ["dummy.csv"]                    
RUNS_ROOT        = "bo_runs"                                          

#  sim output 
SIM_DIR_REL      = os.path.join("DataOutput", "shellwise_density")
SIM_FALLBACK_CSV = "shellwise_skeleton_density_sim.csv"

# parametrs bounds
space = [
    Integer(1, 12, name="micro_steps"),
    Real(0.01, 3.0, name="weight_direction"),
    Real(0.01,  3.0, name="weight_vegf"),
]

# load expt curve
def load_experimental(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        # single column? treat as y only, create a fake radius index
        y = arr
        r = np.arange(len(y))
    else:
        # assume first col is radius, last col is density
        r = arr[:, 0]
        y = arr[:, -1]
    # normalize to max to compare shapes robustly
    y = y / np.max(y) if np.max(y) > 0 else y
    return r, y

exp_r, exp_y = load_experimental(EXPERIMENTAL_CSV)

# ----------- write config ======
def write_config_from_template(template_path, out_txt_path, **overrides):
    with open(template_path, "r") as f:
        lines = f.readlines()
    with open(out_txt_path, "w") as f:
        for line in lines:
            key_written = False
            # replace exactly these 3 keys if the line contains them
            if "micro_steps:" in line:
                f.write(f"micro_steps: {int(overrides['micro_steps'])}\n")
                key_written = True
            elif "weight_direction:" in line:
                f.write(f"weight_direction: {overrides['weight_direction']:.6f}\n")
                key_written = True
            elif "weight_vegf:" in line:
                f.write(f"weight_vegf: {overrides['weight_vegf']:.6f}\n")
                key_written = True

            if not key_written:
                f.write(line)

#running sim i their specific folder
def run_one_sim(run_dir, micro_steps, weight_direction, weight_vegf):
    os.makedirs(run_dir, exist_ok=True)

    
    shutil.copy(SIM_SCRIPT, os.path.join(run_dir, SIM_SCRIPT))

    # redirecting to AMBER path
    amber_link_path = os.path.join(run_dir, AMBER_DIRNAME)
    if os.path.islink(amber_link_path) or os.path.exists(amber_link_path):
        # remove old link or directory if it exists
        os.unlink(amber_link_path) if os.path.islink(amber_link_path) else shutil.rmtree(amber_link_path)
    os.symlink(os.path.abspath(AMBER_DIRNAME), amber_link_path)

    
    for fname in EXTRA_FILES:
        if os.path.exists(fname):
            shutil.copy(fname, os.path.join(run_dir, os.path.basename(fname)))


    # config
    config_basename = "CONFIG_BAYES"                 # what example.py expects (no .txt in CLI)
    config_txt_path = os.path.join(run_dir, config_basename + ".txt")
    write_config_from_template(
        CONFIG_TEMPLATE, config_txt_path,
        micro_steps=micro_steps,
        weight_direction=weight_direction,
        weight_vegf=weight_vegf
    )

    # run sim 
    proc = subprocess.run(
        ["python", SIM_SCRIPT, config_basename],
        cwd=run_dir, capture_output=True, text=True
    )

    # always log stdout/stderr for debugging
    with open(os.path.join(run_dir, "stdout.txt"), "w") as f: f.write(proc.stdout)
    with open(os.path.join(run_dir, "stderr.txt"), "w") as f: f.write(proc.stderr)

    return proc.returncode

# read simulation output and compute loss 
def load_simulated_curve(run_dir):
    # preferred: latest CSV inside DataOutput/shellwise_density
    sim_dir = os.path.join(run_dir, SIM_DIR_REL)
    if os.path.isdir(sim_dir):
        csvs = sorted([os.path.join(sim_dir, f) for f in os.listdir(sim_dir) if f.endswith(".csv")])
        if csvs:
            arr = np.loadtxt(csvs[-1], delimiter=",", skiprows=1)
            r = arr[:, 0]; y = arr[:, -1]
            return r, y

    # print--------------
    fallback = os.path.join(run_dir, SIM_FALLBACK_CSV)
    if os.path.exists(fallback):
        arr = np.loadtxt(fallback, delimiter=",", skiprows=1 if b"," in open(fallback, "rb").read(100) else 0)
        if arr.ndim == 1:
            
            y = arr; r = np.arange(len(y))
        else:
            r = arr[:, 0]; y = arr[:, -1]
        return r, y

    raise FileNotFoundError("No sim CSV")

def curve_loss(sim_r, sim_y, exp_r, exp_y):
    # normalize both to max
    sim_y = sim_y / np.max(sim_y) if np.max(sim_y) > 0 else sim_y
    # align sim onto experimental radii
    sim_y_interp = np.interp(exp_r, sim_r, sim_y, left=0.0, right=0.0)
    # L2 distance over the aligned, normalized curves
    return float(np.linalg.norm(sim_y_interp - exp_y))

# BO states
run_logs = []   # (micro_steps, weight_direction, weight_vegf, loss, run_dir)

# Objective 
@use_named_args(space)
def objective(micro_steps, weight_direction, weight_vegf):
    run_idx  = len(run_logs)
    run_dir  = os.path.join(RUNS_ROOT, f"run_{run_idx:03d}")
    rc = run_one_sim(run_dir, micro_steps, weight_direction, weight_vegf)

    if rc != 0:
        print(f"Sim failed: micro_steps={micro_steps}, dir={weight_direction:.3f}, vegf={weight_vegf:.3f}")
        run_logs.append((micro_steps, weight_direction, weight_vegf, 1e6, run_dir))
        return 1e6

    try:
        sim_r, sim_y = load_simulated_curve(run_dir)
        loss = curve_loss(sim_r, sim_y, exp_r, exp_y)
        print(f"Run {run_idx:03d} → micro_steps={micro_steps}, dir={weight_direction:.3f}, vegf={weight_vegf:.3f}, loss={loss:.4f}")
    except Exception as e:
        print(f" Postproc failed in {run_dir}: {e}")
        loss = 1e6

    run_logs.append((micro_steps, weight_direction, weight_vegf, loss, run_dir))
    # log line per run
    with open(os.path.join(RUNS_ROOT, "bayes_run_summary.txt"), "a") as f:
        f.write(json.dumps({
            "run": run_idx,
            "micro_steps": int(micro_steps),
            "weight_direction": float(weight_direction),
            "weight_vegf": float(weight_vegf),
            "loss": float(loss),
            "run_dir": run_dir
        }) + "\n")

    # --- memory cleanup ---
    plt.close('all')
    import gc
    del sim_r, sim_y
    gc.collect()

    return loss

# ====== MAIN LOOP ======
if __name__ == "__main__":
    os.makedirs(RUNS_ROOT, exist_ok=True)
    print("Starting Bayesian optimization")

    result = gp_minimize(
        func=objective,
        dimensions=space,
        n_calls=100,               # you can increase to 60–100 for tighter fits
        n_initial_points=20,
        random_state=42,
        acq_func="EI",
        #n_jobs=args.n_jobs
    )

    # Save table of all runs
    df = pd.DataFrame(run_logs, columns=["micro_steps","weight_direction","weight_vegf","loss","run_dir"])
    df.to_csv(os.path.join(RUNS_ROOT, "bayes_all_runs.csv"), index=False)

    # Best
    best_idx = int(np.argmin(df["loss"].values))
    best_row = df.iloc[best_idx]
    

    with open(os.path.join(RUNS_ROOT, "bayes_best.txt"), "w") as f:
        f.write(best_row.to_string())

    # Plot loss across iterations
    plt.figure(figsize=(7,4))
    plt.plot(df["loss"].values, marker="o")
    plt.xlabel("Iteration")
    plt.ylabel("Loss (L2 on normalized shellwise density)")
    plt.title("Bayesian Optimization Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(RUNS_ROOT, "bayes_loss_summary.png"))
    plt.close()
    
