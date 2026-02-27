#!/usr/bin/env python3
import os, shutil, subprocess, json, time, uuid, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--maxiter", type=int, default=30, help="DE iterations (each has a population)")
parser.add_argument("--popsize", type=int, default=12, help="Population size multiplier")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--workers", type=int, default=1, help="Parallel workers for DE evaluations")
parser.add_argument("--runs_root", type=str, default="diff_runs", help="Output root folder for runs")
parser.add_argument("--python", type=str, default="python", help="Python executable to run simulation script")
parser.add_argument("--sanity_check_r", action="store_true", help="Print r-range checks for first successful sim")
args = parser.parse_args()

# Files / paths

EXPERIMENTAL_CSV = "week0_placebo/shellwise_skeleton_density_T000939_U000190_v.csv"
CONFIG_TEMPLATE  = "CONFIG_vasculature_irrad_main.txt"
SIM_SCRIPT       = "example.py"
AMBER_DIRNAME    = "amber"
EXTRA_FILES      = ["dummy.csv"]

RUNS_ROOT        = args.runs_root
SIM_DIR_REL      = os.path.join("DataOutput", "shellwise_density")
SIM_FALLBACK_CSV = "shellwise_skeleton_density_sim.csv"

#bounda
bounds = [
    (1, 12),      # micro_steps 
    (0.01, 3.0),  # weight_direction
    (0.01, 3.0),  # weight_vegf
]


def unique_run_id():
    # Unique across processes 
    return f"{os.getpid()}_{int(time.time()*1e6)}_{uuid.uuid4().hex[:8]}"

def load_curve_csv(path):
   
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        y = arr.astype(float)
        r = np.arange(len(y), dtype=float)
    else:
        r = arr[:, 0].astype(float)
        y = arr[:, -1].astype(float)
    # normalize
    m = np.max(y)
    if m > 0:
        y = y / m
    return r, y

def load_experimental(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Experimental CSV not found: {path}")
    return load_curve_csv(path)

exp_r, exp_y = load_experimental(EXPERIMENTAL_CSV)

def write_config_from_template(template_path, out_txt_path, micro_steps, weight_direction, weight_vegf):
    with open(template_path, "r") as f:
        lines = f.readlines()

    def repl_line(line: str) -> str:
        s = line.lstrip()
        if s.startswith("micro_steps:"):
            return f"micro_steps: {int(micro_steps)}\n"
        if s.startswith("weight_direction:"):
            return f"weight_direction: {float(weight_direction):.6f}\n"
        if s.startswith("weight_vegf:"):
            return f"weight_vegf: {float(weight_vegf):.6f}\n"
        return line

    with open(out_txt_path, "w") as f:
        for line in lines:
            f.write(repl_line(line))

def run_one_sim(run_dir, micro_steps, weight_direction, weight_vegf):
    """
    Creates run_dir, links amber, copies needed files, writes config, runs sim.
    """
    os.makedirs(run_dir, exist_ok=True)

    # copy simulation script
    shutil.copy(SIM_SCRIPT, os.path.join(run_dir, SIM_SCRIPT))

    # link amber 
    amber_link_path = os.path.join(run_dir, AMBER_DIRNAME)
    if os.path.islink(amber_link_path):
        os.unlink(amber_link_path)
    elif os.path.exists(amber_link_path):
        shutil.rmtree(amber_link_path)
    os.symlink(os.path.abspath(AMBER_DIRNAME), amber_link_path)

    # extra files
    for fname in EXTRA_FILES:
        if os.path.exists(fname):
            shutil.copy(fname, os.path.join(run_dir, os.path.basename(fname)))

    config_basename = "CONFIG_BAYES"
    config_txt_path = os.path.join(run_dir, config_basename + ".txt")

    write_config_from_template(
        CONFIG_TEMPLATE,
        config_txt_path,
        micro_steps=micro_steps,
        weight_direction=weight_direction,
        weight_vegf=weight_vegf
    )

    proc = subprocess.run(
        [args.python, SIM_SCRIPT, config_basename],
        cwd=run_dir,
        capture_output=True,
        text=True
    )

    # store logs per-run 
    with open(os.path.join(run_dir, "stdout.txt"), "w") as f:
        f.write(proc.stdout)
    with open(os.path.join(run_dir, "stderr.txt"), "w") as f:
        f.write(proc.stderr)

    return proc.returncode

def load_simulated_curve(run_dir):
    # preferred dir
    sim_dir = os.path.join(run_dir, SIM_DIR_REL)
    if os.path.isdir(sim_dir):
        csvs = sorted(
            [os.path.join(sim_dir, f) for f in os.listdir(sim_dir) if f.endswith(".csv")]
        )
        if csvs:
            return load_curve_csv(csvs[-1])

    # =======================================================
    fallback = os.path.join(run_dir, SIM_FALLBACK_CSV)
    if os.path.exists(fallback):
        head = open(fallback, "rb").read(200)
        skip = 1 if b"," in head else 0
        arr = np.loadtxt(fallback, delimiter=",", skiprows=skip)
        if arr.ndim == 1:
            y = arr.astype(float)
            r = np.arange(len(y), dtype=float)
        else:
            r = arr[:, 0].astype(float)
            y = arr[:, -1].astype(float)
        m = np.max(y)
        if m > 0:
            y = y / m
        return r, y

    raise FileNotFoundError("No simulation shellwise density CSV found.")

# L2 norm between normalized curves, sim interpolated onto exp_r
def curve_loss(sim_r, sim_y, exp_r, exp_y):
    # sim already normalized in loader; but keep safe
    m = np.max(sim_y)
    if m > 0:
        sim_y = sim_y / m

    sim_y_interp = np.interp(exp_r, sim_r, sim_y, left=0.0, right=0.0)
    return float(np.linalg.norm(sim_y_interp - exp_y))


_sanity_checked = False  # only for printing r-range once in main process

def objective_de(x):
    global _sanity_checked

    micro_steps = int(np.clip(int(round(x[0])), 1, 12))
    weight_direction = float(x[1])
    weight_vegf = float(x[2])

    run_id = unique_run_id()
    run_dir = os.path.join(RUNS_ROOT, f"run_{run_id}")

    rc = run_one_sim(run_dir, micro_steps, weight_direction, weight_vegf)

    if rc != 0:
        loss = 1e6
        status = "FAIL_RC"
    else:
        try:
            sim_r, sim_y = load_simulated_curve(run_dir)

            if args.sanity_check_r and (not _sanity_checked):
                # Print once in the process that hits it first
                _sanity_checked = True
                print(f"[SANITY] exp_r range: {exp_r.min()} .. {exp_r.max()} (n={len(exp_r)})")
                print(f"[SANITY] sim_r range: {sim_r.min()} .. {sim_r.max()} (n={len(sim_r)})")
                # warn if suspiciously different scale
                exp_span = float(exp_r.max() - exp_r.min())
                sim_span = float(sim_r.max() - sim_r.min())
                if exp_span > 0 and sim_span > 0:
                    ratio = max(exp_span, sim_span) / min(exp_span, sim_span)
                    if ratio > 5:
                        print("[WARNING] exp_r and sim_r spans differ a lot. Check units (mm vs bins).")

            loss = curve_loss(sim_r, sim_y, exp_r, exp_y)
            status = "OK"
        except Exception as e:
            loss = 1e6
            status = f"POSTPROC_FAIL: {type(e).__name__}"

    # per-run summary
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({
            "run_id": run_id,
            "micro_steps": micro_steps,
            "weight_direction": weight_direction,
            "weight_vegf": weight_vegf,
            "loss": float(loss),
            "status": status,
            "run_dir": run_dir
        }, f)

    # print the parameter values
    print(f"[{status}] ms={micro_steps} dir={weight_direction:.3f} vegf={weight_vegf:.3f} -> loss={loss:.6f}")

    return float(loss)

# main loop
if __name__ == "__main__":
    os.makedirs(RUNS_ROOT, exist_ok=True)
    print("Starting Differential Evolution (minimizing loss)")
    print(f"runs_root={RUNS_ROOT} workers={args.workers}")

    result = differential_evolution(
        objective_de,
        bounds=bounds,
        maxiter=args.maxiter,
        popsize=args.popsize,
        seed=args.seed,
        updating="deferred",
        workers=args.workers,
        polish=True,
        init="latinhypercube",
        strategy="best1bin",
        mutation=(0.5, 1.0),
        recombination=0.7,
        tol=0.01,
        disp=True
    )
    # Collect summaries
    rows = []
    for sj in glob.glob(os.path.join(RUNS_ROOT, "run_*", "summary.json")):
        with open(sj, "r") as f:
            rows.append(json.load(f))
    df = pd.DataFrame(rows)

    df.to_csv(os.path.join(RUNS_ROOT, "all_runs.csv"), index=False)

    # Best observed
    best_idx = int(np.argmin(df["loss"].values))
    best_row = df.iloc[best_idx]
    with open(os.path.join(RUNS_ROOT, "best.txt"), "w") as f:
        f.write(best_row.to_string())

    # Plot losse vs iteration
    losses = df["loss"].to_numpy()

    plt.figure(figsize=(7, 4))
    plt.plot(np.sort(losses), marker="o", linestyle="-", label="loss")
    plt.xlabel("Evaluation")
    plt.ylabel("Loss")
    plt.title("Differential Evolution optimization")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RUNS_ROOT, "loss_curve.png"), dpi=200)
    plt.close()
