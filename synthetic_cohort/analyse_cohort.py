#!/usr/bin/env python3


import argparse
import json
import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def read_mani(mani_path: Path) -> List[dict]:
    rows = []
    with open(mani_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_time_series(time_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(time_csv)
    # normalize time column name to 'time_h'
    cols_lower = {c.lower(): c for c in df.columns}
    if "time_h" not in df.columns:
        if "time" in cols_lower:
            df = df.rename(columns={cols_lower["time"]: "time_h"})
        elif "t" in cols_lower:
            df = df.rename(columns={cols_lower["t"]: "time_h"})
        elif "hours" in cols_lower:
            df = df.rename(columns={cols_lower["hours"]: "time_h"})
        else:
            raise ValueError(f"No time column found in {time_csv}. Columns={list(df.columns)}")
    return df


def find_time_csv(cohort_root: Path, run_id: str, time_csv_name: str) -> Optional[Path]:
    p = cohort_root / "y_t" / run_id / time_csv_name
    if p.exists():
        return p
    # search under y_t/run_id
    hits = list((cohort_root / "y_t" / run_id).glob("*.csv"))
    return hits[0] if hits else None


def find_combined_plot(cohort_root: Path, run_id: str) -> Optional[Path]:
    p = cohort_root / "plots" / f"{run_id}_Combined_plots_tumor_evolution.png"
    return p if p.exists() else None


def find_shellwise_csv(cohort_root: Path, run_id: str, pattern: str) -> Optional[Path]:
    # expects shellwise/run_id/*.csv
    d = cohort_root / "shellwise" / run_id
    if not d.exists():
        return None
    csvs = sorted(d.glob(pattern))
    if not csvs:
        csvs = sorted(d.glob("*.csv"))
    return csvs[-1] if csvs else None


def read_shellwise(shell_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    
    #Reads shellwise density CSV.
    
    arr = np.loadtxt(shell_csv, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        y = arr.astype(float)
        r = np.arange(len(y), dtype=float)
    else:
        r = arr[:, 0].astype(float)
        y = arr[:, -1].astype(float)
    return r, y


def interp_to_grid(x: np.ndarray, y: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    # safe interpolation; outside range
    return np.interp(x_grid, x, y, left=0.0, right=0.0)


def quantile_band(values_2d: np.ndarray, qlo=0.05, qhi=0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    values_2d: shape (n_runs, n_points)
    returns: median, qlo, qhi along axis=0
    """
    med = np.nanmedian(values_2d, axis=0)
    lo = np.nanquantile(values_2d, qlo, axis=0)
    hi = np.nanquantile(values_2d, qhi, axis=0)
    return med, lo, hi



# 1) Cohort overview
# -------------------------
def plot_cohort_overview(params: pd.DataFrame, outdir: Path) -> None:
    ensure_dir(outdir)

    # Histograms
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["micro_steps", "weight_direction", "weight_vegf"]):
        ax.hist(params[col].dropna().values, bins=20)
        ax.set_title(f"Histogram: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("count")
        ax.grid(False)   # turn off grid for this subplot
    plt.tight_layout()
    fig.savefig(outdir / "A1_parameter_histograms.png", dpi=150)
    plt.close(fig)

    # Pairwise scatter
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].scatter(params["micro_steps"], params["weight_direction"], s=18)
    axes[1].scatter(params["micro_steps"], params["weight_vegf"], s=18)
    axes[2].scatter(params["weight_direction"], params["weight_vegf"], s=18)

    axes[0].set_xlabel("micro_steps");      axes[0].set_ylabel("weight_direction")
    axes[1].set_xlabel("micro_steps");      axes[1].set_ylabel("weight_vegf")
    axes[2].set_xlabel("weight_direction"); axes[2].set_ylabel("weight_vegf")

    for ax in axes:
        ax.grid(False)   # turn off grid for each subplot

    plt.tight_layout()
    fig.savefig(outdir / "A2_parameter_pairwise_scatter.png", dpi=150)
    plt.close(fig)




# B) Cohort envelopes for time evolution
# ---------------------------------------------------
def build_time_matrix(
    cohort_root: Path,
    run_ids: List[str],
    time_csv_name: str,
    metrics: List[str],
    time_grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    
    # collect per-run dfs
    dfs = {}
    for rid in run_ids:
        p = find_time_csv(cohort_root, rid, time_csv_name)
        if p is None:
            continue
        try:
            df = load_time_series(p)
            dfs[rid] = df
        except Exception:
            continue

    if not dfs:
        raise FileNotFoundError("No time evolution CSV")

    # define common time grid
    if time_grid is None:
        # use union of all time points
        all_t = np.unique(np.concatenate([d["time_h"].to_numpy() for d in dfs.values()]))
        all_t = np.sort(all_t)
        time_grid = all_t

    metric_to_matrix = {}
    for m in metrics:
        mat = np.full((len(run_ids), len(time_grid)), np.nan, dtype=float)
        for i, rid in enumerate(run_ids):
            if rid not in dfs:
                continue
            df = dfs[rid]
            if m not in df.columns:
                continue
            t = df["time_h"].to_numpy(dtype=float)
            y = df[m].to_numpy(dtype=float)
            mat[i, :] = np.interp(time_grid, t, y, left=np.nan, right=np.nan)
        metric_to_matrix[m] = mat

    return time_grid, metric_to_matrix


def plot_time_envelopes(time_grid: np.ndarray, metric_to_matrix: Dict[str, np.ndarray], outdir: Path) -> pd.DataFrame:
    ensure_dir(outdir)

    # save summary phenotypes 
    summary = {}
    for m, mat in metric_to_matrix.items():
        med, lo, hi = quantile_band(mat)
        fig = plt.figure(figsize=(7, 4))
        plt.fill_between(time_grid, lo, hi, alpha=0.25)
        plt.plot(time_grid, med, linewidth=2)
        plt.xlabel("Time [h]")
        plt.ylabel(m)
        plt.title(f"Cohort envelope: {m} (median, 5–95%)")
        plt.grid(True)
        plt.tight_layout()
        fig.savefig(outdir / f"B_envelope_{m}.png", dpi=150)
        plt.close(fig)

        # final phenotype (median of final across runs)
        final_vals = mat[:, -1]
        summary[f"final_{m}_median"] = np.nanmedian(final_vals)
        summary[f"final_{m}_q05"] = np.nanquantile(final_vals, 0.05)
        summary[f"final_{m}_q95"] = np.nanquantile(final_vals, 0.95)

    return pd.DataFrame([summary])



# C) Cohort envelopes for shellwise vessel density
# ----------------------------------------------------------------
def build_shellwise_matrix(
    cohort_root: Path,
    run_ids: List[str],
    shellwise_pattern: str,
    radius_grid: Optional[np.ndarray] = None,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    
      #radius grid, Y: shape (n_runs, len(radius_grid)) interpolated shellwise density
    
    curves = {}
    for rid in run_ids:
        p = find_shellwise_csv(cohort_root, rid, shellwise_pattern)
        if p is None:
            continue
        try:
            r, y = read_shellwise(p)
            if normalize and np.nanmax(y) > 0:
                y = y / np.nanmax(y)
            curves[rid] = (r, y)
        except Exception:
            continue

    if not curves:
        raise FileNotFoundError("No shellwise CSVs found/parsed.")

    if radius_grid is None:
        # choose a stable grid: take the longest radius vector among runs
        rid_best = max(curves.keys(), key=lambda k: len(curves[k][0]))
        radius_grid = np.array(curves[rid_best][0], dtype=float)

    Y = np.full((len(run_ids), len(radius_grid)), np.nan, dtype=float)
    for i, rid in enumerate(run_ids):
        if rid not in curves:
            continue
        r, y = curves[rid]
        Y[i, :] = interp_to_grid(r, y, radius_grid)
    return radius_grid, Y


def plot_shellwise_envelope(radius_grid: np.ndarray, Y: np.ndarray, outdir: Path) -> None:
    ensure_dir(outdir)
    med, lo, hi = quantile_band(Y)

    fig = plt.figure(figsize=(7, 4))
    plt.fill_between(radius_grid, lo, hi, alpha=0.25)
    plt.plot(radius_grid, med, linewidth=2)
    plt.xlabel("Radius (mm)")
    plt.ylabel("Normalized shellwise density")
    #plt.title("Shellwise vessel density envelope (median, 5–95%)")
    plt.grid(True)
    plt.xlim(0, 6)   # time from 0 to 200 h
    plt.ylim(0, 1)
    plt.tight_layout()
    fig.savefig(outdir / "C_shellwise_envelope.png", dpi=150)
    plt.close(fig)

    # Optional: show a handful of individual curves
    fig = plt.figure(figsize=(7, 4))
    idx = np.linspace(0, Y.shape[0] - 1, num=min(12, Y.shape[0]), dtype=int)
    for k in idx:
        plt.plot(radius_grid, Y[k, :], alpha=0.5)
    #plt.plot(radius_grid, linewidth=2)
    plt.xlabel("Radius")
    plt.ylabel("Normalized shellwise density")
    plt.title("Shellwise density: sample curves")
    plt.grid(True)
    plt.tight_layout()
    plt.xlim(0, 6)   # time from 0 to 200 h
    plt.xlim(0, 6)
    plt.ylim(0, 1)
    fig.savefig(outdir / "C_shellwise_sample_curves.png", dpi=150)
    plt.close(fig)



# D) Representative virtual tumors panel
# -------------------------


def choose_representatives(phenos: pd.DataFrame, k: int = 8) -> List[str]:
    
    #Select representative run_ids using final phenotypes.
    #median-like (closest to median final_tumor_size and final_number_vessels)
    #top/bottom final_tumor_size, top/bottom final_number_vessels
      
    df = phenos.dropna(subset=["run_id"]).copy()
    chosen = []

    def add(rid):
        if rid and rid not in chosen:
            chosen.append(rid)

    # median-like
    for cols in [["final_tumor_size", "final_number_vessels"], ["final_tumor_size"], ["final_number_vessels"]]:
        if all(c in df.columns for c in cols):
            med = df[cols].median(numeric_only=True)
            dist = np.zeros(len(df))
            for c in cols:
                dist += (df[c] - med[c]) ** 2
            rid = df.iloc[int(np.nanargmin(dist))]["run_id"]
            add(rid)
            break

    # extremes
    if "final_tumor_size" in df.columns:
        add(df.sort_values("final_tumor_size").iloc[0]["run_id"])
        add(df.sort_values("final_tumor_size").iloc[-1]["run_id"])
    if "final_number_vessels" in df.columns:
        add(df.sort_values("final_number_vessels").iloc[0]["run_id"])
        add(df.sort_values("final_number_vessels").iloc[-1]["run_id"])

    if "final_necrotic_fraction" in df.columns:
        add(df.sort_values("final_necrotic_fraction").iloc[0]["run_id"])
        add(df.sort_values("final_necrotic_fraction").iloc[-1]["run_id"])

    # fill
    for rid in df["run_id"].tolist():
        if len(chosen) >= k:
            break
        add(rid)

    return chosen[:k]


def panel_representatives(
    cohort_root: Path,
    run_ids: List[str],
    shellwise_pattern: str,
    outdir: Path,
) -> None:
    ensure_dir(outdir)

    n = len(run_ids)
    fig = plt.figure(figsize=(14, 2.6 * n))
    gs = fig.add_gridspec(nrows=n, ncols=2, width_ratios=[1.2, 1.0])

    for i, rid in enumerate(run_ids):
        # left: combined plot image
        ax_img = fig.add_subplot(gs[i, 0])
        img_path = find_combined_plot(cohort_root, rid)
        ax_img.set_axis_off()
        ax_img.set_title(rid, loc="left")
        if img_path and img_path.exists():
            img = plt.imread(str(img_path))
            ax_img.imshow(img)
        else:
            ax_img.text(0.5, 0.5, f"Missing plot for {rid}", ha="center", va="center")

        # right: shellwise curve
        ax = fig.add_subplot(gs[i, 1])
        shell_csv = find_shellwise_csv(cohort_root, rid, shellwise_pattern)
        if shell_csv and shell_csv.exists():
            r, y = read_shellwise(shell_csv)
            if np.nanmax(y) > 0:
                y = y / np.nanmax(y)
            ax.plot(r, y)
            ax.set_xlabel("Radius")
            ax.set_ylabel("Norm density")
            ax.grid(True)
        else:
            ax.text(0.5, 0.5, "Missing shellwise", ha="center", va="center")
            ax.set_axis_off()

    plt.tight_layout()
    fig.savefig(outdir / "D_representative_virtual_tumors_panel.png", dpi=150)
    plt.close(fig)



# E) Parameter to phenotype mapping
# ---------------------------------------
def compute_per_run_phenotypes(
    cohort_root: Path,
    run_ids: List[str],
    time_csv_name: str,
) -> pd.DataFrame:
    rows = []
    for rid in run_ids:
        p = find_time_csv(cohort_root, rid, time_csv_name)
        if p is None:
            continue
        try:
            df = load_time_series(p)
        except Exception:
            continue

        row = {"run_id": rid}
        # final values if present
        for col in [
            "tumor_size",
            "tumor_size_free",
            "number_vessels",
            "number_necrotic_cells",
            "number_tumor_cells",
        ]:
            if col in df.columns:
                row[f"final_{col}"] = float(df[col].to_numpy()[-1])

        # derived necrotic fraction if wanted
        if "number_necrotic_cells" in df.columns and "number_tumor_cells" in df.columns:
            denom = float(df["number_tumor_cells"].to_numpy()[-1])
            num = float(df["number_necrotic_cells"].to_numpy()[-1])
            row["final_necrotic_fraction"] = (num / denom) if denom > 0 else np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def plot_param_to_pheno(params: pd.DataFrame, phenos: pd.DataFrame, outdir: Path) -> None:
    ensure_dir(outdir)
    df = params.merge(phenos, on="run_id", how="left")

    # choose phenotypes to color by
    pheno_cols = [c for c in df.columns if c.startswith("final_")]
    key_pairs = [
        ("weight_direction", "weight_vegf"),
        ("micro_steps", "weight_direction"),
        ("micro_steps", "weight_vegf"),
    ]

    for ph in pheno_cols:
        for xcol, ycol in key_pairs:
            if xcol not in df.columns or ycol not in df.columns:
                continue
            fig = plt.figure(figsize=(6, 5))
            sc = plt.scatter(df[xcol], df[ycol], c=df[ph], s=22)
            plt.xlabel(xcol); plt.ylabel(ycol)
            plt.title(f"{xcol} vs {ycol} colored by {ph}")
            plt.grid(True)
            cb = plt.colorbar(sc)
            cb.set_label(ph)
            plt.tight_layout()
            fig.savefig(outdir / f"E_map_{xcol}_vs_{ycol}_by_{ph}.png", dpi=150)
            plt.close(fig)

    # also save merged table
    df.to_csv(outdir / "E_params_plus_phenotypes.csv", index=False)


# -------------------------
# Main Loop
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort_root", type=str, default="cohort_runs")
    ap.add_argument("--time_csv_name", type=str, default="time_evolution.csv")
    ap.add_argument("--shellwise_pattern", type=str, default="*.csv")
    ap.add_argument("--n_representatives", type=int, default=8)
    args = ap.parse_args()

    cohort_root = Path(args.cohort_root)
    outdir = cohort_root / "summary_figures"
    ensure_dir(outdir)

    params_path = cohort_root / "params.csv"
    mani_path = cohort_root / "cohort_mani.jsonl"

    if not params_path.exists():
        raise FileNotFoundError(f"Missing {params_path}")
    params = pd.read_csv(params_path)

    # run_id column handling
    if "run_id" not in params.columns:
        # sometimes you use "run_id" in params.csv
        if "run" in params.columns:
            params["run_id"] = params["run"].apply(lambda x: f"run_{int(x):03d}")
        else:
            params["run_id"] = [f"run_{i:03d}" for i in range(len(params))]

    # filter successful runs 
    if "status" in params.columns:
        params_ok = params[params["status"].astype(str).str.lower().eq("ok")].copy()
    else:
        params_ok = params.copy()

    run_ids = params_ok["run_id"].astype(str).tolist()
    if len(run_ids) == 0:
        raise RuntimeError("No successful runs found in params.csv")

    # A) overview
    plot_cohort_overview(params_ok, outdir / "A_overview")
    

    # B) time envelopes
    time_metrics = [
        "tumor_size",
        "tumor_size_free",
        "number_vessels",
        "number_tumor_cells",
        "number_cycling_cells",
        "number_quiescent_cells",
        "number_necrotic_cells",
    ]
    tgrid, metric_to_mat = build_time_matrix(
        cohort_root=cohort_root,
        run_ids=run_ids,
        time_csv_name=args.time_csv_name,
        metrics=time_metrics,
        time_grid=None,
    )
    _ = plot_time_envelopes(tgrid, metric_to_mat, outdir / "B_time_envelopes")

    # C) shellwise envelopes
    rgrid, Y = build_shellwise_matrix(
        cohort_root=cohort_root,
        run_ids=run_ids,
        shellwise_pattern=args.shellwise_pattern,
        radius_grid=None,
        normalize=True,
    )
    plot_shellwise_envelope(rgrid, Y, outdir / "C_shellwise_envelopes")

    # E) phenotypes table and mapping
    phenos = compute_per_run_phenotypes(cohort_root, run_ids, args.time_csv_name)
    phenos_path = outdir / "E_param_pheno_mapping" / "phenotypes.csv"
    ensure_dir(phenos_path.parent)
    phenos.to_csv(phenos_path, index=False)
    plot_param_to_pheno(params_ok, phenos, outdir / "E_param_pheno_mapping")

    # D) representatives
    merged = params_ok.merge(phenos, on="run_id", how="left")
    reps = choose_representatives(merged, k=args.n_representatives)
    panel_representatives(cohort_root, reps, args.shellwise_pattern, outdir / "D_representatives")

    print("\nSaved figures to:")
    print(f"  {outdir}")
    print("Subfolders:")
    print("  A_overview/")
    print("  B_time_envelopes/")
    print("  C_shellwise_envelopes/")
    print("  D_representatives/")
    print("  E_param_pheno_mapping/")


if __name__ == "__main__":
    main()
