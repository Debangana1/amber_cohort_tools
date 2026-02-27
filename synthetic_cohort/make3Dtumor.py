#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def read_mani(mani_path: Path):
    rows = []
    with open(mani_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_time_csv(cohort_root: Path, run_id: str, time_csv_name: str) -> Path | None:
    p = cohort_root / "y_t" / run_id / time_csv_name
    if p.exists():
        return p
    # fallback: any csv in that folder
    folder = cohort_root / "y_t" / run_id
    if folder.exists():
        hits = sorted(folder.glob("*.csv"))
        return hits[0] if hits else None
    return None


def load_final_tumor_size(time_csv: Path) -> float:
    df = pd.read_csv(time_csv)
    if "tumor_size" not in df.columns:
        raise KeyError(f"'tumor_size' not found in {time_csv}. Columns: {list(df.columns)}")
    return float(df["tumor_size"].to_numpy()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort_root", type=str, default="cohort_runs")
    ap.add_argument("--time_csv_name", type=str, default="time_evolution.csv")
    ap.add_argument("--out_png", type=str, default="final_tumor_size_3D.png")
    ap.add_argument("--only_ok", action="store_true", help="Use only runs with status=='ok' in mani")
    args = ap.parse_args()

    cohort_root = Path(args.cohort_root)
    mani_path = cohort_root / "cohort_mani.jsonl"
    if not mani_path.exists():
        raise FileNotFoundError(f"Missing {mani_path}")

    mani = read_mani(mani_path)

    records = []
    for rec in mani:
        status = str(rec.get("status", "")).lower()
        if args.only_ok and status != "ok":
            continue

        # run_id handling (some  use run index instead)
        run_id = rec.get("run_id")
        if run_id is None and "run" in rec:
            run_id = f"run_{int(rec['run']):03d}"
        if isinstance(run_id, int):
            run_id = f"run_{run_id:03d}"
        if run_id is None:
            continue

        theta = rec.get("theta", {})
        micro = theta.get("micro_steps", np.nan)
        wd = theta.get("weight_direction", np.nan)
        wv = theta.get("weight_vegf", np.nan)

        # time evolution
        time_csv = find_time_csv(cohort_root, run_id, args.time_csv_name)
        if time_csv is None:
            continue

        try:
            final_ts = load_final_tumor_size(time_csv)
        except Exception:
            continue

        records.append(
            {
                "run_id": run_id,
                "micro_steps": float(micro),
                "weight_direction": float(wd),
                "weight_vegf": float(wv),
                "final_tumor_size": float(final_ts),
            }
        )

    if not records:
        raise RuntimeError(
            "No runs found with (theta + time_evolution.csv + tumor_size). "
            "Check your cohort_root and time_csv_name."
        )

    df = pd.DataFrame(records)
    df.to_csv(cohort_root / "final_tumor_size_table.csv", index=False)

    # 3D scatter: x,y,z are parameters; color = final_tumor_size
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(
        df["micro_steps"].to_numpy(),
        df["weight_direction"].to_numpy(),
        df["weight_vegf"].to_numpy(),
        c=df["final_tumor_size"].to_numpy(),
        s=30,
    )

    ax.set_xlabel("micro_steps")
    ax.set_ylabel("weight_direction")
    ax.set_zlabel("weight_vegf")
    ax.set_title("3D parameter space colored by final_tumor_size")

    cbar = plt.colorbar(sc, ax=ax, pad=0.12)
    cbar.set_label("final_tumor_size")

    plt.tight_layout()
    out_png = Path(args.out_png)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    print(f"Saved: {out_png}")
    print(f"Saved table: {cohort_root / 'final_tumor_size_table.csv'}")


if __name__ == "__main__":
    main()
