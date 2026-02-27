#!/usr/bin/env python3
import json
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort_root", default="cohort_runs", type=str)
    args = ap.parse_args()

    cohort_root = Path(args.cohort_root)
    mani = cohort_root / "cohort_mani.jsonl"
    out_csv = cohort_root / "params.csv"

    if not mani.exists():
        raise FileNotFoundError(f"Missing mani: {mani}")

    rows = []
    with open(mani, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            theta = rec.get("theta", {})
            run_id = rec.get("run_id") or rec.get("run_id".lower()) or rec.get("run")  # handle variants
            # If run_id isn't present, try to construct from run index
            if run_id is None and "run" in rec:
                run_id = f"run_{int(rec['run']):03d}"
            if isinstance(run_id, int):
                run_id = f"run_{run_id:03d}"

            rows.append({
                "run_id": run_id,
                "status": rec.get("status", ""),
                "run_dir": rec.get("run_dir", ""),
                "micro_steps": theta.get("micro_steps"),
                "weight_direction": theta.get("weight_direction"),
                "weight_vegf": theta.get("weight_vegf"),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} with {len(df)} rows")

if __name__ == "__main__":
    main()
