#!/usr/bin/env python3
import os, json, glob
import pandas as pd

RUNS_ROOT = "cohort_runs"

def main():
    parts_dir = os.path.join(RUNS_ROOT, "mani_parts")
    mani_path = os.path.join(RUNS_ROOT, "cohort_mani.jsonl")
    params_path = os.path.join(RUNS_ROOT, "params.csv")

    json_files = sorted(glob.glob(os.path.join(parts_dir, "run_*.json")))
    if not json_files:
        raise RuntimeError(f"No per-run json found in {parts_dir}")

    records = []
    rows = []

    for jf in json_files:
        with open(jf, "r") as f:
            rec = json.load(f)
        records.append(rec)
        t = rec.get("theta", {})
        rows.append({
            "run": rec.get("run"),
            "run_id": rec.get("run_id"),
            "micro_steps": t.get("micro_steps"),
            "weight_direction": t.get("weight_direction"),
            "weight_vegf": t.get("weight_vegf"),
            "status": rec.get("status"),
        })

    # Sort by run index
    records = sorted(records, key=lambda r: r.get("run", 10**9))
    df = pd.DataFrame(rows).sort_values("run")

    # Write mani jsonl
    with open(mani_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # Write params.csv
    df.to_csv(params_path, index=False)

    print("Wrote:")
    print(" ", mani_path)
    print(" ", params_path)
    print(f"Merged {len(records)} runs.")

if __name__ == "__main__":
    main()
