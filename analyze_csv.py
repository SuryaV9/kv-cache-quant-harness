"""Analyze kvstress CSV outputs with pandas.

Usage:
    python analyze_csv.py results/kvstress_*/baseline/
    # or
    from analyze_csv import summarize_run
    summarize_run("results/kvstress_20261114_.../baseline")
"""

import sys
from pathlib import Path
import pandas as pd

from system_monitor import is_throttled


def load_csvs(folder: str) -> dict:
    folder = Path(folder)
    data = {}
    for p in folder.glob("*.csv"):
        try:
            df = pd.read_csv(p)
            data[p.stem] = df
        except Exception as e:
            print(f"skip {p.name}: {e}")
    return data


def summarize_monitor(df: pd.DataFrame) -> dict:
    """Summary for a background-monitor samples CSV."""
    if df.empty or "power_w" not in df.columns:
        return {}
    # Drop phase marker rows (gpu_util == -1)
    real = df[df.get("gpu_util", 0) >= 0]
    if real.empty:
        return {}
    out = {
        "samples": len(real),
        "power_mean_w": round(real["power_w"].mean(), 1),
        "power_max_w": round(real["power_w"].max(), 1),
        "gpu_util_mean": round(real["gpu_util"].mean(), 1),
        "gpu_util_max": round(real["gpu_util"].max(), 1),
        "mem_util_mean": round(real["mem_util"].mean(), 1),
    }
    if "throttle" in real.columns:
        # The old test matched "Not Active" and "0x0000000000000000" too, so
        # it counted every sample as throttled.
        out["throttle_samples"] = int(real["throttle"].map(is_throttled).sum())
    if "phase" in real.columns and real["phase"].notna().any():
        by_phase = real.groupby("phase")[["power_w", "gpu_util"]].mean().round(1)
        out["by_phase"] = by_phase.to_dict("index")
    return out


def summarize_run(folder: str):
    """Print a compact summary of all CSVs in a run folder."""
    data = load_csvs(folder)
    if not data:
        print(f"No CSVs in {folder}")
        return
    print(f"\n=== {folder} ===")
    for name, df in data.items():
        print(f"\n-- {name} ({len(df)} rows) --")
        if "power_w" in df.columns:
            print(summarize_monitor(df))
        else:
            # Generic numeric summary
            nums = df.select_dtypes("number")
            if not nums.empty:
                print(nums.describe().round(2).to_string())
            else:
                print(df.head(3).to_string())


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "results"
    summarize_run(target)
