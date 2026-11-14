"""Visualize kvstress CSV metrics.

Usage:
    python visualize_csv.py results/kvstress_*/baseline
    # or
    from visualize_csv import plot_monitor, plot_comparison
"""

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_monitor(csv_path: str, out_path: str = None):
    """Line plot of power and GPU util over time."""
    df = pd.read_csv(csv_path)
    real = df[df.get("gpu_util", 0) >= 0].copy()
    if real.empty:
        print("no real samples")
        return
    real["t"] = real["timestamp"] - real["timestamp"].iloc[0]

    fig, ax1 = plt.subplots(figsize=(8, 3.5))
    ax1.plot(real["t"], real["power_w"], color="tab:red", label="Power (W)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Power (W)", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(real["t"], real["gpu_util"], color="tab:blue", alpha=0.7, label="GPU util %")
    ax2.set_ylabel("GPU util %", color="tab:blue")
    plt.title(Path(csv_path).stem)
    fig.tight_layout()
    out = out_path or str(Path(csv_path).with_suffix(".png"))
    fig.savefig(out, dpi=120)
    plt.close()
    print(f"wrote {out}")


def plot_comparison(folder: str, metric: str = "latency_s"):
    """Bar chart of a metric across favorable/stressed CSVs if present."""
    folder = Path(folder)
    frames = []
    for p in folder.glob("*.csv"):
        if "monitor" in p.name or "samples" in p.name:
            continue
        try:
            df = pd.read_csv(p)
            if metric in df.columns:
                df["source"] = p.stem
                frames.append(df)
        except Exception:
            continue
    if not frames:
        print(f"no CSVs with column '{metric}'")
        return
    all_df = pd.concat(frames, ignore_index=True)
    summary = all_df.groupby("source")[metric].mean().sort_values()
    ax = summary.plot.barh(figsize=(7, max(2, len(summary) * 0.4)))
    ax.set_xlabel(metric)
    ax.set_title(f"Mean {metric}")
    plt.tight_layout()
    out = folder / f"comparison_{metric}.png"
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "results"
    p = Path(target)
    if p.is_file() and p.suffix == ".csv":
        plot_monitor(str(p))
    else:
        # Plot every monitor CSV and a comparison if possible
        for csv in p.rglob("*samples.csv"):
            plot_monitor(str(csv))
        plot_comparison(str(p))
