"""Visualize favorable vs stressed performance deltas.

Usage:
    python visualize_deltas.py results/kvstress_.../baseline
"""

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


METRICS = ["peak_vram_gb", "latency_s", "energy_j", "quality_score"]


def load_pair(folder: Path, claim: str):
    fav = folder / f"{claim}_favorable.csv"
    st = folder / f"{claim}_stressed.csv"
    if not fav.exists() or not st.exists():
        return None, None
    return pd.read_csv(fav), pd.read_csv(st)


def plot_deltas(folder: str, claim: str = "quant_quality_claim"):
    folder = Path(folder)
    fav, st = load_pair(folder, claim)
    if fav is None:
        print(f"missing pair for {claim}")
        return

    # Mean by dtype
    fav_m = fav.groupby("dtype")[METRICS].mean()
    st_m = st.groupby("dtype")[METRICS].mean()
    delta = (st_m - fav_m).round(2)

    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 3.2))
    for ax, col in zip(axes, METRICS):
        delta[col].plot.bar(ax=ax, color=["#4c78a8" if v >= 0 else "#e45756" for v in delta[col]])
        ax.set_title(col)
        ax.set_xlabel("")
        ax.axhline(0, color="gray", lw=0.6)
    fig.suptitle(f"{claim}: stressed − favorable")
    fig.tight_layout()
    out = folder / f"{claim}_deltas.png"
    fig.savefig(out, dpi=130)
    plt.close()
    print(f"wrote {out}")
    print(delta)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "results"
    # Auto-detect claims
    p = Path(folder)
    claims = set()
    for f in p.glob("*_favorable.csv"):
        claims.add(f.stem.replace("_favorable", ""))
    for c in sorted(claims):
        plot_deltas(folder, c)
