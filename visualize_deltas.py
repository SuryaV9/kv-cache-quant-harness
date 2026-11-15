"""Visualize how a quantized cache compares with BF16, favorable vs stressed.

Each bar is a quantized dtype measured against BF16 at the same context and
batch size (see claim_compare.py). One panel per metric, with the favorable
and stressed values side by side.

Usage:
    python visualize_deltas.py results/kv-cache-quant-harness_.../baseline
"""

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from claim_compare import RELATIVE_METRICS, compare_conditions, is_dry_run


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

    cmp = compare_conditions(fav, st)
    metrics = [m for m in RELATIVE_METRICS if m in cmp.columns.get_level_values(0)
               and cmp[m].notna().any().any()] if not cmp.empty else []
    if not metrics:
        print(f"{claim}: nothing to compare with BF16 (no quantized dtype, or nothing fitted)")
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 3.4), squeeze=False)
    colors = {"favorable": "#2c5282", "stressed": "#dd6b20"}
    for ax, metric in zip(axes[0], metrics):
        data = cmp[metric].reindex(columns=["favorable", "stressed"])
        data.plot.bar(ax=ax, color=[colors[c] for c in data.columns], rot=0, legend=False)
        ax.set_title(RELATIVE_METRICS[metric], fontsize=8)
        ax.set_xlabel("")
        ax.axhline(0, color="gray", lw=0.6)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    title = f"{claim}: quantized vs BF16 at the same context"
    if is_dry_run(fav) or is_dry_run(st):
        title += "  (SYNTHETIC DRY-RUN DATA)"
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = folder / f"{claim}_deltas.png"
    fig.savefig(out, dpi=130)
    plt.close()
    print(f"wrote {out}")
    print(cmp[metrics].round(2))


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "results"
    # Auto-detect claims
    p = Path(folder)
    claims = set()
    for f in p.glob("*_favorable.csv"):
        claims.add(f.stem.replace("_favorable", ""))
    for c in sorted(claims):
        plot_deltas(folder, c)
