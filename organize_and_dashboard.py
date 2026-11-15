"""Organize raw logs into categories and build one HTML dashboard.

Categories:
  raw/          - original CSVs and commentary
  metrics/      - favorable vs stressed summaries
  system/       - monitor samples
  plots/        - generated PNGs
  dashboard.html

Usage:
    python organize_and_dashboard.py results/kvstress_.../baseline
"""

import sys
import shutil
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from claim_compare import RELATIVE_METRICS, compare_conditions


def organize(src: Path, dst: Path):
    raw = dst / "raw"
    metrics = dst / "metrics"
    system = dst / "system"
    plots = dst / "plots"
    for d in (raw, metrics, system, plots):
        d.mkdir(parents=True, exist_ok=True)

    # Copy raw
    for p in src.glob("*"):
        if p.is_file():
            shutil.copy(p, raw / p.name)
    mon = src / "monitor"
    if mon.exists():
        for p in mon.glob("*"):
            shutil.copy(p, system / p.name)

    # Build metric summaries
    claims = set()
    for f in src.glob("*_favorable.csv"):
        claims.add(f.stem.replace("_favorable", ""))
    for claim in claims:
        fav = pd.read_csv(src / f"{claim}_favorable.csv")
        st = pd.read_csv(src / f"{claim}_stressed.csv")
        fav["condition"] = "favorable"
        st["condition"] = "stressed"
        both = pd.concat([fav, st], ignore_index=True)
        both.to_csv(metrics / f"{claim}.csv", index=False)

        # Quantized vs BF16 at the same context and batch, favorable vs stressed.
        # (Not stressed-minus-favorable means: the two conditions use different
        # context lengths, so that difference mostly shows the longer context.)
        cmp = compare_conditions(fav, st)
        pct = [m for m in ("vram_saving_pct", "latency_overhead_pct", "energy_overhead_pct")
               if not cmp.empty and m in cmp.columns.get_level_values(0) and cmp[m].notna().any().any()]
        if pct:
            fig, axes = plt.subplots(1, len(pct), figsize=(3.4 * len(pct), 3), squeeze=False)
            for ax, m in zip(axes[0], pct):
                cmp[m].reindex(columns=["favorable", "stressed"]).plot.bar(
                    ax=ax, rot=0, color=["#2c5282", "#dd6b20"], legend=(m == pct[0]))
                ax.set_title(RELATIVE_METRICS[m], fontsize=8)
                ax.set_xlabel("")
                ax.axhline(0, color="gray", lw=0.6)
            fig.suptitle(f"{claim}: quantized vs BF16", fontsize=10)
            plt.tight_layout()
            plt.savefig(plots / f"{claim}_delta.png", dpi=120)
            plt.close()

    # System plots
    for csv in system.glob("*samples.csv"):
        df = pd.read_csv(csv)
        real = df[df.get("gpu_util", 0) >= 0]
        if real.empty or "power_w" not in real.columns:
            continue
        real = real.copy()
        real["t"] = real["timestamp"] - real["timestamp"].iloc[0]
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.plot(real["t"], real["power_w"], label="power")
        ax.set_title(csv.stem)
        ax.set_xlabel("s")
        ax.set_ylabel("W")
        plt.tight_layout()
        plt.savefig(plots / f"{csv.stem}.png", dpi=100)
        plt.close()

    return claims


def write_dashboard(dst: Path, claims):
    html = dst / "dashboard.html"
    plot_files = sorted((dst / "plots").glob("*.png"))
    sections = []
    for claim in sorted(claims):
        sections.append(f"<h2>{claim}</h2>")
        for p in plot_files:
            if claim in p.name:
                sections.append(f'<img src="plots/{p.name}" style="max-width:100%;margin:8px 0;">')
    # system
    sections.append("<h2>System behavior</h2>")
    for p in plot_files:
        if "samples" in p.name:
            sections.append(f'<img src="plots/{p.name}" style="max-width:100%;margin:8px 0;">')

    body = "\n".join(sections) or "<p>No plots generated.</p>"
    html.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>kvstress dashboard</title>
<style>body{{font-family:sans-serif;margin:24px;}} h1{{margin-bottom:4px;}}</style>
</head><body>
<h1>kvstress — organized results</h1>
<p>Raw data in <code>raw/</code> and <code>system/</code>. Plots in <code>plots/</code>.</p>
{body}
</body></html>""")
    print(f"dashboard: {html}")


def main(src_folder: str):
    src = Path(src_folder)
    if not src.exists():
        print(f"NOTE: folder not found — {src}")
        return
    dst = src.parent / (src.name + "_organized")
    try:
        if dst.exists():
            shutil.rmtree(dst)
        claims = organize(src, dst)
        write_dashboard(dst, claims)
        print(f"organized → {dst}")
    except Exception as e:
        print(f"NOTE: organize/dashboard skipped ({e})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
