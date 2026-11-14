"""Assess collected data to explain why latency / energy / utilization changed.

Reads the CSVs and monitor samples already produced by kvstress and writes
a short, evidence-based assessment.

Usage:
    python assess_why.py results/kvstress_.../baseline
"""

import sys
from pathlib import Path
import pandas as pd


def _mean(df, col):
    return round(df[col].mean(), 2) if col in df.columns and len(df) else None


def assess_pair(folder: Path, claim: str) -> str:
    fav_p = folder / f"{claim}_favorable.csv"
    st_p = folder / f"{claim}_stressed.csv"
    if not fav_p.exists() or not st_p.exists():
        return ""

    fav = pd.read_csv(fav_p)
    st = pd.read_csv(st_p)
    lines = [f"## {claim}", ""]

    for dtype in sorted(set(fav["dtype"]) & set(st["dtype"])):
        f = fav[fav.dtype == dtype]
        s = st[st.dtype == dtype]
        lines.append(f"### {dtype}")
        # Latency
        lat_f, lat_s = _mean(f, "latency_s"), _mean(s, "latency_s")
        if lat_f and lat_s:
            delta = round(lat_s - lat_f, 2)
            lines.append(f"- Latency: {lat_f}s → {lat_s}s (Δ {delta:+}s)")
        # Energy
        en_f, en_s = _mean(f, "energy_j"), _mean(s, "energy_j")
        if en_f and en_s:
            lines.append(f"- Energy: {en_f}J → {en_s}J (Δ {round(en_s-en_f,1):+}J)")
        # VRAM
        v_f, v_s = _mean(f, "peak_vram_gb"), _mean(s, "peak_vram_gb")
        if v_f and v_s:
            lines.append(f"- Peak VRAM: {v_f}GB → {v_s}GB (Δ {round(v_s-v_f,2):+}GB)")
        # Quality
        q_f, q_s = _mean(f, "quality_score"), _mean(s, "quality_score")
        if q_f is not None and q_s is not None and q_s < q_f - 0.05:
            lines.append(f"- Quality drop: {q_f} → {q_s}")
        lines.append("")
    return "\n".join(lines)


def assess_monitor(folder: Path) -> str:
    mon = folder / "monitor"
    if not mon.exists():
        return ""
    lines = ["## System behavior", ""]
    for csv in sorted(mon.glob("*samples.csv")):
        df = pd.read_csv(csv)
        real = df[df.get("gpu_util", 0) >= 0]
        if real.empty:
            continue
        power = _mean(real, "power_w")
        util = _mean(real, "gpu_util")
        throttle = 0
        if "throttle" in real.columns:
            throttle = real["throttle"].astype(str).str.contains("0x|Active", na=False).sum()
        lines.append(f"- {csv.stem}: power≈{power}W, gpu_util≈{util}%, throttle_samples={throttle}")
    lines.append("")
    return "\n".join(lines)


def assess_why(folder: str) -> str:
    folder = Path(folder)
    claims = set()
    for f in folder.glob("*_favorable.csv"):
        claims.add(f.stem.replace("_favorable", ""))

    parts = ["# Why assessment", "",
             "Evidence-based notes from the collected CSVs and monitor samples.", ""]
    for c in sorted(claims):
        parts.append(assess_pair(folder, c))
    parts.append(assess_monitor(folder))
    parts.append("## How to read this")
    parts.append("- Large positive Δ latency / energy under stress → claim does not hold for realistic lengths or prompts.")
    parts.append("- VRAM Δ shows when quantization becomes necessary.")
    parts.append("- Throttle samples > 0 explain sudden latency spikes.")
    parts.append("- For kernel-level why, add the ncu CSV exports and re-run.")
    text = "\n".join(parts)
    out = folder / "why_assessment.md"
    out.write_text(text)
    print(f"wrote {out}")
    return text


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "results"
    print(assess_why(folder))
