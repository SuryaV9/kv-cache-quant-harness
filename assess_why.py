"""Assess collected data to explain where a claim holds and where it breaks.

Reads the CSVs and monitor samples already produced by kvstress and writes
a short, evidence-based assessment.

Every number about a quantized cache is measured against BF16 at the same
context length and batch size, first under favorable conditions and then
under stressed ones. (Comparing favorable and stressed means directly would
mostly show that longer contexts cost more.)

Usage:
    python assess_why.py results/kv-cache-quant-harness_.../baseline
"""

import json
import sys
from pathlib import Path
import pandas as pd

from claim_compare import RELATIVE_METRICS, compare_conditions, is_dry_run
from system_monitor import is_throttled


def _mean(df, col):
    return round(df[col].mean(), 2) if col in df.columns and len(df) else None


def _fmt(v, unit="%"):
    if v is None or pd.isna(v):
        return "n/a"
    return f"{v:+.1f}{unit}" if unit == "%" else f"{v:+.3f}"


def assess_pair(folder: Path, claim: str) -> str:
    fav_p = folder / f"{claim}_favorable.csv"
    st_p = folder / f"{claim}_stressed.csv"
    if not fav_p.exists() or not st_p.exists():
        return ""

    fav = pd.read_csv(fav_p)
    st = pd.read_csv(st_p)
    lines = [f"## {claim}", ""]
    if is_dry_run(fav) or is_dry_run(st):
        lines += ["**Synthetic dry-run numbers. Not measurements.**", ""]

    def ctx(df):
        return ", ".join(str(c) for c in sorted(df["context"].unique()))
    lines.append(f"Favorable contexts: {ctx(fav)}. Stressed contexts: {ctx(st)}.")
    lines.append("")

    cmp = compare_conditions(fav, st)
    if cmp.empty:
        lines += ["No quantized dtype to compare with BF16.", ""]
        return "\n".join(lines)

    def cell(dtype, metric, cond):
        try:
            return cmp.loc[dtype, (metric, cond)]
        except KeyError:
            return None

    for dtype in cmp.index:
        lines.append(f"### {dtype} vs bf16 (same context and batch)")
        for metric, label in RELATIVE_METRICS.items():
            unit = "" if metric == "quality_drop" else "%"
            f, s = cell(dtype, metric, "favorable"), cell(dtype, metric, "stressed")
            if (f is None or pd.isna(f)) and (s is None or pd.isna(s)):
                continue
            lines.append(f"- {label}: favorable {_fmt(f, unit)} → stressed {_fmt(s, unit)}")
        for cond in ("favorable", "stressed"):
            only = cell(dtype, "cells_only_quantized_fits", cond)
            oom = cell(dtype, "cells_quantized_oom", cond)
            if only is not None and not pd.isna(only) and only > 0:
                lines.append(f"- {cond}: BF16 ran out of memory in {int(only)} cell(s) where {dtype} still fitted")
            if oom is not None and not pd.isna(oom) and oom > 0:
                both = cell(dtype, "cells_both_oom", cond)
                both = 0 if both is None or pd.isna(both) else int(both)
                lines.append(f"- {cond}: {dtype} ran out of memory in {int(oom)} cell(s); "
                             f"BF16 also ran out of memory in {both} of them")
        lines.append("")

    # Needle position (only present when the sweep scored quality)
    pos_cols = [c for c in ("quality_early", "quality_middle", "quality_late") if c in st.columns]
    if pos_cols and st[pos_cols].notna().any().any():
        lines.append("### NIAH score by needle position (mean over cells)")
        for name, df in (("favorable", fav), ("stressed", st)):
            if not set(pos_cols) <= set(df.columns):
                continue
            by = df.groupby("dtype")[pos_cols].mean().round(3)
            for dtype, row in by.iterrows():
                parts = ", ".join(f"{c.replace('quality_', '')} {row[c]}" for c in pos_cols)
                lines.append(f"- {name} {dtype}: {parts}")
        lines.append("")
    return "\n".join(lines)


def assess_prompts(folder: Path) -> str:
    """Per-prompt results written by prompt_eval.py."""
    p = folder / "prompt_results.csv"
    if not p.exists():
        return ""
    df = pd.read_csv(p)
    lines = ["## Prompt results", ""]
    for dtype, grp in df.groupby("dtype", sort=False):
        scored = grp[grp["correct"].notna()]
        acc = f"{int(scored['correct'].astype(bool).sum())}/{len(scored)} correct" if len(scored) else "no expected answers"
        agree = ""
        if dtype != "bf16" and grp["matches_bf16"].notna().any():
            m = grp["matches_bf16"].dropna().astype(bool)
            agree = f", same output as bf16 on {int(m.sum())}/{len(m)}"
        lines.append(f"- {dtype}: {acc}{agree}")
    lines.append("")

    scored = df[df["correct"].notna()].copy()
    if not scored.empty:
        scored["correct"] = scored["correct"].astype(bool)
        wide = scored.pivot_table(index="prompt_id", columns="dtype", values="correct", aggfunc="first")
        if "bf16" in wide.columns:
            for dtype in [c for c in wide.columns if c != "bf16"]:
                lost = wide.index[(wide["bf16"] == True) & (wide[dtype] == False)].tolist()   # noqa: E712
                gained = wide.index[(wide["bf16"] == False) & (wide[dtype] == True)].tolist()  # noqa: E712
                if lost:
                    lines.append(f"- bf16 correct, {dtype} wrong: {', '.join(map(str, lost))}")
                if gained:
                    lines.append(f"- bf16 wrong, {dtype} correct: {', '.join(map(str, gained))}")
            lines.append("")
    return "\n".join(lines)


def assess_prefix(folder: Path) -> str:
    """Prefix-cache TTFT probe written by stress_runner.py for prefix vectors."""
    files = sorted(folder.glob("*_prefix.json"))
    if not files:
        return ""
    lines = ["## Prefix caching (TTFT with and without reusing the cached prefix)", ""]
    for f in files:
        r = json.loads(f.read_text())
        if "ttft_speedup" not in r:
            continue
        mode = "favorable" if "_favorable_" in f.name else "stressed" if "_stressed_" in f.name else f.stem
        kind = "stable prefix" if r["prefix_stable"] else "prefix changes at its start every turn"
        lines.append(f"- {mode}: {r['shared_prefix_tokens']} shared tokens of {r['context']}, {kind}. "
                     f"Reused {r['mean_reused_tokens']} tokens per turn; TTFT "
                     f"{r['mean_ttft_no_cache_s']}s → {r['mean_ttft_cached_s']}s "
                     f"({r['ttft_speedup']}x). Same first token with and without cache: "
                     f"{r['same_first_token_all_turns']}.")
    lines.append("")
    return "\n".join(lines) if len(lines) > 3 else ""


def assess_paging(folder: Path) -> str:
    """Allocation accounting written by paged_experiment.py."""
    p = folder / "paged_attention_claim_summary.json"
    if not p.exists():
        return ""
    d = json.loads(p.read_text())
    if "contiguous_waste" not in d.get("favorable", {}):
        return ""
    lines = ["## Paged allocation (accounting model, not a GPU measurement)", ""]
    for mode in ("favorable", "stressed"):
        r = d[mode]
        abl = ", ".join(f"{b}: {w * 100:.1f}%" for b, w in r.get("block_size_ablation", {}).items())
        lines.append(f"- {mode}: {r['num_sequences']} sequences, {r['used_tokens']} tokens in use. "
                     f"Contiguous {r['reserve_len']}-token slots waste {r['contiguous_waste'] * 100:.1f}%; "
                     f"{r['block_size']}-token blocks waste {r['paged_waste'] * 100:.2f}%.")
        if abl:
            lines.append(f"  - paged waste by block size: {abl}")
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
            throttle = int(real["throttle"].map(is_throttled).sum())
        lines.append(f"- {csv.stem}: power≈{power}W, gpu_util≈{util}%, throttle_samples={throttle}")
        if "phase" in real.columns and real["phase"].notna().any():
            for phase, grp in real.groupby("phase"):
                lines.append(f"  - {phase}: power≈{_mean(grp, 'power_w')}W, "
                             f"gpu_util≈{_mean(grp, 'gpu_util')}% ({len(grp)} samples)")
    lines.append("")
    return "\n".join(lines)


def assess_why(folder: str) -> str:
    folder = Path(folder)
    claims = set()
    for f in folder.glob("*_favorable.csv"):
        claims.add(f.stem.replace("_favorable", ""))

    parts = ["# Why assessment", "",
             "Evidence-based notes from the collected CSVs and monitor samples.", ""]
    sections = [assess_pair(folder, c) for c in sorted(claims)]
    sections += [assess_prompts(folder), assess_prefix(folder), assess_paging(folder),
                 assess_monitor(folder)]
    parts += [s for s in sections if s]
    parts.append("## How to read this")
    parts.append("- Each quantized number is relative to BF16 at the same context and batch size.")
    parts.append("- A claim holds under stress if the favorable and stressed values stay close; "
                 "it weakens if the saving shrinks or the overhead / quality loss grows.")
    parts.append("- VRAM saved is a share of total peak VRAM (weights included), so a small "
                 "percentage means the KV cache is a small part of the total.")
    parts.append("- Throttle samples > 0 can explain latency spikes; they count power-cap and "
                 "thermal slowdowns only.")
    parts.append("- For kernel-level why, add the ncu CSV exports.")
    text = "\n".join(parts)
    out = folder / "why_assessment.md"
    out.write_text(text)
    print(f"wrote {out}")
    return text


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "results"
    print(assess_why(folder))
