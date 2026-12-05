"""Compare a quantized KV cache with BF16 under the SAME conditions.

A favorable CSV and a stressed CSV cover different context lengths, so
"mean latency stressed minus mean latency favorable" mostly measures the
longer context, not the optimization. The question a claim asks is different:
how much does INT8 / INT4 gain or cost relative to BF16, and does that gap
change under stress?

relative_to_baseline()  one row per quantized cell, measured against the BF16
                        cell with the same context and batch size
summarize()             mean of those per dtype
compare_conditions()    favorable and stressed summaries side by side

Used by assess_why.py, visualize_deltas.py, dashboard.py and
organize_and_dashboard.py.
"""
import numpy as np
import pandas as pd

KEYS = ["context", "batch"]

# column -> what it means (all relative to BF16 at the same context and batch)
RELATIVE_METRICS = {
    "vram_saving_pct": "Peak VRAM saved vs BF16 (%)",
    "latency_overhead_pct": "Latency added vs BF16 (%)",
    "energy_overhead_pct": "Energy added vs BF16 (%)",
    "quality_drop": "NIAH score lost vs BF16 (points, 0-1 scale)",
}


def _fitted(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower() == "true"


def relative_to_baseline(df: pd.DataFrame, baseline: str = "bf16") -> pd.DataFrame:
    """One row per (quantized dtype, context, batch).

    Percentages are only filled where both the quantized cell and the BF16
    cell fitted in memory. `only_quantized_fits` marks the cells where BF16
    ran out of memory and the quantized cache did not: the cases where
    quantization is what makes the context possible at all.
    """
    df = df.copy()
    if "batch" not in df.columns:
        df["batch"] = 1
    df["fitted"] = _fitted(df["fitted"]) if "fitted" in df.columns else True
    for col in ("peak_vram_gb", "latency_s", "energy_j", "quality_score"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    cols = KEYS + ["peak_vram_gb", "latency_s", "energy_j", "quality_score", "fitted"]
    base = df[df["dtype"] == baseline][cols]
    other = df[df["dtype"] != baseline][["dtype"] + cols]
    m = other.merge(base, on=KEYS, how="left", suffixes=("", "_base"))
    m["fitted_base"] = m["fitted_base"].fillna(False).astype(bool)

    both = m["fitted"] & m["fitted_base"]

    def pct(new, old):
        return (100 * (new - old) / old).where(both)

    m["vram_saving_pct"] = -pct(m["peak_vram_gb"], m["peak_vram_gb_base"])
    m["latency_overhead_pct"] = pct(m["latency_s"], m["latency_s_base"])
    m["energy_overhead_pct"] = pct(m["energy_j"], m["energy_j_base"])
    m["quality_drop"] = (m["quality_score_base"] - m["quality_score"]).where(both)
    m["only_quantized_fits"] = m["fitted"] & ~m["fitted_base"]
    return m


def summarize(rel: pd.DataFrame) -> pd.DataFrame:
    """Mean of each relative metric per dtype, plus cell counts."""
    if rel.empty:
        return pd.DataFrame()
    out = rel.groupby("dtype")[list(RELATIVE_METRICS)].mean()
    out["cells"] = rel.groupby("dtype").size()
    out["cells_only_quantized_fits"] = rel.groupby("dtype")["only_quantized_fits"].sum().astype(int)
    out["cells_quantized_oom"] = (~rel["fitted"]).groupby(rel["dtype"]).sum().astype(int)
    out["cells_both_oom"] = (~rel["fitted"] & ~rel["fitted_base"]).groupby(rel["dtype"]).sum().astype(int)
    return out


def compare_conditions(fav: pd.DataFrame, stressed: pd.DataFrame,
                       baseline: str = "bf16") -> pd.DataFrame:
    """Rows: quantized dtype. Columns: (metric, "favorable" | "stressed")."""
    parts = {
        "favorable": summarize(relative_to_baseline(fav, baseline)),
        "stressed": summarize(relative_to_baseline(stressed, baseline)),
    }
    parts = {k: v for k, v in parts.items() if not v.empty}
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, axis=1).swaplevel(axis=1).sort_index(axis=1)


def is_dry_run(df) -> bool:
    """True if the rows are the synthetic numbers written by --dry-run."""
    return df is not None and "gpu" in df.columns and (df["gpu"] == "dry-run").any()
