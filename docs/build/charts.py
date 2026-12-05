"""Charts for the Evaluation 2 PDFs. Every value comes from data.load()."""
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import data

OUT = data.BUILD / "charts"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e4e4dc"
BLUE, TEAL, ORANGE, PURPLE, NEUTRAL = "#2f5fa8", "#119c8d", "#d9622b", "#8a5cc2", "#aab0b8"
DT = {"bf16": BLUE, "int8": TEAL, "int4": ORANGE}
SURFACE = "#fbfbf7"

plt.rcParams.update({
    "font.family": "Inter", "font.size": 10.5, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#c9c9c0", "axes.labelcolor": MUTED, "axes.titlesize": 11,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 10,
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.04, facecolor=SURFACE)
    plt.close(fig)


def bar_labels(ax, bars, fmt, dy=0.0, size=9.5):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt(b.get_height()),
                ha="center", va="bottom", fontsize=size, color=INK)


def quality(D):
    ctxs = [1024, 2048, 4096]
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    w = 0.25
    for i, dt in enumerate(("bf16", "int8", "int4")):
        vals = [D["quality"][c][dt]["q"] for c in ctxs]
        bars = ax.bar([x + (i - 1) * (w + 0.02) for x in range(len(ctxs))], vals, w, color=DT[dt], label=dt.upper())
        bar_labels(ax, bars, lambda v: f"{v:.2f}", dy=0.012)
    ax.set_xticks(range(len(ctxs)), ["1,024 tokens", "2,048 tokens", "4,096 tokens\n(hard needles)"])
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Needle retrieval score (0 to 1)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.2, columnspacing=1.6)
    save(fig, "quality")


def breakdown(D):
    ctxs = [1024, 2048, 4096, 6144]
    B = D["breakdown"]
    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    xs = list(range(len(ctxs)))
    w = 0.52
    weights = [B[c]["weights"] for c in ctxs]
    cache = [B[c]["cache"] for c in ctxs]
    work = [B[c]["working"] for c in ctxs]
    ax.bar(xs, weights, w, color=BLUE, label="Model weights (fixed)")
    ax.bar(xs, cache, w, bottom=weights, color=TEAL, label="KV cache in BF16 (computed)")
    ax.bar(xs, work, w, bottom=[a + b for a, b in zip(weights, cache)], color=ORANGE, label="Prefill working memory")
    for x, c in zip(xs, ctxs):
        ax.text(x, B[c]["peak"] + 0.25, f"{B[c]['peak']:.2f}", ha="center", va="bottom", fontsize=9.5, color=INK)
    lim = D["gpu_total_gib"]
    ax.axhline(lim, color=INK, lw=1.1, ls=(0, (4, 3)))
    ax.text(-0.42, lim + 0.25, f"Tesla T4 memory: {lim:.2f} GiB", fontsize=9.5, color=INK, va="bottom")
    ax.text(4, lim / 2, "8,192 tokens:\nruns out of\nmemory for\nBF16, INT8\nand INT4", ha="center", va="center", fontsize=9.5, color=INK)
    ax.set_xticks(xs + [4], [f"{c:,}" for c in ctxs] + ["8,192"])
    ax.set_xlim(-0.5, 4.6)
    ax.set_ylim(0, 17.6)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_ylabel("Peak GPU memory, BF16 cache (GiB)")
    ax.set_xlabel("Context length (tokens), batch 1")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), handlelength=1.2, fontsize=9.5)
    save(fig, "breakdown")


def overhead(D):
    ctxs = [1024, 2048, 4096]
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    w = 0.3
    for i, dt in enumerate(("int8", "int4")):
        vals = [D["quality"][c][dt]["lat_over_pct"] for c in ctxs]
        bars = ax.bar([x + (i - 0.5) * (w + 0.03) for x in range(len(ctxs))], vals, w, color=DT[dt], label=dt.upper())
        bar_labels(ax, bars, lambda v: f"+{v:.0f}%", dy=0.4)
    ax.set_xticks(range(len(ctxs)), ["1,024 tokens*", "2,048 tokens", "4,096 tokens"])
    ax.set_ylim(0, 34)
    ax.set_yticks([0, 10, 20, 30], ["0%", "10%", "20%", "30%"])
    ax.set_ylabel("Extra latency vs BF16")
    ax.legend(ncol=2, loc="upper right", handlelength=1.2)
    save(fig, "overhead")


def prefix(D):
    P = D["prefix"]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    w = 0.3
    groups = ["favorable", "stressed"]
    cold = [P[g]["mean_ttft_no_cache_s"] for g in groups]
    warm = [P[g]["mean_ttft_cached_s"] for g in groups]
    b1 = ax.bar([x - (w + 0.03) / 2 for x in range(2)], cold, w, color=BLUE, label="No cache")
    b2 = ax.bar([x + (w + 0.03) / 2 for x in range(2)], warm, w, color=TEAL, label="Prefix cache reused")
    bar_labels(ax, b1, lambda v: f"{v:.2f} s", dy=0.08)
    bar_labels(ax, b2, lambda v: f"{v:.2f} s", dy=0.08)
    ax.set_xticks(range(2), ["Favorable\n1,536 of 2,048 tokens shared, stable", "Stressed\nprefix changes at its start each turn"])
    ax.set_ylim(0, 7.6)
    ax.set_ylabel("Time to first token (s)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.2, columnspacing=1.6)
    save(fig, "prefix")


def paging(D):
    S = D["paging"]["stressed"]
    labels = ["Contiguous\nslot per\nsequence", "16", "64", "256", "1,024"]
    vals = [S["contiguous_waste"] * 100] + [S["block_size_ablation"][k] * 100 for k in ("16", "64", "256", "1024")]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bars = ax.bar(range(5), vals, 0.56, color=[BLUE] + [TEAL] * 4)
    for b in bars:   # labels for bars below the 4% line sit above it, so they stay readable
        y = b.get_height() + 0.8 if b.get_height() > 4 else 5.0
        ax.text(b.get_x() + b.get_width() / 2, y, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.axhline(4, color=INK, lw=1.0, ls=(0, (4, 3)))
    ax.text(4.42, 5.0, "claimed:\nunder 4%", ha="left", va="bottom", fontsize=9.5, color=INK)
    ax.set_xlim(-0.5, 5.35)
    ax.set_xticks(range(5), labels)
    ax.set_xlabel("Paged allocation, block size in tokens", x=0.52)
    ax.set_ylim(0, 74)
    ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    ax.set_ylabel("Memory reserved but unused")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Contiguous"), Patch(color=TEAL, label="Paged")], ncol=2,
              loc="upper right", handlelength=1.2)
    save(fig, "paging")


def thermal(D):
    rows = list(csv.DictReader(open(data.R / "monitor/quant_quality_claim_favorable_samples.csv")))
    t0 = float(rows[0]["timestamp"])
    t = [float(r["timestamp"]) - t0 for r in rows]
    keep = [i for i, x in enumerate(t) if x <= 300]

    def smooth(key, k=9):
        v = [float(rows[i][key]) for i in keep]
        return [st.median(v[max(0, i - k): i + k + 1]) for i in range(len(v))]
    tt = [t[i] for i in keep]
    first = [t[i] for i in keep if rows[i]["phase"] in ("prefill", "decode")]
    cell_start, cell_end = first[0], next(x for a, x in zip(first, first[1:]) if x - a > 20) if any(b - a > 20 for a, b in zip(first, first[1:])) else first[-1]
    # end of the first measurement block = last tagged sample before the first long gap
    for a, b in zip(first, first[1:]):
        if b - a > 20:
            cell_end = a
            break

    fig, axes = plt.subplots(2, 1, figsize=(6.2, 3.9), sharex=True, gridspec_kw={"hspace": 0.32})
    for ax, key, title, color, ylim in ((axes[0], "sm_clock", "GPU clock (MHz)", BLUE, (600, 1700)),
                                        (axes[1], "temp_c", "GPU temperature (°C)", ORANGE, (30, 85))):
        ax.axvspan(cell_start, cell_end, color="#d9dde3", lw=0)
        ax.plot(tt, smooth(key), color=color, lw=2)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5, pad=4)
        ax.set_ylim(*ylim)
    axes[0].text(cell_end + 5, 1640, "shaded: the first cell (BF16, 1,024 tokens) was measured here", ha="left", va="top", fontsize=9, color=INK)
    axes[1].set_xlabel("Seconds since the run started")
    axes[1].set_xlim(0, 300)
    save(fig, "thermal")


def kernels(D):
    K = D["kernels"]
    cats = [("BF16 matrix multiply (GEMM)", BLUE), ("Float32 matrix multiply (attention)", TEAL),
            ("Matrix-vector multiply (GEMV)", ORANGE), ("Elementwise operations", PURPLE), ("Other", NEUTRAL)]
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    for y, phase in enumerate(("decode", "prefill")):
        left = 0
        for name, color in cats:
            v = K[phase]["share"].get(name, 0)
            if v <= 0:
                continue
            ax.barh(y, v, 0.5, left=left, color=color, edgecolor=SURFACE, linewidth=1.5)
            if v >= 8:
                ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=9.5, color="white", fontweight="semibold")
            left += v
    ax.set_yticks([0, 1], ["Decode", "Prefill"])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Share of GPU kernel time")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=n) for n, c in cats], ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.02), handlelength=1.1, fontsize=9, columnspacing=1.4)
    save(fig, "kernels")


if __name__ == "__main__":
    assert any("Inter" in f.name for f in font_manager.fontManager.ttflist), "Inter font not found"
    D = data.load()
    for fn in (quality, breakdown, overhead, prefix, paging, thermal, kernels):
        fn(D)
    print(sorted(p.name for p in OUT.glob("*.png")))
