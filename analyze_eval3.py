"""Turn the Evaluation 3 result folders into charts and one results page.

Reads results_eval3/ (the folder names the Evaluation 3 notebook writes; any
missing folder is skipped) and writes into results_eval3/report/:

  EVAL3_RESULTS.md              every number for the slides, with its source file
  f1_capacity.png               Feedback 1: users that fit per cache type (L4, Qwen2.5-3B)
  f1_tradeoff.png               Feedback 1: users that fit vs total tokens/s
  f2_capacity_vs_qwen.png       Feedback 2: the same search for Phi-3 next to Qwen2.5-3B
  t4_attention.png              T4: peak memory vs prompt length per attention path
  kv_ablation.png               INT4 settings: needle score and prompts kept
  predicted_vs_measured.csv/png every new measured row against predict.py

Usage:
    python analyze_eval3.py                 # results_eval3/
    python analyze_eval3.py path/to/results_eval3
"""
import csv
import json
import sys
from pathlib import Path

import predict

FOLDERS = {
    "f1_capacity": "f1_l4_qwen3b_capacity",
    "f1_quality": "f1_l4_qwen3b_quality_long",
    "f2_capacity": "f2_l4_phi3_capacity",
    "f2_quality": "f2_l4_phi3_quality",
    "f2_prompts": "f2_l4_phi3_prompts",
    "f1_prompts": "f1_l4_qwen3b_prompts",
    "t4_fp16_prompts": "t4_attn_fp16_efficient_prompts",
    "f2_t4_memory": "f2_t4_phi3_memory",
    "s0_t4_memory": "s0_t4_qwen3b_memory",
    "t4_fp16_math": "t4_attn_fp16_math",
    "t4_fp16_eff": "t4_attn_fp16_efficient",
    "t4_fp16_quality": "t4_attn_fp16_efficient_quality",
    "ablation": "kv_ablation_l4",
    "kivi_official": "kivi_official_mistral",
    "kivi_compare": "kivi_compare",
    "kivi_ours_cap": "kivi_ours_mistral_capacity",
    "kivi_ours_quality": "kivi_ours_mistral_quality",
    "kivi_ours_prompts": "kivi_ours_mistral_prompts",
    "kivi_qwen_quality": "kivi_l4_qwen3b_quality",
}
QWEN, PHI3 = "Qwen/Qwen2.5-3B-Instruct", "microsoft/Phi-3-mini-128k-instruct"
MISTRAL = "mistralai/Mistral-7B-Instruct-v0.3"
DTYPE_COLORS = {"bf16": "#5b6770", "int8": "#2471a3", "int4": "#c0392b", "kivi4": "#b9770e", "kivi2": "#7d3c98",
                "fp16": "#5b6770"}
DTYPE_ORDER = ("bf16", "fp16", "int8", "int4", "kivi4", "kivi2")


def read_csv(path):
    if not Path(path).exists():
        return []
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("context", "batch", "n_trials", "n_warmup"):
            if r.get(k) not in (None, ""):
                r[k] = int(float(r[k]))
        for k in ("peak_vram_gb", "latency_s", "energy_j", "prefill_s", "decode_tok_per_s",
                  "quality_score", "quality_early", "quality_middle", "quality_late", "latency_std_s"):
            if k in r:
                r[k] = float(r[k]) if r[k] not in ("", None) else None
        if "fitted" in r:
            r["fitted"] = str(r["fitted"]) == "True"
    return rows


def read_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def sweep_rows(folder: Path):
    rows = []
    for f in sorted(folder.glob("*_favorable.csv")) + sorted(folder.glob("*_stressed.csv")) + sorted(folder.glob("capacity.csv")):
        rows += read_csv(f)
    return rows


def plt_or_none():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


# ------------------------------------------------------------------ sections

def capacity_section(res: Path, key: str, model: str, title: str, md: list):
    summ = read_json(res / FOLDERS[key] / "capacity_summary.json")
    if not summ:
        return None
    md.append(f"## {title}\n")
    md.append(f"Source: `{FOLDERS[key]}/capacity_summary.json`, `capacity.csv`, `probes.csv`. "
              f"GPU {summ['gpu']}, {summ['gpu_total_gib']} GiB, free after loading {summ['free_after_load_gib']} GiB.\n")
    md.append("| Prompt | Cache | Users that fit | vs BF16 | Predicted (fits-borderline) | First token (s) | Total tok/s | Energy / request (J) |")
    md.append("|---|---|---|---|---|---|---|---|")
    gpu = predict.gpu_info(summ["gpu"])[0]
    table = {}
    for ctx, entry in summ["summary"].items():
        for dt, info in entry["dtypes"].items():
            sure, maybe = predict.max_users(model, gpu, dt, int(ctx))
            table[(int(ctx), dt)] = (info, sure, maybe)
            md.append(f"| {int(ctx):,} | {dt.upper()} | {info['max_users']} | {info.get('users_vs_bf16') or '-'}x | "
                      f"{sure}-{maybe} | {info.get('first_token_s') or '-'} | {info.get('total_tok_per_s') or '-'} | "
                      f"{info.get('energy_per_request_j') or '-'} |")
    md.append("")
    same = [(ctx, dt, e["dtypes"][dt]["at_bf16_max_users"]) for ctx, e in summ["summary"].items()
            for dt in e["dtypes"] if e["dtypes"][dt].get("at_bf16_max_users")]
    if same:
        md.append("Cost at the same load (each cache type at BF16's largest batch):\n")
        md.append("| Prompt | Cache | Users | First token (s) | Total tok/s | Energy / request (J) |")
        md.append("|---|---|---|---|---|---|")
        for ctx, dt, c in same:
            md.append(f"| {int(ctx):,} | {dt.upper()} | {c['batch']} | {c['first_token_s']} | {c['total_tok_per_s']} | {c['energy_per_request_j']} |")
        md.append("")
    return table


def plot_capacity(tables: dict, out: Path):
    plt = plt_or_none()
    if not plt or not tables:
        return
    fig, axes = plt.subplots(1, len(tables), figsize=(6.2 * len(tables), 4.4), squeeze=False)
    for ax, (label, table) in zip(axes[0], tables.items()):
        ctxs = sorted({c for c, _ in table})
        dts = [d for d in DTYPE_ORDER if any(d == x for _, x in table)]
        width = 0.8 / len(dts)
        for i, dt in enumerate(dts):
            xs = [j + (i - (len(dts) - 1) / 2) * width for j in range(len(ctxs))]
            meas = [table.get((c, dt), ({"max_users": 0}, 0, 0))[0]["max_users"] for c in ctxs]
            ax.bar(xs, meas, width * 0.92, color=DTYPE_COLORS[dt], label=dt.upper())
            for x, c in zip(xs, ctxs):
                _, sure, maybe = table.get((c, dt), (None, 0, 0))
                ax.plot([x, x], [sure, maybe], color="black", lw=1.6)
                ax.plot([x - width * 0.3, x + width * 0.3], [maybe, maybe], color="black", lw=1)
        ax.set_xticks(range(len(ctxs)), [f"{c // 1024}K" for c in ctxs])
        ax.set_xlabel("Prompt length")
        ax.set_ylabel("Users that fit (measured)")
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", alpha=0.25)
    axes[0][0].legend(frameon=False)
    fig.text(0.5, -0.02, "Bars: measured. Black line: predicted range before the run (clearly fits to 100% of memory).",
             ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(res: Path, out: Path):
    plt = plt_or_none()
    rows = [r for r in read_csv(res / FOLDERS["f1_capacity"] / "capacity.csv") if r.get("fitted")]
    if not plt or not rows:
        return
    ctxs = sorted({r["context"] for r in rows})
    fig, axes = plt.subplots(1, len(ctxs), figsize=(4 * len(ctxs), 3.8), squeeze=False, sharey=False)
    for ax, ctx in zip(axes[0], ctxs):
        for dt, color in DTYPE_COLORS.items():
            if dt == "fp16":
                continue
            pts = sorted((r["batch"], r["decode_tok_per_s"] * r["batch"]) for r in rows
                         if r["context"] == ctx and r["dtype"] == dt and r["decode_tok_per_s"])
            if pts:
                ax.plot(*zip(*pts), marker="o", color=color, label=dt.upper())
        ax.set_title(f"{ctx // 1024}K prompt", fontsize=11)
        ax.set_xlabel("Users at once")
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("Total tokens / s")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def quality_section(res: Path, md: list):
    for key, label in (("f1_quality", "Feedback 1: answer quality at long prompts (L4, Qwen2.5-3B)"),
                       ("f2_quality", "Feedback 2: answer quality, Phi-3-mini (L4)"),
                       ("kivi_ours_quality", "KIVI vs HQQ in the harness: needle quality, Mistral-7B (L4)"),
                       ("kivi_qwen_quality", "KIVI on Qwen2.5-3B: needle quality (L4)"),
                       ("t4_fp16_quality", "T4 with FP16 weights and memory-efficient attention: quality")):
        rows = [r for r in sweep_rows(res / FOLDERS[key]) if r.get("quality_score") is not None]
        if not rows:
            continue
        md.append(f"## {label}\n\nSource: `{FOLDERS[key]}/`\n")
        md.append("| Prompt | Users | Cache | Needle score | Early | Middle | Late | Trials |")
        md.append("|---|---|---|---|---|---|---|---|")
        for r in sorted(rows, key=lambda r: (r["context"], r["batch"], r["dtype"])):
            md.append(f"| {r['context']:,} | {r['batch']} | {r['dtype'].upper()} | {r['quality_score']} | "
                      f"{r['quality_early']} | {r['quality_middle']} | {r['quality_late']} | {r['n_trials']} |")
        md.append("")


def prompts_section(res: Path, md: list):
    for key, label in (("f1_prompts", "Failure prompts, Qwen2.5-3B (L4), strict checker"),
                       ("f2_prompts", "Feedback 2: failure prompts, Phi-3-mini (L4)"),
                       ("kivi_ours_prompts", "KIVI vs HQQ in the harness: failure prompts, Mistral-7B (L4)"),
                       ("t4_fp16_prompts", "Failure prompts, Qwen2.5-3B on T4 with FP16 weights")):
        s = read_json(res / FOLDERS[key] / "prompt_scores.json")
        if not s:
            continue
        md.append(f"## {label}\n\nSource: `{FOLDERS[key]}/prompt_scores.json` (strict checker)\n")
        md.append("| Cache | Correct | Same output as BF16 |")
        md.append("|---|---|---|")
        for dt, v in s["by_dtype"].items():
            same = f"{v['same_output_as_bf16']}/{v['compared_with_bf16']}" if v["compared_with_bf16"] else "-"
            md.append(f"| {dt.upper()} | {v['correct']}/{v['scored']} | {same} |")
        md.append("")


def conclusions_section(res: Path, md: list):
    """Feedback 2: each Evaluation 2 conclusion, Qwen2.5-3B (Evaluation 2 + F1) next to Phi-3."""
    phi = sweep_rows(res / FOLDERS["f2_quality"]) + read_csv(res / FOLDERS["f2_capacity"] / "capacity.csv")
    qwen = sweep_rows(res / FOLDERS["f1_quality"]) + read_csv(res / FOLDERS["f1_capacity"] / "capacity.csv")
    if not phi:
        return
    md.append("## Feedback 2: do the Evaluation 2 conclusions hold for a large-cache model?\n")
    md.append("Each value compares a quantized cache with BF16 at the same prompt length and users.\n")
    md.append("| Conclusion from Evaluation 2 | Qwen2.5-3B (36 KiB/token) | Phi-3-mini (384 KiB/token) |")
    md.append("|---|---|---|")

    def pairs(rows, dt):
        bf = {(r["context"], r["batch"]): r for r in rows if r["dtype"] == "bf16" and r.get("fitted")}
        return [(bf[(r["context"], r["batch"])], r) for r in rows
                if r["dtype"] == dt and r.get("fitted") and (r["context"], r["batch"]) in bf]

    def quality_gap(rows, dt):
        ps = [(b["quality_score"], q["quality_score"]) for b, q in pairs(rows, dt)
              if b.get("quality_score") is not None and q.get("quality_score") is not None]
        return f"{min(q - b for b, q in ps):+.2f} worst case ({len(ps)} cells)" if ps else "-"

    def mem_saved(rows, dt):
        ps = [(b["peak_vram_gb"] - q["peak_vram_gb"]) / b["peak_vram_gb"] for b, q in pairs(rows, dt)]
        return f"up to {100 * max(ps):.0f}% ({len(ps)} cells)" if ps else "-"

    def time_added(rows, dt):
        ps = [(q["latency_s"] - b["latency_s"]) / b["latency_s"] for b, q in pairs(rows, dt)
              if b.get("latency_s") and q.get("latency_s")]
        return f"{100 * min(ps):+.0f}% to {100 * max(ps):+.0f}%" if ps else "-"

    md.append(f"| INT8 keeps the needle score | {quality_gap(qwen, 'int8')} | {quality_gap(phi, 'int8')} |")
    md.append(f"| INT4 loses needle score | {quality_gap(qwen, 'int4')} | {quality_gap(phi, 'int4')} |")
    md.append(f"| A smaller cache saves little memory (INT8) | {mem_saved(qwen, 'int8')} | {mem_saved(phi, 'int8')} |")
    md.append(f"| A smaller cache costs time (INT8) | {time_added(qwen, 'int8')} | {time_added(phi, 'int8')} |")
    md.append("")


def t4_attention(res: Path, md: list, out: Path):
    runs = {"BF16, default (Evaluation 2 path)": ("s0_t4_memory", "bf16"),
            "FP16, math attention (scores stored)": ("t4_fp16_math", "fp16"),
            "FP16, memory-efficient attention": ("t4_fp16_eff", "fp16")}
    data = {}
    for label, (key, weights) in runs.items():
        rows = [r for r in sweep_rows(res / FOLDERS[key]) if r["dtype"] == "bf16" and r["batch"] == 1]
        if rows:
            data[label] = (rows, weights, key)
    if not data:
        return
    md.append("## T4: which attention path fills memory\n")
    md.append("Unquantized cache, 1 user. Peak GiB, or OOM.\n")
    ctxs = sorted({r["context"] for rows, _, _ in data.values() for r in rows})
    md.append("| Path | " + " | ".join(f"{c:,}" for c in ctxs) + " | Source |")
    md.append("|---|" + "---|" * len(ctxs) + "---|")
    for label, (rows, _, key) in data.items():
        by = {r["context"]: r for r in rows}
        cells = [("OOM" if not by[c]["fitted"] else f"{by[c]['peak_vram_gb']:.2f}") if c in by else "-" for c in ctxs]
        md.append(f"| {label} | " + " | ".join(cells) + f" | `{FOLDERS[key]}/` |")
    md.append("")
    plt = plt_or_none()
    if not plt:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    colors = ["#5b6770", "#c0392b", "#1e8449"]
    for (label, (rows, weights, key)), color in zip(data.items(), colors):
        ok = sorted((r["context"], r["peak_vram_gb"]) for r in rows if r["fitted"])
        bad = sorted(r["context"] for r in rows if not r["fitted"])
        if ok:
            ax.plot(*zip(*ok), marker="o", color=color, label=label)
        for c in bad:
            ax.scatter([c], [14.56], marker="x", s=70, color=color)
        attn = "eager" if "math" in key else "sdpa"
        pc = sorted({r["context"] for r in rows})
        pred = [predict.predict(QWEN, "T4", "bf16", c, 1, weights=weights,
                                attn="eager" if (weights == "bf16" or "math" in key) else "sdpa")["peak_gib"] for c in pc]
        ax.plot(pc, pred, ls="--", lw=1, color=color, alpha=0.7)
    ax.axhline(14.56, color="#888", lw=1)
    ax.text(ctxs[0], 14.8, "T4 memory (14.56 GiB); x = out of memory", fontsize=8, color="#555")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctxs, [f"{c // 1024}K" for c in ctxs])
    ax.set_ylim(0, 18)
    ax.set_xlabel("Prompt length (1 user)")
    ax.set_ylabel("Peak GPU memory (GiB)")
    ax.set_title("Qwen2.5-3B on a T4. Solid: measured. Dashed: predicted before the run.", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def ablation(res: Path, md: list, out: Path):
    rows = read_csv(res / FOLDERS["ablation"] / "kv_ablation.csv")
    if not rows:
        return
    for r in rows:
        for k in ("niah_mean", "prompts_correct", "prompts_scored", "prompts_same_as_bf16", "peak_vram_gb", "latency_s"):
            r[k] = float(r[k]) if r.get(k) not in ("", None) else None
    md.append("## INT4 settings (KIVI ideas)\n\nSource: `kv_ablation_l4/kv_ablation.csv`\n")
    md.append("| Setting | Options | Cache | Prompt | Needle score | Prompts correct | Same as BF16 | Peak GiB | Time (s) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        pc = f"{r['prompts_correct']:.0f}/{r['prompts_scored']:.0f}" if r["prompts_scored"] else "-"
        same = f"{r['prompts_same_as_bf16']:.0f}" if r["prompts_same_as_bf16"] is not None else "-"
        md.append(f"| {r['setting']} | {r['options'] or '-'} | {r['dtype'].upper()} | {int(r['context']):,} | "
                  f"{r['niah_mean']} | {pc} | {same} | {r['peak_vram_gb'] or '-'} | {r['latency_s'] or '-'} |")
    md.append("")
    plt = plt_or_none()
    q = [r for r in rows if r["setting"] != "reference" and r["dtype"] == "int4"]
    if not plt or not q:
        return
    settings = list(dict.fromkeys(r["setting"] for r in q))
    ctxs = sorted({int(r["context"]) for r in q})
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    width = 0.8 / len(ctxs)
    for i, ctx in enumerate(ctxs):
        ys = [next((r["niah_mean"] for r in q if r["setting"] == s and int(r["context"]) == ctx), 0) for s in settings]
        ax.bar([j + (i - (len(ctxs) - 1) / 2) * width for j in range(len(settings))], ys, width * 0.9,
               label=f"INT4, {ctx // 1024}K prompt", color=["#e59866", "#c0392b"][i % 2])
    ref = [r for r in rows if r["setting"] == "reference"]
    if ref:
        ax.axhline(min(r["niah_mean"] for r in ref), color="#5b6770", ls="--", lw=1, label="BF16")
    ax.set_xticks(range(len(settings)), settings, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Needle score")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def kivi_section(res: Path, md: list, out_dir: Path):
    """Official KIVI on Mistral-7B: users, quality, prompts, and the paper's claims against the measurement."""
    folder = res / FOLDERS["kivi_official"]
    meta = read_json(folder / "kivi_meta.json")
    if not meta:
        return
    md.append("## KIVI's official code on Mistral-7B (L4)\n")
    md.append(f"Source: `{FOLDERS['kivi_official']}/`. torch {meta['torch']}, transformers {meta['transformers']}, "
              f"KIVI commit `{(meta.get('kivi_commit') or '')[:8]}`, group {meta['kivi_group']}, "
              f"{meta['kivi_residual']} recent tokens in FP16, matrix multiply: **{meta['kivi_matmul']}**"
              + (" (KIVI's CUDA kernel)" if meta['kivi_matmul'] == "cuda" else " (PyTorch stand-in: decode speed is not KIVI's)")
              + f", FlashAttention for the prompt: {meta.get('flash_attn')}.\n")
    needles = read_csv(folder / "kivi_needles.csv")
    for r in needles:
        r["niah_mean"] = float(r["niah_mean"]) if r.get("niah_mean") not in (None, "") else None
    if needles:
        ctxs = sorted({int(r["context"]) for r in needles})
        modes = list(dict.fromkeys(r["mode"] for r in needles))
        md.append("Needle score (mean of early / middle / late):\n")
        md.append("| Mode | " + " | ".join(f"{c:,}" for c in ctxs) + " |")
        md.append("|---|" + "---|" * len(ctxs))
        for m in modes:
            by = {int(r["context"]): r["niah_mean"] for r in needles if r["mode"] == m}
            md.append(f"| {m} | " + " | ".join(str(by.get(c, "-")) for c in ctxs) + " |")
        md.append("")
    pr = read_csv(folder / "kivi_prompts.csv")
    if pr:
        md.append("| Mode | Prompts correct | Same output as FP16 |")
        md.append("|---|---|---|")
        for m in dict.fromkeys(r["dtype"] for r in pr):
            rs = [r for r in pr if r["dtype"] == m]
            scored = [r for r in rs if r["correct"] not in ("", "None")]
            same = "-" if m == "fp16" else f"{sum(r['matches_bf16'] == 'True' for r in rs)}/{len(rs)}"
            md.append(f"| {m} | {sum(r['correct'] == 'True' for r in scored)}/{len(scored)} | {same} |")
        md.append("")
    cap = [r for r in read_csv(folder / "kivi_capacity.csv") if r.get("fitted")]
    probes = read_csv(folder / "kivi_probes.csv")
    if probes:
        best = {}
        for r in probes:
            if r["fits"] == "True":
                k = (r["mode"], int(r["context"]))
                best[k] = max(best.get(k, 0), int(r["batch"]))
        ctxs = sorted({c for _, c in best})
        md.append("Most users that fit:\n")
        md.append("| Mode | " + " | ".join(f"{c:,}" for c in ctxs) + " |")
        md.append("|---|" + "---|" * len(ctxs))
        for m in dict.fromkeys(r["mode"] for r in probes):
            md.append(f"| {m} | " + " | ".join(str(best.get((m, c), 0)) for c in ctxs) + " |")
        md.append("")
        claims = []
        for c in ctxs:
            f, k2 = best.get(("fp16", c), 0), best.get(("kivi2", c), 0)
            if f:
                claims.append(f"{c:,}: {k2 / f:.1f}x")
        same = {}
        for r in cap:
            same.setdefault((int(r["context"]), r["batch"]), {})[r["dtype"]] = r
        mem, thr = [], []
        for (c, b), d in sorted(same.items()):
            if "fp16" in d and "kivi2" in d:
                mem.append(f"{c:,} x {b}: {d['fp16']['peak_vram_gb'] / d['kivi2']['peak_vram_gb']:.2f}x")
        for c in ctxs:
            f = next((r for r in cap if r["dtype"] == "fp16" and int(r["context"]) == c and r["batch"] == best.get(("fp16", c))), None)
            k = next((r for r in cap if r["dtype"] == "kivi2" and int(r["context"]) == c and r["batch"] == best.get(("kivi2", c))), None)
            if f and k and f.get("decode_tok_per_s") and k.get("decode_tok_per_s"):
                thr.append(f"{c:,}: {k['decode_tok_per_s'] * k['batch'] / (f['decode_tok_per_s'] * f['batch']):.2f}x")
        md.append("The paper's claims (2-bit KIVI against FP16) and what we measured:\n")
        md.append("| Claim (Liu et al., ICML 2024) | Paper | Measured here |")
        md.append("|---|---|---|")
        md.append(f"| Peak memory, same load (weights included) | 2.6x less | {'; '.join(mem) or '-'} |")
        md.append(f"| Largest batch | up to 4x | {'; '.join(claims) or '-'} |")
        md.append(f"| Throughput at the largest batch | 2.35x-3.47x | {'; '.join(thr) or '-'} |")
        md.append("")
    cmp = read_json(res / FOLDERS["kivi_compare"] / "kivi_compare.json")
    if cmp:
        md.append(f"Our KIVI (`kivi_cache.py`) against the official code, greedy tokens on 3 needle prompts "
                  f"(source `{FOLDERS['kivi_compare']}/kivi_compare.json`):\n")
        md.append("| Pair | Identical tokens | First difference (per prompt) |")
        md.append("|---|---|---|")
        for k, v in cmp.items():
            md.append(f"| {k} | {v['identical_tokens_pct']}% | {v['first_difference']} |")
        md.append("")


def prediction_check(res: Path, md: list, out_dir: Path):
    """Every new measured row against predict.py (coefficients unchanged since Evaluation 2)."""
    plan = [("f1_capacity", QWEN, "bf16"), ("f2_capacity", PHI3, "bf16"), ("f2_quality", PHI3, "bf16"),
            ("f2_t4_memory", PHI3, "bf16"), ("s0_t4_memory", QWEN, "bf16"), ("t4_fp16_math", QWEN, "fp16"),
            ("t4_fp16_eff", QWEN, "fp16"), ("f1_quality", QWEN, "bf16"), ("kivi_ours_cap", MISTRAL, "bf16")]
    table = []
    for key, model, weights in plan:
        folder = res / FOLDERS[key]
        rows = sweep_rows(folder)
        probes = read_csv(folder / "probes.csv")
        for r in probes:
            r.update(fitted=str(r["fits"]) == "True", peak_vram_gb=float(r["peak_vram_gb"]) if r["peak_vram_gb"] else None,
                     model=model, gpu=read_json(folder / "capacity_summary.json")["gpu"], new_tokens=16)
        for r in rows + probes:
            model_r = r.get("model") or model
            new = r.get("new_tokens") or (16 if key in ("f2_t4_memory", "t4_fp16_math", "t4_fp16_eff") else 32)
            attn = "eager" if "math" in key else "sdpa"
            p = predict.predict(model_r, r["gpu"], r["dtype"], r["context"], r["batch"], int(new),
                                weights=weights, attn=attn)
            meas = r.get("peak_vram_gb")
            table.append({"run": FOLDERS[key], "model": model_r.split("/")[-1], "gpu": predict.gpu_info(r["gpu"])[0],
                          "dtype": r["dtype"], "context": r["context"], "batch": r["batch"],
                          "measured_gib": meas, "predicted_gib": p["peak_gib"],
                          "error_pct": round(100 * (p["peak_gib"] - meas) / meas, 1) if meas else None,
                          "measured_fits": r["fitted"], "predicted": p["verdict"]})
    if not table:
        return
    with open(out_dir / "predicted_vs_measured.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    md.append("## Predictions vs the Evaluation 3 measurements\n")
    md.append("Coefficients unchanged since Evaluation 2 (fitted on Qwen2.5-3B only). Source: `report/predicted_vs_measured.csv`.\n")
    md.append("| Run | Rows | Mean memory error | Fit / OOM called right | Borderline |")
    md.append("|---|---|---|---|---|")
    for run in dict.fromkeys(r["run"] for r in table):
        rs = [r for r in table if r["run"] == run]
        errs = [abs(r["error_pct"]) for r in rs if r["error_pct"] is not None]
        clear = [r for r in rs if r["predicted"] != "borderline"]
        right = sum((r["predicted"] == "fits") == r["measured_fits"] for r in clear)
        md.append(f"| `{run}` | {len(rs)} | {sum(errs) / len(errs):.1f}% | {right}/{len(clear)} | "
                  f"{sum(r['predicted'] == 'borderline' for r in rs)} |" if errs else
                  f"| `{run}` | {len(rs)} | - | {right}/{len(clear)} | {sum(r['predicted'] == 'borderline' for r in rs)} |")
    md.append("")
    plt = plt_or_none()
    pts = [r for r in table if r["measured_gib"]]
    if plt and pts:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for model, color in (("Qwen2.5-3B-Instruct", "#2471a3"), ("Phi-3-mini-128k-instruct", "#c0392b"),
                             ("Mistral-7B-Instruct-v0.3", "#1e8449")):
            g = [r for r in pts if r["model"] == model]
            ax.scatter([r["measured_gib"] for r in g], [r["predicted_gib"] for r in g], s=18, color=color, label=model)
        lim = max(max(r["measured_gib"] for r in pts), max(r["predicted_gib"] for r in pts)) * 1.05
        ax.plot([0, lim], [0, lim], ls="--", color="#888", lw=1)
        ax.set_xlabel("Measured peak (GiB)")
        ax.set_ylabel("Predicted before the run (GiB)")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "predicted_vs_measured.png", dpi=160)
        plt.close(fig)


def main():
    res = Path(sys.argv[1] if len(sys.argv) > 1 else "results_eval3")
    if not res.exists():
        raise SystemExit(f"{res} not found")
    out = res / "report"
    out.mkdir(exist_ok=True)
    md = ["# Evaluation 3 results\n", f"Generated by `analyze_eval3.py` from `{res}/`. "
          "Every number below comes from the file named in its section.\n"]
    found = [k for k, f in FOLDERS.items() if (res / f).exists()]
    md.append("Folders found: " + ", ".join(f"`{FOLDERS[k]}`" for k in found) + "\n")
    tables = {}
    t = capacity_section(res, "f1_capacity", QWEN, "Feedback 1: L4 pushed until each cache stops fitting (Qwen2.5-3B)", md)
    if t:
        tables["Qwen2.5-3B on L4 (36 KiB/token)"] = t
    t = capacity_section(res, "f2_capacity", PHI3, "Feedback 2: the same search with Phi-3-mini (L4)", md)
    if t:
        tables["Phi-3-mini on L4 (384 KiB/token)"] = t
    t = capacity_section(res, "kivi_ours_cap", MISTRAL, "KIVI vs HQQ in the harness: users per cache type, Mistral-7B (L4)", md)
    if t:
        plot_capacity({"Mistral-7B on L4 (128 KiB/token)": t}, out / "kivi_capacity_mistral.png")
    kivi_section(res, md, out)
    if "Qwen2.5-3B on L4 (36 KiB/token)" in tables:
        plot_capacity({k: v for k, v in tables.items() if "Qwen" in k}, out / "f1_capacity.png")
    if len(tables) == 2:
        plot_capacity(tables, out / "f2_capacity_vs_qwen.png")
    plot_tradeoff(res, out / "f1_tradeoff.png")
    quality_section(res, md)
    prompts_section(res, md)
    conclusions_section(res, md)
    if (res / "t4_kernel_check.txt").exists():
        md.append("## T4 kernel check\n\nSource: `t4_kernel_check.txt`\n\n```\n"
                  + (res / "t4_kernel_check.txt").read_text().strip() + "\n```\n")
    t4_attention(res, md, out / "t4_attention.png")
    ablation(res, md, out / "kv_ablation.png")
    prediction_check(res, md, out)
    (out / "EVAL3_RESULTS.md").write_text("\n".join(md))
    print(f"Wrote {out / 'EVAL3_RESULTS.md'} and charts:")
    for f in sorted(out.glob("*.png")):
        print(f"  {f}")


if __name__ == "__main__":
    main()
