"""Live comprehensive report on GPU."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import torch

def _is_oom(e):
    return "out of memory" in str(e).lower()

from config import ExperimentConfig
import sweep
from quality import score_niah_positions
from perplexity import compute_perplexity
from runtime import load_model
from feasibility import normalize_sweep_rows, merge_results, save_feasibility_report

def get_gpu_tag():
    name = torch.cuda.get_device_name(0).lower()
    for k in ["a100", "l4", "t4", "h100"]:
        if k in name:
            return k
    return "gpu"

def plot_combined(sys_results, qual_results, out_path, title, ppl_results=None):
    n_panels = 4 if ppl_results else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(14 if n_panels == 3 else 18, 4.3))
    colors = {"bf16": "#2c5282", "int8": "#38a169", "int4": "#dd6b20"}

    for dt, c in colors.items():
        pts = [(int(r["context"]), float(r["peak_vram_gb"]))
               for r in sys_results if r["dtype"] == dt and str(r.get("fitted","true")).lower()=="true"]
        if pts:
            xs, ys = zip(*sorted(pts))
            axes[0].plot(xs, ys, marker="o", color=c, label=dt.upper(), lw=2)
    axes[0].set_title("Peak VRAM (GB)")

    for dt, c in colors.items():
        pts = [(int(r["context"]), float(r["energy_j"]))
               for r in sys_results if r["dtype"] == dt and str(r.get("fitted","true")).lower()=="true"]
        if pts:
            xs, ys = zip(*sorted(pts))
            axes[1].plot(xs, ys, marker="o", color=c, label=dt.upper(), lw=2)
    axes[1].set_title("Energy (J)")

    for dt, c in colors.items():
        pts = [(int(r["context"]), float(r["quality"]))
               for r in qual_results if r["dtype"] == dt and r.get("quality") is not None]
        if pts:
            xs, ys = zip(*sorted(pts))
            axes[2].plot(xs, ys, marker="o", color=c, label=dt.upper(), lw=2)
    axes[2].set_title("NIAH Quality (mean over positions)")
    axes[2].set_ylim(0, 1.05)

    if ppl_results:
        for dt, c in colors.items():
            pts = [(int(r["context"]), float(r["perplexity"]))
                   for r in ppl_results if r["dtype"] == dt and r.get("perplexity") is not None]
            if pts:
                xs, ys = zip(*sorted(pts))
                axes[3].plot(xs, ys, marker="o", color=c, label=dt.upper(), lw=2)
        axes[3].set_title("Perplexity (lower = better)")

    for ax in axes:
        ax.set_xlabel("Context")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print("Saved", out_path)

def generate_report():
    gpu_tag = get_gpu_tag()
    cfg = ExperimentConfig(
        dry_run=False,
        context_lengths=[2048, 8192, 16384],
        dtypes=["bf16", "int8", "int4"],
        batch_sizes=[1],
        max_new_tokens=32,
    )
    model_short = cfg.model_id.split("/")[-1].replace(".", "")
    out_dir = Path(f"results/report_{gpu_tag}_{model_short}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Systems sweep...")
    sys_results = sweep.run_sweep(cfg)
    sweep.save_csv(sys_results, out_dir / "systems.csv")

    print("Quality sweep (NIAH across early/middle/late positions)...")
    model, tokenizer = load_model(cfg.model_id)
    qual = []            # aggregated: dtype, context, quality (mean over positions)
    qual_by_position = []  # detailed: dtype, context, position, quality
    for dt in cfg.dtypes:
        for ctx in cfg.context_lengths:
            try:
                scores = score_niah_positions(model, tokenizer, dt, context_len=ctx)
            except RuntimeError as e:
                if not _is_oom(e):
                    raise
                torch.cuda.empty_cache()
                print(f"  OOM during NIAH at {dt} ctx={ctx} — skipping cell")
                scores = {"early": None, "middle": None, "late": None, "mean": None}
            qual.append({"dtype": dt, "context": ctx, "quality": scores["mean"]})
            for pos in ("early", "middle", "late"):
                qual_by_position.append({"dtype": dt, "context": ctx, "position": pos,
                                          "quality": scores[pos]})
            print(dt, ctx, scores)

    with open(out_dir / "quality.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dtype", "context", "quality"])
        w.writeheader(); w.writerows(qual)

    with open(out_dir / "quality_by_position.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dtype", "context", "position", "quality"])
        w.writeheader(); w.writerows(qual_by_position)

    print("Perplexity sweep (teacher-forced, cache carried across chunks)...")
    ppl = []
    for dt in cfg.dtypes:
        for ctx in cfg.context_lengths:
            try:
                r = compute_perplexity(model, tokenizer, dt, context_len=ctx)
            except ImportError as e:
                print(f"  cache class unavailable for perplexity at {dt} ctx={ctx} ({e}) — skipping cell")
                r = {"perplexity": None, "n_tokens": 0, "tiled": None}
            except RuntimeError as e:
                if not _is_oom(e):
                    raise
                torch.cuda.empty_cache()
                print(f"  OOM during perplexity at {dt} ctx={ctx} — skipping cell")
                r = {"perplexity": None, "n_tokens": 0, "tiled": None}
            ppl.append({"dtype": dt, "context": ctx, "perplexity": r["perplexity"],
                        "n_tokens": r["n_tokens"], "tiled": r["tiled"]})
            print(dt, ctx, r)

    with open(out_dir / "perplexity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dtype", "context", "perplexity", "n_tokens", "tiled"])
        w.writeheader(); w.writerows(ppl)

    title = f"KV-Cache Quantization — {sys_results[0]['gpu']}\n{cfg.model_id}"
    plot_combined(sys_results, qual, out_dir / "combined.png", title, ppl_results=ppl)

    print("Feasibility analysis...")
    merged = merge_results(normalize_sweep_rows(sys_results), qual, ppl)
    save_feasibility_report(
        merged, gpu_name=sys_results[0]["gpu"], model_id=cfg.model_id,
        out_dir=out_dir, default_quality_threshold=0.8,
    )

    print("Done →", out_dir)

if __name__ == "__main__":
    generate_report()