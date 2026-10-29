"""Live comprehensive report on GPU."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import torch

from config import ExperimentConfig
import sweep
from quality import score_niah
from runtime import load_model
from feasibility import normalize_sweep_rows, merge_results, save_feasibility_report

def get_gpu_tag():
    name = torch.cuda.get_device_name(0).lower()
    for k in ["a100", "l4", "t4", "h100"]:
        if k in name:
            return k
    return "gpu"

def plot_combined(sys_results, qual_results, out_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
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
               for r in qual_results if r["dtype"] == dt]
        if pts:
            xs, ys = zip(*sorted(pts))
            axes[2].plot(xs, ys, marker="o", color=c, label=dt.upper(), lw=2)
    axes[2].set_title("NIAH Quality")
    axes[2].set_ylim(0, 1.05)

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

    print("Quality sweep...")
    model, tokenizer = load_model(cfg.model_id)
    qual = []
    for dt in cfg.dtypes:
        for ctx in cfg.context_lengths:
            s = score_niah(model, tokenizer, dt, context_len=ctx, position="late")
            qual.append({"dtype": dt, "context": ctx, "quality": s})
            print(dt, ctx, s)

    with open(out_dir / "quality.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dtype","context","quality"])
        w.writeheader(); w.writerows(qual)

    title = f"KV-Cache Quantization — {sys_results[0]['gpu']}\n{cfg.model_id}"
    plot_combined(sys_results, qual, out_dir / "combined.png", title)

    print("Feasibility analysis...")
    merged = merge_results(normalize_sweep_rows(sys_results), qual)
    save_feasibility_report(
        merged, gpu_name=sys_results[0]["gpu"], model_id=cfg.model_id,
        out_dir=out_dir, default_quality_threshold=0.8,
    )

    print("Done →", out_dir)

if __name__ == "__main__":
    generate_report()