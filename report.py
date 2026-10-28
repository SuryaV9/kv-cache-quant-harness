"""Flexible report. Can run live on GPU or offline from existing CSVs."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def plot_combined(sys_results, qual_results, out_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    colors = {"bf16": "#2c5282", "int8": "#38a169", "int4": "#dd6b20"}
    dtypes = ["bf16", "int8", "int4"]

    for dt in dtypes:
        pts = [(int(r["context"]), float(r["peak_vram_gb"]))
               for r in sys_results
               if r["dtype"] == dt and str(r.get("fitted", "true")).lower() == "true"]
        if pts:
            xs, ys = zip(*sorted(pts))
            axes[0].plot(xs, ys, marker="o", color=colors[dt], label=dt.upper(), linewidth=2)
    axes[0].set_title("Peak VRAM")
    axes[0].set_ylabel("GB")

    for dt in dtypes:
        pts = [(int(r["context"]), float(r["energy_j"]))
               for r in sys_results
               if r["dtype"] == dt and str(r.get("fitted", "true")).lower() == "true"]
        if pts:
            xs, ys = zip(*sorted(pts))
            axes[1].plot(xs, ys, marker="o", color=colors[dt], label=dt.upper(), linewidth=2)
    axes[1].set_title("Energy")
    axes[1].set_ylabel("Joules")

    for dt in dtypes:
        pts = [(int(r["context"]), float(r["quality"]))
               for r in qual_results if r["dtype"] == dt]
        if pts:
            xs, ys = zip(*sorted(pts))
            axes[2].plot(xs, ys, marker="o", color=colors[dt], label=dt.upper(), linewidth=2)
    axes[2].set_title("NIAH Quality")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0, 1.05)

    for ax in axes:
        ax.set_xlabel("Context Length (tokens)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

def report_from_csvs(systems_csv, quality_csv, out_dir="results/report_offline", title=None):
    """Offline path: no GPU, no model load. Just plot existing results."""
    sys_results = load_csv(systems_csv)
    qual_results = load_csv(quality_csv)

    if title is None:
        gpu = sys_results[0].get("gpu", "Unknown") if sys_results else "Unknown"
        model = sys_results[0].get("model", "") if sys_results else ""
        title = f"KV-Cache Quantization — {gpu}\n{model}"

    out_path = Path(out_dir) / "combined.png"
    plot_combined(sys_results, qual_results, out_path, title)
    print(f"Offline report complete → {out_dir}")
    return out_dir

# Optional live path (only imported/used when GPU is available)
def generate_report_live():
    try:
        import torch
        from config import ExperimentConfig
        import sweep
        from quality import score_niah
        from runtime import load_model
    except ImportError as e:
        print("Live mode requires torch + project modules:", e)
        return

    if not torch.cuda.is_available():
        print("No GPU detected. Use report_from_csvs() for offline plotting.")
        return

    # ... (live sweep code can be added here if needed)
    print("Live mode not fully expanded in this snippet — use offline path for now.")

if __name__ == "__main__":
    # Example offline usage (edit paths)
    report_from_csvs(
        systems_csv="results/l4_crossover.csv",
        quality_csv="results/quality_full.csv",
        out_dir="results/report_offline",
    )