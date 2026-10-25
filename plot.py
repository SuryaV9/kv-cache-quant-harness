"""GPU-agnostic tradeoff plots with OOM markers. Defaults to batch=4 for clear crossover."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

def load_results(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def plot_tradeoff(results, out_path="plots/l4_crossover_batch4.png", batch_filter=4):
    Path(out_path).parent.mkdir(exist_ok=True)

    # Filter to one batch size
    results = [r for r in results if int(r["batch"]) == batch_filter]
    if not results:
        print(f"No data for batch={batch_filter}")
        return

    gpu_name = results[0].get("gpu", "Unknown GPU")

    series = {}
    for r in results:
        key = r["dtype"].lower()
        ctx = int(r["context"])
        fitted = str(r.get("fitted", "True")).lower() == "true"
        series.setdefault(key, {"ctx": [], "vram": [], "energy": [], "fitted": []})
        series[key]["ctx"].append(ctx)
        series[key]["vram"].append(float(r["peak_vram_gb"]))
        series[key]["energy"].append(float(r["energy_j"]))
        series[key]["fitted"].append(fitted)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    colors = {"bf16": "#2c5282", "int8": "#38a169", "int4": "#dd6b20"}
    markers = {"bf16": "o", "int8": "s", "int4": "^"}

    for dt, vals in series.items():
        c = colors.get(dt, "gray")
        m = markers.get(dt, "o")

        ok = [(ctx, v, e) for ctx, v, e, f in zip(vals["ctx"], vals["vram"], vals["energy"], vals["fitted"]) if f]
        bad = [(ctx, v, e) for ctx, v, e, f in zip(vals["ctx"], vals["vram"], vals["energy"], vals["fitted"]) if not f]

        if ok:
            ctxs, vrams, energies = zip(*sorted(ok))
            ax1.plot(ctxs, vrams, marker=m, label=dt.upper(), color=c, linewidth=2)
            ax2.plot(ctxs, energies, marker=m, label=dt.upper(), color=c, linewidth=2)
        if bad:
            ctxs, vrams, energies = zip(*bad)
            ax1.scatter(ctxs, vrams, marker="x", s=100, color="red", zorder=5, linewidths=2)
            ax2.scatter(ctxs, energies, marker="x", s=100, color="red", zorder=5, linewidths=2)

    ax1.set_xlabel("Context Length (tokens)")
    ax1.set_ylabel("Peak VRAM (GB)")
    ax1.set_title(f"Memory — batch={batch_filter} (red ✕ = OOM)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Context Length (tokens)")
    ax2.set_ylabel("Energy (J)")
    ax2.set_title(f"Energy — batch={batch_filter} (red ✕ = OOM)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f"KV-Cache Quantization Crossover\nGPU: {gpu_name}", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    results = load_results("results/l4_crossover.csv")
    plot_tradeoff(results, batch_filter=4)