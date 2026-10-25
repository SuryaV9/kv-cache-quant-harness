"""GPU-agnostic tradeoff plots. Shows which GPU the data came from."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

def load_results(path="results/a100_qwen2.5-3b_512-8192_bf16-int8-int4.csv"):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def plot_tradeoff(results, out_path="plots/tradeoff_a100_qwen2.5-3b_512-8192_bf16-int8-int4.png"):
    Path(out_path).parent.mkdir(exist_ok=True)

    # Detect GPU (assumes one GPU per file for now)
    gpu_name = results[0].get("gpu", "Unknown GPU") if results else "Unknown GPU"

    series = {}
    for r in results:
        key = r["dtype"].lower()
        ctx = int(r["context"])
        series.setdefault(key, {"ctx": [], "vram": [], "energy": []})
        series[key]["ctx"].append(ctx)
        series[key]["vram"].append(float(r["peak_vram_gb"]))
        series[key]["energy"].append(float(r["energy_j"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    colors = {"bf16": "#2c5282", "int8": "#38a169", "int4": "#dd6b20"}
    markers = {"bf16": "o", "int8": "s", "int4": "^"}

    for dt, vals in series.items():
        pairs = sorted(zip(vals["ctx"], vals["vram"], vals["energy"]))
        if not pairs:
            continue
        ctxs, vrams, energies = zip(*pairs)
        c = colors.get(dt, "gray")
        m = markers.get(dt, "o")
        ax1.plot(ctxs, vrams, marker=m, label=dt.upper(), color=c, linewidth=2)
        ax2.plot(ctxs, energies, marker=m, label=dt.upper(), color=c, linewidth=2)

    ax1.set_xlabel("Context Length (tokens)")
    ax1.set_ylabel("Peak VRAM (GB)")
    ax1.set_title("Memory")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Context Length (tokens)")
    ax2.set_ylabel("Energy (J)")
    ax2.set_title("Energy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Optional sweet-spot line (adjust later)
    for ax in (ax1, ax2):
        ax.axvline(x=4096, color="red", linestyle="--", alpha=0.5)

    plt.suptitle(f"KV-Cache Quantization Tradeoff\nGPU: {gpu_name}", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}  |  GPU: {gpu_name}")

if __name__ == "__main__":
    results = load_results("results/a100_qwen2.5-3b_512-8192_bf16-int8-int4.csv")
    plot_tradeoff(results)