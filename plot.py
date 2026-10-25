"""Read results/sweep.csv and save a VRAM tradeoff plot."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

def load_results(path="results/sweep.csv"):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def plot_vram(results, out_path="plots/vram_tradeoff.png"):
    Path(out_path).parent.mkdir(exist_ok=True)

    # group by dtype
    data = {}
    for r in results:
        dt = r["dtype"]
        ctx = int(r["context"])
        vram = float(r["peak_vram_gb"])
        data.setdefault(dt, {"ctx": [], "vram": []})
        data[dt]["ctx"].append(ctx)
        data[dt]["vram"].append(vram)

    plt.figure(figsize=(7, 4.5))
    for dt, vals in data.items():
        # sort by context
        pairs = sorted(zip(vals["ctx"], vals["vram"]))
        ctxs, vrams = zip(*pairs)
        plt.plot(ctxs, vrams, marker="o", label=dt.upper())

    plt.xlabel("Context Length (tokens)")
    plt.ylabel("Peak VRAM (GB)")
    plt.title("KV-Cache Quantization — Peak VRAM vs Context")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    results = load_results()
    plot_vram(results)