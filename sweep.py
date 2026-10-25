@"
import csv
from pathlib import Path
from config import ExperimentConfig

def run_sweep(cfg: ExperimentConfig):
    results = []
    for ctx in cfg.context_lengths:
        for dt in cfg.dtypes:
            for bs in cfg.batch_sizes:
                if cfg.dry_run:
                    base = 6.0 + (ctx / 1024) * 1.5
                    vram = base if dt == "bf16" else base * 0.75
                    results.append({
                        "model": cfg.model_id,
                        "dtype": dt,
                        "context": ctx,
                        "batch": bs,
                        "peak_vram_gb": round(vram, 2),
                        "latency_s": round(1.5 + ctx/2000, 2),
                        "energy_j": round(200 + ctx/10, 1),
                        "fitted": True,
                    })
                else:
                    raise NotImplementedError("Real GPU path comes later")
    return results

def save_csv(results, path="results/sweep.csv"):
    Path(path).parent.mkdir(exist_ok=True)
    if not results:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {path}")

if __name__ == "__main__":
    cfg = ExperimentConfig(dry_run=True)
    res = run_sweep(cfg)
    save_csv(res)
    for r in res:
        print(r)
"@ | Out-File -Encoding utf8 sweep.py