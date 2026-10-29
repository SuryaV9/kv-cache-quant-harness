"""Sweep with dry-run and real GPU path. GPU-agnostic. Optional quality."""
import csv
import time
from pathlib import Path

import torch
import pynvml

from config import ExperimentConfig
from runtime import load_model, generate
from quality import score_niah

def get_gpu_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"

def measure_real(cfg, model, tokenizer, context_len, dtype, batch_size):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_energy = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
    t0 = time.perf_counter()

    try:
        generate(
            model, tokenizer,
            context_len=context_len,
            dtype=dtype,
            max_new_tokens=cfg.max_new_tokens,
            batch_size=batch_size,
            cache_backend=cfg.cache_backend,
        )
        fitted = True
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            fitted = False
        else:
            raise
    finally:
        torch.cuda.synchronize()

    latency = time.perf_counter() - t0
    energy_j = (pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) - start_energy) / 1000.0
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    quality = None
    if getattr(cfg, "measure_quality", False) and fitted:
        quality = score_niah(model, tokenizer, dtype, context_len=context_len,
                             cache_backend=cfg.cache_backend)

    return {
        "model": cfg.model_id,
        "dtype": dtype,
        "context": context_len,
        "batch": batch_size,
        "gpu": get_gpu_name(),
        "peak_vram_gb": round(peak_gb, 2),
        "latency_s": round(latency, 2),
        "energy_j": round(energy_j, 1),
        "fitted": fitted,
        "quality_score": quality,
    }

def run_sweep(cfg: ExperimentConfig):
    results = []
    model = tokenizer = None

    if not cfg.dry_run:
        print(f"Loading {cfg.model_id} on {get_gpu_name()}...")
        model, tokenizer = load_model(cfg.model_id)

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
                        "gpu": "dry-run",
                        "peak_vram_gb": round(vram, 2),
                        "latency_s": round(1.5 + ctx / 2000, 2),
                        "energy_j": round(200 + ctx / 10, 1),
                        "fitted": True,
                        "quality_score": 1.0,
                    })
                else:
                    print(f"Running {dt} @ {ctx} batch={bs} on {get_gpu_name()}...")
                    r = measure_real(cfg, model, tokenizer, ctx, dt, bs)
                    results.append(r)
                    print(r)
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