"""Sweep with dry-run and real GPU path. GPU-agnostic. Optional quality.

Measurement protocol
--------------------
For each (dtype, context_len, batch_size) cell:
  1. n_warmup throwaway runs  — lets CUDA JIT-compile kernels and fills the
     GPU caches so the first measured run is not artificially slow.
  2. n_trials measured runs   — each run records peak VRAM, wall-clock
     latency, and energy independently.
  3. Mean ± std are written to CSV.  The mean columns keep the original names
     (peak_vram_gb, latency_s, energy_j) so plot.py / report.py are unchanged.
"""
import csv
import json
import time
from pathlib import Path

import torch
import pynvml

from config import ExperimentConfig
from environment import collect_metadata
from runtime import load_model, generate
from quality import score_niah_positions

def get_gpu_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"

def _stats(vals):
    """Return (mean, std) for a list of floats, both rounded to 3 d.p.
    Returns (None, None) when vals is empty (e.g. after an OOM on trial 1)."""
    if not vals:
        return None, None
    n = len(vals)
    mean = sum(vals) / n
    variance = sum((v - mean) ** 2 for v in vals) / n if n > 1 else 0.0
    return round(mean, 3), round(variance ** 0.5, 3)


def _run_once(model, tokenizer, context_len, dtype, max_new_tokens,
              batch_size, cache_backend):
    """Single generate call; raises RuntimeError on OOM so the caller decides."""
    generate(
        model, tokenizer,
        context_len=context_len,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        cache_backend=cache_backend,
    )


def measure_trials(cfg, model, tokenizer, context_len, dtype, batch_size):
    """Run warmup + n_trials measured generations; return mean ± std per metric.

    Warmup runs are identical to measured runs but their timings are discarded.
    If an OOM occurs during warmup we skip the cell immediately (no point
    measuring a config that doesn't fit).  An OOM during a measured trial
    records fitted=False and stops collecting further trials.
    """
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    n_warmup = cfg.n_warmup
    n_trials = cfg.n_trials

    gen_kwargs = dict(
        model=model, tokenizer=tokenizer,
        context_len=context_len, dtype=dtype,
        max_new_tokens=cfg.max_new_tokens,
        batch_size=batch_size, cache_backend=cfg.cache_backend,
    )

    # ── Warmup ────────────────────────────────────────────────────────────────
    for w in range(n_warmup):
        try:
            torch.cuda.synchronize()
            _run_once(**gen_kwargs)
            torch.cuda.synchronize()
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                print(f"  OOM during warmup {w+1}/{n_warmup} — skipping cell")
                return _oom_result(cfg, dtype, context_len, batch_size)
            raise

    # ── Measured trials ───────────────────────────────────────────────────────
    # Each trial times two passes so prefill and decode are separated — they
    # have very different performance profiles (prefill is compute-bound,
    # decode is memory-bound, and KV-cache quantization mainly affects decode):
    #   • prefill probe (max_new_tokens=1) → time to first token (TTFT).
    #   • full pass      (max_new_tokens=N) → total latency; decode time is the
    #     remainder (total − prefill), covering the other N−1 tokens.
    # Both passes are greedy (do_sample=False) so the first token is identical
    # and the subtraction is consistent.  VRAM and energy are measured around
    # the full pass only, so the short prefill probe does not inflate them.
    latencies, energies, vrams = [], [], []
    prefill_lat, decode_lat, tok_per_s = [], [], []
    fitted = True

    prefill_kwargs = {**gen_kwargs, "max_new_tokens": 1}
    decode_tokens = max(cfg.max_new_tokens - 1, 0)

    for t in range(n_trials):
        try:
            # --- prefill probe: time to first token ---
            torch.cuda.synchronize()
            tp = time.perf_counter()
            _run_once(**prefill_kwargs)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - tp

            # --- full pass: VRAM + energy + total latency ---
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            try:
                e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            except pynvml.NVMLError:
                e0 = None

            t0 = time.perf_counter()
            _run_once(**gen_kwargs)
            torch.cuda.synchronize()
            total_s = time.perf_counter() - t0
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                fitted = False
                print(f"  OOM on trial {t+1}/{n_trials}")
                break
            raise

        latencies.append(total_s)
        vrams.append(torch.cuda.max_memory_allocated() / 1024 ** 3)

        decode_s = max(total_s - prefill_s, 0.0)
        prefill_lat.append(prefill_s)
        decode_lat.append(decode_s)
        if decode_s > 0 and decode_tokens > 0:
            tok_per_s.append(decode_tokens / decode_s)

        try:
            e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            energies.append((e1 - e0) / 1000.0 if e0 is not None else None)
        except pynvml.NVMLError:
            energies.append(None)

    # Drop None energy readings before computing stats
    valid_energies = [e for e in energies if e is not None]

    lat_mean, lat_std = _stats(latencies)
    eng_mean, eng_std = _stats(valid_energies)
    vrm_mean, vrm_std = _stats(vrams)
    pre_mean, pre_std = _stats(prefill_lat)
    dec_mean, dec_std = _stats(decode_lat)
    tps_mean, tps_std = _stats(tok_per_s)

    # Quality is scored with the needle early, in the middle and late. The
    # quantized cache keeps the newest tokens (residual_length, 128 by default)
    # unquantized, so a late needle alone never reads quantized entries.
    quality = None
    q_pos = {}
    if cfg.measure_quality and fitted:
        try:
            q_pos = score_niah_positions(model, tokenizer, dtype, context_len=context_len,
                                         cache_backend=cfg.cache_backend,
                                         needles=cfg.needles, batch_size=batch_size)
            quality = q_pos["mean"]
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            torch.cuda.empty_cache()
            print("  OOM during quality scoring — quality left empty for this cell")

    return {
        "model": cfg.model_id,
        "dtype": dtype,
        "context": context_len,
        "batch": batch_size,
        "gpu": get_gpu_name(),
        "n_warmup": n_warmup,
        "n_trials": len(latencies),        # actual completed trials
        # means — keep original column names so plot.py / report.py are unchanged
        "peak_vram_gb": vrm_mean,
        "latency_s": lat_mean,
        "energy_j": eng_mean,
        # latency breakdown — prefill (TTFT) vs decode, plus decode throughput
        "prefill_s": pre_mean,
        "decode_s": dec_mean,
        "decode_tok_per_s": tps_mean,
        # standard deviations — new columns
        "peak_vram_std_gb": vrm_std,
        "latency_std_s": lat_std,
        "energy_std_j": eng_std,
        "prefill_std_s": pre_std,
        "decode_std_s": dec_std,
        "decode_tok_per_s_std": tps_std,
        "fitted": fitted,
        "quality_score": quality,          # mean over the three needle positions
        "quality_early": q_pos.get("early"),
        "quality_middle": q_pos.get("middle"),
        "quality_late": q_pos.get("late"),
    }


def _oom_result(cfg, dtype, context_len, batch_size):
    """Sentinel row for a cell that OOM-ed before any measurement."""
    return {
        "model": cfg.model_id,
        "dtype": dtype,
        "context": context_len,
        "batch": batch_size,
        "gpu": get_gpu_name(),
        "n_warmup": cfg.n_warmup,
        "n_trials": 0,
        "peak_vram_gb": None,
        "latency_s": None,
        "energy_j": None,
        "prefill_s": None,
        "decode_s": None,
        "decode_tok_per_s": None,
        "peak_vram_std_gb": None,
        "latency_std_s": None,
        "energy_std_j": None,
        "prefill_std_s": None,
        "decode_std_s": None,
        "decode_tok_per_s_std": None,
        "fitted": False,
        "quality_score": None,
        "quality_early": None,
        "quality_middle": None,
        "quality_late": None,
    }

def run_sweep(cfg: ExperimentConfig, checkpoint_path=None):
    """checkpoint_path: if given, the CSV is rewritten there after every cell,
    so a run that is cut off (session timeout, crash) keeps what it measured."""
    results = []
    model = tokenizer = None

    if not cfg.dry_run:
        print(f"Loading {cfg.model_id} on {get_gpu_name()}...")
        model, tokenizer = load_model(cfg.model_id)

    total = len(cfg.context_lengths) * len(cfg.dtypes) * len(cfg.batch_sizes)
    cell = 0
    for ctx in cfg.context_lengths:
        for dt in cfg.dtypes:
            for bs in cfg.batch_sizes:
                cell += 1
                if cfg.dry_run:
                    # Dry-run: synthetic numbers so the pipeline can be tested
                    # without a GPU.  Std fields are 0 (single synthetic point).
                    base = 6.0 + (ctx / 1024) * 1.5
                    vram = base if dt == "bf16" else base * 0.75
                    latency = round(1.5 + ctx / 2000, 2)
                    # prefill grows with context (compute-bound); decode is the
                    # remainder and yields the synthetic tokens/sec.
                    prefill = round(0.3 + ctx / 10000, 3)
                    decode = round(max(latency - prefill, 0.001), 3)
                    dec_tokens = max(cfg.max_new_tokens - 1, 0)
                    results.append({
                        "model": cfg.model_id,
                        "dtype": dt,
                        "context": ctx,
                        "batch": bs,
                        "gpu": "dry-run",
                        "n_warmup": cfg.n_warmup,
                        "n_trials": cfg.n_trials,
                        "peak_vram_gb": round(vram, 2),
                        "latency_s": latency,
                        "energy_j": round(200 + ctx / 10, 1),
                        "prefill_s": prefill,
                        "decode_s": decode,
                        "decode_tok_per_s": round(dec_tokens / decode, 1) if decode > 0 else None,
                        "peak_vram_std_gb": 0.0,
                        "latency_std_s": 0.0,
                        "energy_std_j": 0.0,
                        "prefill_std_s": 0.0,
                        "decode_std_s": 0.0,
                        "decode_tok_per_s_std": 0.0,
                        "fitted": True,
                        "quality_score": 1.0,
                        "quality_early": 1.0,
                        "quality_middle": 1.0,
                        "quality_late": 1.0,
                    })
                else:
                    print(
                        f"[{cell}/{total}] {dt} ctx={ctx} batch={bs} "
                        f"({cfg.n_warmup}w + {cfg.n_trials}t) ..."
                    )
                    r = measure_trials(cfg, model, tokenizer, ctx, dt, bs)
                    results.append(r)
                    print(
                        f"  vram={r['peak_vram_gb']}±{r['peak_vram_std_gb']} GB  "
                        f"lat={r['latency_s']}±{r['latency_std_s']} s  "
                        f"prefill={r['prefill_s']}s decode={r['decode_s']}s "
                        f"({r['decode_tok_per_s']} tok/s)  "
                        f"energy={r['energy_j']}±{r['energy_std_j']} J  "
                        f"fitted={r['fitted']}"
                    )
                    if checkpoint_path:
                        save_csv(results, checkpoint_path, quiet=True)
    return results

def save_csv(results, path="results/sweep.csv", quiet=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not results:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    if not quiet:
        print(f"Saved {path}")


def save_metadata(meta, path="results/metadata.json"):
    """Write environment snapshot as a JSON sidecar next to the CSV.

    Storing this alongside every run means results are always paired with the
    exact software stack and GPU state that produced them — essential for
    reproducibility and for comparing runs across machines.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    cfg = ExperimentConfig(dry_run=True)
    res = run_sweep(cfg)
    save_csv(res)
    # Metadata is always written, even in dry-run, so the file exists for
    # inspection and the collected_at timestamp marks when the sweep ran.
    save_metadata(collect_metadata())