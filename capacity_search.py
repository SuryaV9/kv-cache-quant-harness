"""Push a GPU until each KV-cache type stops fitting, then measure what the
extra room costs.

For every context length and cache type it finds the largest number of
concurrent users (batch size) that fits: batch 1, 2, 4, 8 ... until a run
runs out of memory, then bisection between the last fit and the first
failure. Each probe is one short generation (16 new tokens).

Then, at every context length, it measures with warmup + trials:
  - each cache type at its own largest batch   ("how many users can it serve")
  - each cache type at BF16's largest batch    ("what does it cost at the same load")

Usage:
    python capacity_search.py --model Qwen/Qwen2.5-3B-Instruct \\
        --contexts 8192,16384,24576,32768 --out results_eval3/l4_qwen3b_capacity
    python capacity_search.py --model microsoft/Phi-3-mini-128k-instruct \\
        --contexts 4096,8192,16384,32768 --max-batch 16 --out results_eval3/l4_phi3_capacity

Writes into --out:
  probes.csv              every fit / out-of-memory probe
  capacity.csv            measured rows (same columns as the sweep CSVs)
  capacity_summary.json   largest batch per context and cache type, and the
                          cost at those points
  monitor/                GPU power, clock and temperature samples
The CSVs are rewritten after every probe / cell, so a cut-off run keeps its work, and a
re-run with the same --out reuses every probe and measured cell already on disk (--fresh
starts over). Before each search and each measured cell the GPU is cooled (thermal.py).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch

from background_monitor import BackgroundMonitor
from config import ExperimentConfig
from runtime import generate, load_model, run_settings, set_phase_hook
from sweep import _ordered, get_gpu_name, measure_trials, save_csv
from thermal import wait_until_cool

GIB = 1024 ** 3
OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)   # torch < 2.5 has only the cuda one


def _is_oom(e: Exception) -> bool:
    return isinstance(e, OOM) or "out of memory" in str(e).lower()


def probe(model, tokenizer, context_len, dtype, batch, new_tokens):
    """One short generation. Returns (fits, peak_gib, seconds)."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        generate(model, tokenizer, context_len=context_len, dtype=dtype,
                 max_new_tokens=new_tokens, batch_size=batch, mark_phases=False)
        torch.cuda.synchronize()
    except (RuntimeError, OOM) as e:
        if not _is_oom(e):
            raise
        torch.cuda.empty_cache()
        return False, None, round(time.perf_counter() - t0, 2)
    return True, round(torch.cuda.max_memory_allocated() / GIB, 3), round(time.perf_counter() - t0, 2)


def largest_batch(fits, max_batch):
    """Largest b in 1..max_batch with fits(b) True, assuming fit is monotonic in b.
    Doubles (capped at max_batch) until a failure, then bisects. Returns 0 if
    batch 1 does not fit."""
    lo, b = 0, 1
    while True:
        b = min(b, max_batch)
        if not fits(b):
            hi = b
            break
        lo = b
        if b == max_batch:
            return lo
        b *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def summarize(capacity, measured):
    """capacity: {ctx: {dtype: max_batch}}; measured: list of sweep rows."""
    by_key = {(r["context"], r["dtype"], r["batch"]): r for r in measured if r.get("fitted")}
    out = {}
    for ctx, per_dtype in capacity.items():
        bf16_max = per_dtype.get("bf16", 0)
        entry = {"max_users": per_dtype, "dtypes": {}}
        for dt, b in per_dtype.items():
            row = by_key.get((ctx, dt, b))
            info = {"max_users": b,
                    "users_vs_bf16": round(b / bf16_max, 2) if bf16_max else None}
            if row:
                info.update(_cost(row))
            same = by_key.get((ctx, dt, bf16_max)) if bf16_max else None
            if same and b != bf16_max:
                info["at_bf16_max_users"] = _cost(same)
            entry["dtypes"][dt] = info
        out[str(ctx)] = entry
    return out


def _cost(row):
    b = row["batch"]
    tps = row.get("decode_tok_per_s")
    return {
        "batch": b,
        "peak_vram_gb": row.get("peak_vram_gb"),
        "first_token_s": row.get("prefill_s"),
        "total_tok_per_s": round(tps * b, 2) if tps else None,
        "energy_per_request_j": round(row["energy_j"] / b, 1) if row.get("energy_j") else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--contexts", default="8192,16384,24576,32768")
    p.add_argument("--dtypes", default="bf16,int8,int4")
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--probe-tokens", type=int, default=16, help="new tokens per fit probe")
    p.add_argument("--max-new-tokens", type=int, default=32, help="new tokens per measured run")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--skip-measure", action="store_true", help="only find the limits")
    p.add_argument("--out", default="results_eval3/capacity")
    p.add_argument("--fresh", action="store_true", help="ignore results already in --out")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("capacity_search.py needs a CUDA GPU")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]

    model, tokenizer = load_model(args.model)
    free, total = torch.cuda.mem_get_info()
    meta = {
        "model": args.model, "gpu": get_gpu_name(),
        "gpu_total_gib": round(total / GIB, 3),
        "free_after_load_gib": round(free / GIB, 3),
        "weights_gib": round(torch.cuda.memory_allocated() / GIB, 3),
        "settings": run_settings(), "args": vars(args),
    }
    print(json.dumps(meta, indent=2))

    probes, capacity, measured = [], {}, []
    if not args.fresh and (out / "probes.csv").exists():
        for r in csv.DictReader(open(out / "probes.csv")):
            probes.append({"context": int(r["context"]), "dtype": r["dtype"], "batch": int(r["batch"]),
                           "fits": r["fits"] == "True",
                           "peak_vram_gb": float(r["peak_vram_gb"]) if r["peak_vram_gb"] else None,
                           "seconds": float(r["seconds"])})
        print(f"Resuming: {len(probes)} probes already on disk")
    if not args.fresh and (out / "capacity.csv").exists():
        for r in csv.DictReader(open(out / "capacity.csv")):
            r["context"], r["batch"] = int(r["context"]), int(r["batch"])
            r["fitted"] = r["fitted"] == "True"
            for k in ("peak_vram_gb", "prefill_s", "decode_tok_per_s", "energy_j", "latency_s"):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
            measured.append(r)
        print(f"Resuming: {len(measured)} measured cells already on disk")
    known = {(p["context"], p["dtype"], p["batch"]): p for p in probes}

    def save_probes():
        with open(out / "probes.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["context", "dtype", "batch", "fits", "peak_vram_gb", "seconds"])
            w.writeheader()
            w.writerows(probes)

    with BackgroundMonitor(tag="capacity", interval=0.5, out_dir=str(out / "monitor")) as mon:
        set_phase_hook(mon.mark_phase)
        try:
            # 1. Limits
            for ctx in contexts:
                capacity[ctx] = {}
                for dt in _ordered(dtypes, ctx):
                    if (ctx, dt, 1) not in known:          # a fresh search, not a resumed one
                        wait_until_cool(f"capacity {dt} ctx={ctx}")

                    def fits(b, ctx=ctx, dt=dt):
                        if (ctx, dt, b) in known:
                            return known[(ctx, dt, b)]["fits"]
                        ok, peak, sec = probe(model, tokenizer, ctx, dt, b, args.probe_tokens)
                        known[(ctx, dt, b)] = {"context": ctx, "dtype": dt, "batch": b, "fits": ok,
                                               "peak_vram_gb": peak, "seconds": sec}
                        probes.append(known[(ctx, dt, b)])
                        save_probes()
                        print(f"  probe {dt} ctx={ctx} users={b}: "
                              + (f"fits, {peak} GiB, {sec}s" if ok else f"out of memory ({sec}s)"))
                        return ok
                    capacity[ctx][dt] = largest_batch(fits, args.max_batch)
                    print(f"{dt} ctx={ctx}: largest batch that fits = {capacity[ctx][dt]}")
                (out / "capacity_summary.json").write_text(
                    json.dumps({**meta, "summary": summarize(capacity, measured)}, indent=2))

            # 2. Cost at those points
            if not args.skip_measure:
                cfg = ExperimentConfig(model_id=args.model, dtypes=dtypes, max_new_tokens=args.max_new_tokens,
                                       n_warmup=args.warmup, n_trials=args.trials, dry_run=False)
                for ctx in contexts:
                    bf16_max = capacity[ctx].get("bf16", 0)
                    cells = []
                    for dt in _ordered(dtypes, ctx + 1):
                        for b in (capacity[ctx][dt], bf16_max):
                            if b and (dt, b) not in cells:
                                cells.append((dt, b))
                    done = {(r["context"], r["dtype"], r["batch"]) for r in measured}
                    for dt, b in cells:
                        if (ctx, dt, b) in done:
                            continue
                        print(f"measure {dt} ctx={ctx} users={b} ({args.warmup}w + {args.trials}t)")
                        r = measure_trials(cfg, model, tokenizer, ctx, dt, b)
                        measured.append(r)
                        save_csv(measured, out / "capacity.csv", quiet=True)
                        print(f"  vram={r['peak_vram_gb']} GiB first token={r['prefill_s']}s "
                              f"decode={r['decode_tok_per_s']} tok/s per user fitted={r['fitted']}")
                    (out / "capacity_summary.json").write_text(
                        json.dumps({**meta, "summary": summarize(capacity, measured)}, indent=2))
        finally:
            set_phase_hook(None)
        meta["system"] = mon.summary()
        meta["phases"] = mon.phase_summary()

    (out / "capacity_summary.json").write_text(
        json.dumps({**meta, "summary": summarize(capacity, measured)}, indent=2))
    print(f"\nSaved {out / 'capacity_summary.json'}")
    for ctx in contexts:
        print(f"  ctx={ctx}: " + ", ".join(f"{dt} {capacity[ctx][dt]} users" for dt in dtypes))


if __name__ == "__main__":
    main()
