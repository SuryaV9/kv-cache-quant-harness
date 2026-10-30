"""Live comprehensive report on GPU.

Usage as a CLI:
    python report.py --model Qwen/Qwen2.5-3B-Instruct --dtypes bf16,int8,int4 \\
        --contexts 2048,8192,16384

Every knob has a default matching the original single-model report, so
`python report.py` with no arguments reproduces the original behaviour.
Any dtype string works as long as it's either "bf16" (or any other name not
in config.QUANT_LEVELS, treated as unquantized) or a key you've added to
config.QUANT_LEVELS — no code changes needed to sweep a new quantization
level or a different model.
"""
import argparse
import csv
import json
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

# Fixed hues for the dtypes this project ships with, so existing reports keep
# their familiar colors; any other dtype falls back to this cycle.
_DEFAULT_COLORS = {"bf16": "#2c5282", "int8": "#38a169", "int4": "#dd6b20"}
_FALLBACK_CYCLE = ["#805ad5", "#d53f8c", "#319795", "#b7791f", "#718096"]

def _colors_for(dtypes):
    colors = {}
    fallback_i = 0
    for dt in dtypes:
        if dt in _DEFAULT_COLORS:
            colors[dt] = _DEFAULT_COLORS[dt]
        else:
            colors[dt] = _FALLBACK_CYCLE[fallback_i % len(_FALLBACK_CYCLE)]
            fallback_i += 1
    return colors

def get_gpu_tag():
    name = torch.cuda.get_device_name(0).lower()
    for k in ["a100", "l4", "t4", "h100"]:
        if k in name:
            return k
    return "gpu"

def _plot_one(series_by_dtype, colors, ylabel, title, suptitle, out_path, ylim=None):
    """series_by_dtype: {dtype: [(context, value), ...] or [(context, value, std), ...]}.
    A std of None/0, or a missing third element, draws no band for that dtype —
    quality/perplexity have no std (one measurement per cell, not averaged over
    trials), so their 2-tuples just plot a plain line. Skips dtypes with no points."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for dt, pts in series_by_dtype.items():
        if not pts:
            continue
        pts = sorted(pts)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        stds = [p[2] if len(p) > 2 and p[2] is not None else 0.0 for p in pts]
        ax.plot(xs, ys, marker="o", color=colors[dt], label=dt.upper(), lw=2)
        if any(s > 0 for s in stds):
            lo = [y - s for y, s in zip(ys, stds)]
            hi = [y + s for y, s in zip(ys, stds)]
            ax.fill_between(xs, lo, hi, color=colors[dt], alpha=0.15, linewidth=0)
    ax.set_xlabel("Context")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Saved", out_path)

def save_plots(sys_results, qual_results, out_dir, title, dtypes, ppl_results=None):
    """Save each chart as its own PNG in out_dir, instead of one combined
    multi-panel image, so each plot can be viewed/shared independently."""
    out_dir = Path(out_dir)
    colors = _colors_for(dtypes)

    vram_series = {
        dt: [(int(r["context"]), float(r["peak_vram_gb"]),
              float(r["peak_vram_std_gb"]) if r.get("peak_vram_std_gb") not in (None, "") else None)
             for r in sys_results
             if r["dtype"] == dt and str(r.get("fitted", "true")).lower() == "true"]
        for dt in dtypes
    }
    _plot_one(vram_series, colors, "Peak VRAM (GB)", "Peak VRAM (GB) (shaded band = ±1 std over trials)",
              title, out_dir / "plot_vram.png")

    energy_series = {
        dt: [(int(r["context"]), float(r["energy_j"]),
              float(r["energy_std_j"]) if r.get("energy_std_j") not in (None, "") else None)
             for r in sys_results
             if r["dtype"] == dt and str(r.get("fitted", "true")).lower() == "true"]
        for dt in dtypes
    }
    _plot_one(energy_series, colors, "Energy (J)", "Energy (J) (shaded band = ±1 std over trials)",
              title, out_dir / "plot_energy.png")

    # Latency is wall-clock timing — the metric most exposed to real run-to-run
    # noise (CUDA kernel scheduling, GPU clock/thermal state, OS jitter), so a
    # confidence band here is the most meaningful of any plot in this report.
    latency_series = {
        dt: [(int(r["context"]), float(r["latency_s"]),
              float(r["latency_std_s"]) if r.get("latency_std_s") not in (None, "") else None)
             for r in sys_results
             if r["dtype"] == dt and str(r.get("fitted", "true")).lower() == "true"]
        for dt in dtypes
    }
    _plot_one(latency_series, colors, "Latency (s)", "Total Latency (s) (shaded band = ±1 std over trials)",
              title, out_dir / "plot_latency.png")

    if qual_results:
        quality_series = {
            dt: [(int(r["context"]), float(r["quality"])) for r in qual_results
                 if r["dtype"] == dt and r.get("quality") is not None]
            for dt in dtypes
        }
        _plot_one(quality_series, colors, "NIAH quality", "NIAH Quality (mean over positions)",
                  title, out_dir / "plot_quality.png", ylim=(0, 1.05))

    if ppl_results:
        ppl_series = {
            dt: [(int(r["context"]), float(r["perplexity"])) for r in ppl_results
                 if r["dtype"] == dt and r.get("perplexity") is not None]
            for dt in dtypes
        }
        _plot_one(ppl_series, colors, "Perplexity", "Perplexity (lower = better)",
                  title, out_dir / "plot_perplexity.png")

def generate_report(
    model_id="Qwen/Qwen2.5-3B-Instruct",
    dtypes=None,
    context_lengths=None,
    batch_sizes=None,
    max_new_tokens=32,
    cache_backend="hqq",
    n_warmup=1,
    n_trials=3,
    quality_threshold=0.8,
    needles=None,
    out_dir=None,
    gpu_tag=None,
    skip_quality=False,
    skip_perplexity=False,
):
    cfg = ExperimentConfig(
        model_id=model_id,
        dry_run=False,
        context_lengths=context_lengths or [2048, 8192, 16384],
        dtypes=dtypes or ["bf16", "int8", "int4"],
        batch_sizes=batch_sizes or [1],
        max_new_tokens=max_new_tokens,
        cache_backend=cache_backend,
        n_warmup=n_warmup,
        n_trials=n_trials,
        needles=needles,
    )
    gpu_tag = gpu_tag or get_gpu_tag()
    model_short = cfg.model_id.split("/")[-1].replace(".", "")
    out_dir = Path(out_dir) if out_dir else Path(f"results/report_{gpu_tag}_{model_short}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Systems sweep...")
    sys_results = sweep.run_sweep(cfg)
    sweep.save_csv(sys_results, out_dir / "systems.csv")

    qual, ppl = [], []

    if not skip_quality or not skip_perplexity:
        model, tokenizer = load_model(cfg.model_id)

    if not skip_quality:
        print("Quality sweep (NIAH across early/middle/late positions)...")
        qual_by_position = []  # detailed: dtype, context, batch, position, quality
        for dt in cfg.dtypes:
            for ctx in cfg.context_lengths:
                for b in cfg.batch_sizes:
                    try:
                        scores = score_niah_positions(model, tokenizer, dt, context_len=ctx,
                                                       cache_backend=cfg.cache_backend,
                                                       needles=cfg.needles, batch_size=b)
                    except RuntimeError as e:
                        if not _is_oom(e):
                            raise
                        torch.cuda.empty_cache()
                        print(f"  OOM during NIAH at {dt} ctx={ctx} batch={b} — skipping cell")
                        scores = {"early": None, "middle": None, "late": None, "mean": None}
                    qual.append({"dtype": dt, "context": ctx, "batch": b, "quality": scores["mean"]})
                    for pos in ("early", "middle", "late"):
                        qual_by_position.append({"dtype": dt, "context": ctx, "batch": b, "position": pos,
                                                  "quality": scores[pos]})
                    print(dt, ctx, b, scores)

        with open(out_dir / "quality.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["dtype", "context", "batch", "quality"])
            w.writeheader(); w.writerows(qual)

        with open(out_dir / "quality_by_position.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["dtype", "context", "batch", "position", "quality"])
            w.writeheader(); w.writerows(qual_by_position)

    if not skip_perplexity:
        print("Perplexity sweep (teacher-forced, cache carried across chunks)...")
        for dt in cfg.dtypes:
            for ctx in cfg.context_lengths:
                try:
                    r = compute_perplexity(model, tokenizer, dt, context_len=ctx,
                                            cache_backend=cfg.cache_backend)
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
    save_plots(sys_results, qual, out_dir, title, cfg.dtypes,
               ppl_results=ppl if ppl else None)

    print("Feasibility analysis...")
    merged = merge_results(normalize_sweep_rows(sys_results), qual, ppl)
    # save_feasibility_report() filters rows to one batch size at a time, so a
    # sweep across several batch sizes needs one report per batch — otherwise
    # every batch but the default (1) is silently dropped to an empty report.
    for b in cfg.batch_sizes:
        batch_out_dir = out_dir if len(cfg.batch_sizes) == 1 else out_dir / f"batch{b}"
        save_feasibility_report(
            merged, gpu_name=sys_results[0]["gpu"], model_id=cfg.model_id,
            out_dir=batch_out_dir, default_quality_threshold=quality_threshold,
            batch=b,
        )

    print("Done →", out_dir)
    return out_dir

def _parse_csv_list(s, cast=str):
    return [cast(x.strip()) for x in s.split(",") if x.strip()]

def _cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="HF model id")
    p.add_argument("--dtypes", default="bf16,int8,int4",
                    help="comma-separated cache dtypes; any name in config.QUANT_LEVELS "
                         "is quantized, anything else is treated as full precision")
    p.add_argument("--contexts", default="2048,8192,16384", help="comma-separated context lengths")
    p.add_argument("--batch-sizes", default="1", help="comma-separated batch sizes")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--cache-backend", default="hqq", choices=["hqq", "quanto"])
    p.add_argument("--n-warmup", type=int, default=1)
    p.add_argument("--n-trials", type=int, default=3)
    p.add_argument("--quality-threshold", type=float, default=0.8,
                    help="minimum NIAH score for the feasibility report's example recommendation")
    p.add_argument("--needles", help="path to a JSON file of custom NIAH needles (see quality.BASE_NEEDLES)")
    p.add_argument("--out-dir", help="output directory; default: results/report_<gpu>_<model>")
    p.add_argument("--gpu-tag", help="override auto-detected GPU tag used in the default output dir name")
    p.add_argument("--skip-quality", action="store_true", help="skip the NIAH sweep (and perplexity, which needs it)")
    p.add_argument("--skip-perplexity", action="store_true", help="skip the perplexity sweep only")
    args = p.parse_args()

    needles = json.loads(Path(args.needles).read_text()) if args.needles else None

    generate_report(
        model_id=args.model,
        dtypes=_parse_csv_list(args.dtypes),
        context_lengths=_parse_csv_list(args.contexts, int),
        batch_sizes=_parse_csv_list(args.batch_sizes, int),
        max_new_tokens=args.max_new_tokens,
        cache_backend=args.cache_backend,
        n_warmup=args.n_warmup,
        n_trials=args.n_trials,
        quality_threshold=args.quality_threshold,
        needles=needles,
        out_dir=args.out_dir,
        gpu_tag=args.gpu_tag,
        skip_quality=args.skip_quality,
        skip_perplexity=args.skip_perplexity,
    )

if __name__ == "__main__":
    _cli()
