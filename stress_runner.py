"""Run a named stress vector: favorable conditions vs stressed conditions.

Usage:
    python stress_runner.py --vector quant_quality_claim
    python stress_runner.py --vector prefix_caching_claim --dry-run
"""

import argparse
import json
from pathlib import Path

import torch

from config import ExperimentConfig
from vectors import get_vector, list_vectors
from sweep import run_sweep, save_csv
from prefix_stress import run_prefix_probe
from runtime import load_model, set_phase_hook
from background_monitor import BackgroundMonitor
from quality import BASE_NEEDLES

# "needles_override" values a vector can use, as the needle categories from
# quality.py. "hard" drops the short literal-recall needles and keeps the ones
# that need an exact multi-word answer or a calculation.
NEEDLE_SETS = {
    "hard": ("multiword", "reasoning"),
}


def _needles_for(cfg_dict):
    name = cfg_dict.get("needles_override")
    if not name:
        return None                      # quality.py default: all BASE_NEEDLES
    if name not in NEEDLE_SETS:
        raise KeyError(f"Unknown needles_override '{name}'. Available: {list(NEEDLE_SETS)}")
    return [n for n in BASE_NEEDLES if n.get("category") in NEEDLE_SETS[name]]


def run_favorable_vs_stressed(vector_name: str, dry_run: bool = True, out_dir: str = "results",
                              model_id: str = None, stressed_overrides: dict = None,
                              n_trials: int = None, n_warmup: int = None,
                              max_new_tokens: int = None):
    """model_id overrides the model named in the vector (default: the vector's own).

    n_trials / n_warmup / max_new_tokens replace the defaults (3 trials, 1
    warmup, the vector's token count) in both conditions. Long contexts take
    minutes per pass, so a single trial is the practical choice there.

    stressed_overrides replaces keys of the vector's stressed conditions for
    this run only, e.g. {"context_lengths": [4096, 8192], "batch_sizes": [1]}
    to fit a time-limited GPU session. It is recorded in the summary JSON.
    """
    vec = get_vector(vector_name)
    model_id = model_id or vec.model_id
    stressed = {**vec.stressed, **(stressed_overrides or {})}
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    print(f"=== Stress Vector: {vec.name} ===")
    print(f"Claim: {vec.claim}")
    print(f"Model: {model_id}")

    results = {"vector": vec.name, "claim": vec.claim, "favorable": None, "stressed": None,
               "model": model_id, "stressed_overrides": stressed_overrides or {}}
    if stressed_overrides:
        print(f"Stressed conditions overridden for this run: {stressed_overrides}")

    for mode, cfg_dict in [("favorable", vec.favorable), ("stressed", stressed)]:
        print(f"\n--- Running {mode} conditions ---")
        cfg = ExperimentConfig(
            model_id=model_id,
            needles=_needles_for(cfg_dict),
            dtypes=cfg_dict.get("dtypes", ["bf16"]),
            context_lengths=cfg_dict.get("context_lengths", [2048]),
            batch_sizes=cfg_dict.get("batch_sizes", [1]),
            max_new_tokens=max_new_tokens or cfg_dict.get("max_new_tokens", 64),
            n_trials=n_trials if n_trials is not None else 3,
            n_warmup=n_warmup if n_warmup is not None else 1,
            dry_run=dry_run,
            measure_quality=cfg_dict.get("measure_quality", False),
            shared_prefix_tokens=cfg_dict.get("shared_prefix_tokens", 0),
        )

        # Standard sweep path with background raw CSV + commentary monitor
        mon_tag = f"{vec.name}_{mode}"
        csv_path = out / f"{vec.name}_{mode}.csv"
        with BackgroundMonitor(tag=mon_tag, interval=0.25) as mon:
            # Every generate() call now tells the monitor which phase it is
            # in, so each power sample is tagged prefill / decode / idle.
            set_phase_hook(mon.mark_phase)
            try:
                # The CSV is rewritten after every cell, so a cut-off run
                # keeps the cells it finished.
                sys_results = run_sweep(cfg, checkpoint_path=csv_path)
            finally:
                set_phase_hook(None)
        # Read after the monitor has stopped, so the last samples are included
        sys_summary = mon.summary()
        save_csv(sys_results, csv_path)
        results[mode] = str(csv_path)
        results[f"{mode}_system"] = sys_summary
        results[f"{mode}_phases"] = mon.phase_summary()
        results[f"{mode}_raw_csv"] = str(mon.csv_path)
        results[f"{mode}_log"] = str(mon.log_path)
        print(f"Saved {mode} results to {csv_path}")
        print(f"  System summary: {sys_summary}")
        print(f"  Raw samples: {mon.csv_path}")
        print(f"  Commentary:  {mon.log_path}")

        # Special handling for prefix caching claim
        if "shared_prefix_tokens" in cfg_dict and cfg_dict["shared_prefix_tokens"] > 0:
            print(f"  (Prefix stress: stable={cfg_dict.get('prefix_stable', True)})")
            if not dry_run and torch.cuda.is_available():
                _run_prefix_ttft_probe(cfg, cfg_dict, out / f"{vec.name}_{mode}_prefix.json")

    summary_path = out / f"{vec.name}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSummary written to {summary_path}")
    return results


def _run_prefix_ttft_probe(cfg, cfg_dict, out_path):
    """TTFT with and without reusing the cached prefix, over several turns.
    See prefix_stress.run_prefix_probe for what is measured."""
    model, tokenizer = load_model(cfg.model_id)
    result = run_prefix_probe(
        model, tokenizer,
        context_len=cfg.context_lengths[0],
        shared_prefix_tokens=cfg_dict["shared_prefix_tokens"],
        num_turns=cfg_dict.get("num_turns", 4),
        prefix_stable=cfg_dict.get("prefix_stable", True),
    )
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Prefix probe: reuse {result['mean_reused_tokens']} of {result['context']} tokens, "
          f"TTFT {result['mean_ttft_no_cache_s']}s → {result['mean_ttft_cached_s']}s "
          f"({result['ttft_speedup']}x)")
    print(f"  Prefix TTFT probe saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run claim stress vectors")
    parser.add_argument("--vector", type=str, help="Vector name")
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--real", action="store_true", help="Disable dry-run (needs GPU)")
    parser.add_argument("--list", action="store_true", help="List available vectors")
    parser.add_argument("--model", type=str, default=None,
                        help="HF id or local path; overrides the model named in the vector")
    parser.add_argument("--trials", type=int, default=None, help="measured trials per cell (default 3)")
    parser.add_argument("--warmup", type=int, default=None, help="warmup runs per cell (default 1)")
    parser.add_argument("--max-new-tokens", type=int, default=None,
                        help="tokens generated per run; replaces the vector's value")
    parser.add_argument("--stressed-contexts", type=str, default=None,
                        help="comma-separated context lengths replacing the vector's stressed ones, e.g. 4096,8192")
    parser.add_argument("--stressed-batch-sizes", type=str, default=None,
                        help="comma-separated batch sizes replacing the vector's stressed ones, e.g. 1")
    args = parser.parse_args()

    if args.list:
        print("Available stress vectors:")
        for name in list_vectors():
            print(f"  - {name}")
        return
    if not args.vector:
        parser.error("--vector is required (use --list to see the names)")

    dry = not args.real
    overrides = {}
    if args.stressed_contexts:
        overrides["context_lengths"] = [int(x) for x in args.stressed_contexts.split(",") if x.strip()]
    if args.stressed_batch_sizes:
        overrides["batch_sizes"] = [int(x) for x in args.stressed_batch_sizes.split(",") if x.strip()]
    run_favorable_vs_stressed(args.vector, dry_run=dry, model_id=args.model,
                              stressed_overrides=overrides or None,
                              n_trials=args.trials, n_warmup=args.warmup,
                              max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
    main()
