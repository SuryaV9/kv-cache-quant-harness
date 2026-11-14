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
from prefix_stress import make_multiturn_batch
from runtime import load_model, generate
from system_monitor import SystemMonitor
from background_monitor import BackgroundMonitor
import time


def run_favorable_vs_stressed(vector_name: str, dry_run: bool = True, out_dir: str = "results"):
    vec = get_vector(vector_name)
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    print(f"=== Stress Vector: {vec.name} ===")
    print(f"Claim: {vec.claim}")
    print(f"Model: {vec.model_id}")

    results = {"vector": vec.name, "claim": vec.claim, "favorable": None, "stressed": None}

    for mode, cfg_dict in [("favorable", vec.favorable), ("stressed", vec.stressed)]:
        print(f"\n--- Running {mode} conditions ---")
        cfg = ExperimentConfig(
            model_id=vec.model_id,
            dtypes=cfg_dict.get("dtypes", ["bf16"]),
            context_lengths=cfg_dict.get("context_lengths", [2048]),
            batch_sizes=cfg_dict.get("batch_sizes", [1]),
            max_new_tokens=cfg_dict.get("max_new_tokens", 64),
            dry_run=dry_run,
            measure_quality=cfg_dict.get("measure_quality", False),
            shared_prefix_tokens=cfg_dict.get("shared_prefix_tokens", 0),
        )

        # Standard sweep path with background raw CSV + commentary monitor
        mon_tag = f"{vec.name}_{mode}"
        with BackgroundMonitor(tag=mon_tag, interval=0.25) as mon:
            sys_results = run_sweep(cfg)
            sys_summary = mon.summary()
        csv_path = out / f"{vec.name}_{mode}.csv"
        save_csv(sys_results, csv_path)
        results[mode] = str(csv_path)
        results[f"{mode}_system"] = sys_summary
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
    """Quick multi-turn TTFT measurement for prefix reuse benefit."""
    model, tokenizer = load_model(cfg.model_id)
    device = next(model.parameters()).device
    turns = make_multiturn_batch(
        tokenizer,
        shared_prefix_tokens=cfg_dict["shared_prefix_tokens"],
        turn_tokens=128,
        num_turns=cfg_dict.get("num_turns", 4),
        batch_size=1,
        device=device,
        prefix_stable=cfg_dict.get("prefix_stable", True),
    )
    ttfts = []
    for i, inputs in enumerate(turns):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        generate(model, tokenizer, context_len=inputs.shape[1], dtype="bf16",
                 max_new_tokens=1, batch_size=1)
        torch.cuda.synchronize()
        ttfts.append(time.perf_counter() - t0)
    with open(out_path, "w") as f:
        json.dump({"ttfts_s": ttfts, "mean_ttft": sum(ttfts)/len(ttfts)}, f, indent=2)
    print(f"  Prefix TTFT probe saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run claim stress vectors")
    parser.add_argument("--vector", type=str, required=True, help="Vector name")
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--real", action="store_true", help="Disable dry-run (needs GPU)")
    parser.add_argument("--list", action="store_true", help="List available vectors")
    args = parser.parse_args()

    if args.list:
        print("Available stress vectors:")
        for name in list_vectors():
            print(f"  - {name}")
        return

    dry = not args.real
    run_favorable_vs_stressed(args.vector, dry_run=dry)


if __name__ == "__main__":
    main()
