"""CLI entry point for kv-cache-quant-harness.

Examples
--------
    # Run everything in dry-run mode and build the dashboard
    python kvstress.py --all --dry-run --dashboard

    # Run one vector for real and refresh the dashboard
    python kvstress.py --vector quant_quality_claim --real --dashboard

    # Just regenerate the dashboard from existing results
    python kvstress.py --dashboard-only
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"Command failed with code {result.returncode}")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="KV-Cache Stress Harness — one-call API")
    parser.add_argument("--all", action="store_true", help="Run all standard vectors + paging experiment")
    parser.add_argument("--vector", type=str, help="Run a single stress vector")
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--real", action="store_true", help="Disable dry-run (needs GPU)")
    parser.add_argument("--dashboard", action="store_true", help="Generate HTML dashboard after runs")
    parser.add_argument("--dashboard-only", action="store_true", help="Only rebuild the dashboard")
    parser.add_argument("--model", type=str, default=None,
                        help="HF id or local path; overrides the model named in each vector")
    args = parser.parse_args()

    dry = not args.real
    root = Path(__file__).parent

    if args.dashboard_only:
        run([sys.executable, str(root / "dashboard.py")])
        return

    if args.all or args.vector is None and not args.dashboard_only:
        # paging experiment (always synthetic)
        run([sys.executable, str(root / "paged_experiment.py")])

    vectors = []
    if args.vector:
        vectors = [args.vector]
    elif args.all:
        vectors = ["quant_quality_claim", "memory_crossover_claim", "prefix_caching_claim"]

    for v in vectors:
        cmd = [sys.executable, str(root / "stress_runner.py"), "--vector", v]
        if dry:
            cmd.append("--dry-run")
        else:
            cmd.append("--real")
        if args.model:
            cmd.extend(["--model", args.model])
        run(cmd)

    if args.dashboard or args.all:
        run([sys.executable, str(root / "dashboard.py")])

    print("\nHarness run complete. Results are in ./results/")
    if args.dashboard or args.all:
        print("Dashboard: results/dashboard.html")


if __name__ == "__main__":
    main()
