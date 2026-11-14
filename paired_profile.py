"""Paired baseline + ncu workflow under identical conditions.

1. Baseline run  → normal latency / VRAM / energy (no profiler)
2. ncu run       → paced kernel metrics for trade-off study

Usage:
    python paired_profile.py --vector quant_quality_claim --dtype int8
"""

import argparse
import subprocess
import sys
from ncu_profile import build_command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector", default="quant_quality_claim")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("PAIRED WORKFLOW")
    print("=" * 60)
    print("Step 1 — Baseline (normal measurement, no ncu)")
    print("         Captures latency, VRAM, energy under real conditions.\n")

    cmd = [sys.executable, "kvstress.py", "--vector", args.vector]
    if args.real:
        cmd.append("--real")
    else:
        cmd.append("--dry-run")
    cmd.append("--dashboard")
    print(">>>", " ".join(cmd))
    subprocess.run(cmd)

    print("\n" + "=" * 60)
    print("Step 2 — ncu trade-off study (run separately)")
    print("         Same vector / model / context, but kernels are instrumented.")
    print("         Do NOT compare latency numbers from this run to the baseline.\n")

    for phase in ("prefill", "decode"):
        ncu_cmd = build_command(args.vector, phase, args.dtype)
        print(f"# {phase.upper()} ({args.dtype})")
        print(ncu_cmd)
        print()

    print("Interpretation guide")
    print("- Baseline CSV  → what the user actually experiences (latency, memory)")
    print("- ncu metrics   → why (occupancy, registers, cache, DRAM, fusion effects)")
    print("- Feed both to an LLM for the trade-off assessment.")


if __name__ == "__main__":
    main()
