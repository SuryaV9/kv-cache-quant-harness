"""Run the PagedAttention-style accounting experiment.

Usage:
    python paged_experiment.py
    python paged_experiment.py --block-size 32
"""

import argparse
import json
from pathlib import Path

from vectors import get_vector
from paged_accounting import compare_continuous_vs_paged


def run(vector_name: str = "paged_attention_claim", out_dir: str = "results"):
    vec = get_vector(vector_name)
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    print(f"=== {vec.name} ===")
    print(f"Claim: {vec.claim}\n")

    results = {}
    for mode in ("favorable", "stressed"):
        cfg = getattr(vec, mode)
        lengths = cfg["seq_lengths"]
        block = cfg.get("block_size", 16)
        report = compare_continuous_vs_paged(lengths, block)
        results[mode] = report
        print(f"{mode.upper()}")
        print(f"  sequences: {report['num_sequences']}")
        print(f"  continuous tokens: {report['continuous_tokens']}")
        print(f"  paged tokens:      {report['paged_tokens']}")
        print(f"  internal fragmentation: {report['internal_fragmentation']*100:.2f}%")
        print(f"  utilization: {report['utilization']*100:.1f}%\n")

    summary = {
        "vector": vec.name,
        "claim": vec.claim,
        "favorable": results["favorable"],
        "stressed": results["stressed"],
    }
    path = out / f"{vec.name}_summary.json"
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary written to {path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector", default="paged_attention_claim")
    parser.add_argument("--block-size", type=int, default=None)
    args = parser.parse_args()
    run(args.vector)
