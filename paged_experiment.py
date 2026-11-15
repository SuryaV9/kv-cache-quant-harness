"""Run the PagedAttention-style accounting experiment.

Compares reserving a contiguous max-length slot per sequence with handing out
fixed-size blocks on demand, for the favorable and stressed sequence-length
mixes of the vector, and shows how the paged waste changes with block size.

This is an accounting model of the allocation policy. It does not run a
serving engine or measure GPU memory.

Usage:
    python paged_experiment.py
    python paged_experiment.py --block-size 32
    python paged_experiment.py --reserve-len 32768
"""

import argparse
import json
from pathlib import Path

from vectors import get_vector
from paged_accounting import compare_continuous_vs_paged

ABLATION_BLOCK_SIZES = (16, 64, 256, 1024)


def run(vector_name: str = "paged_attention_claim", out_dir: str = "results",
        block_size: int = None, reserve_len: int = None):
    vec = get_vector(vector_name)
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    print(f"=== {vec.name} ===")
    print(f"Claim: {vec.claim}\n")

    results = {}
    for mode in ("favorable", "stressed"):
        cfg = getattr(vec, mode)
        lengths = cfg["seq_lengths"]
        block = block_size or cfg.get("block_size", 16)
        report = compare_continuous_vs_paged(lengths, block, reserve_len)
        report["block_size_ablation"] = {
            b: compare_continuous_vs_paged(lengths, b, reserve_len)["paged_waste"]
            for b in ABLATION_BLOCK_SIZES
        }
        results[mode] = report
        print(f"{mode.upper()}  ({report['num_sequences']} sequences, {report['used_tokens']} tokens in use)")
        print(f"  contiguous, {report['reserve_len']}-token slot each: "
              f"{report['contiguous_tokens']} tokens reserved, {report['contiguous_waste']*100:.1f}% wasted")
        print(f"  paged, {block}-token blocks: "
              f"{report['paged_tokens']} tokens allocated, {report['paged_waste']*100:.2f}% wasted")
        print("  paged waste by block size: "
              + ", ".join(f"{b}: {w*100:.1f}%" for b, w in report["block_size_ablation"].items()) + "\n")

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
    parser.add_argument("--block-size", type=int, default=None,
                        help="tokens per block; default: the vector's value")
    parser.add_argument("--reserve-len", type=int, default=None,
                        help="contiguous slot size per sequence; default: the longest sequence")
    args = parser.parse_args()
    run(args.vector, block_size=args.block_size, reserve_len=args.reserve_len)
