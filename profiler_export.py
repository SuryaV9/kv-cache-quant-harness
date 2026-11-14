"""Lightweight PyTorch profiler export with NVTX ranges.

Usage:
    python profiler_export.py --dtype int8 --max-new 32
Produces:
    results/profiler/trace.json   (open in chrome://tracing or Perfetto)
"""

import argparse
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity
from runtime import load_model, generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--out", default="results/profiler/trace.json")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...")
    model, tokenizer = load_model(args.model)

    print("Profiling with NVTX ranges (prefill / decode) ...")
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
    ) as prof:
        generate(
            model, tokenizer,
            context_len=args.context,
            dtype=args.dtype,
            max_new_tokens=args.max_new,
            mark_phases=True,
        )

    prof.export_chrome_trace(str(out))
    print(f"Chrome trace written to {out}")
    print("Open in chrome://tracing or https://ui.perfetto.dev")
    print("Look for NVTX ranges named 'prefill' and 'decode'.")


if __name__ == "__main__":
    main()
