"""ncu (Nsight Compute) helper with prefill / decode phase markers.

Generates ready-to-run ncu commands that isolate prefill vs decode
so you can see fusion and occupancy trade-offs.

Usage:
    python ncu_profile.py --vector quant_quality_claim --phase prefill
    python ncu_profile.py --vector quant_quality_claim --phase decode
"""

import argparse
from vectors import get_vector


PREFILL_METRICS = (
    "sm__warps_active.avg.pct_of_peak_sustained_active,"
    "launch__registers_per_thread,"
    "l1tex__t_sector_hit_rate.pct,"
    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
)

DECODE_METRICS = PREFILL_METRICS  # same set; different launch selection


def build_command(vector: str, phase: str, dtype: str = "bf16", extra_opts: str = "") -> str:
    """extra_opts: additional ncu options. They are placed before `python`,
    because anything after the program name is passed to the program, not ncu."""
    vec = get_vector(vector)
    model = vec.model_id
    if phase == "prefill":
        launch_ctrl = "--launch-count 3"
        max_new = 1
    else:
        launch_ctrl = "--launch-skip 8 --launch-count 12"
        max_new = 32

    script = (
        f"from runtime import load_model, generate; "
        f"m,t=load_model('{model}'); "
        f"generate(m,t,context_len=2048,dtype='{dtype}',max_new_tokens={max_new})"
    )
    return (
        f"ncu --target-processes all {launch_ctrl} "
        # Quoted: unquoted, the shell treats each | as a pipe and runs
        # `gemm`, `fmha` and `quant` as separate commands.
        f"--kernel-name \"regex:attention|gemm|fmha|quant\" "
        f"--metrics {PREFILL_METRICS if phase=='prefill' else DECODE_METRICS} "
        + (f"{extra_opts} " if extra_opts else "")
        + f"python -c \"{script}\""
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector", default="quant_quality_claim")
    parser.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--paced", action="store_true", default=True,
                        help="Use conservative launch counts so ncu does not dominate runtime")
    args = parser.parse_args()

    print("# LIMITATION: ncu slows kernels significantly.")
    print("# Run this separately from normal kvstress measurement runs.")
    print("# On Colab / restricted platforms ncu may be unavailable.\n")

    cmd = build_command(args.vector, args.phase, args.dtype)
    print(f"# Paced ncu command for {args.phase} ({args.dtype})")
    print(cmd)
    print("\n# Metrics focus on fusion trade-offs:")
    print("#   SM active %, registers/thread, L1 hit rate, DRAM throughput %")
    print("# Compare two dtypes or fused vs unfused kernels with the same command.")


if __name__ == "__main__":
    main()
