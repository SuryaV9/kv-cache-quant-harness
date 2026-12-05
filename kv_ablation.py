"""INT4 (or INT8) cache settings against BF16: which quantizer options keep
the answers, and what each one costs.

Each setting is a set of transformers QuantizedCache options (see runtime.py,
KVH_KV_*). KIVI's two ideas map onto them as follows:
  - keys and values grouped along different axes  -> axis_key / axis_value
  - recent tokens kept in full precision           -> residual_length
plus the group size (q_group_size): smaller groups, finer scales, more metadata.
Note: transformers quantizes the whole prompt at prefill, so residual_length
only changes how often the generated tokens are re-quantized, not whether the
prompt is.

For every setting it runs, with the same model loaded once:
  - the 8 failure prompts (prompt_eval)          correct / same output as BF16
  - the needle test at each --contexts length     early / middle / late score
  - one generation at the longest context         peak memory and time

Usage:
    python kv_ablation.py --model Qwen/Qwen2.5-3B-Instruct --out results_eval3/kv_ablation_l4
    python kv_ablation.py --settings default,group32 --contexts 4096

Writes kv_ablation.csv (one row per setting, dtype and context),
prompts_<setting>/ (the prompt_eval files) and kv_ablation_summary.json.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch

import prompt_eval
from failure_prompts import get_local_failure_prompts
from quality import score_niah_positions
from runtime import _KV_ENV, generate, load_model

GIB = 1024 ** 3

SETTINGS = {
    "default":     {},
    "group32":     {"q_group_size": 32},
    "group128":    {"q_group_size": 128},
    "axis_k1_v1":  {"axis_key": 1, "axis_value": 1},
    "axis_k0_v1":  {"axis_key": 0, "axis_value": 1},
    "axis_k1_v0":  {"axis_key": 1, "axis_value": 0},
    "residual512": {"residual_length": 512},
    # all three changes at once; which axis pairing helps is what the rows above show
    "combined":    {"axis_key": 0, "axis_value": 1, "q_group_size": 32, "residual_length": 512},
}

FIELDS = ["setting", "options", "dtype", "context", "niah_mean", "niah_early", "niah_middle",
          "niah_late", "prompts_correct", "prompts_scored", "prompts_same_as_bf16",
          "peak_vram_gb", "latency_s"]


def apply(options: dict):
    for key, env in _KV_ENV.items():
        os.environ.pop(env, None)
    for key, value in options.items():
        os.environ[_KV_ENV[key]] = str(value)


def timed_peak(model, tokenizer, ctx, dtype):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    generate(model, tokenizer, context_len=ctx, dtype=dtype, max_new_tokens=32, mark_phases=False)
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / GIB, 3), round(time.perf_counter() - t0, 3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--settings", default=",".join(SETTINGS))
    p.add_argument("--dtype", default="int4", help="quantized dtype to ablate")
    p.add_argument("--contexts", default="4096,8192")
    p.add_argument("--out", default="results_eval3/kv_ablation")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [s.strip() for s in args.settings.split(",") if s.strip()]
    unknown = [n for n in names if n not in SETTINGS]
    if unknown:
        p.error(f"unknown settings {unknown}; choose from {list(SETTINGS)}")
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    on_cuda = torch.cuda.is_available()

    apply({})
    model, tokenizer = load_model(args.model)
    prompts = prompt_eval.normalize_prompts(get_local_failure_prompts())
    rows = []

    def save():
        with open(out / "kv_ablation.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    # BF16 reference: needle scores and cost do not depend on the quantizer options
    for ctx in contexts:
        q = score_niah_positions(model, tokenizer, "bf16", context_len=ctx)
        peak, lat = timed_peak(model, tokenizer, ctx, "bf16") if on_cuda and ctx == contexts[-1] else (None, None)
        rows.append({"setting": "reference", "options": "", "dtype": "bf16", "context": ctx,
                     "niah_mean": q["mean"], "niah_early": q["early"], "niah_middle": q["middle"],
                     "niah_late": q["late"], "peak_vram_gb": peak, "latency_s": lat})
        print(f"bf16 ctx={ctx}: needle {q}")
        save()

    for name in names:
        options = SETTINGS[name]
        apply(options)
        print(f"\n=== {name}: {options or 'library defaults'} ===")
        dtypes = ("bf16", args.dtype) if name != "default" else ("bf16", "int8", args.dtype)
        prompt_rows = prompt_eval.evaluate_prompts(model, tokenizer, prompts, dtypes=dtypes)
        scores = prompt_eval.save(prompt_rows, out / f"prompts_{name}", f"{args.model} [{name}]")["by_dtype"]
        for dt in dtypes[1:]:
            s = scores[dt]
            for ctx in contexts:
                q = score_niah_positions(model, tokenizer, dt, context_len=ctx)
                peak, lat = timed_peak(model, tokenizer, ctx, dt) if on_cuda and ctx == contexts[-1] else (None, None)
                rows.append({"setting": name, "options": json.dumps(options), "dtype": dt, "context": ctx,
                             "niah_mean": q["mean"], "niah_early": q["early"], "niah_middle": q["middle"],
                             "niah_late": q["late"], "prompts_correct": s["correct"],
                             "prompts_scored": s["scored"], "prompts_same_as_bf16": s["same_output_as_bf16"],
                             "peak_vram_gb": peak, "latency_s": lat})
                print(f"{name} {dt} ctx={ctx}: needle {q['mean']}, prompts {s['correct']}/{s['scored']}, "
                      f"same as bf16 {s['same_output_as_bf16']}/{s['compared_with_bf16']}, peak {peak} GiB")
                save()
    apply({})

    best = max((r for r in rows if r["setting"] != "reference" and r["dtype"] == args.dtype),
               key=lambda r: (r["prompts_same_as_bf16"] or 0, r["niah_mean"] or 0), default=None)
    summary = {"model": args.model, "dtype": args.dtype, "contexts": contexts,
               "settings": {n: SETTINGS[n] for n in names}, "best": best}
    (out / "kv_ablation_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out / 'kv_ablation.csv'}\nBest {args.dtype} setting: {best}")


if __name__ == "__main__":
    main()
