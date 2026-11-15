"""Run prompts through the model once per KV-cache dtype and score the answers.

This is what makes custom prompts and the failure prompts part of the
measurement: every prompt is generated with BF16, INT8 and INT4 caches, and
for each one the output is recorded together with
  - correct       expected answer found in the output (when one is known)
  - matches_bf16  the quantized output is identical to the BF16 output

Prompts may be plain strings or dicts with "prompt" and optionally
"expected", "id", "category". A plain string that is one of the built-in
failure prompts (failure_prompts.py) gets its id, category and expected
answer back automatically, so get_local_prompt_strings() output is scored.

Usage:
    python prompt_eval.py --failure-prompts --out results
    python prompt_eval.py --failure-prompts --category retrieval
    python prompt_eval.py --prompt-file prompts.txt --model /path/to/model
    python prompt_eval.py --prompts-json prompts_used.json --out run/baseline

Writes prompt_results.csv (one row per prompt and dtype) and
prompt_scores.json (totals per dtype) into --out.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import torch

from config import QUANT_LEVELS
from failure_prompts import FAILURE_PROMPTS, get_local_failure_prompts

FIELDS = ["prompt_id", "category", "dtype", "n_prompt_tokens", "latency_s",
          "expected", "output", "correct", "matches_bf16"]


def normalize_prompts(items) -> list:
    """Turn strings / dicts into dicts with a unique id, category, prompt, expected."""
    known = {p["prompt"].strip(): p for p in FAILURE_PROMPTS}
    out, seen = [], set()
    for i, item in enumerate(items):
        if isinstance(item, str):
            item = known.get(item.strip(), {"prompt": item})
        elif not item.get("expected") and item.get("prompt", "").strip() in known:
            item = {**known[item["prompt"].strip()], **{k: v for k, v in item.items() if v}}
        pid = str(item.get("id") or f"prompt_{i + 1}")
        base, n = pid, 2
        while pid in seen:
            pid, n = f"{base}_{n}", n + 1
        seen.add(pid)
        out.append({
            "id": pid,
            "category": item.get("category") or "custom",
            "prompt": item["prompt"],
            "expected": item.get("expected") or None,
        })
    return out


def _norm(text) -> str:
    return re.sub(r"\s+", "", str(text)).lower()


def is_correct(output: str, expected):
    """None when there is no expected answer. Whitespace and case are ignored,
    so '{"name": "Priya", "age": 34}' matches '{"name":"Priya","age":34}'.
    A list of expected values must all be present."""
    if expected is None:
        return None
    answers = expected if isinstance(expected, (list, tuple)) else [expected]
    return all(_norm(a) in _norm(output) for a in answers)


def _encode(tokenizer, prompt: str, device):
    """Instruct models are prompted through their chat template, the way an
    application would call them. Models without one get the raw text."""
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    else:
        enc = tokenizer(prompt, return_tensors="pt")
    return enc.to(device)


def evaluate_prompts(model, tokenizer, prompts, dtypes=("bf16", "int8", "int4"),
                     max_new_tokens: int = 32, cache_backend: str = "hqq") -> list:
    """One row per (prompt, dtype). `prompts` is the output of normalize_prompts()."""
    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows = []

    for p in prompts:
        enc = _encode(tokenizer, p["prompt"], device)
        n_tokens = enc["input_ids"].shape[1]
        bf16_output = None
        for dtype in dtypes:
            kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
            if pad_id is not None:
                kwargs["pad_token_id"] = pad_id
            if dtype.lower() in QUANT_LEVELS:
                kwargs["cache_implementation"] = "quantized"
                kwargs["cache_config"] = {"backend": cache_backend,
                                          "nbits": QUANT_LEVELS[dtype.lower()]}
            try:
                if on_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(**enc, **kwargs)
                if on_cuda:
                    torch.cuda.synchronize()
                latency = round(time.perf_counter() - t0, 3)
                output = tokenizer.decode(out[0][n_tokens:], skip_special_tokens=True).strip()
                correct = is_correct(output, p["expected"])
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                latency, output, correct = None, "<out of memory>", None

            if dtype.lower() == "bf16":
                bf16_output, matches = output, None
            else:
                matches = None if bf16_output is None else (output == bf16_output)

            expected = p["expected"]
            rows.append({
                "prompt_id": p["id"],
                "category": p["category"],
                "dtype": dtype,
                "n_prompt_tokens": n_tokens,
                "latency_s": latency,
                "expected": json.dumps(expected) if isinstance(expected, (list, tuple)) else expected,
                "output": output,
                "correct": correct,
                "matches_bf16": matches,
            })
            mark = "" if correct is None else (" ✓" if correct else " ✗")
            print(f"  {p['id']} [{dtype}] {n_tokens} tok → {output[:60]!r}{mark}")
    return rows


def score(rows) -> dict:
    """Totals per dtype."""
    out = {}
    for dtype in dict.fromkeys(r["dtype"] for r in rows):
        grp = [r for r in rows if r["dtype"] == dtype]
        scored = [r for r in grp if r["correct"] is not None]
        compared = [r for r in grp if r["matches_bf16"] is not None]
        out[dtype] = {
            "prompts": len(grp),
            "scored": len(scored),
            "correct": sum(bool(r["correct"]) for r in scored),
            "accuracy": round(sum(bool(r["correct"]) for r in scored) / len(scored), 3) if scored else None,
            "same_output_as_bf16": sum(bool(r["matches_bf16"]) for r in compared) if compared else None,
            "compared_with_bf16": len(compared),
        }
    return out


def save(rows, out_dir, model_id: str) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "prompt_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    scores = {"model": model_id, "by_dtype": score(rows)}
    (out_dir / "prompt_scores.json").write_text(json.dumps(scores, indent=2))
    print(f"Saved {out_dir / 'prompt_results.csv'}")
    print(f"Saved {out_dir / 'prompt_scores.json'}")
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="HF id or local path")
    p.add_argument("--prompts-json", help="JSON list of prompt strings or {prompt, expected, ...} dicts")
    p.add_argument("--prompt-file", help="text file, one prompt per line")
    p.add_argument("--failure-prompts", action="store_true", help="use the built-in failure prompts")
    p.add_argument("--category", default=None, help="with --failure-prompts: only this category")
    p.add_argument("--max-samples", type=int, default=8, help="with --failure-prompts: how many")
    p.add_argument("--dtypes", default="bf16,int8,int4")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--cache-backend", default="hqq", choices=["hqq", "quanto"])
    p.add_argument("--out", default="results")
    args = p.parse_args()

    items = []
    if args.prompts_json:
        items += json.loads(Path(args.prompts_json).read_text())
    if args.prompt_file:
        items += [line.strip() for line in Path(args.prompt_file).read_text().splitlines() if line.strip()]
    if args.failure_prompts:
        items += get_local_failure_prompts(args.max_samples, args.category)
    if not items:
        p.error("no prompts: use --failure-prompts, --prompt-file or --prompts-json")

    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    if "bf16" in dtypes:   # BF16 first, so the others can be compared with it
        dtypes = ["bf16"] + [d for d in dtypes if d != "bf16"]

    from runtime import load_model
    print(f"Loading {args.model} ...")
    model, tokenizer = load_model(args.model)

    prompts = normalize_prompts(items)
    print(f"Evaluating {len(prompts)} prompt(s) × {dtypes}")
    rows = evaluate_prompts(model, tokenizer, prompts, dtypes=dtypes,
                            max_new_tokens=args.max_new_tokens, cache_backend=args.cache_backend)
    scores = save(rows, args.out, args.model)
    for dtype, s in scores["by_dtype"].items():
        print(f"  {dtype}: {s['correct']}/{s['scored']} correct"
              + (f", same output as bf16 on {s['same_output_as_bf16']}/{s['compared_with_bf16']}"
                 if s["compared_with_bf16"] else ""))


if __name__ == "__main__":
    main()
