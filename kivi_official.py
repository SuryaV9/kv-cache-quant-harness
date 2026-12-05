"""The official KIVI code on the harness's tests. Runs in the KIVI environment (kivi_setup.py:
torch 2.1.2, transformers 4.36.2, the versions KIVI's Mistral model is written for):

    /content/kivi_env/bin/python kivi_official.py --kivi-src /content/KIVI --out results_eval3/kivi_official_mistral

For each mode -- fp16 (KIVI's baseline, the plain model), kivi4, kivi2 (KIVI's Mistral model,
group size 32, 128 recent tokens in FP16, the paper's settings) -- it measures:
  needles   the needle test at --needle-contexts (early / middle / late)
  prompts   the 8 failure prompts; output compared with the fp16 mode's
  capacity  most users that fit at --capacity-contexts, then warmup + trials at those points
            (and at fp16's largest batch)
  serve     RULER tasks (--serve-ruler-dir) served in batches of --serve-users; energy per
            correct answer (serve_eval.py), saved in <out>/serve

The kernel used is recorded in every row: "cuda" = KIVI's compiled kernel; "torch" = the same
packed cache with a PyTorch matrix multiply (kivi_setup.py could not compile the kernel).
Each finished (mode, part) is saved as it completes; a re-run skips it.
"""
import argparse
import csv
import gc
import json
import os
import sys
import time
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- KIVI loading

def torch_bmm_fA_qB_outer(group_size, fA, qB, scales, zeros, bits):
    """Same result as KIVI's cuda_bmm_fA_qB_outer: fA @ dequant(qB), qB packed along its last dim."""
    per_int = 32 // bits
    shifts = torch.arange(per_int, device=qB.device, dtype=torch.int32) * bits
    codes = (qB.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    codes = codes.reshape(*qB.shape[:-1], -1).to(fA.dtype)
    n = codes.shape[-1]
    deq = (codes.view(*codes.shape[:-1], n // group_size, group_size) * scales.unsqueeze(-1)
           + zeros.unsqueeze(-1)).view(codes.shape)
    rep = fA.shape[1] // qB.shape[1]
    if rep > 1:
        deq = deq.repeat_interleave(rep, dim=1)
    return torch.matmul(fA, deq)


def torch_quantize_and_pack_along_last_dim(data, group_size, bit):
    """Same result as KIVI's triton_quantize_and_pack_along_last_dim (used when Triton cannot run)."""
    B, nh, D, T = data.shape
    g = data.reshape(B * nh * D, T // group_size, group_size)
    mn, mx = g.amin(-1), g.amax(-1)
    scale = (mx - mn) / (2 ** bit - 1)
    q = ((g - mn.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp_(0, 2 ** bit - 1).round_().to(torch.int32)
    per_int = 32 // bit
    q = q.view(-1, T // per_int, per_int)
    shifts = torch.arange(per_int, device=data.device, dtype=torch.int32) * bit
    code = (q << shifts).sum(-1, dtype=torch.int32)
    shape = (B, nh, D, T // group_size)
    return code.view(B, nh, D, -1), scale.reshape(shape), mn.reshape(shape)


def import_kivi(src: str, kernel: str):
    """Import KIVI's Mistral model; kernel 'cuda' uses the compiled kernel, 'torch' the stand-in."""
    sys.path.insert(0, str(Path(src) / "quant"))
    sys.path.insert(0, str(src))
    if kernel != "cuda":
        sys.modules.setdefault("kivi_gemv", types.ModuleType("kivi_gemv"))
    import models.mistral_kivi as mk
    # KIVI keeps its cache as a tuple per layer. transformers 4.43's generate() would otherwise
    # hand the model a DynamicCache (KeyError: 'Cache only has 0 layers'), so declare no Cache support.
    mk.MistralForCausalLM_KIVI._supports_cache_class = False
    used = {"matmul": "cuda", "pack": "triton"}
    if kernel != "cuda":
        mk.cuda_bmm_fA_qB_outer = torch_bmm_fA_qB_outer
        used["matmul"] = "torch"
    if not torch.cuda.is_available() or os.environ.get("KVH_KIVI_PACK") == "torch":
        mk.triton_quantize_and_pack_along_last_dim = torch_quantize_and_pack_along_last_dim
        used["pack"] = "torch"
    return mk, used


def load(mode, model_id, mk, dtype, flash=False):
    """flash: FlashAttention for the prompt pass (KIVI's use_flash, and flash_attention_2 for the
    fp16 baseline). Without it both use plain attention, which stores the prompt x prompt scores."""
    from transformers import AutoTokenizer, MistralConfig, MistralForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=False)  # tokenizers 0.15 cannot read v0.3 tokenizer.json
    device_map = "auto" if torch.cuda.is_available() else None
    if mode == "fp16":
        model = MistralForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device_map,
                                                   attn_implementation="flash_attention_2" if flash else "eager")
    else:
        cfg = MistralConfig.from_pretrained(model_id)
        cfg.k_bits = cfg.v_bits = int(mode[-1])
        cfg.group_size = int(os.environ.get("KVH_KIVI_GROUP", "32"))
        cfg.residual_length = int(os.environ.get("KVH_KIVI_RESIDUAL", "128"))
        cfg.use_flash = flash
        cfg._flash_attn_2_enabled = flash   # KIVI passes the 2-D mask to FlashAttention only with this flag
        model = mk.MistralForCausalLM_KIVI.from_pretrained(model_id, config=cfg, torch_dtype=dtype,
                                                           device_map=device_map, low_cpu_mem_usage=True)
    model.eval()
    return model, tok


# ------------------------------------------------------------------ the tests

def done(out: Path, mode: str, part: str) -> bool:
    return (out / f".done_{mode}_{part}").exists()


def mark(out: Path, mode: str, part: str):
    (out / f".done_{mode}_{part}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def append_rows(path: Path, rows):
    if not rows:
        return
    new = not path.exists()
    fields = list(rows[0])
    if not new:
        with open(path) as f:
            fields = next(csv.reader(f))
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def needles(model, tok, mode, contexts, out, extra):
    from quality import score_niah_positions
    from thermal import wait_until_cool
    rows = []
    for ctx in contexts:
        wait_until_cool(f"kivi {mode} needles ctx={ctx}")
        q = score_niah_positions(model, tok, "bf16", context_len=ctx)   # "bf16": no external cache; KIVI's own
        rows.append({"mode": mode, "context": ctx, **{f"niah_{k}": v for k, v in q.items()}, **extra})
        print(f"{mode} needles ctx={ctx}: {q}")
    append_rows(out / "kivi_needles.csv", rows)


def prompts(model, tok, mode, out, extra):
    import prompt_eval
    from failure_prompts import get_local_failure_prompts
    from thermal import wait_until_cool
    wait_until_cool(f"kivi {mode} prompts")
    ps = prompt_eval.normalize_prompts(get_local_failure_prompts())
    rows = prompt_eval.evaluate_prompts(model, tok, ps, dtypes=("bf16",))
    ref = {}
    ref_path = out / "prompts_fp16.json"
    if mode == "fp16":
        ref_path.write_text(json.dumps({r["prompt_id"]: r["output"] for r in rows}, indent=2))
    elif ref_path.exists():
        ref = json.loads(ref_path.read_text())
    for r in rows:
        r["dtype"] = mode
        r["matches_bf16"] = (r["output"].strip() == ref[r["prompt_id"]].strip()) if r["prompt_id"] in ref else None
        r.update(extra)
    append_rows(out / "kivi_prompts.csv", rows)
    scored = [r for r in rows if r["correct"] is not None]
    print(f"{mode} prompts: {sum(bool(r['correct']) for r in scored)}/{len(scored)} correct, "
          f"same as fp16 {sum(bool(r['matches_bf16']) for r in rows)}/{len(rows)}")


def capacity(model, tok, mode, contexts, out, args, extra, fp16_max):
    from capacity_search import largest_batch, probe
    from config import ExperimentConfig
    from sweep import measure_trials
    from thermal import wait_until_cool
    found = {}
    for ctx in contexts:
        wait_until_cool(f"kivi {mode} capacity ctx={ctx}")
        log = []

        def fits(b, ctx=ctx):
            ok, peak, sec = probe(model, tok, ctx, "bf16", b, args.probe_tokens)
            log.append({"mode": mode, "context": ctx, "batch": b, "fits": ok, "peak_vram_gb": peak,
                        "seconds": sec, **extra})
            print(f"  probe {mode} ctx={ctx} users={b}: " + (f"fits, {peak} GiB" if ok else "out of memory"))
            return ok
        found[ctx] = largest_batch(fits, args.max_batch)
        append_rows(out / "kivi_probes.csv", log)
        print(f"{mode} ctx={ctx}: largest batch {found[ctx]}")
    cfg = ExperimentConfig(model_id=args.model, dtypes=[mode], max_new_tokens=args.max_new_tokens,
                           n_warmup=args.warmup, n_trials=args.trials, dry_run=False)
    rows = []
    for ctx in contexts:
        for b in sorted({found[ctx], fp16_max.get(ctx, 0)} - {0}):
            r = measure_trials(cfg, model, tok, ctx, "bf16", b)
            r.update(dtype=mode, **extra)
            rows.append(r)
            print(f"  {mode} ctx={ctx} users={b}: {r['peak_vram_gb']} GiB, first token {r['prefill_s']} s, "
                  f"{r['decode_tok_per_s']} tok/s per user, fitted={r['fitted']}")
    append_rows(out / "kivi_capacity.csv", rows)
    return found


def serve(model, tok, mode, out, args, extra):
    import serve_eval
    items = serve_eval.load_ruler(args.serve_ruler_dir, args.serve_tasks.split(","), args.serve_n)
    plan = dict(x.split("=") for x in args.serve_users.split(",") if x)

    def limit(m):   # a mode's largest batch at --serve-context, from --parts capacity
        f = out / f"{m}_capacity.json"
        if not f.exists():
            raise SystemExit(f"{f} missing: run --parts capacity with --capacity-contexts {args.serve_context} first")
        return int(json.loads(f.read_text())[str(args.serve_context)])

    want = [u for u in plan.get(mode, "").split("+") if u]
    users_list = [int(u) if u.isdigit() else limit(mode if u == "max" else u) for u in want]
    for users in dict.fromkeys(users_list):
        label = f"{mode}_u{users}"
        if (out / "serve" / f".done_{label}").exists():
            print(f"{label}: already done")
            continue
        # "bf16": no external cache, KIVI's own. Padding is attended (no mask) in both modes:
        # KIVI's FlashAttention decode path cannot take a padded batch.
        s, b = serve_eval.run(model, tok, items, "bf16", users, label=label, mask_padding=False,
                              pool=args.serve_pool)
        summary = serve_eval.save(out / "serve", s, b, {"model": args.model, "padding": "attended newlines", **extra})
        (out / "serve" / f".done_{label}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        print(f"{label}: {json.dumps(summary['by_cache'].get(label))}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--kivi-src", default="/content/KIVI")
    p.add_argument("--status", default="kivi_env_status.json", help="written by kivi_setup.py")
    p.add_argument("--modes", default="fp16,kivi4,kivi2")
    p.add_argument("--parts", default="needles,prompts,capacity")
    p.add_argument("--needle-contexts", default="4096,8192,16384")
    p.add_argument("--capacity-contexts", default="4096,8192,16384")
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--probe-tokens", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--serve-ruler-dir", default="", help="ruler_prepare.py output, for --parts serve")
    p.add_argument("--serve-tasks", default="niah_multikey_2,niah_multikey_3,vt,cwe")
    p.add_argument("--serve-n", type=int, default=20)
    p.add_argument("--serve-users", default="fp16=4,kivi2=4+7",
                   help="users per mode; + for several; 'max' = this mode's limit, a mode name = that mode's limit")
    p.add_argument("--serve-context", type=int, default=4096, help="prompt length the limits are read for")
    p.add_argument("--serve-pool", action="store_true", help="serve all tasks in one stream")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"], help="fp32 only for CPU tests")
    p.add_argument("--out", default="results_eval3/kivi_official_mistral")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    status = json.loads(Path(a.status).read_text()) if Path(a.status).exists() else {"kernel": "torch"}
    mk, used = import_kivi(a.kivi_src, status.get("kernel", "torch"))
    dtype = torch.float16 if a.dtype == "fp16" else torch.float32
    import transformers
    extra = {"kivi_matmul": used["matmul"], "kivi_pack": used["pack"],
             "flash_attn": bool(status.get("flash_attn")) and torch.cuda.is_available(),
             "kivi_group": os.environ.get("KVH_KIVI_GROUP", "32"),
             "kivi_residual": os.environ.get("KVH_KIVI_RESIDUAL", "128")}
    meta = {"model": a.model, "torch": torch.__version__, "transformers": transformers.__version__,
            "kivi_commit": status.get("commit"), "setup": status, **extra, "args": vars(a)}
    (out / "kivi_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    parts = [x for x in a.parts.split(",") if x]
    fp16_max_path = out / "fp16_capacity.json"
    for mode in [m for m in a.modes.split(",") if m]:
        todo = [part for part in parts if not done(out, mode, part)]
        if not todo:
            print(f"{mode}: all parts already done")
            continue
        model, tok = load(mode, a.model, mk, dtype, flash=extra["flash_attn"])
        for part in todo:
            if part == "needles":
                needles(model, tok, mode, [int(x) for x in a.needle_contexts.split(",")], out, extra)
            elif part == "prompts":
                prompts(model, tok, mode, out, extra)
            elif part == "serve":
                serve(model, tok, mode, out, a, extra)
            elif part == "capacity":
                if not torch.cuda.is_available():
                    print("capacity needs a GPU; skipped on this machine")
                    continue
                fp16_max = {int(k): v for k, v in json.loads(fp16_max_path.read_text()).items()} if fp16_max_path.exists() else {}
                found = capacity(model, tok, mode, [int(x) for x in a.capacity_contexts.split(",")], out, a,
                                 extra, fp16_max)
                if mode == "fp16":
                    fp16_max_path.write_text(json.dumps(found))
                (out / f"{mode}_capacity.json").write_text(json.dumps(found))
            mark(out, mode, part)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
