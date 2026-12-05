"""Does our KIVI (kivi_cache.py) give the same answers as the official KIVI code, on the real model?

  KIVI environment:  python kivi_compare.py --side official --out results_eval3/kivi_compare
  main environment:  python kivi_compare.py --side ours     --out results_eval3/kivi_compare

Both sides greedily generate --new-tokens tokens for the same needle prompts (Mistral-7B, FP16
weights, 2- and 4-bit, group 32, 128 recent tokens). The official side runs twice, with KIVI's
CUDA kernel and with the PyTorch stand-in, if the kernel was built. The ours side then writes
kivi_compare.json: for each pair, the share of identical tokens and the first position where
they differ. On CPU with a small model the two match to 1e-6 in the logits (eval3/KIVI_CHECK.md);
on a GPU, different attention kernels round differently, so later tokens can drift.
"""
import argparse
import json
from pathlib import Path

import torch

PROMPTS = [("BASE_NEEDLES", 0, "early"), ("BASE_NEEDLES", 1, "middle"), ("BASE_NEEDLES", 2, "late")]


def prompts(tok, ctx):
    from quality import BASE_NEEDLES, build_prompt
    return [build_prompt(BASE_NEEDLES[i], ctx, pos, tok) for _, i, pos in PROMPTS]


def generate_all(model, tok, texts, new_tokens, extra=None):
    out = []
    for text in texts:
        ids = tok(text, return_tensors="pt").input_ids.to(model.device)
        with torch.no_grad():
            g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=new_tokens,
                               min_new_tokens=new_tokens, do_sample=False,
                               pad_token_id=tok.eos_token_id, **((extra() if extra else {})))
        out.append(g[0, ids.shape[1]:].tolist())
    return out


def compare(a, b):
    same = sum(x == y for s, t in zip(a, b) for x, y in zip(s, t))
    total = sum(len(s) for s in a)
    first = [next((i for i, (x, y) in enumerate(zip(s, t)) if x != y), None) for s, t in zip(a, b)]
    return {"identical_tokens_pct": round(100 * same / total, 1), "first_difference": first}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--side", choices=["official", "ours"], required=True)
    p.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--kivi-src", default="/content/KIVI")
    p.add_argument("--status", default="kivi_env_status.json")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--out", default="results_eval3/kivi_compare")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.side == "official":
        import kivi_official as ko
        status = json.loads(Path(a.status).read_text()) if Path(a.status).exists() else {"kernel": "torch"}
        mk, used = ko.import_kivi(a.kivi_src, status.get("kernel", "torch"))
        cuda_matmul = mk.cuda_bmm_fA_qB_outer
        flash = bool(status.get("flash_attn")) and torch.cuda.is_available()
        res = {}
        for bits in (4, 2):
            model, tok = ko.load(f"kivi{bits}", a.model, mk, torch.float16 if torch.cuda.is_available() else torch.float32, flash=flash)
            texts = prompts(tok, a.context)
            kernels = ["cuda", "torch"] if used["matmul"] == "cuda" else ["torch"]
            for k in kernels:
                mk.cuda_bmm_fA_qB_outer = cuda_matmul if k == "cuda" else ko.torch_bmm_fA_qB_outer
                res[f"official_kivi{bits}_{k}"] = generate_all(model, tok, texts, a.new_tokens)
                print(f"official kivi{bits} ({k} matmul): done")
            mk.cuda_bmm_fA_qB_outer = cuda_matmul
            del model
            torch.cuda.empty_cache()
        (out / "official_tokens.json").write_text(json.dumps(res))
        return

    import os
    os.environ.setdefault("KVH_WEIGHTS_DTYPE", "fp16")
    import runtime
    from kivi_cache import kivi_cache_for
    model, tok = runtime.load_model(a.model)
    texts = prompts(tok, a.context)
    official = json.loads((out / "official_tokens.json").read_text())
    ours = {bits: generate_all(model, tok, texts, a.new_tokens,
                               extra=lambda b=bits: {"past_key_values": kivi_cache_for(model, b, 32, 128)})
            for bits in (4, 2)}
    report = {}
    for name, toks in official.items():
        bits = int(name.split("_")[1][-1])
        report[f"ours_kivi{bits} vs {name}"] = compare(ours[bits], toks)
    for bits in (4, 2):
        names = [n for n in official if n.startswith(f"official_kivi{bits}_")]
        if len(names) == 2:
            report[f"{names[0]} vs {names[1]}"] = compare(official[names[0]], official[names[1]])
    (out / "kivi_compare.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
