"""Single source of every number used in the PDFs. Everything is read from eval2_results/."""
import csv, json, collections, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # repository root
R = ROOT / "eval2_results"
BUILD = Path(__file__).resolve().parent
GIB = 1024 ** 3
KV_BYTES_PER_TOKEN = 2 * 36 * 2 * 128 * 2          # 2 (K,V) x layers x KV heads x head dim x 2 bytes (BF16)


def rows(name):
    return list(csv.DictReader(open(R / name)))


def f(x):
    return float(x) if x not in ("", None) else None


def cell(rs, dtype, ctx, batch=1):
    for r in rs:
        if r["dtype"] == dtype and int(r["context"]) == ctx and int(r["batch"]) == batch:
            return r
    return None


def load():
    D = {}
    q = rows("quant_quality_claim_favorable.csv") + rows("quant_quality_claim_stressed.csv")
    D["quality"] = {}
    for ctx in (1024, 2048, 4096, 8192):
        D["quality"][ctx] = {}
        base = cell(q, "bf16", ctx)
        for dt in ("bf16", "int8", "int4"):
            r = cell(q, dt, ctx)
            fit = r["fitted"] == "True"
            e = {"fitted": fit}
            if fit:
                e.update(vram=f(r["peak_vram_gb"]), lat=f(r["latency_s"]), lat_std=f(r["latency_std_s"]), prefill=f(r["prefill_s"]),
                         decode=f(r["decode_s"]), tps=f(r["decode_tok_per_s"]), energy=f(r["energy_j"]), q=f(r["quality_score"]),
                         q_early=f(r["quality_early"]), q_mid=f(r["quality_middle"]), q_late=f(r["quality_late"]))
                if dt != "bf16":
                    e["vram_saved"] = round(f(base["peak_vram_gb"]) - e["vram"], 3)
                    e["lat_over_pct"] = round(100 * (e["lat"] / f(base["latency_s"]) - 1), 1)
                    e["energy_over_pct"] = round(100 * (e["energy"] / f(base["energy_j"]) - 1), 1)
                    e["prefill_extra_s"] = round(e["prefill"] - f(base["prefill_s"]), 2)
                    e["q_drop"] = round(f(base["quality_score"]) - e["q"], 3)
            D["quality"][ctx][dt] = e

    m = rows("memory_crossover_claim_favorable.csv") + rows("memory_crossover_claim_stressed.csv")
    grid = {}
    for r in m:
        key = (int(r["context"]), int(r["batch"]))
        grid.setdefault(key, {})[r["dtype"]] = {"fitted": r["fitted"] == "True", "vram": f(r["peak_vram_gb"])}
    D["memory_grid"] = {k: grid[k] for k in sorted(grid)}

    D["vram_split"] = json.load(open(R / "vram_split.json"))
    w = D["vram_split"]["weights_mb"] / 1024
    D["weights_gib"] = round(w, 2)
    D["gpu_total_gib"] = round(15637086208 / GIB, 2)
    D["breakdown"] = {}
    for ctx, peak in ((1024, D["quality"][1024]["bf16"]["vram"]), (2048, D["quality"][2048]["bf16"]["vram"]),
                      (4096, D["quality"][4096]["bf16"]["vram"]), (6144, D["memory_grid"][(6144, 1)]["bf16"]["vram"])):
        cache = ctx * KV_BYTES_PER_TOKEN / GIB
        D["breakdown"][ctx] = {"peak": peak, "weights": round(w, 3), "cache": round(cache, 3), "working": round(peak - w - cache, 3)}
    D["attn_alloc_gib"] = {ctx: round(16 * ctx * ctx * 4 / GIB, 2) for ctx in (4096, 6144, 8192, 16384, 30720)}

    def prompts(path):
        out = collections.OrderedDict()
        for r in csv.DictReader(open(R / path)):
            out.setdefault(r["prompt_id"], {"category": r["category"], "tokens": int(r["n_prompt_tokens"]), "expected": r["expected"]})[r["dtype"]] = {
                "output": r["output"], "correct": r["correct"] == "True", "same": r["matches_bf16"] == "True"}
        return out
    D["prompts"] = prompts("prompt_results.csv")
    D["prompts_axis1"] = prompts("axis1/prompt_results.csv")

    def score(p, skip=("coref_long",)):
        s = {}
        for dt in ("bf16", "int8", "int4"):
            ids = [k for k in p if k not in skip]
            s[dt] = {"correct": sum(p[k][dt]["correct"] for k in ids), "n": len(ids),
                     "same": sum(p[k][dt]["same"] for k in p), "n_all": len(p)}
        return s
    D["prompt_score"] = score(D["prompts"])
    D["prompt_score_axis1"] = score(D["prompts_axis1"])

    D["prefix"] = {mode: json.load(open(R / f"prefix_caching_claim_{mode}_prefix.json")) for mode in ("favorable", "stressed")}
    D["paging"] = json.load(open(R / "paged_attention_claim_summary.json"))
    ks = json.load(open(R / "profiler/kernel_summary.json"))["phases"]
    D["kernels"] = {ph: {"range_s": round(k["range_duration_s"], 2), "kernel_s": round(k["kernel_time_s"], 2), "launches": k["kernel_launches"],
                         "share": k["share_pct_by_type"], "count": k["launches_by_type"]} for ph, k in ks.items()}

    # same BF16 2,048-token cell measured cool and hot (prefix vector, favorable then stressed)
    D["thermal"] = {}
    for mode in ("favorable", "stressed"):
        r = rows(f"prefix_caching_claim_{mode}.csv")[0]
        mon = [x for x in csv.DictReader(open(R / f"monitor/prefix_caching_claim_{mode}_samples.csv")) if x["phase"] == "prefill"]
        D["thermal"][mode] = {"prefill_s": f(r["prefill_s"]), "clock": round(st.mean(float(x["sm_clock"]) for x in mon)),
                              "temp": round(st.mean(float(x["temp_c"]) for x in mon)),
                              "power": round(st.mean(float(x["power_w"]) for x in mon), 1),
                              "capped_pct": round(100 * sum(x["throttle"].endswith("4") for x in mon) / len(mon))}

    # the 1,024-token check before and after the double-prefill fix (report.py, 1 trial, 16 new tokens)
    fx = json.load(open(R / "fix_evidence.json"))
    D["fix"] = {k: {"lat": fx[f"{k}_fix"]["latency_s"], "tps": fx[f"{k}_fix"]["decode_tok_per_s"], "energy": fx[f"{k}_fix"]["energy_j"]}
                for k in ("before", "after")}
    ppl = {r["dtype"]: f(r["perplexity"]) for r in csv.DictReader(open(R / "report_t4_Qwen25-3B-Instruct/perplexity.csv"))}
    D["perplexity"] = ppl
    return D


if __name__ == "__main__":
    D = load()
    Q = D["quality"]
    for ctx in Q:
        print(ctx, {dt: ({k: v for k, v in e.items() if k in ("vram", "lat", "q", "vram_saved", "lat_over_pct", "energy_over_pct", "prefill_extra_s", "q_drop")} if e["fitted"] else "OOM") for dt, e in Q[ctx].items()})
    print("grid:", {k: "".join("Y" if v[d]["fitted"] else "n" for d in ("bf16", "int8", "int4")) for k, v in D["memory_grid"].items()})
    print("breakdown:", D["breakdown"]); print("attn:", D["attn_alloc_gib"], "| weights", D["weights_gib"], "| gpu", D["gpu_total_gib"])
    print("prompt score:", D["prompt_score"]); print("axis1:", D["prompt_score_axis1"])
    print("prefix:", {m: (p["mean_reused_tokens"], p["mean_ttft_no_cache_s"], p["mean_ttft_cached_s"], p["ttft_speedup"]) for m, p in D["prefix"].items()})
    print("thermal:", D["thermal"]); print("fix:", D["fix"]); print("ppl:", D["perplexity"])
