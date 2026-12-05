"""Feasibility map: crossover detection, summary table, recommendation engine.

The sweep (sweep.py / report.py) answers "what happens at each cell?". This
module answers the question the project actually promises: "at what context
length does quantization become worth it, and which dtype should I use?"

Three pieces, all operating on the same merged (dtype, context, batch) rows:
  - crossover detection — where does bf16 stop fitting while a quantized
    dtype still does (memory crossover), and does a quantized dtype ever
    become *faster* than bf16 (latency crossover)?
  - a human-readable summary table / narrative per context.
  - recommend_dtype() — given a target context length and a minimum quality
    score, pick the dtype that uses the least VRAM while still fitting and
    meeting the quality bar.

Works on in-memory result dicts (as produced by sweep.run_sweep() and the
quality list in report.py) or on CSVs saved by a previous run, so it can be
re-run standalone against saved results without re-launching the GPU sweep.
"""
import argparse
import csv
import json
from pathlib import Path

# Dtypes ordered from "most aggressive compression" to "safest", used as a
# tie-breaker when two dtypes are equally good on the chosen metric.
_DTYPE_PREFERENCE = ["int4", "int8", "bf16"]


# ─────────────────────────────────────────────────────────────────────────
# Loading / merging
# ─────────────────────────────────────────────────────────────────────────

def _to_float(v):
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None

def _to_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes")


def load_systems_csv(path):
    """Load a systems.csv saved by sweep.save_csv, coercing types."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append({
            "dtype": r["dtype"],
            "context": int(r["context"]),
            "batch": int(r.get("batch", 1) or 1),
            "gpu": r.get("gpu"),
            "fitted": _to_bool(r.get("fitted", "true")),
            "peak_vram_gb": _to_float(r.get("peak_vram_gb")),
            "latency_s": _to_float(r.get("latency_s")),
            "energy_j": _to_float(r.get("energy_j")),
            "decode_tok_per_s": _to_float(r.get("decode_tok_per_s")),
            "quality": _to_float(r.get("quality_score")),
        })
    return out


def load_quality_csv(path):
    """Load a quality.csv saved by report.py (dtype, context, batch, quality).
    `batch` defaults to 1 for files saved before quality.csv tracked it, so
    older saved results still load (and only join against batch=1 rows)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{"dtype": r["dtype"], "context": int(r["context"]),
              "batch": int(r.get("batch") or 1),
              "quality": _to_float(r["quality"])} for r in rows]


def normalize_sweep_rows(sys_results):
    """Adapt sweep.run_sweep()'s in-memory rows (which use 'quality_score')
    to the schema load_systems_csv() produces (which uses 'quality'), so
    merge_results() can take either an in-memory sweep or a saved CSV."""
    return [{
        "dtype": r["dtype"],
        "context": int(r["context"]),
        "batch": int(r.get("batch", 1) or 1),
        "gpu": r.get("gpu"),
        "fitted": bool(r["fitted"]),
        "peak_vram_gb": r.get("peak_vram_gb"),
        "latency_s": r.get("latency_s"),
        "energy_j": r.get("energy_j"),
        "decode_tok_per_s": r.get("decode_tok_per_s"),
        "quality": r.get("quality_score"),
    } for r in sys_results]


def merge_results(sys_rows, qual_rows=None, ppl_rows=None):
    """Merge systems rows with a separate quality sweep (quality.csv rows)
    and, optionally, a perplexity sweep (perplexity.csv rows: dtype,
    context, perplexity).

    sys_rows may come from normalize_sweep_rows() (in-memory sweep output)
    or load_systems_csv() (saved CSV) — both use the same 'quality' field.

    quality.csv (measured once per dtype/context/batch) takes precedence
    over any quality already on the systems row — report.py runs the
    quality sweep separately from the systems sweep, but at the same batch
    size, so a cell that fails to fit at a given batch size correctly has
    no quality score for that batch rather than borrowing one measured at a
    different (e.g. batch=1) memory profile. ppl_rows is purely additive:
    every row gets a 'perplexity' key (None if not provided).
    """
    merged = [dict(r) for r in sys_rows]
    if qual_rows:
        qmap = {(q["dtype"], q["context"], q["batch"]): q["quality"] for q in qual_rows}
        for r in merged:
            q = qmap.get((r["dtype"], r["context"], r["batch"]))
            if q is not None:
                r["quality"] = q
    pmap = {(p["dtype"], p["context"]): p["perplexity"] for p in ppl_rows} if ppl_rows else {}
    for r in merged:
        r["perplexity"] = pmap.get((r["dtype"], r["context"]))
    return merged


# ─────────────────────────────────────────────────────────────────────────
# Crossover detection
# ─────────────────────────────────────────────────────────────────────────

def memory_crossover(rows, baseline="bf16", batch=1):
    """For each non-baseline dtype, find the smallest context at which the
    baseline (bf16) no longer fits while that dtype still does.

    Returns {dtype: {"context": int, "baseline_fits": False, "dtype_fits": True}
             or None if no such crossover was observed in the tested range}.
    """
    contexts = sorted({r["context"] for r in rows if r["batch"] == batch})
    dtypes = sorted({r["dtype"] for r in rows if r["dtype"] != baseline})

    def fits(dtype, ctx):
        for r in rows:
            if r["dtype"] == dtype and r["context"] == ctx and r["batch"] == batch:
                return r["fitted"]
        return None  # not tested

    out = {}
    for dt in dtypes:
        found = None
        for ctx in contexts:
            base_fits = fits(baseline, ctx)
            dt_fits = fits(dt, ctx)
            if base_fits is False and dt_fits is True:
                found = {"context": ctx, "baseline_fits": False, f"{dt}_fits": True}
                break
        out[dt] = found
    return out


def latency_crossover(rows, baseline="bf16", batch=1):
    """For each non-baseline dtype, find the smallest context at which it is
    measured *faster* than bf16 (both must have fitted at that context).

    Quantized caches add a dequantization cost per step, so this often never
    happens on small/mid contexts — that's a legitimate finding, not a bug,
    and is reported as None rather than silently omitted.
    """
    contexts = sorted({r["context"] for r in rows if r["batch"] == batch})
    dtypes = sorted({r["dtype"] for r in rows if r["dtype"] != baseline})

    def row_at(dtype, ctx):
        for r in rows:
            if r["dtype"] == dtype and r["context"] == ctx and r["batch"] == batch:
                return r
        return None

    out = {}
    for dt in dtypes:
        found = None
        for ctx in contexts:
            base = row_at(baseline, ctx)
            cur = row_at(dt, ctx)
            if (base and cur and base["fitted"] and cur["fitted"]
                    and base["latency_s"] is not None and cur["latency_s"] is not None
                    and cur["latency_s"] < base["latency_s"]):
                found = {
                    "context": ctx,
                    "bf16_latency_s": base["latency_s"],
                    f"{dt}_latency_s": cur["latency_s"],
                }
                break
        out[dt] = found
    return out


# ─────────────────────────────────────────────────────────────────────────
# Summary table + narrative
# ─────────────────────────────────────────────────────────────────────────

def build_summary_table(rows, baseline="bf16", batch=1):
    """One row per (dtype, context) with savings computed relative to bf16
    at the same context. Returns a list of dicts (JSON-friendly)."""
    contexts = sorted({r["context"] for r in rows if r["batch"] == batch})

    def row_at(dtype, ctx):
        for r in rows:
            if r["dtype"] == dtype and r["context"] == ctx and r["batch"] == batch:
                return r
        return None

    table = []
    for ctx in contexts:
        base = row_at(baseline, ctx)
        for r in [r for r in rows if r["context"] == ctx and r["batch"] == batch]:
            entry = {
                "context": ctx,
                "dtype": r["dtype"],
                "fitted": r["fitted"],
                "peak_vram_gb": r["peak_vram_gb"],
                "latency_s": r["latency_s"],
                "decode_tok_per_s": r["decode_tok_per_s"],
                "quality": r["quality"],
                "perplexity": r.get("perplexity"),
                "vram_savings_gb": None,
                "vram_savings_pct": None,
                "latency_delta_pct": None,
                "perplexity_ratio": None,
            }
            if (r["dtype"] != baseline and base and base.get("perplexity")
                    and entry["perplexity"] is not None):
                entry["perplexity_ratio"] = round(entry["perplexity"] / base["perplexity"], 3)
            if (r["dtype"] != baseline and base and base["fitted"] and r["fitted"]
                    and base["peak_vram_gb"] and r["peak_vram_gb"] is not None):
                savings = base["peak_vram_gb"] - r["peak_vram_gb"]
                entry["vram_savings_gb"] = round(savings, 3)
                entry["vram_savings_pct"] = round(100 * savings / base["peak_vram_gb"], 1)
            if (r["dtype"] != baseline and base and base["fitted"] and r["fitted"]
                    and base["latency_s"] and r["latency_s"] is not None):
                delta = r["latency_s"] - base["latency_s"]
                entry["latency_delta_pct"] = round(100 * delta / base["latency_s"], 1)
            table.append(entry)
    return table


def format_summary_table(table):
    """Fixed-width text rendering of build_summary_table()'s output — no
    external dependency (e.g. tabulate) needed on a bare cluster venv.

    The perplexity column only appears if at least one row actually has a
    perplexity value, so callers who never ran the perplexity sweep see the
    same table as before.
    """
    has_ppl = any(r.get("perplexity") is not None for r in table)

    headers = ["context", "dtype", "fitted", "vram_gb", "Δvram", "lat_s", "Δlat%", "tok/s", "quality"]
    widths = [8, 6, 7, 8, 7, 7, 7, 7, 7]
    if has_ppl:
        headers += ["ppl", "Δppl"]
        widths += [8, 7]

    def fmt(v, w, pct=False):
        if v is None:
            s = "-"
        elif pct:
            s = f"{v:+.1f}%"
        elif isinstance(v, bool):
            s = str(v)
        elif isinstance(v, float):
            s = f"{v:.3f}"
        else:
            s = str(v)
        return s.rjust(w)

    lines = ["  ".join(h.rjust(w) for h, w in zip(headers, widths))]
    lines.append("-" * (sum(widths) + 2 * (len(widths) - 1)))
    for r in table:
        cells = [
            fmt(r["context"], widths[0]),
            fmt(r["dtype"], widths[1]),
            fmt(r["fitted"], widths[2]),
            fmt(r["peak_vram_gb"], widths[3]),
            fmt(r["vram_savings_pct"], widths[4], pct=True),
            fmt(r["latency_s"], widths[5]),
            fmt(r["latency_delta_pct"], widths[6], pct=True),
            fmt(r["decode_tok_per_s"], widths[7]),
            fmt(r["quality"], widths[8]),
        ]
        if has_ppl:
            ratio_pct = (r["perplexity_ratio"] - 1) * 100 if r.get("perplexity_ratio") is not None else None
            cells += [fmt(r.get("perplexity"), widths[9]), fmt(ratio_pct, widths[10], pct=True)]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def narrative_summary(rows, gpu_name, model_id, baseline="bf16", batch=1):
    """Plain-English sentences like the ones the design doc promised, e.g.:
    'On <gpu> with <model>: INT8 saves 1.2 GB at 8K context with no quality
    loss. INT4 saves 2.1 GB but NIAH drops to 0.6. BF16 OOMs at 16K, INT8
    still fits.'
    """
    table = build_summary_table(rows, baseline=baseline, batch=batch)
    sentences = [f"On {gpu_name} with {model_id}:"]

    contexts = sorted({e["context"] for e in table})
    for ctx in contexts:
        for e in table:
            if e["context"] != ctx or e["dtype"] == baseline:
                continue
            tag = f"{e['dtype'].upper()} at {ctx} context"
            if not e["fitted"]:
                sentences.append(f"{tag}: also OOMs.")
                continue
            parts = []
            if e["vram_savings_gb"] is not None:
                parts.append(f"saves {e['vram_savings_gb']:.2f} GB "
                              f"({e['vram_savings_pct']:.0f}%) vs BF16")
            if e["quality"] is not None:
                parts.append(f"NIAH quality {e['quality']:.2f}")
            if e.get("perplexity") is not None:
                ppl_txt = f"perplexity {e['perplexity']:.2f}"
                if e.get("perplexity_ratio") is not None:
                    ppl_txt += f" ({(e['perplexity_ratio']-1)*100:+.0f}% vs BF16)"
                parts.append(ppl_txt)
            if e["latency_delta_pct"] is not None:
                sign = "slower" if e["latency_delta_pct"] > 0 else "faster"
                parts.append(f"{abs(e['latency_delta_pct']):.0f}% {sign} than BF16")
            sentences.append(f"{tag}: " + ", ".join(parts) + "." if parts
                              else f"{tag}: fits, but BF16 baseline unavailable for comparison.")

    mem_cross = memory_crossover(rows, baseline=baseline, batch=batch)
    for dt, info in mem_cross.items():
        if info:
            sentences.append(
                f"Memory crossover: BF16 OOMs at context {info['context']}, "
                f"{dt.upper()} still fits."
            )
    return "\n".join(sentences)


# ─────────────────────────────────────────────────────────────────────────
# Recommendation engine
# ─────────────────────────────────────────────────────────────────────────

def recommend_dtype(rows, target_context, quality_threshold=None,
                     max_perplexity_ratio=None, metric="vram", batch=1, baseline="bf16"):
    """Recommend the best dtype for a target context length and (optional)
    minimum quality score and/or maximum perplexity ratio vs BF16.

    metric: "vram" (default, minimise peak VRAM), "latency" (minimise total
    latency) or "energy" (minimise energy per run). Among dtypes tied on the
    chosen metric, prefer the more aggressively quantized one (int4 > int8 >
    bf16) since it means more headroom for the same resource cost.

    max_perplexity_ratio: e.g. 1.05 rejects any dtype whose perplexity is
    more than 5% above BF16's at this context. A ratio (not an absolute
    perplexity) is used because raw perplexity varies by model/passage, so
    only the relative degradation vs BF16 is comparable across setups.

    Returns a dict with the recommendation plus the reasoning and every
    candidate considered, so the decision is auditable rather than a black
    box.
    """
    metric_key = {"vram": "peak_vram_gb", "latency": "latency_s", "energy": "energy_j"}.get(metric)
    if metric_key is None:
        raise ValueError(f"unknown metric {metric!r}; choose vram, latency or energy")

    contexts = sorted({r["context"] for r in rows if r["batch"] == batch})
    if not contexts:
        return {"recommended_dtype": None, "reasoning": "No results available for this batch size."}

    exact = target_context in contexts
    ctx = target_context if exact else min(contexts, key=lambda c: abs(c - target_context))

    cell_rows = [r for r in rows if r["context"] == ctx and r["batch"] == batch]
    fitted_rows = [r for r in cell_rows if r["fitted"]]

    base_row = next((r for r in cell_rows if r["dtype"] == baseline), None)
    base_ppl = base_row.get("perplexity") if base_row else None

    excluded_for_quality = []
    candidates = fitted_rows
    if quality_threshold is not None:
        candidates = []
        for r in fitted_rows:
            if r["quality"] is None:
                excluded_for_quality.append({"dtype": r["dtype"], "reason": "quality not measured"})
            elif r["quality"] < quality_threshold:
                excluded_for_quality.append({"dtype": r["dtype"], "quality": r["quality"],
                                              "reason": f"below threshold {quality_threshold}"})
            else:
                candidates.append(r)

    excluded_for_perplexity = []
    if max_perplexity_ratio is not None:
        kept = []
        for r in candidates:
            ppl = r.get("perplexity")
            if ppl is None or base_ppl is None:
                excluded_for_perplexity.append({"dtype": r["dtype"], "reason": "perplexity not measured"})
                continue
            ratio = ppl / base_ppl
            if ratio > max_perplexity_ratio:
                excluded_for_perplexity.append({"dtype": r["dtype"], "perplexity_ratio": round(ratio, 3),
                                                 "reason": f"perplexity ratio above {max_perplexity_ratio}"})
            else:
                kept.append(r)
        candidates = kept

    result = {
        "target_context": target_context,
        "context_used": ctx,
        "exact_context_match": exact,
        "quality_threshold": quality_threshold,
        "max_perplexity_ratio": max_perplexity_ratio,
        "metric": metric,
        "candidates_considered": [
            {"dtype": r["dtype"], "fitted": r["fitted"], metric_key: r[metric_key],
             "quality": r["quality"], "perplexity": r.get("perplexity")} for r in cell_rows
        ],
        "excluded_for_quality": excluded_for_quality,
        "excluded_for_perplexity": excluded_for_perplexity,
    }

    if not fitted_rows:
        result["recommended_dtype"] = None
        result["reasoning"] = (
            f"No dtype fits at context {ctx}"
            + ("" if exact else f" (nearest tested context to {target_context})")
            + ". Reduce context length or batch size, or test a dtype not yet swept."
        )
        return result

    if not candidates:
        result["recommended_dtype"] = None
        reasons = []
        if excluded_for_quality:
            reasons.append("quality threshold " + str(quality_threshold) + ": " +
                           ", ".join(f"{e['dtype']}={e.get('quality', 'unmeasured')}" for e in excluded_for_quality))
        if excluded_for_perplexity:
            reasons.append("perplexity ratio <= " + str(max_perplexity_ratio) + ": " +
                           ", ".join(f"{e['dtype']}={e.get('perplexity_ratio', 'unmeasured')}"
                                     for e in excluded_for_perplexity))
        result["reasoning"] = (
            f"{len(fitted_rows)} dtype(s) fit at context {ctx} but none met "
            + " and ".join(reasons)
            + ". Consider relaxing the threshold(s) or using BF16 if it fits."
        )
        return result

    def sort_key(r):
        pref = _DTYPE_PREFERENCE.index(r["dtype"]) if r["dtype"] in _DTYPE_PREFERENCE else len(_DTYPE_PREFERENCE)
        val = r[metric_key] if r[metric_key] is not None else float("inf")
        return (val, pref)

    best = sorted(candidates, key=sort_key)[0]
    base = next((r for r in cell_rows if r["dtype"] == baseline), None)

    reasoning = (
        f"At context {ctx}"
        + ("" if exact else f" (nearest tested to requested {target_context})")
        + f", {best['dtype'].upper()} has the lowest {metric} "
        f"({best[metric_key]:.3f})"
        + (f" and meets the quality threshold ({best['quality']:.3f} >= {quality_threshold})"
           if quality_threshold is not None else "")
        + (f" and perplexity ratio {round(best['perplexity']/base_ppl, 3)} <= {max_perplexity_ratio}"
           if max_perplexity_ratio is not None and best.get("perplexity") and base_ppl else "")
        + "."
    )
    if base and base["fitted"] and best["dtype"] != baseline and base.get(metric_key):
        delta = base[metric_key] - best[metric_key]
        if metric == "vram":
            reasoning += f" Saves {delta:.2f} GB vs BF16 ({100*delta/base[metric_key]:.0f}%)."
    elif base and not base["fitted"]:
        reasoning += " BF16 does not fit at this context."

    result["recommended_dtype"] = best["dtype"]
    result["recommended_row"] = {k: best.get(k) for k in
                                  ("dtype", "fitted", "peak_vram_gb", "latency_s",
                                   "decode_tok_per_s", "quality", "perplexity")}
    result["reasoning"] = reasoning
    return result


# ─────────────────────────────────────────────────────────────────────────
# Report assembly + CLI
# ─────────────────────────────────────────────────────────────────────────

def recommend_serving(candidates, users_needed, min_score=None, max_score_drop=0.02, base=None):
    """Pick the cache to serve `users_needed` users at the lowest energy per correct answer (E5).

    candidates: dicts with name, users (its limit), score, J_per_correct (at its limit) and, for the
    E1 check, J_per_request_equal (at the 16-bit cache's user count). `base` names the 16-bit cache;
    min_score defaults to the base score minus max_score_drop.

    E1 (break-even rule): energy per request barely moves with the number of users, so a cache's
    J_per_correct at its limit also holds at fewer users, and when the 16-bit cache fits, a cache
    that is not cheaper per request at equal users cannot pay: it is skipped before comparing.
    """
    by = {c["name"]: c for c in candidates}
    b = by.get(base) if base else None
    if min_score is None:
        min_score = (b["score"] - max_score_drop) if b else 0.0
    out = {"users_needed": users_needed, "min_score": round(min_score, 3), "considered": []}
    base_fits = bool(b and b["users"] >= users_needed)
    pool = []
    for c in candidates:
        row = {"name": c["name"], "users": c["users"], "score": c["score"], "J_per_correct": c["J_per_correct"]}
        if c["users"] < users_needed:
            row["skipped"] = f"fits {c['users']} users, {users_needed} needed"
        elif c["score"] < min_score:
            row["skipped"] = f"score {c['score']} below {round(min_score, 3)}"
        elif base_fits and c is not b and c.get("J_per_request_equal") is not None \
                and c["J_per_request_equal"] >= b["J_per_request_equal"]:
            row["skipped"] = (f"cannot pay (E1): {c['J_per_request_equal']} J/request at {b['users']} users "
                              f"vs {b['J_per_request_equal']} for {base}")
        else:
            pool.append(c)
        out["considered"].append(row)
    if not pool:
        out["recommended"] = None
        out["reasoning"] = "No cache serves this many users at the quality bar."
        return out
    best = min(pool, key=lambda c: c["J_per_correct"])
    out["recommended"] = best["name"]
    ref = f"; {100 * (best['J_per_correct'] / b['J_per_correct'] - 1):+.0f}% vs {base}" if b and best is not b else ""
    out["reasoning"] = (f"{best['name']}: lowest energy per correct answer ({best['J_per_correct']} J{ref}) "
                        f"among caches that fit {users_needed} users with score >= {round(min_score, 3)}.")
    return out


def serving_candidates(res_dir):
    """Candidate groups from the novelty run folders (serve_eval.py and kivi_official.py output).
    Official KIVI: quality from the 1-user run (no padding), energy from the batched run minus the
    padding share recorded in NOVELTY_RESULTS_SCORED.md (about 2%)."""
    res = Path(res_dir)
    load = lambda rel: json.loads((res / rel).read_text())["by_cache"] if (res / rel).exists() else {}
    groups = {}
    for name, rel, eq in (("Mistral-7B 4K, harness caches", "e2_mistral_4k/serve_summary.json", "_u7"),
                          ("Qwen2.5-3B 8K, harness caches", "e2_qwen_8k/serve_summary.json", "_eq")):
        d = load(rel)
        if not d:
            continue
        base_users = d.get("bf16", {}).get("users")
        groups[name] = [{"name": k, "users": v["users"], "score": v["score"], "J_per_correct": v["J_per_correct"],
                         "J_per_request_equal": (v if k == "bf16" else d.get(k + eq, {})).get("J_per_request")}
                        for k, v in d.items() if not k.endswith(eq) and v.get("J_per_correct")]
        if base_users is None:
            groups.pop(name)
    batched, single = load("kivi_official_mistral/serve/serve_summary.json"), load("kivi_official_mistral_b1/serve/serve_summary.json")
    if batched and single:
        pad = 0.98
        fp, k4, k7 = batched.get("fp16_u4"), batched.get("kivi2_u4"), batched.get("kivi2_u7")
        if fp and k4 and k7:
            groups["Mistral-7B 4K, official KIVI code"] = [
                {"name": "fp16", "users": fp["users"], "score": single["fp16_u1"]["score"],
                 "J_per_correct": round(pad * fp["J_per_request"] / single["fp16_u1"]["score"], 1),
                 "J_per_request_equal": round(pad * fp["J_per_request"], 1)},
                {"name": "kivi2", "users": k7["users"], "score": single["kivi2_u1"]["score"],
                 "J_per_correct": round(pad * k7["J_per_request"] / single["kivi2_u1"]["score"], 1),
                 "J_per_request_equal": round(pad * k4["J_per_request"], 1)}]
    return groups


def save_feasibility_report(rows, gpu_name, model_id, out_dir,
                             default_context=None, default_quality_threshold=0.8,
                             batch=1, baseline="bf16"):
    """Write feasibility_summary.txt (human-readable) and .json (structured)
    into out_dir, covering crossovers, the full table, and one example
    recommendation. Returns the structured dict that was saved."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table = build_summary_table(rows, baseline=baseline, batch=batch)
    mem_cross = memory_crossover(rows, baseline=baseline, batch=batch)
    lat_cross = latency_crossover(rows, baseline=baseline, batch=batch)
    narrative = narrative_summary(rows, gpu_name, model_id, baseline=baseline, batch=batch)

    if default_context is None:
        contexts = sorted({r["context"] for r in rows if r["batch"] == batch})
        default_context = contexts[-1] if contexts else None

    example_reco = None
    if default_context is not None:
        example_reco = recommend_dtype(
            rows, target_context=default_context,
            quality_threshold=default_quality_threshold,
            batch=batch, baseline=baseline,
        )

    text = (
        narrative + "\n\n"
        + "Summary table:\n" + format_summary_table(table) + "\n\n"
        + "Memory crossovers (first context where BF16 OOMs but dtype fits):\n"
        + "\n".join(f"  {dt}: {info}" for dt, info in mem_cross.items()) + "\n\n"
        + "Latency crossovers (first context where dtype is faster than BF16):\n"
        + "\n".join(f"  {dt}: {info}" for dt, info in lat_cross.items())
    )
    if example_reco is not None:
        text += (
            f"\n\nExample recommendation (context={default_context}, "
            f"quality>={default_quality_threshold}):\n  {example_reco['reasoning']}"
        )

    (out_dir / "feasibility_summary.txt").write_text(text)

    payload = {
        "gpu": gpu_name,
        "model": model_id,
        "table": table,
        "memory_crossover": mem_cross,
        "latency_crossover": lat_cross,
        "example_recommendation": example_reco,
    }
    (out_dir / "feasibility_summary.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_dir / 'feasibility_summary.txt'}")
    print(f"Saved {out_dir / 'feasibility_summary.json'}")
    return payload


def _cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--systems", required=True, help="path to systems.csv")
    p.add_argument("--quality", help="path to quality.csv (optional)")
    p.add_argument("--gpu", default="gpu", help="GPU name for the report header")
    p.add_argument("--model", default="model", help="model id for the report header")
    p.add_argument("--out", default=".", help="output directory for the report files")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--baseline", default="bf16")
    p.add_argument("--context", type=int, help="target context for a one-off recommendation")
    p.add_argument("--quality-threshold", type=float, default=0.8)
    args = p.parse_args()

    sys_rows = load_systems_csv(args.systems)
    qual_rows = load_quality_csv(args.quality) if args.quality else None
    rows = merge_results(sys_rows, qual_rows)

    save_feasibility_report(
        rows, args.gpu, args.model, args.out,
        default_context=args.context, default_quality_threshold=args.quality_threshold,
        batch=args.batch, baseline=args.baseline,
    )

    if args.context:
        reco = recommend_dtype(rows, args.context, args.quality_threshold,
                                batch=args.batch, baseline=args.baseline)
        print("\nRecommendation:")
        print(" ", reco["reasoning"])


if __name__ == "__main__":
    _cli()
