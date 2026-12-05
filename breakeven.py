"""E1: does a compressed KV cache lower the energy per request once its extra users are used?

Reads the capacity CSVs (ours and official KIVI) and, for every model / prompt length / cache,
compares two runs of the same cache: at the BF16 user count (B0) and at the cache's own limit (B1).

The rule being tested: on a GPU running at its power cap with long prompts, run time grows in
proportion to the number of users, so the energy per request does not depend on how many users
are packed in. It is fixed by the cache's speed at equal users:

    E_req(cache, B1)  ~  E_run(cache, B0) / B0                (prediction, from the B0 run alone)
    compression pays  <=>  E_run(cache, B0) < E_run(BF16, B0)  (time ratio k < 1)

    python breakeven.py results_eval3 --out results_eval3/breakeven
"""
import argparse
import csv
import json
from pathlib import Path

SOURCES = {
    "Qwen2.5-3B": "f1_l4_qwen3b_capacity/capacity.csv",
    "Phi-3-mini-128k": "f2_l4_phi3_capacity/capacity.csv",
    "Mistral-7B (ours)": "kivi_ours_mistral_capacity/capacity.csv",
    "Mistral-7B (official KIVI)": "kivi_official_mistral/kivi_capacity.csv",
}
BASE = {"bf16", "fp16"}


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        if not r.get("energy_j") or str(r.get("fitted")).lower() == "false":
            continue
        rows.append({"dtype": r.get("dtype") or r.get("mode"), "ctx": int(r["context"]), "b": int(r["batch"]),
                     "e": float(r["energy_j"]), "t": float(r["latency_s"])})
    return rows


def analyse(res_dir):
    out = []
    for model, rel in SOURCES.items():
        path = Path(res_dir) / rel
        if not path.exists():
            continue
        rows = load(path)
        for ctx in sorted({r["ctx"] for r in rows}):
            at = {(r["dtype"], r["b"]): r for r in rows if r["ctx"] == ctx}
            base = [r for r in rows if r["ctx"] == ctx and r["dtype"] in BASE]
            if not base:
                continue
            b0 = max(r["b"] for r in base)
            ref = at[(base[0]["dtype"], b0)]
            ref_req = ref["e"] / b0
            for dtype in sorted({r["dtype"] for r in rows if r["ctx"] == ctx} - BASE):
                same = at.get((dtype, b0))
                b1 = max(r["b"] for r in rows if r["ctx"] == ctx and r["dtype"] == dtype)
                lim = at.get((dtype, b1))
                if not same or not lim or b1 == b0:
                    continue
                pred_req = same["e"] / b0
                meas_req = lim["e"] / b1
                k = same["t"] / ref["t"]
                out.append({
                    "model": model, "context": ctx, "cache": dtype,
                    "base_users": b0, "cache_users": b1,
                    "base_J_per_request": round(ref_req, 1),
                    "time_ratio_k_at_equal_users": round(k, 2),
                    "predicted_J_per_request_at_limit": round(pred_req, 1),
                    "measured_J_per_request_at_limit": round(meas_req, 1),
                    "prediction_error_pct": round(100 * (pred_req - meas_req) / meas_req, 1),
                    "packing_gain_pct": round(100 * (meas_req - pred_req) / pred_req, 1),
                    "predicted_pays": k < 1,
                    "actually_pays": meas_req < ref_req,
                    "vs_base_pct": round(100 * (meas_req - ref_req) / ref_req, 1),
                })
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="results_eval3 folder")
    p.add_argument("--out", default=None, help="folder for breakeven.csv and breakeven.json")
    a = p.parse_args()
    rows = analyse(a.results)
    if not rows:
        raise SystemExit("no paired runs found")
    hits = sum(r["predicted_pays"] == r["actually_pays"] for r in rows)
    errs = [abs(r["prediction_error_pct"]) for r in rows]
    summary = {"cases": len(rows), "pays_called_right": hits,
               "mean_abs_error_pct": round(sum(errs) / len(errs), 1), "max_abs_error_pct": max(errs)}
    print(f"{'model':<27}{'ctx':>6} {'cache':<6}{'users':>8}{'k':>6}{'pred J/req':>11}{'meas J/req':>11}"
          f"{'err':>7}{'vs BF16':>9}  pays(pred/actual)")
    for r in rows:
        print(f"{r['model']:<27}{r['context']:>6} {r['cache']:<6}{r['base_users']:>3}->{r['cache_users']:<3}"
              f"{r['time_ratio_k_at_equal_users']:>6}{r['predicted_J_per_request_at_limit']:>11}"
              f"{r['measured_J_per_request_at_limit']:>11}{r['prediction_error_pct']:>6}%{r['vs_base_pct']:>8}%  "
              f"{r['predicted_pays']}/{r['actually_pays']}")
    print(json.dumps(summary))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "breakeven.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / "breakeven.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
        print(f"Saved {out / 'breakeven.csv'}")


if __name__ == "__main__":
    main()
