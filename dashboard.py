"""Generate a self-contained HTML dashboard from stress-harness results.

Usage:
    python dashboard.py
    python dashboard.py --results-dir results --out results/dashboard.html

Opens in any browser. Uses Chart.js from CDN for interactive charts.
"""

import argparse
import html as html_lib
import json
import sys
from pathlib import Path
import pandas as pd

from claim_compare import compare_conditions, is_dry_run


def load_results(results_dir: Path):
    data = {}
    for csv_path in results_dir.glob("*_favorable.csv"):
        name = csv_path.stem.replace("_favorable", "")
        stressed = results_dir / f"{name}_stressed.csv"
        summary = results_dir / f"{name}_summary.json"
        data[name] = {
            "favorable": pd.read_csv(csv_path) if csv_path.exists() else None,
            "stressed": pd.read_csv(stressed) if stressed.exists() else None,
            "summary": json.loads(summary.read_text()) if summary.exists() else {},
        }
    # also pick up pure JSON summaries (e.g. paging)
    for js in results_dir.glob("*_summary.json"):
        name = js.stem.replace("_summary", "")
        if name not in data:
            data[name] = {"summary": json.loads(js.read_text()), "favorable": None, "stressed": None}
    return data


def df_to_chart_data(df, x_col="context", y_col="peak_vram_gb", group_col="dtype"):
    if df is None or df.empty:
        return {"labels": [], "datasets": []}
    labels = sorted(df[x_col].unique())
    datasets = []
    colors = {"bf16": "#2c5282", "int8": "#38a169", "int4": "#dd6b20"}
    for g in df[group_col].unique():
        sub = df[df[group_col] == g]
        values = [float(sub[sub[x_col] == lab][y_col].mean()) if not sub[sub[x_col] == lab].empty else None
                  for lab in labels]
        datasets.append({
            "label": str(g),
            "data": values,
            "borderColor": colors.get(str(g), "#718096"),
            "backgroundColor": colors.get(str(g), "#718096") + "33",
            "tension": 0.2,
        })
    return {"labels": [str(l) for l in labels], "datasets": datasets}


def tradeoff_bars(fav_df, stress_df):
    """Bar data per quantized dtype: peak VRAM saved and latency added, both
    relative to BF16 at the same context and batch size, favorable vs stressed.

    Raw favorable-vs-stressed means are not used: the two conditions cover
    different context lengths, so their difference mostly shows that longer
    contexts cost more.
    """
    if fav_df is None or stress_df is None:
        return None
    cmp = compare_conditions(fav_df, stress_df)
    if cmp.empty:
        return None

    def series(metric, cond):
        if (metric, cond) not in cmp.columns:
            return [None] * len(cmp)
        return [None if pd.isna(v) else round(float(v), 2) for v in cmp[(metric, cond)]]

    return {
        "labels": [str(d) for d in cmp.index],
        "vram": {"fav": series("vram_saving_pct", "favorable"),
                 "stress": series("vram_saving_pct", "stressed")},
        "lat": {"fav": series("latency_overhead_pct", "favorable"),
                "stress": series("latency_overhead_pct", "stressed")},
    }


def prompt_section(results_dir: Path) -> str:
    """Table of per-prompt results written by prompt_eval.py, if present."""
    path = results_dir / "prompt_results.csv"
    if not path.exists():
        return ""
    df = pd.read_csv(path)
    dtypes = list(dict.fromkeys(df["dtype"]))

    summary = []
    for dt in dtypes:
        grp = df[df["dtype"] == dt]
        scored = grp[grp["correct"].notna()]
        acc = f"{int(scored['correct'].astype(bool).sum())}/{len(scored)}" if len(scored) else "-"
        same = "-"
        if dt != "bf16" and grp["matches_bf16"].notna().any():
            m = grp["matches_bf16"].dropna().astype(bool)
            same = f"{int(m.sum())}/{len(m)}"
        summary.append(f"<tr><td>{dt}</td><td>{acc}</td><td>{same}</td></tr>")

    rows = []
    for pid, grp in df.groupby("prompt_id", sort=False):
        first = grp.iloc[0]
        cells = []
        for dt in dtypes:
            r = grp[grp["dtype"] == dt]
            if r.empty:
                cells.append("<td>-</td>")
                continue
            r = r.iloc[0]
            mark = "?" if pd.isna(r["correct"]) else ("✓" if bool(r["correct"]) else "✗")
            css = "" if pd.isna(r["correct"]) else (" class='ok'" if bool(r["correct"]) else " class='bad'")
            out = html_lib.escape(str(r["output"])[:80])
            cells.append(f"<td{css}>{mark} <small>{out}</small></td>")
        expected = "" if pd.isna(first["expected"]) else html_lib.escape(str(first["expected"]))
        rows.append(f"<tr><td>{html_lib.escape(str(pid))}</td><td>{html_lib.escape(str(first['category']))}</td>"
                    f"<td>{int(first['n_prompt_tokens'])}</td><td>{expected}</td>{''.join(cells)}</tr>")

    head = "".join(f"<th>{dt}</th>" for dt in dtypes)
    return f"""
    <section class="card">
      <h2>Prompt results</h2>
      <p class="claim">Each prompt run once per KV-cache dtype. ✓ / ✗ = expected answer found in the output.</p>
      <table><tr><th>dtype</th><th>correct</th><th>same output as bf16</th></tr>{''.join(summary)}</table>
      <table><tr><th>prompt</th><th>category</th><th>tokens</th><th>expected</th>{head}</tr>{''.join(rows)}</table>
    </section>
    """


def build_html(data: dict, title: str = "KV-Cache Stress Harness Dashboard", extra_html: str = "") -> str:
    sections = []
    for name, payload in data.items():
        claim = payload.get("summary", {}).get("claim", name)
        fav = payload.get("favorable")
        stress = payload.get("stressed")
        sys_fav = payload.get("summary", {}).get("favorable_system", {})
        sys_stress = payload.get("summary", {}).get("stressed_system", {})

        def sys_html(label, s):
            if not s or s.get("samples", 0) == 0:
                return f"<p><b>{label} system:</b> no samples</p>"
            return (f"<p><b>{label} system</b> ({s.get('source','?')}): "
                    f"GPU {s.get('gpu_util_mean','-')}% · "
                    f"Power {s.get('power_w_mean','-')} W · "
                    f"Temp {s.get('temp_c_mean','-')} °C · "
                    f"SM {s.get('sm_clock_mean','-')} MHz</p>")

        bars = tradeoff_bars(fav, stress)
        dry_banner = ('<p class="dry">SYNTHETIC DRY-RUN DATA. These are placeholder numbers, not measurements.</p>'
                      if is_dry_run(fav) or is_dry_run(stress) else "")
        chart_vram_fav = df_to_chart_data(fav, y_col="peak_vram_gb") if fav is not None else None
        chart_vram_stress = df_to_chart_data(stress, y_col="peak_vram_gb") if stress is not None else None
        chart_lat_fav = df_to_chart_data(fav, y_col="latency_s") if fav is not None else None

        bar_section = ""
        if bars:
            bar_section = f"""
            <div class="charts">
              <div><canvas id="{name}_bar_vram"></canvas><p>Peak VRAM saved vs BF16 (%), same context — Favorable vs Stressed</p></div>
              <div><canvas id="{name}_bar_lat"></canvas><p>Latency added vs BF16 (%), same context — Favorable vs Stressed</p></div>
            </div>
            <script>
              new Chart(document.getElementById('{name}_bar_vram'), {{
                type: 'bar',
                data: {{
                  labels: {json.dumps(bars["labels"])},
                  datasets: [
                    {{label: 'Favorable', data: {json.dumps(bars["vram"]["fav"])}, backgroundColor: '#2c5282'}},
                    {{label: 'Stressed', data: {json.dumps(bars["vram"]["stress"])}, backgroundColor: '#dd6b20'}}
                  ]
                }},
                options: {{responsive: true, plugins: {{legend: {{position: 'bottom'}}}}}}
              }});
              new Chart(document.getElementById('{name}_bar_lat'), {{
                type: 'bar',
                data: {{
                  labels: {json.dumps(bars["labels"])},
                  datasets: [
                    {{label: 'Favorable', data: {json.dumps(bars["lat"]["fav"])}, backgroundColor: '#2c5282'}},
                    {{label: 'Stressed', data: {json.dumps(bars["lat"]["stress"])}, backgroundColor: '#dd6b20'}}
                  ]
                }},
                options: {{responsive: true, plugins: {{legend: {{position: 'bottom'}}}}}}
              }});
            </script>
            """

        section = f"""
        <section class="card">
          <h2>{name.replace('_', ' ').title()}</h2>
          <p class="claim">{claim}</p>
          {dry_banner}
          {sys_html("Favorable", sys_fav)}
          {sys_html("Stressed", sys_stress)}
          {bar_section}
          <div class="charts">
            <div><canvas id="{name}_vram_fav"></canvas><p>Favorable — Peak VRAM (GB)</p></div>
            <div><canvas id="{name}_vram_stress"></canvas><p>Stressed — Peak VRAM (GB)</p></div>
            <div><canvas id="{name}_lat_fav"></canvas><p>Favorable — Latency (s)</p></div>
          </div>
        </section>
        <script>
          new Chart(document.getElementById('{name}_vram_fav'), {{
            type: 'line',
            data: {json.dumps(chart_vram_fav or {"labels":[],"datasets":[]})},
            options: {{responsive: true, plugins: {{legend: {{position: 'bottom'}}}}}}
          }});
          new Chart(document.getElementById('{name}_vram_stress'), {{
            type: 'line',
            data: {json.dumps(chart_vram_stress or {"labels":[],"datasets":[]})},
            options: {{responsive: true, plugins: {{legend: {{position: 'bottom'}}}}}}
          }});
          new Chart(document.getElementById('{name}_lat_fav'), {{
            type: 'line',
            data: {json.dumps(chart_lat_fav or {"labels":[],"datasets":[]})},
            options: {{responsive: true, plugins: {{legend: {{position: 'bottom'}}}}}}
          }});
        </script>
        """
        sections.append(section)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{title}</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #f7fafc; color: #1a202c; }}
    h1 {{ color: #2c5282; }}
    .card {{ background: white; border-radius: 8px; padding: 1.5rem; margin-bottom: 2rem; box-shadow: 0 1px 3px rgba(0,0,0,.1); }}
    .claim {{ font-style: italic; color: #4a5568; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1.5rem; }}
    canvas {{ max-height: 280px; }}
    .dry {{ background: #fed7d7; color: #9b2c2c; font-weight: 600; padding: .5rem .75rem; border-radius: 6px; }}
    table {{ border-collapse: collapse; margin: .75rem 0; font-size: .9rem; }}
    th, td {{ border: 1px solid #e2e8f0; padding: .3rem .6rem; text-align: left; vertical-align: top; }}
    td.ok {{ background: #f0fff4; }} td.bad {{ background: #fff5f5; }}
    small {{ color: #718096; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p>Favorable (paper-like) vs Stressed (realistic) conditions. Generated from the stress harness results.</p>
  {''.join(sections)}
  {extra_html}
</body>
</html>"""
    return html


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default="results/dashboard.html")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"No results directory: {results_dir}")
        sys.exit(1)

    data = load_results(results_dir)
    extra = prompt_section(results_dir)
    if not data and not extra:
        print("No result files found.")
        return

    html = build_html(data, extra_html=extra)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    print(f"Dashboard written to {out_path}")
    print("Open it in a browser to view the charts.")


if __name__ == "__main__":
    main()
