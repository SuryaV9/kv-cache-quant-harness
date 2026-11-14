"""Generate a self-contained HTML dashboard from stress-harness results.

Usage:
    python dashboard.py
    python dashboard.py --results-dir results --out results/dashboard.html

Opens in any browser. Uses Chart.js from CDN for interactive charts.
"""

import argparse
import json
import sys
from pathlib import Path
import pandas as pd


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
    """Simple bar data: mean peak VRAM and latency per dtype, fav vs stress."""
    if fav_df is None or stress_df is None:
        return None
    labels = []
    vram_fav, vram_stress, lat_fav, lat_stress = [], [], [], []
    for dt in sorted(set(fav_df["dtype"]).union(stress_df["dtype"])):
        labels.append(dt)
        vram_fav.append(float(fav_df[fav_df["dtype"]==dt]["peak_vram_gb"].mean() or 0))
        vram_stress.append(float(stress_df[stress_df["dtype"]==dt]["peak_vram_gb"].mean() or 0))
        lat_fav.append(float(fav_df[fav_df["dtype"]==dt]["latency_s"].mean() or 0))
        lat_stress.append(float(stress_df[stress_df["dtype"]==dt]["latency_s"].mean() or 0))
    return {
        "labels": labels,
        "vram": {"fav": vram_fav, "stress": vram_stress},
        "lat": {"fav": lat_fav, "stress": lat_stress},
    }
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


def build_html(data: dict, title: str = "KV-Cache Stress Harness Dashboard") -> str:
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
        chart_vram_fav = df_to_chart_data(fav, y_col="peak_vram_gb") if fav is not None else None
        chart_vram_stress = df_to_chart_data(stress, y_col="peak_vram_gb") if stress is not None else None
        chart_lat_fav = df_to_chart_data(fav, y_col="latency_s") if fav is not None else None

        bar_section = ""
        if bars:
            bar_section = f"""
            <div class="charts">
              <div><canvas id="{name}_bar_vram"></canvas><p>Mean Peak VRAM — Favorable vs Stressed</p></div>
              <div><canvas id="{name}_bar_lat"></canvas><p>Mean Latency — Favorable vs Stressed</p></div>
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
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p>Favorable (paper-like) vs Stressed (realistic) conditions. Generated from the stress harness results.</p>
  {''.join(sections)}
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
    if not data:
        print("No result files found.")
        return

    html = build_html(data)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    print(f"Dashboard written to {out_path}")
    print("Open it in a browser to view the charts.")


if __name__ == "__main__":
    main()
