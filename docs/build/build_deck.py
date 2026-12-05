"""Evaluation 2 presentation. Numbers come from data.load(); charts from charts.py.

    python charts.py && python build_deck.py      (see README.md in this folder)
"""
import os
import html
from pathlib import Path

import data

D = data.load()
Q = D["quality"]
CH = str(data.BUILD / "charts")
OUT_HTML = data.BUILD / "deck.html"
OUT_PDF = str(data.ROOT / "docs" / "KV-Cache_Stress_Harness_Evaluation_2.pdf")
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")

AUTHORS = [("Piyush Kumar Agarwal", "2025201082"), ("V Surya Savarni Kumar", "2026901004"), ("Y Poorna Sahiti", "2026901012")]

CSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Inter', sans-serif; color: #1f2937; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.slide { width: 1280px; height: 720px; padding: 54px 80px 54px; position: relative; overflow: hidden;
         background: #fbfbf7; page-break-after: always; break-after: page; }
.slide { display: flex; flex-direction: column; }
.body { flex: 1; min-height: 0; display: flex; flex-direction: column; justify-content: center; padding-top: 18px; padding-bottom: 20px; }
.body > .cols { margin-top: 0; }
.slide.dark { background: linear-gradient(128deg, #0e1833 0%, #111d3d 58%, #174643 100%); color: #e8ecf3; }
.eyebrow { font-size: 13.5px; font-weight: 600; letter-spacing: .19em; text-transform: uppercase; color: #1f8a7d; margin-bottom: 14px; }
.dark .eyebrow { color: #7fd0c4; }
h1 { font-family: 'Lora', serif; font-weight: 500; font-size: 41px; line-height: 1.18; color: #14203c; letter-spacing: -.005em; max-width: 1060px; }
.dark h1 { color: #ffffff; }
.lead { font-size: 20px; line-height: 1.5; color: #4a5568; margin-top: 14px; max-width: 980px; }
.key { font-size: 20px; font-weight: 600; color: #1f8a7d; line-height: 1.45; }
.foot { position: absolute; left: 80px; right: 80px; bottom: 22px; display: flex; justify-content: space-between;
        font-size: 11px; color: #9aa1ad; letter-spacing: .02em; }
.dark .foot { color: #7f8aa3; }
.cols { display: flex; gap: 44px; margin-top: 30px; align-items: flex-start; }
.col { flex: 1; min-width: 0; }
.card { background: #ffffff; border: 1px solid #e5e5db; border-radius: 12px; padding: 22px 24px; }
.card h3 { font-size: 19px; font-weight: 650; color: #14203c; margin-bottom: 8px; }
.card p, .card li { font-size: 16.5px; line-height: 1.5; color: #4a5568; }
.card .tag { font-size: 12px; font-weight: 600; letter-spacing: .16em; text-transform: uppercase; color: #8a93a3; margin-bottom: 8px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
.grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
ul.plain { list-style: none; }
ul.plain li { padding-left: 20px; position: relative; margin-bottom: 10px; }
ul.plain li::before { content: ''; position: absolute; left: 0; top: .62em; width: 7px; height: 7px; border-radius: 50%; background: #1f8a7d; }
ul.facts { list-style: none; }
ul.facts li { font-size: 18px; line-height: 1.48; color: #374151; padding-left: 20px; position: relative; margin-bottom: 16px; }
ul.facts li::before { content: ''; position: absolute; left: 0; top: .6em; width: 7px; height: 7px; border-radius: 50%; background: #1f8a7d; }
ul.facts b { color: #14203c; }
table { border-collapse: collapse; width: 100%; font-size: 16.5px; }
th { background: #14203c; color: #fff; font-weight: 600; text-align: left; padding: 11px 14px; font-size: 14.5px; }
td { padding: 12px 14px; border-bottom: 1px solid #e5e5db; color: #374151; vertical-align: top; line-height: 1.4; }
tr:nth-child(even) td { background: #f3f5f1; }
table.tight td { padding: 8px 14px; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
td.c, th.c { text-align: center; }
.mono { font-family: 'DejaVu Sans Mono', monospace; font-size: 14.5px; }
.pill { display: inline-block; padding: 5px 13px; border-radius: 999px; font-size: 13.5px; font-weight: 650; letter-spacing: .02em; white-space: nowrap; }
.pill.ok { background: #d9f0ec; color: #0f6b60; }
.pill.bad { background: #fbe3d6; color: #9a3c12; }
.pill.mid { background: #dde7f6; color: #234a85; }
.pill.na { background: #ececE6; color: #7b8290; }
.note { font-size: 14px; color: #7b8290; line-height: 1.45; }
.chart { width: 100%; display: block; }
.formula { background: #14203c; color: #fff; border-radius: 12px; padding: 18px 24px; font-family: 'DejaVu Sans Mono', monospace; font-size: 20px; }
.formula small { display: block; color: #9fb0cc; font-size: 13px; margin-top: 8px; font-family: 'Inter', sans-serif; }
.verdict { background: #14203c; color: #fff; border-radius: 12px; padding: 18px 24px; font-size: 19.5px; line-height: 1.45; }
.verdict b { color: #7fd0c4; }
.flow { display: flex; align-items: stretch; gap: 0; margin-top: 26px; }
.flow .step { flex: 1; background: #fff; border: 1px solid #e5e5db; border-radius: 12px; padding: 20px 20px; }
.flow .arrow { width: 34px; display: flex; align-items: center; justify-content: center; color: #9aa1ad; font-size: 22px; }
.step .n { font-size: 12px; font-weight: 700; letter-spacing: .16em; color: #1f8a7d; margin-bottom: 6px; }
.step h3 { font-size: 19px; color: #14203c; margin-bottom: 8px; }
.step p { font-size: 16px; line-height: 1.45; color: #4a5568; }
.dark .dcard { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); border-radius: 10px; padding: 18px 20px; }
.out { font-family: 'DejaVu Sans Mono', monospace; font-size: 13.5px; line-height: 1.4; word-break: break-word; }
.out.bad { color: #9a3c12; }
"""

slides = []


def esc(s):
    return html.escape(str(s))


def slide(body, dark=False):
    if "<!--BODY-->" in body:
        hd, rest = body.split("<!--BODY-->", 1)
        body = f'{hd}<div class="body">{rest}</div>'
    slides.append((body, dark))


def head(eyebrow, title, lead=None):
    h = f'<div class="eyebrow">{eyebrow}</div><h1>{title}</h1>'
    if lead:
        h += f'<p class="lead">{lead}</p>'
    return h + "<!--BODY-->"


def chart(name, width=None):
    w = f' style="width:{width}px"' if width else ""
    return f'<img class="chart" src="{CH}/{name}.svg"{w}>'


# ── 1. Title ─────────────────────────────────────────────────────────────
names = "".join(f'<div style="margin-right:44px"><div style="font-size:16px;font-weight:650;color:#fff">{n}</div>'
                f'<div style="font-size:12.5px;color:#9fb0cc;margin-top:4px">{r}</div></div>' for n, r in AUTHORS)
slide(f"""
<div style="padding-top:38px">
  <div class="eyebrow">KV-Cache Optimization Claims</div>
  <div style="font-family:'Lora',serif;font-size:68px;font-weight:500;color:#fff;line-height:1.08;letter-spacing:-.01em">A Stress Harness</div>
  <p style="font-size:21px;line-height:1.45;color:#c6cfdf;margin-top:20px;max-width:820px">Re-testing published KV-cache claims under the conditions
  real serving meets, and measuring where each one holds and where it breaks.</p>
</div>
<div style="position:absolute;left:88px;right:88px;bottom:70px;display:flex;justify-content:space-between;align-items:flex-end">
  <div style="display:flex">{names}</div>
  <div style="text-align:right">
    <span style="display:inline-block;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.08);border-radius:999px;padding:9px 18px;font-size:14.5px;color:#e8ecf3">favorable → stressed</span>
    <div style="font-size:12.5px;color:#9fb0cc;margin-top:12px">Evaluation 2 · November 2026</div>
  </div>
</div>""", dark=True)

# ── 2. Recap ─────────────────────────────────────────────────────────────
slide(head("Recap", "Where Evaluation 1 left us") + """
<div class="cols">
  <div class="col" style="flex:1.9">
    <table>
      <tr><th>Model / GPU</th><th>Crossover found at</th><th>Fits</th><th class="num">Quality</th><th>Verdict</th></tr>
      <tr><td>Mistral-7B · L4 22 GB</td><td>8,192 tokens, batch 4</td><td>INT8 / INT4</td><td class="num">0.889</td><td><span class="pill ok">PASS</span></td></tr>
      <tr><td>Phi-3-mini · T4 16 GB</td><td>3,072 tokens, batch 2</td><td>INT8 / INT4</td><td class="num">1.000</td><td><span class="pill ok">PASS</span></td></tr>
      <tr><td>Qwen2.5-0.5B · RTX 3050 4 GB</td><td>5,120 tokens, batch 2</td><td>INT4 only</td><td class="num">0.629</td><td><span class="pill bad">FAIL</span></td></tr>
    </table>
    <p class="note" style="margin-top:14px">Evaluation 1: the feasibility harness found the point where BF16 runs out of memory and a quantized cache still fits.</p>
  </div>
  <div class="col">
    <div class="card">
      <div class="tag">The roadmap we set then</div>
      <ul class="plain">
        <li>Split latency into prefill and decode</li>
        <li>Test another architecture, such as Qwen2.5-3B, to see whether the crossover moves</li>
        <li>Measure energy</li>
      </ul>
    </div>
  </div>
</div>
<p class="key" style="margin-top:30px">Evaluation 2 delivers all three, and asks a harder question: do the published claims survive realistic conditions?</p>
""")

# ── 3. The question ──────────────────────────────────────────────────────
slide(head("The question", "Published numbers come from favorable conditions",
           "Papers and blog posts report an optimization where it works best. Serving traffic rarely looks like that.") + """
<div class="grid2" style="margin-top:26px">
  <div class="card">
    <div class="tag">Favorable · how claims are measured</div>
    <ul class="plain">
      <li>Short contexts</li><li>Easy retrieval prompts</li><li>A long, stable shared prefix</li><li>Uniform sequence lengths</li><li>One request at a time</li>
    </ul>
  </div>
  <div class="card">
    <div class="tag">Stressed · what serving meets</div>
    <ul class="plain">
      <li>Long contexts</li><li>Exact, multi-step and format-sensitive prompts</li><li>A prefix that changes between turns</li><li>Irregular sequence lengths</li><li>Larger batches</li>
    </ul>
  </div>
</div>
<p class="key" style="margin-top:26px">A stress vector runs one claim under both sets of conditions and reports the difference.</p>
""")

# ── 4. Four claims ───────────────────────────────────────────────────────
slide(head("What we test", "Four claims, each tested both ways") + """
<table style="margin-top:26px">
  <tr><th style="width:31%">Claim</th><th style="width:33%">Favorable conditions</th><th>Stressed conditions</th></tr>
  <tr><td><b>Quality.</b> An INT8 or INT4 cache loses under 1–2% quality.</td><td>1,024 and 2,048 tokens, all needle questions</td><td>4,096 and 8,192 tokens, hard needles only; eight failure prompts</td></tr>
  <tr><td><b>Memory.</b> A quantized cache fits much longer contexts.</td><td>2,048 to 8,192 tokens, batch 1</td><td>Up to 30,720 tokens, batch 1 and 2</td></tr>
  <tr><td><b>Prefix caching.</b> Time to first token falls 3–10×.</td><td>1,536 of 2,048 tokens shared, stable across turns</td><td>The prefix changes at its start on every turn</td></tr>
  <tr><td><b>Paging.</b> Wasted memory falls from 60–80% to under 4%.</td><td>Regular sequence lengths, 16-token blocks</td><td>Irregular lengths, blocks up to 1,024 tokens</td></tr>
</table>
<p class="note" style="margin-top:16px">All four run from one harness on one GPU, so the results can be compared directly.</p>
""")

# ── 5. What we added ─────────────────────────────────────────────────────
adds = [("Stress vectors", "One definition per claim, with its favorable and stressed conditions."),
        ("Scored failure prompts", "Every prompt is run with BF16, INT8 and INT4 and checked against its expected answer."),
        ("Like-for-like comparison", "Each quantized cell is measured against BF16 at the same context and batch."),
        ("Prefix-cache probe", "Reuses the cached prefix up to the first token that differs."),
        ("Paging accounting", "Contiguous slots against fixed-size blocks, across block sizes."),
        ("System monitor", "Power, clock, temperature and throttling, tagged prefill, decode or idle."),
        ("Profiler timeline", "Prefill and decode ranges, kernel by kernel."),
        ("Kernel counters", "Nsight Compute on the matrix-multiply kernels.")]
slide(head("Evaluation 2", "What we added to the harness") + '<div class="grid4" style="margin-top:28px">'
      + "".join(f'<div class="card" style="padding:16px 16px"><h3>{t}</h3><p>{d}</p></div>' for t, d in adds) + "</div>"
      + '<p class="key" style="margin-top:26px">The Evaluation 1 sweep is still the core. Everything above sits on top of it.</p>')

# ── 6. How one cell is measured ──────────────────────────────────────────
steps = [("1", "Warmup", "One run that is not counted."),
         ("2", "Three trials", "A 1-token run gives prefill time. A full run gives peak memory, energy and total latency."),
         ("3", "Quality", "Needle questions with the needle early, in the middle and late."),
         ("4", "Save", "The row is written to the CSV before the next cell starts.")]
flow = ""
for i, (n, t, d) in enumerate(steps):
    flow += f'<div class="step"><div class="n">STEP {n}</div><h3>{t}</h3><p>{d}</p></div>'
    if i < len(steps) - 1:
        flow += '<div class="arrow">→</div>'
slide(head("Method", "How one cell is measured",
           "A cell is one cache type at one context length and batch size.") + f'<div class="flow">{flow}</div>' + """
<div class="grid2" style="margin-top:22px">
  <div class="card"><h3>Prefill and decode are separated</h3><p>Decode time is the full run minus the prefill run. Every run generates exactly the same number of tokens, so cache types are compared like for like.</p></div>
  <div class="card"><h3>The GPU is watched throughout</h3><p>A background monitor samples power, clock, temperature and throttling about three times a second and tags each sample with the current phase.</p></div>
</div>""")

# ── 7. Three runs ────────────────────────────────────────────────────────
slide(head("Workflow", "Three runs, three questions") + """
<div class="grid3" style="margin-top:28px">
  <div class="card"><div class="tag">Run 1 · Baseline</div><h3>What changed?</h3><p>Latency, memory, energy and quality, favorable against stressed.</p><p class="mono" style="margin-top:10px">stress_runner.py</p></div>
  <div class="card"><div class="tag">Run 2 · Timeline</div><h3>When, and in which kernels?</h3><p>A profiler trace with the prefill and decode ranges marked.</p><p class="mono" style="margin-top:10px">profiler_export.py</p></div>
  <div class="card"><div class="tag">Run 3 · Kernel counters</div><h3>Why?</h3><p>Occupancy, registers, cache hits and memory throughput from Nsight Compute.</p><p class="mono" style="margin-top:10px">ncu_profile.py</p></div>
</div>
<p class="note" style="margin-top:20px">Run 3 slows the kernels it profiles, so its timings are never compared with Run 1.</p>
<p class="key" style="margin-top:14px">All three ran on the same GPU and model. The next slides are their results.</p>
""")

# ── 8. Setup ─────────────────────────────────────────────────────────────
slide(head("Experiment design", "One GPU, one model chosen to stress the claims") + f"""
<div class="grid3" style="margin-top:24px">
  <div class="card"><div class="tag">GPU</div><h3>Tesla T4 · 16 GB</h3><p>Google Colab. {D['gpu_total_gib']:.2f} GiB usable.</p></div>
  <div class="card"><div class="tag">Model</div><h3>Qwen2.5-3B-Instruct</h3><p>36 layers. 16 attention heads share 2 key/value heads (grouped-query attention). BF16 weights: {D['weights_gib']:.2f} GiB.</p></div>
  <div class="card"><div class="tag">Cache</div><h3>BF16, INT8, INT4</h3><p>Hugging Face quantized cache, HQQ backend. The newest 128 tokens stay unquantized.</p></div>
</div>
<div class="formula" style="margin-top:20px">KV bytes = 2 × L × n_kv × d_h × S × B × b
  <small>L = layers · n_kv = key/value heads · d_h = head dimension · S = sequence length · B = batch · b = bytes per element</small></div>
<div class="grid2" style="margin-top:16px">
  <div class="card" style="padding:14px 18px"><h3>Qwen2.5-3B (this evaluation)</h3><p>2 × 36 × 2 × 128 × 2 bytes = <b>36,864 bytes per token</b></p></div>
  <div class="card" style="padding:14px 18px"><h3>Phi-3-mini (Evaluation 1)</h3><p>2 × 32 × 32 × 96 × 2 bytes = <b>393,216 bytes per token</b></p></div>
</div>
<p class="key" style="margin-top:16px">This model stores about a tenth of the cache per token. That is the stress on the memory claim.</p>
""")

# ── 9. Claim 1: quality ──────────────────────────────────────────────────
qrows = "".join(
    f"<tr><td>{c:,} tokens</td>" + "".join(f'<td class="num">{Q[c][dt]["q"]:.2f}</td>' for dt in ("bf16", "int8", "int4")) + "</tr>"
    for c in (1024, 2048, 4096))
slide(head("Claim 1 · Quality", "INT8 matches BF16 at every length. INT4 does not.") + f"""
<div class="cols">
  <div class="col" style="flex:1.3">{chart('quality')}</div>
  <div class="col">
    <table>
      <tr><th>Context</th><th class="num">BF16</th><th class="num">INT8</th><th class="num">INT4</th></tr>{qrows}
      <tr><td>8,192 tokens</td><td class="c" colspan="3">all three ran out of memory</td></tr>
    </table>
    <ul class="facts" style="margin-top:18px">
      <li>INT4 loses <b>{Q[2048]['int4']['q_drop']:.2f} to {Q[4096]['int4']['q_drop']:.2f} points</b>, and loses them with the needle early, in the middle and late.</li>
      <li>Perplexity at 1,024 tokens: BF16 {D['perplexity']['bf16']:.2f}, INT8 {D['perplexity']['int8']:.2f} (+0.2%).</li>
    </ul>
    <p class="note">Score: share of needle questions answered, averaged over three needle positions. 27 questions per cell at 1,024 and 2,048 tokens; 12 hard ones at 4,096.</p>
  </div>
</div>""")

# ── 10. Claim 1: failure prompts ─────────────────────────────────────────
P = D["prompts"]
show = [("needle_mid", "Code in the middle"), ("precision_code", "Exact config value"), ("format_json", "Strict JSON output"),
        ("needle_start", "Fact at the start"), ("needle_end", "Fact at the end"), ("instruction_distract", "Ignore a distractor")]


def clip(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


prow = ""
for pid, label in show:
    p = P[pid]
    ok4 = p["int4"]["correct"]
    prow += (f"<tr><td>{label}<div class='note'>{p['tokens']:,} tokens</div></td>"
             f"<td class='out'>{esc(p['expected'])}</td>"
             f"<td class='out'>{esc(clip(p['bf16']['output'], 62))}</td>"
             f"<td class='out{'' if ok4 else ' bad'}'>{esc(clip(p['int4']['output'], 62))}</td></tr>")
ps = D["prompt_score"]
slide(head("Claim 1 · Failure prompts", "On real prompts, INT4 does not degrade. It collapses.") + f"""
<table class="tight">
  <tr><th style="width:17%">Prompt</th><th style="width:19%">Expected</th><th style="width:32%">BF16 and INT8 (identical)</th><th>INT4</th></tr>{prow}
</table>
<div style="display:flex;gap:36px;margin-top:16px;align-items:flex-start">
  <p class="key" style="flex:1.2">INT8 gave exactly the BF16 output on all {ps['int8']['n_all']} prompts. INT4 matched on {ps['int4']['same']}.</p>
  <p class="note" style="flex:1">Two prompts are not shown: a calculation the base model itself gets wrong, and one whose automatic scoring is unreliable. Outputs are shortened to fit.</p>
</div>""")

# ── 11. Claim 1: configuration check ─────────────────────────────────────
pa = D["prompt_score_axis1"]
slide(head("Claim 1 · Check", "Is it our configuration? No.",
           "The Transformers documentation recommends a different grouping axis for the HQQ quantizer than the library default. We repeated the eight prompts with it.") + f"""
<table style="margin-top:24px">
  <tr><th>Quantizer setting</th><th class="c">INT8: same output as BF16</th><th class="c">INT4: same output as BF16</th><th class="c">INT4: correct answers</th></tr>
  <tr><td>Library default (axis 0)</td><td class="c">{ps['int8']['same']} of {ps['int8']['n_all']}</td><td class="c">{ps['int4']['same']} of {ps['int4']['n_all']}</td><td class="c">{ps['int4']['correct']} of {ps['int4']['n']}</td></tr>
  <tr><td>Recommended for HQQ (axis 1)</td><td class="c">{pa['int8']['same']} of {pa['int8']['n_all']}</td><td class="c">{pa['int4']['same']} of {pa['int4']['n_all']}</td><td class="c">{pa['int4']['correct']} of {pa['int4']['n']}</td></tr>
</table>
<p class="note" style="margin-top:10px">Correct answers are out of the seven prompts that can be scored reliably. BF16 and INT8 each answer {ps['bf16']['correct']} of {ps['bf16']['n']}.</p>
<div class="verdict" style="margin-top:26px"><b>Claim 1.</b> Holds for INT8. Breaks for INT4, on this model and with this quantizer, in both settings.</div>
<p class="note" style="margin-top:14px">Scope: eight prompts, one model, one quantizer backend (HQQ).</p>
""")

# ── 12. Claim 2: grid ────────────────────────────────────────────────────
G = D["memory_grid"]


def chip(ctx, b, dt):
    c = G.get((ctx, b))
    if c is None:
        return '<td class="c"><span class="pill na">not run</span></td>'
    return f'<td class="c"><span class="pill {"ok" if c[dt]["fitted"] else "bad"}">{"fits" if c[dt]["fitted"] else "fails"}</span></td>'


grows = ""
for ctx in (2048, 4096, 6144, 8192, 16384, 30720):
    peak = G[(ctx, 1)]["bf16"]["vram"]
    grows += (f"<tr><td>{ctx:,}</td>" + "".join(chip(ctx, 1, dt) for dt in ("bf16", "int8", "int4"))
              + "".join(chip(ctx, 2, dt) for dt in ("bf16", "int8", "int4"))
              + f'<td class="num" style="white-space:nowrap">{peak:.2f} GiB</td></tr>' if peak else
              f"<tr><td>{ctx:,}</td>" + "".join(chip(ctx, 1, dt) for dt in ("bf16", "int8", "int4"))
              + "".join(chip(ctx, 2, dt) for dt in ("bf16", "int8", "int4")) + '<td class="num">–</td></tr>')
best = round(G[(4096, 2)]["bf16"]["vram"] - G[(4096, 2)]["int4"]["vram"], 2)
slide(head("Claim 2 · Memory", "No crossover: all three fit and fail together.") + f"""
<div class="cols">
  <div class="col" style="flex:1.9">
    <table>
      <tr><th rowspan="2" style="vertical-align:bottom">Context</th><th class="c" colspan="3">Batch 1</th><th class="c" colspan="3">Batch 2</th><th class="num" rowspan="2" style="vertical-align:bottom;white-space:nowrap">BF16 peak</th></tr>
      <tr><th class="c">BF16</th><th class="c">INT8</th><th class="c">INT4</th><th class="c">BF16</th><th class="c">INT8</th><th class="c">INT4</th></tr>{grows}
    </table>
  </div>
  <div class="col">
    <ul class="facts">
      <li>There is <b>no context or batch size</b> where BF16 fails and a quantized cache fits.</li>
      <li>The most a quantized cache saved was <b>{best:.2f} GiB</b> of {G[(4096, 2)]['bf16']['vram']:.1f} GiB (INT4, 4,096 tokens, batch 2).</li>
      <li>The limit sits between 6,144 and 8,192 tokens at batch 1, and between 4,096 and 6,144 at batch 2.</li>
    </ul>
    <div class="verdict" style="margin-top:6px"><b>Claim 2.</b> Does not hold on this setup.</div>
  </div>
</div>""")

# ── 13. Claim 2: why ─────────────────────────────────────────────────────
B = D["breakdown"][4096]
slide(head("Claim 2 · Why", "The wall is prefill working memory, not the cache.") + f"""
<div class="cols">
  <div class="col" style="flex:1.3">{chart('breakdown')}</div>
  <div class="col">
    <ul class="facts">
      <li>At 4,096 tokens: weights <b>{B['weights']:.2f} GiB</b>, prefill working memory <b>{B['working']:.2f} GiB</b>, cache <b>{B['cache']:.2f} GiB</b>.</li>
      <li>The allocation that fails at 8,192 tokens is <b>{D['attn_alloc_gib'][8192]:.0f} GiB, the same for all three cache types</b>.</li>
      <li>That is batch × 16 heads × context² × 4 bytes: the attention score matrix. It grows with the square of the context. The cache grows in a straight line.</li>
    </ul>
    <p class="note">This is the standard attention path on this GPU. A memory-efficient attention kernel would shrink the working memory and change the balance; we did not measure that.</p>
  </div>
</div>""")

# ── 14. Cost ─────────────────────────────────────────────────────────────
e8 = [Q[c]["int8"]["energy_over_pct"] for c in (1024, 2048, 4096)]
e4 = [Q[c]["int4"]["energy_over_pct"] for c in (1024, 2048, 4096)]
p8 = [Q[c]["int8"]["prefill_extra_s"] for c in (1024, 2048, 4096)]
p4 = [Q[c]["int4"]["prefill_extra_s"] for c in (1024, 2048, 4096)]
slide(head("The cost", "Quantization costs time and energy at every length.") + f"""
<div class="cols">
  <div class="col" style="flex:1.3">{chart('overhead')}
    <p class="note" style="margin-top:8px">* At 1,024 tokens BF16 was measured first, on a cooler and faster GPU, so that gap is overstated. The next slide shows why.</p></div>
  <div class="col">
    <ul class="facts">
      <li>INT8 adds <b>{min(p8):.1f} to {max(p8):.1f} s</b> of prefill, INT4 <b>{min(p4):.1f} to {max(p4):.1f} s</b>, at every context. The share shrinks as the run gets longer.</li>
      <li>Energy rises with it: <b>+{min(e8):.0f}% to +{max(e8):.0f}%</b> for INT8, <b>+{min(e4):.0f}% to +{max(e4):.0f}%</b> for INT4.</li>
      <li>In return, INT8 saves <b>{Q[1024]['int8']['vram_saved']:.2f} to {Q[4096]['int8']['vram_saved']:.2f} GiB</b>.</li>
    </ul>
    <p class="key">On this model INT8 is safe, but it buys almost nothing for what it costs.</p>
  </div>
</div>""")

# ── 15. System behaviour ─────────────────────────────────────────────────
T = D["thermal"]
slow = round(100 * (T["stressed"]["prefill_s"] / T["favorable"]["prefill_s"] - 1))
clk = round(100 * (1 - T["stressed"]["clock"] / T["favorable"]["clock"]))
slide(head("System behaviour", "The GPU itself changes during a run.") + f"""
<div class="cols">
  <div class="col" style="flex:1.3">{chart('thermal')}</div>
  <div class="col">
    <ul class="facts">
      <li>The T4 sat at its <b>power cap</b> on {T['favorable']['capped_pct']}–{T['stressed']['capped_pct']}% of prefill samples, at about {T['favorable']['power']:.0f} W.</li>
      <li>Its clock can reach 1,590 MHz. In prefill it ran at about <b>{T['favorable']['clock']:,}&nbsp;MHz cool</b> ({T['favorable']['temp']}&nbsp;°C) and <b>{T['stressed']['clock']}&nbsp;MHz hot</b> ({T['stressed']['temp']}&nbsp;°C).</li>
      <li>The same BF16 run took <b>{T['favorable']['prefill_s']:.2f} s</b> of prefill cool and <b>{T['stressed']['prefill_s']:.2f} s</b> hot: {slow}% slower, on a clock {clk}% lower.</li>
    </ul>
    <p class="key">Timing gaps under about 20% need the clock data beside them. The monitor records it for every sample.</p>
  </div>
</div>""")

# ── 16. Prefix caching ───────────────────────────────────────────────────
PF, PS = D["prefix"]["favorable"], D["prefix"]["stressed"]
turns = len(PF["turns"]) + len(PS["turns"])
slide(head("Claim 3 · Prefix caching", f"{PF['ttft_speedup']:.1f}× with a stable prefix. {PS['ttft_speedup']:.1f}× without.") + f"""
<div class="cols">
  <div class="col" style="flex:1.3">{chart('prefix')}</div>
  <div class="col">
    <ul class="facts">
      <li><b>Stable prefix:</b> {PF['mean_reused_tokens']:,.0f} tokens reused per turn. Time to first token {PF['mean_ttft_no_cache_s']:.2f} s → {PF['mean_ttft_cached_s']:.2f} s, <b>{PF['ttft_speedup']:.2f}×</b>.</li>
      <li><b>Changing prefix:</b> {PS['mean_reused_tokens']:.0f} tokens reused. {PS['mean_ttft_no_cache_s']:.2f} s → {PS['mean_ttft_cached_s']:.2f} s, <b>{PS['ttft_speedup']:.1f}×</b>.</li>
      <li>Reuse stops at the first token that differs, so a timestamp at the top of the prompt defeats the cache.</li>
      <li>The first generated token was identical with and without the cache on all {turns} turns.</li>
    </ul>
    <div class="verdict"><b>Claim 3.</b> Holds only with a stable prefix.</div>
  </div>
</div>""")

# ── 17. Paging ───────────────────────────────────────────────────────────
PG = D["paging"]
slide(head("Claim 4 · Paging", "Paging saves memory, until the blocks get large.") + f"""
<div class="cols">
  <div class="col" style="flex:1.3">{chart('paging')}
    <p class="note" style="margin-top:6px">Irregular mix: 12 sequences of 100 to 4,123 tokens.</p></div>
  <div class="col">
    <ul class="facts">
      <li>A contiguous slot per sequence wastes <b>{PG['favorable']['contiguous_waste']*100:.0f}%</b> with regular lengths and <b>{PG['stressed']['contiguous_waste']*100:.0f}%</b> with irregular ones.</li>
      <li>16-token blocks waste <b>{PG['stressed']['paged_waste']*100:.1f}%</b>.</li>
      <li>1,024-token blocks waste <b>{PG['stressed']['block_size_ablation']['1024']*100:.0f}%</b> on the irregular mix.</li>
    </ul>
    <div class="verdict"><b>Claim 4.</b> Holds at small block sizes.</div>
    <p class="note" style="margin-top:12px">This is an accounting model of the allocation policy. It does not run a serving engine or measure GPU memory.</p>
  </div>
</div>""")

# ── 18. Kernel view ──────────────────────────────────────────────────────
K = D["kernels"]
slide(head("Timeline and kernel counters", "Inside the GPU: one kernel does most of prefill.") + f"""
<div class="cols">
  <div class="col" style="flex:1.3">{chart('kernels')}
    <table class="tight" style="margin-top:10px;font-size:14px">
      <tr><th>Kernel (Nsight Compute)</th><th class="num">Warps active</th><th class="num">Registers / thread</th><th class="num">Memory throughput</th></tr>
      <tr><td>BF16 matrix multiply</td><td class="num">34–50%</td><td class="num">110</td><td class="num">5–18%</td></tr>
      <tr><td>Float32 matrix multiply</td><td class="num">46–50%</td><td class="num">122</td><td class="num">17–31%</td></tr>
    </table>
  </div>
  <div class="col">
    <ul class="facts">
      <li><b>Prefill:</b> 81% of kernel time is the BF16 matrix multiply. 252 launches: 36 layers × 7 linear layers.</li>
      <li>It runs as a general-purpose kernel at under half occupancy, and uses little memory bandwidth. It is limited by computation.</li>
      <li><b>Decode:</b> {K['decode']['launches']:,} small launches for 31 tokens. Kernels are busy for {K['decode']['kernel_s']:.1f} s of the {K['decode']['range_s']:.1f} s.</li>
    </ul>
    <p class="note">Timeline: INT8, 2,048 tokens. Counters: 15 launches, all in prefill. Percentages are of each kernel's sustained peak.</p>
  </div>
</div>""")

# ── 19. At a glance ──────────────────────────────────────────────────────
slide(head("At a glance", "No claim holds unconditionally.") + f"""
<table style="margin-top:22px">
  <tr><th style="width:17%">Claim</th><th style="width:27%">Favorable</th><th style="width:31%">Stressed</th><th>Verdict</th></tr>
  <tr><td><b>Quality</b></td><td>INT8 equals BF16. INT4 loses {Q[2048]['int4']['q_drop']:.2f} to {Q[1024]['int4']['q_drop']:.2f} points.</td>
      <td>INT8 equals BF16. INT4 loses {Q[4096]['int4']['q_drop']:.2f} and matches BF16 on {ps['int4']['same']} of {ps['int4']['n_all']} prompts.</td>
      <td><span class="pill ok">Holds for INT8</span> <span class="pill bad">Breaks for INT4</span></td></tr>
  <tr><td><b>Memory</b></td><td>Saves {Q[1024]['int8']['vram_saved']:.2f} to {Q[4096]['int4']['vram_saved']:.2f} GiB of 6 to 8 GiB.</td>
      <td>All three cache types fit and fail together, up to 30,720 tokens.</td><td><span class="pill bad">Breaks</span></td></tr>
  <tr><td><b>Prefix caching</b></td><td>{PF['ttft_speedup']:.2f}× faster first token.</td><td>{PS['ttft_speedup']:.1f}× when the prefix changes.</td>
      <td><span class="pill mid">Holds with a stable prefix</span></td></tr>
  <tr><td><b>Paging</b></td><td>Waste {PG['favorable']['contiguous_waste']*100:.0f}% → {PG['favorable']['paged_waste']*100:.0f}%.</td>
      <td>{PG['stressed']['contiguous_waste']*100:.0f}% → {PG['stressed']['paged_waste']*100:.1f}% with 16-token blocks, {PG['stressed']['block_size_ablation']['1024']*100:.0f}% with 1,024.</td>
      <td><span class="pill mid">Holds at small blocks</span></td></tr>
</table>
<div class="grid2" style="margin-top:22px">
  <div class="card"><h3>What Evaluation 1 showed</h3><p>On models that store a lot of cache per token, quantization buys real headroom.</p></div>
  <div class="card"><h3>What Evaluation 2 adds</h3><p>On a grouped-query model the cache is small, so the saving nearly disappears while the costs remain.</p></div>
</div>""")

# ── 20. Validity ─────────────────────────────────────────────────────────
F = D["fix"]
slide(head("Validity", "We stress-tested our own harness first.") + f"""
<table style="margin-top:22px">
  <tr><th style="width:27%">What we checked</th><th style="width:38%">What we found</th><th>What it does now</th></tr>
  <tr><td>Timing</td><td>Prefill ran twice in every measured call: {F['before']['lat']:.2f} s and {F['before']['tps']:.1f} tokens/s reported.</td><td>One run per call: {F['after']['lat']:.2f} s and {F['after']['tps']:.1f} tokens/s for the same cell.</td></tr>
  <tr><td>Quality scoring</td><td>Only a late needle, which the cache never quantizes.</td><td>Early, middle and late needles.</td></tr>
  <tr><td>Favorable against stressed</td><td>Raw averages, which mostly showed the longer context.</td><td>Each cell against BF16 at the same context and batch.</td></tr>
  <tr><td>Prefix caching</td><td>No cache was reused between turns.</td><td>Real reuse, checked against the uncached answer.</td></tr>
  <tr><td>Paging</td><td>Compared with a perfect allocator, so paging always looked worse.</td><td>Compared with a max-length slot per sequence.</td></tr>
  <tr><td>Throttling</td><td>Every sample was counted as throttled.</td><td>Read from the GPU's throttle-reason bits.</td></tr>
</table>
<p class="key" style="margin-top:22px">Every number in this deck was measured after these fixes.</p>
""")

# ── 21. Limits and next ──────────────────────────────────────────────────
slide(head("Limits and next steps", "What these results do not cover yet") + """
<div class="grid2" style="margin-top:26px">
  <div class="card">
    <div class="tag">Limits</div>
    <ul class="plain">
      <li>One model, one GPU, one quantizer backend (HQQ)</li>
      <li>Eight failure prompts; answers are matched as substrings</li>
      <li>Timing at 1,024 tokens is affected by GPU warm-up</li>
      <li>The long-context memory run used a single trial</li>
      <li>Kernel counters cover prefill only</li>
      <li>Paging is an accounting model</li>
    </ul>
  </div>
  <div class="card">
    <div class="tag">Next</div>
    <ul class="plain">
      <li>Decode-only kernel counters, using the phase markers</li>
      <li>Memory-efficient attention or chunked prefill, then re-test the memory claim</li>
      <li>FP16 weights on the T4</li>
      <li>A large-cache model in the same harness, to reproduce the Evaluation 1 crossover</li>
      <li>The Quanto backend, and more prompts</li>
    </ul>
  </div>
</div>""")

# ── 22. Closing ──────────────────────────────────────────────────────────
slide("""
<div style="padding-top:150px">
  <div style="font-family:'Lora',serif;font-size:50px;font-weight:500;color:#fff;line-height:1.15;max-width:980px">A claim is only as strong as the conditions it was measured under.</div>
  <p style="font-size:21px;color:#c6cfdf;margin-top:22px">Measure it where you will run it.</p>
</div>
<div style="position:absolute;left:88px;bottom:76px">
  <span style="display:inline-block;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.08);border-radius:999px;padding:9px 20px;font-size:14.5px;color:#e8ecf3">Thank you</span>
</div>""", dark=True)


def build():
    n = len(slides)
    parts = []
    for i, (body, dark) in enumerate(slides, 1):
        foot = "" if i in (1, n) else f'<div class="foot"><span>kv-cache-quant-harness · Evaluation 2</span><span>{i} / {n}</span></div>'
        parts.append(f'<section class="slide{" dark" if dark else ""}">{body}{foot}</section>')
    OUT_HTML.write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{"".join(parts)}</body></html>')

    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        page = b.new_page(viewport={"width": 1280, "height": 720})
        page.goto(f"file://{OUT_HTML}")
        page.wait_for_load_state("networkidle")
        # report any slide whose content is taller than the slide
        over = page.evaluate("""() => [...document.querySelectorAll('.slide')].map((s, i) => {
            const b = s.querySelector('.body'); if (!b) return [i + 1, 0];
            return [i + 1, b.scrollHeight - b.clientHeight]; }).filter(x => x[1] > 0)""")
        page.pdf(path=OUT_PDF, width="1280px", height="720px", print_background=True, prefer_css_page_size=True)
        b.close()
    print(f"{n} slides -> {OUT_PDF}")
    print("slides whose content is taller than the space available [slide, px over]:", over)


if __name__ == "__main__":
    build()
