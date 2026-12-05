"""Understanding guide (A4) for the team. Numbers come from data.load(); charts from charts.py.

    python charts.py && python build_guide.py     (see README.md in this folder)
"""
import os
import html
import re
import subprocess
from pathlib import Path

import data

D = data.load()
Q = D["quality"]
G = D["memory_grid"]
CH = str(data.BUILD / "charts")
OUT_HTML = data.BUILD / "guide.html"
OUT_PDF = str(data.ROOT / "docs" / "KV-Cache_Stress_Harness_Understanding_Guide.pdf")
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")
GIB = 1024 ** 3
KVB = data.KV_BYTES_PER_TOKEN

CSS = """
@page { size: A4; margin: 17mm 17mm 18mm 17mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: 'Inter', sans-serif; font-size: 10.2pt; line-height: 1.52; color: #1f2937; margin: 0; }
h1 { font-family: 'Lora', serif; font-weight: 500; font-size: 22pt; line-height: 1.2; color: #14203c; margin: 0 0 4mm; break-before: page; break-after: avoid; }
h1 .n { color: #1f8a7d; margin-right: 3mm; }
h2 { font-family: 'Inter', sans-serif; font-weight: 650; font-size: 12.5pt; color: #14203c; margin: 6.5mm 0 2mm; break-after: avoid; }
h3 { font-weight: 650; font-size: 10.4pt; color: #14203c; margin: 4mm 0 1.2mm; break-after: avoid; }
p { margin: 0 0 2.6mm; }
ul, ol { margin: 0 0 2.6mm; padding-left: 5.5mm; }
li { margin-bottom: 1.1mm; }
b { color: #14203c; font-weight: 650; }
code, .mono { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; }
code { background: #eff1ec; padding: 0.2mm 1mm; border-radius: 1mm; }
pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.2pt; line-height: 1.45; background: #14203c; color: #e8ecf3; padding: 3mm 4mm;
      border-radius: 2mm; margin: 0 0 3mm; white-space: pre-wrap; word-break: break-word; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 9.1pt; margin: 1mm 0 3.2mm; }
th { background: #14203c; color: #fff; font-weight: 600; text-align: left; padding: 1.7mm 2.2mm; font-size: 8.6pt; vertical-align: bottom; }
td { padding: 1.6mm 2.2mm; border-bottom: 0.25mm solid #e2e2d8; vertical-align: top; line-height: 1.4; }
tr { break-inside: avoid; }
tr:first-child { break-after: avoid; }
table.keep { break-inside: avoid; }
tr:nth-child(even) td { background: #f5f6f2; }
table.tight td { padding: 1.05mm 2.2mm; font-size: 8.7pt; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
td.num { white-space: nowrap; }
td.c, th.c { text-align: center; }
td.out { font-family: 'DejaVu Sans Mono', monospace; font-size: 7.8pt; word-break: break-word; }
td.bad { color: #9a3c12; }
.box { border-left: 1mm solid #1f8a7d; background: #eef6f4; padding: 2.6mm 4mm; margin: 2mm 0 3.4mm; border-radius: 0 2mm 2mm 0; break-inside: avoid; }
.box.warn { border-left-color: #d9622b; background: #fbf0ea; }
.box.plain { border-left-color: #14203c; background: #f1f2f5; }
.box .t { font-size: 8pt; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #1f8a7d; margin-bottom: 1mm; }
.box.warn .t { color: #b04a1c; }
.box.plain .t { color: #14203c; }
.box p:last-child, .box ul:last-child { margin-bottom: 0; }
.fig { margin: 2mm 0 3.5mm; break-inside: avoid; text-align: center; }
.fig img { width: 76%; }
.fig .cap { font-size: 8.4pt; color: #6b7280; margin-top: 1mm; text-align: center; }
.pill { display: inline-block; padding: 0.4mm 2.4mm; border-radius: 99px; font-size: 8.2pt; font-weight: 650; white-space: nowrap; }
.pill.ok { background: #d9f0ec; color: #0f6b60; } .pill.bad { background: #fbe3d6; color: #9a3c12; } .pill.mid { background: #dde7f6; color: #234a85; }
.fit { color: #0f6b60; font-weight: 600; } .fail { color: #9a3c12; font-weight: 600; }
.small { font-size: 8.6pt; color: #6b7280; }
.cover { height: 258mm; border-radius: 4mm; background: linear-gradient(128deg, #0e1833 0%, #111d3d 58%, #174643 100%); color: #e8ecf3; padding: 26mm 20mm; position: relative; }
.cover .eyebrow { font-size: 9pt; font-weight: 600; letter-spacing: .2em; text-transform: uppercase; color: #7fd0c4; }
.cover .title { font-family: 'Lora', serif; font-size: 38pt; font-weight: 500; color: #fff; line-height: 1.1; margin-top: 8mm; }
.cover .sub { font-size: 13pt; line-height: 1.5; color: #c6cfdf; margin-top: 7mm; max-width: 130mm; }
.cover .meta { position: absolute; left: 20mm; right: 20mm; bottom: 22mm; font-size: 9.6pt; color: #c6cfdf; line-height: 1.7; }
.cover .meta b { color: #fff; }
.toc { width: 100%; font-size: 10.4pt; }
.toc td { border-bottom: 0.25mm dotted #c9c9c0; padding: 2.1mm 1mm; background: none !important; }
.toc td.n { width: 9mm; color: #1f8a7d; font-weight: 650; }
.toc td.p { width: 12mm; text-align: right; color: #6b7280; font-variant-numeric: tabular-nums; }
.two { display: flex; gap: 6mm; } .two > div { flex: 1; min-width: 0; }
.qa { break-inside: avoid; margin-bottom: 3mm; }
.qa .q { font-weight: 650; color: #14203c; margin-bottom: 0.8mm; }
.qa .a { margin: 0; }
"""

parts = []
toc = []


def esc(s):
    return html.escape(str(s))


def add(s):
    parts.append(s)


def h1(n, title, brk=True):
    toc.append((n, title))
    st = "" if brk else ' style="break-before:auto;margin-top:11mm"'
    add(f'<h1 id="s{n}"{st}><span class="n">{n}</span>{title}</h1>')


def tbl(head, rows, widths=None, cls=""):
    cg = ""
    if widths:
        cg = "<colgroup>" + "".join(f'<col style="width:{w}%">' for w in widths) + "</colgroup>"
    th = "".join(f'<th class="{c}">{t}</th>' if c else f"<th>{t}</th>" for t, c in [(h if isinstance(h, tuple) else (h, "")) for h in head])
    body = ""
    for r in rows:
        body += "<tr>" + "".join(f'<td class="{c[1]}">{c[0]}</td>' if isinstance(c, tuple) else f"<td>{c}</td>" for c in r) + "</tr>"
    keep = " keep" if len(rows) <= 8 else ""
    add(f'<table class="{cls}{keep}">{cg}<tr>{th}</tr>{body}</table>')


def box(title, body, kind=""):
    add(f'<div class="box {kind}"><div class="t">{title}</div>{body}</div>')


def fig(name, cap, width=76):
    add(f'<div class="fig"><img src="{CH}/{name}.svg" style="width:{width}%"><div class="cap">{cap}</div></div>')


def n(x, d=2):
    return f"{x:.{d}f}"


def num(x, d=2):
    return (n(x, d), "num")


# ── Cover ────────────────────────────────────────────────────────────────
add(f"""
<div class="cover">
  <div class="eyebrow">KV-Cache Optimization Claims · Evaluation 2</div>
  <div class="title">Understanding Guide</div>
  <div class="sub">Everything behind the Evaluation 2 presentation: the ideas, how each number was measured,
  what each result means, what not to claim, and answers to the questions you are likely to get.</div>
  <div class="meta">
    <b>For the team.</b> Read this before presenting. It follows the slide deck
    <i>KV-Cache_Stress_Harness_Evaluation_2.pdf</i> and uses the same numbers.<br>
    Project: kv-cache-quant-harness · Course: Programming AI Accelerators<br>
    Model: Qwen/Qwen2.5-3B-Instruct · GPU: Tesla T4 (Google Colab) · Results measured on 15 November 2026 (UTC)
  </div>
</div>""")

add('<h1 style="break-before:page">Contents</h1><!--TOC-->')

# ── 1. Read this first ───────────────────────────────────────────────────
h1(1, "Read this first")
add(f"""
<p>If you read only two pages, read these two.</p>
<h2>What the project is</h2>
<p>Papers and blog posts about the KV cache report numbers such as "INT8 loses under 1% quality" or "prefix caching makes the
first token 5 to 10 times faster". Those numbers are measured where the optimization works best. Our harness takes one such claim,
runs it under the <b>favorable</b> conditions the claim was made in and again under <b>stressed</b> conditions that real serving
meets, and reports where the claim holds and where it breaks. Evaluation 1 built the measuring tool. Evaluation 2 uses it to test
four claims on one GPU and one model.</p>
<h2>The four verdicts</h2>""")
tbl(["Claim", "Favorable", "Stressed", "Verdict"], [
    ["<b>Quality.</b> An INT8 or INT4 cache loses under 1–2% quality.",
     "INT8 equals BF16. INT4 loses 0.15 to 0.26 points on the needle test.",
     "INT8 equals BF16. INT4 loses 0.33 points and gives the BF16 answer on 1 of 8 real prompts.",
     '<span class="pill ok">Holds for INT8</span><br><span class="pill bad">Breaks for INT4</span>'],
    ["<b>Memory.</b> A quantized cache fits much longer contexts.",
     "Saves 0.02 to 0.10 GiB out of 6 to 8 GiB.",
     "BF16, INT8 and INT4 fit and fail together at every size tried, up to 30,720 tokens.",
     '<span class="pill bad">Breaks</span>'],
    ["<b>Prefix caching.</b> Time to first token falls 3–10×.",
     "3.89× faster with a stable 1,536-token prefix.",
     "1.0× when the prefix changes at its start.",
     '<span class="pill mid">Holds with a stable prefix</span>'],
    ["<b>Paging.</b> Wasted memory falls from 60–80% to under 4%.",
     "Waste 53% → 0% with 16-token blocks.",
     "63% → 0.4% with 16-token blocks, but 29% with 1,024-token blocks.",
     '<span class="pill mid">Holds at small blocks</span>'],
], widths=[26, 24, 30, 20])
add(f"""
<h2>The story in five sentences</h2><!--STORY-->
<ol>
<li>Evaluation 1 showed that on models that store a lot of cache per token, quantizing the cache buys real memory headroom.</li>
<li>Evaluation 2 moved to Qwen2.5-3B, which stores about a tenth of the cache per token because of grouped-query attention.</li>
<li>On this model the cache is so small ({n(D['breakdown'][4096]['cache'])} GiB at 4,096 tokens, next to {D['weights_gib']} GiB of weights) that quantizing it
saves almost nothing, while it still costs time and energy, and INT4 damages the answers.</li>
<li>What actually runs the GPU out of memory is the attention score matrix during prefill, which no cache setting changes.</li>
<li>Prefix caching and paging do work, but only under the conditions their claims assume.</li>
</ol>
<h2 style="break-before:page;margin-top:0">Numbers worth remembering</h2>""")
tbl(["Number", "What it is"], [
    [("36,864 bytes", "num"), "KV cache per token on Qwen2.5-3B in BF16. Phi-3-mini (Evaluation 1) needs 393,216 bytes, about 10.7 times more."],
    [("8 of 8 · 1 of 8", "num"), "Prompts where INT8 and INT4 produced exactly the BF16 output."],
    [("0.19 GiB", "num"), "The most memory any quantized cache saved in any cell (INT4, 4,096 tokens, batch 2, out of 11.0 GiB)."],
    [("4 GiB", "num"), "The single allocation that fails at 8,192 tokens, for all three cache types: the attention score matrix."],
    [("3.89× · 1.0×", "num"), "Time-to-first-token speedup from prefix caching with a stable prefix, and with a changing one."],
    [("63% → 0.4%", "num"), "Reserved-but-unused memory with a contiguous slot per sequence, and with 16-token blocks."],
    [("18%", "num"), "How much slower the same BF16 run was when the GPU was hot and its clock had dropped."],
    [("5.21 s → 2.98 s", "num"), "The same cell before and after we fixed a timing bug in our own harness."],
], widths=[22, 78])
box("If you are asked for the one-line conclusion",
    "<p>No claim holds unconditionally. A claim is only as strong as the conditions it was measured under, so measure it where you will run it.</p>")
add("<h2>How to use this guide</h2>")
tbl(["If you need to…", "Read"], [
    ["Understand the ideas before anything else", "Section 2 (background) and section 4 (setup)"],
    ["Explain how a number was measured", "Section 5"],
    ["Present a result slide and defend it", "Section 6 for the four claims, section 7 for cost and GPU behaviour, section 8 for the kernel view"],
    ["Know what not to claim", "The orange \"Careful\" boxes, and section 10"],
    ["Prepare your part of the talk", "Section 11 (slide by slide, with a pace for 10 minutes)"],
    ["Prepare for questions", "Section 12"],
    ["Run it again", "Section 13, and <code>docs/SESSION_RECORD.md</code> for the full runbook"],
], widths=[42, 58])

# ── 2. Background ────────────────────────────────────────────────────────
h1(2, "Background, in plain terms")
add(f"""
<h2>2.1 What the KV cache is</h2>
<p>A language model generates one token at a time. To produce each new token, every layer looks back at all the earlier tokens
(this is attention). For each earlier token the layer needs two vectors, a <b>key</b> and a <b>value</b>. These do not change once
computed, so instead of recomputing them at every step the model stores them. That store is the <b>KV cache</b>. It grows by a
fixed number of bytes for every token in the sequence, for every sequence in the batch.</p>

<h2>2.2 How big it is</h2>
<pre>KV bytes = 2 × L × n_kv × d_h × S × B × b

2     keys and values                 S   sequence length in tokens
L     number of layers                B   batch size
n_kv  key/value heads per layer       b   bytes per stored number (BF16 = 2)
d_h   size of each head</pre>""")
tbl(["Model", "L", "n_kv", "d_h", ("Bytes per token (BF16)", "num"), ("Cache at 4,096 tokens", "num")], [
    ["Qwen2.5-3B-Instruct (this evaluation)", "36", "2", "128", ("2 × 36 × 2 × 128 × 2 = 36,864", "num"), (f"{4096 * KVB / GIB:.2f} GiB", "num")],
    ["Phi-3-mini (Evaluation 1)", "32", "32", "96", ("2 × 32 × 32 × 96 × 2 = 393,216", "num"), (f"{4096 * 393216 / GIB:.2f} GiB", "num")],
], widths=[34, 6, 7, 7, 28, 18])
add(f"""
<h2>2.3 Grouped-query attention, and why it matters here</h2>
<p>Qwen2.5-3B has 16 attention heads per layer, but they share only <b>2</b> key/value heads. This is grouped-query attention (GQA):
groups of 8 query heads read the same keys and values. The model keeps its 16 heads for computing attention but stores only 2 heads'
worth of cache. That is why its cache per token is about a tenth of Phi-3-mini's. Most recent open models use GQA, so this is the
common case today, and it is the reason the memory claim is under stress in this evaluation.</p>

<h2>2.4 Quantizing the cache</h2>
<p>By default the cache is stored in BF16 (16 bits per number). A <b>quantized cache</b> stores each number in 8 bits (INT8) or
4 bits (INT4), so it takes a half or a quarter of the space. We use the quantized cache that ships in Hugging Face Transformers,
with the HQQ quantizer as its backend. Three facts about it explain most of our results:</p>
<ul>
<li><b>Only the cache shrinks.</b> The model weights and the working memory used while computing are untouched.</li>
<li><b>The newest 128 tokens stay unquantized.</b> This is the <code>residual_length</code> setting. Older entries are quantized
and are converted back to full precision every time they are read.</li>
<li><b>It costs time.</b> Quantizing the entries and converting them back is extra work. We measured 0.5 to 0.8 seconds added to
prefill.</li>
</ul>
<p>Fewer bits means larger rounding error in the stored keys and values. The quality claim is about whether that error changes the
model's answers.</p>

<h2>2.5 Prefill, decode and time to first token</h2>
<p><b>Prefill</b> is the first forward pass, where the model reads the whole prompt and fills the cache. <b>Decode</b> is everything
after, one new token per step, each step reading the cache. The time from sending the prompt to seeing the first generated token is
the <b>time to first token (TTFT)</b>, and it is almost entirely prefill. We report prefill and decode separately because they
behave very differently: prefill is one large computation, decode is many small ones.</p>

<h2>2.6 How quality is measured</h2>
<ul>
<li><b>Needle test (needle in a haystack, NIAH).</b> One fact is hidden in a long filler text, and the model is asked for it. The score
is the share of questions answered correctly, from 0 to 1. We place the needle <b>early, in the middle and late</b> in the context.
The full set has 9 questions (5 simple recall, 2 multi-word answers, 2 small calculations), so 27 questions per cell. The
<b>hard</b> set keeps only the 2 multi-word and 2 calculation questions, so 12 per cell.</li>
<li><b>Failure prompts.</b> Eight realistic prompts designed to expose errors: an exact code, strict JSON, a fact at the start of a long
text, a distractor instruction, and so on. Each is run with BF16, INT8 and INT4. We record whether the answer contains the expected
value and whether the output is identical to the BF16 output.</li>
<li><b>Perplexity.</b> A standard measure of how well the model predicts text (lower is better). We use it as a second opinion for INT8.</li>
</ul>

<h2>2.7 Prefix caching</h2>
<p>In a chat or a retrieval system, consecutive requests often start with the same text: a system prompt, a document, the earlier
turns. If the cache from the previous request is kept, the model can skip prefill for the shared beginning and only process the new
part. Reuse is possible only up to the <b>first token that differs</b>. Everything after that point must be recomputed, because each
token's keys and values depend on all tokens before it.</p>

<h2>2.8 Paging (PagedAttention)</h2>
<p>A server handling many sequences must reserve cache memory for each. The simple way is one contiguous slot per sequence, sized
for the longest sequence allowed. Short sequences then leave most of their slot empty. <b>Paging</b>, introduced by vLLM as
PagedAttention, gives each sequence fixed-size blocks as it grows, so the only waste is the unfilled part of each sequence's last
block. The claim is about how much reserved memory goes unused.</p>

<h2>2.9 Power cap, clock and temperature</h2>
<p>The T4 is limited to about 70 W. When a workload wants more, the GPU lowers its clock frequency to stay under the limit, and it
lowers it further as it heats up. A lower clock means slower kernels. This is normal behaviour, but it means the <b>same</b> run can
take different times depending on how warm the GPU is, which matters when two results differ by only a few percent.</p>

<h2>2.10 Kernels, the profiler and Nsight Compute</h2>
<p>Work on the GPU is done by <b>kernels</b>: small programs launched from PyTorch. A matrix-matrix multiply kernel is called GEMM,
and a matrix-vector multiply is GEMV. The <b>PyTorch profiler</b> records every kernel launch and how long it ran, with little
overhead. <b>Nsight Compute (ncu)</b> profiles a few launches in depth and reports hardware counters such as how busy the GPU cores
were, at the price of slowing those kernels down. We use the first to see <i>when and which</i>, and the second to see <i>why</i>.</p>
""")

# ── 3. Evaluation 1 to 2 ─────────────────────────────────────────────────
h1(3, "From Evaluation 1 to Evaluation 2", brk=False)
add("""<p>Evaluation 1 delivered the feasibility harness: sweep cache type, context length and batch size, record memory, latency and
quality, and find the <b>crossover</b>, the point where BF16 runs out of memory and a quantized cache still fits.</p>""")
tbl(["Model / GPU", "Crossover found at", "What still fits", ("Quality", "num"), "Verdict"], [
    ["Mistral-7B · L4 22 GB", "8,192 tokens, batch 4", "INT8 and INT4", ("0.889", "num"), '<span class="pill ok">PASS</span>'],
    ["Phi-3-mini · T4 16 GB", "3,072 tokens, batch 2", "INT8 and INT4", ("1.000", "num"), '<span class="pill ok">PASS</span>'],
    ["Qwen2.5-0.5B · RTX 3050 4 GB", "5,120 tokens, batch 2", "INT4 only", ("0.629", "num"), '<span class="pill bad">FAIL</span>'],
], widths=[30, 24, 18, 10, 18])
add("""
<p>The roadmap we presented then had three items. Evaluation 2 delivers all three and adds the stress testing:</p>""")
tbl(["Roadmap item from Evaluation 1", "Where it is in Evaluation 2"], [
    ["Split latency into prefill and decode", "Every cell reports prefill time, decode time and decode tokens per second. The profiler and the monitor mark the two phases."],
    ["Test another architecture, such as Qwen2.5-3B, to see whether the crossover moves", "All results are on Qwen2.5-3B. The crossover does not move, it disappears (section 6.2)."],
    ["Measure energy", "Every cell reports energy in joules from the GPU's own energy counter. The monitor records power over time."],
], widths=[38, 62])
box("How to connect the two evaluations when speaking",
    "<p>Evaluation 1 asked \"where does quantization start to help?\" and found a crossover on large-cache models. Evaluation 2 asks "
    "\"do the published claims survive realistic conditions?\" and finds that on a small-cache model the memory benefit nearly "
    "vanishes while the costs remain. The two results agree: the benefit scales with how much cache the model stores per token.</p>")

# ── 4. Setup ─────────────────────────────────────────────────────────────
h1(4, "The setup", brk=False)
tbl(["Item", "Value"], [
    ["GPU", f"NVIDIA Tesla T4, 16 GB card, {D['gpu_total_gib']} GiB usable, on Google Colab (free tier)"],
    ["Model", "<code>Qwen/Qwen2.5-3B-Instruct</code>: 36 layers, 16 attention heads, 2 key/value heads, head size 128"],
    ["Weights", f"BF16, {D['weights_gib']} GiB on the GPU"],
    ["Cache types compared", "BF16 (default), INT8 and INT4 through the Hugging Face quantized cache with the HQQ backend; newest 128 tokens unquantized"],
    ["Generation", "Greedy decoding. Every run generates exactly the requested number of new tokens, so cache types are compared like for like."],
    ["Memory unit", "GiB (1,024³ bytes). The harness prints these values with the label \"GB\"; the deck and this guide write GiB."],
], widths=[24, 76])
box("Why this model", "<p>It was on our Evaluation 1 roadmap, it fits a free T4, and its small cache per token is exactly the condition under "
    "which the memory claim is weakest. We chose it to stress the claim, not to make quantization look bad.</p>")

# ── 5. How the harness measures ──────────────────────────────────────────
h1(5, "How the harness measures")
add("""
<h2>5.1 One cell</h2>
<p>A <b>cell</b> is one cache type at one context length and one batch size, for example INT8 at 2,048 tokens, batch 1. For each cell
the harness does the following.</p>
<ol>
<li><b>Warmup.</b> One run that is not counted, so that one-time setup costs do not land in the first measurement.</li>
<li><b>Trials.</b> Three measured trials. Each trial is two generations: a 1-token run, whose time is the prefill time (time to first
token), and a full run, which gives total latency, peak memory and energy. Decode time is the full run minus the prefill run.</li>
<li><b>Quality.</b> If the vector asks for it, the needle questions are run with the needle early, in the middle and late.</li>
<li><b>Save.</b> The row is written to the CSV before the next cell starts, so an interrupted run keeps what it finished.</li>
</ol>
<p>If a cell runs out of memory, it is recorded as "did not fit" and the sweep continues.</p>
""")
tbl(["Quantity", "How it is measured"], [
    ["Peak memory", "PyTorch's peak allocated GPU memory during the full run (<code>torch.cuda.max_memory_allocated</code>)."],
    ["Latency", "Wall-clock time around the generation, with the GPU synchronised before and after. Mean and standard deviation over the trials."],
    ["Energy", "The GPU's total-energy counter (NVML) read before and after the full run. GPU only, not the whole machine."],
    ["Decode speed", "Tokens generated after the first one, divided by decode time."],
    ["Quality", "Share of needle questions whose answer contains the expected value."],
], widths=[20, 80])
add("""
<h2>5.2 The background monitor</h2>
<p>While a vector runs, a background thread samples the GPU about three times a second: utilisation, power, temperature, clock
frequency and the throttle reason. Each sample is tagged with the phase that was running (<code>prefill</code>, <code>decode</code>
or <code>idle</code>), because the generation code tells the monitor when prefill ends. Throttling is read from the GPU's
throttle-reason bits: bit 0x4 is the software power cap, 0x8 a hardware slowdown, 0x20 and 0x40 thermal slowdowns.</p>

<h2>5.3 Comparing like with like</h2>
<p>A favorable run and a stressed run cover different context lengths, so comparing their raw averages mostly shows that longer
contexts are slower. The harness instead compares each quantized cell with the <b>BF16 cell at the same context and batch</b>, and
then puts the favorable and stressed gaps side by side. All percentages in the deck ("INT8 adds 8% latency") are of this kind.</p>

<h2>5.4 Stress vectors</h2>
<p>A <b>stress vector</b> is the definition of one claim: its text, the favorable conditions and the stressed conditions. The four
vectors and what we actually ran:</p>""")
tbl(["Vector", "Favorable", "Stressed (as run)"], [
    ["<code>quant_quality_claim</code>", "1,024 and 2,048 tokens, batch 1, 32 new tokens, all 9 needle questions", "4,096 and 8,192 tokens, batch 1, 64 new tokens, hard needles only"],
    ["<code>memory_crossover_claim</code>", "2,048, 4,096 and 8,192 tokens, batch 1", "4,096, 6,144, 16,384 and 30,720 tokens, batch 1 and 2"],
    ["<code>prefix_caching_claim</code>", "2,048 tokens, 1,536 shared and stable, 8 turns", "2,048 tokens, prefix changes at its start on every turn, 8 turns"],
    ["<code>paged_attention_claim</code>", "4 sequences: 512, 1,024, 2,048, 4,096 tokens", "12 sequences of irregular length, 100 to 4,123 tokens"],
], widths=[28, 34, 38])
add("""
<h2>5.5 Three runs, three questions</h2>""")
tbl(["Run", "Tool", "Question it answers"], [
    ["1. Baseline", "<code>stress_runner.py</code>", "<b>What</b> changed: latency, memory, energy, quality, favorable against stressed."],
    ["2. Timeline", "<code>profiler_export.py</code>", "<b>When</b>, and in which kernels: a trace with the prefill and decode ranges marked."],
    ["3. Kernel counters", "<code>ncu_profile.py</code> (Nsight Compute)", "<b>Why</b>: how busy the GPU cores were, registers, cache hits, memory throughput."],
], widths=[18, 30, 52])
box("Careful", "<p>Run 3 slows down the kernels it profiles. Its timings are never compared with Run 1.</p>", "warn")

# ── 6. Results ───────────────────────────────────────────────────────────
h1(6, "Results, claim by claim")
add("<h2>6.1 Claim 1: quality</h2><p><b>The claim.</b> An INT8 or INT4 KV cache loses under 1–2% quality compared with BF16.</p><h3>Needle test</h3>")
rows = []
for ctx in (1024, 2048, 4096):
    for dt in ("bf16", "int8", "int4"):
        e = Q[ctx][dt]
        rows.append([f"{ctx:,}" + (" (hard)" if ctx == 4096 else ""), dt.upper(), num(e["q_early"], 3), num(e["q_mid"], 3), num(e["q_late"], 3),
                     (f"<b>{e['q']:.3f}</b>", "num"), ("–" if dt == "bf16" else f"{e['q_drop']:.3f}", "num")])
rows.append(["8,192", "all three", ("ran out of memory", "c"), "", "", "", ""])
tbl(["Context (tokens)", "Cache", ("Early", "num"), ("Middle", "num"), ("Late", "num"), ("Mean score", "num"), ("Lost vs BF16", "num")], rows, widths=[20, 12, 12, 12, 12, 16, 16])
fig("quality", "Needle retrieval score by context length. Slide 9.")
add(f"""
<p><b>How to read it.</b> INT8 has exactly the BF16 score in every cell and at every needle position. INT4 is lower in every cell and
at every position, including the late position. BF16 itself scores 0.963 rather than 1.0 at 1,024 and 2,048 tokens because it misses
one of the nine questions when the needle is early (8 of 9); INT8 misses the same one. At 4,096 tokens only the four hard questions
are asked, and BF16 answers all 12.</p>
<h3>Failure prompts</h3>
<p>Eight prompts, each run with all three cache types (<code>prompt_eval.py --failure-prompts</code>).</p>""")
P = D["prompts"]
names = {"needle_mid": "Code in the middle", "needle_end": "Fact at the end", "needle_start": "Fact at the start", "multihop_math": "Two-step calculation",
         "precision_code": "Exact config value", "coref_long": "Who is \"he\"? (coreference)", "format_json": "Strict JSON output",
         "instruction_distract": "Ignore a distractor"}


def short(s, k=70):
    s = " ".join(s.split())
    return esc(s if len(s) <= k else s[:k].rstrip() + "…")


rows = []
for pid, p in P.items():
    rows.append([f"{names[pid]}<br><span class='small'>{p['tokens']:,} tokens</span>", (short(p["expected"], 40), "out"),
                 (short(p["bf16"]["output"]), "out"),
                 "identical to BF16" if p["int8"]["same"] else (short(p["int8"]["output"]), "out"),
                 (short(p["int4"]["output"]), "out" if p["int4"]["same"] else "out bad")])
tbl(["Prompt", "Expected", "BF16 output", "INT8 output", "INT4 output"], rows, widths=[18, 14, 26, 12, 30])
S, S1 = D["prompt_score"], D["prompts_axis1"]
add(f"""
<ul>
<li><b>INT8 produced exactly the BF16 text on 8 of 8 prompts.</b> INT4 did so on 1 of 8 (the shortest prompt, 252 tokens).</li>
<li>INT4's failures are not near misses on long prompts only. It drops characters from exact strings (<span class="mono">XY-99-Z</span>),
breaks JSON, and on the 2,400-token prompts produces text that is not a sentence.</li>
<li><b>Two prompts are left out of the "correct" count</b>, and you should say so if asked. In the two-step calculation BF16 itself
answers 6 where 7.5 is expected, so it does not test the cache. In the coreference prompt the BF16 answer hedges and is marked correct
only because it contains the word "Bob"; INT4's garbled output is marked correct for the same reason. With those two removed the
scores are BF16 {S['bf16']['correct']} of {S['bf16']['n']}, INT8 {S['int8']['correct']} of {S['int8']['n']}, INT4 {S['int4']['correct']} of {S['int4']['n']}.
With all eight counted as scored by the tool they are 7, 7 and 2 of 8.</li>
</ul>
<h3>Was it our configuration?</h3>
<p>The Transformers documentation recommends a different grouping axis for the HQQ quantizer (axis 1) than the library default
(axis 0). We repeated the eight prompts with axis 1 (<code>axis_check.py</code>). The result did not change: INT8 identical to BF16 on
8 of 8, INT4 on 1 of 8, INT4 correct on 1 of 7.</p>
<h3>Perplexity</h3>
<p>At 1,024 tokens BF16 has perplexity {D['perplexity']['bf16']:.2f} and INT8 {D['perplexity']['int8']:.2f}, a difference of
{100 * (D['perplexity']['int8'] / D['perplexity']['bf16'] - 1):.1f}%. This agrees with the other two tests: INT8 is indistinguishable from BF16.</p>""")
box("Verdict and what to say",
    "<p><b>Holds for INT8. Breaks for INT4</b>, on this model and with this quantizer, in both quantizer settings. "
    "\"INT8 gave exactly the same output as BF16 on every prompt we tried. INT4 lost between 0.15 and 0.33 points on the needle test "
    "and matched BF16 on one prompt out of eight.\"</p>")
box("Careful",
    "<p>Do not say \"INT4 never works\". We tested one model, one quantizer backend (HQQ as shipped in Transformers) and eight prompts. "
    "Published INT4 or 2-bit results, such as KIVI, use a different quantization scheme. What we can say is that the generic claim "
    "\"INT4 loses under 2%\" did not survive on this setup.</p>", "warn")

add("""<h2>6.2 Claim 2: memory</h2><p><b>The claim.</b> A quantized KV cache fits significantly longer contexts before running out of memory.
In Evaluation 1 terms: there is a crossover where BF16 fails and INT8 or INT4 still fits.</p>""")
rows = []
for ctx in (2048, 4096, 6144, 8192, 16384, 30720):
    r = [f"{ctx:,}"]
    for b in (1, 2):
        g = G.get((ctx, b))
        for dt in ("bf16", "int8", "int4"):
            if g is None:
                r.append(('<span class="small">not run</span>', "c"))
            elif g[dt]["fitted"]:
                r.append((f'<span class="fit">{g[dt]["vram"]:.2f}</span>', "c"))
            else:
                r.append(('<span class="fail">fails</span>', "c"))
    rows.append(r)
tbl(["Context", ("BF16 · b1", "c"), ("INT8 · b1", "c"), ("INT4 · b1", "c"), ("BF16 · b2", "c"), ("INT8 · b2", "c"), ("INT4 · b2", "c")], rows,
    widths=[16, 14, 14, 14, 14, 14, 14])
add("""<p class="small">Peak memory in GiB where the cell fitted; b1 and b2 are batch 1 and batch 2. One trial per cell, no warmup, 16 new tokens.</p>
<p><b>How to read it.</b> In every row the three cache types either all fit or all fail. There is no cell where BF16 fails and a
quantized cache fits, so there is no crossover. The limit is between 6,144 and 8,192 tokens at batch 1, and between 4,096 and 6,144
at batch 2, whatever the cache type.</p>
<h3>The quantized cache does save what the formula predicts. It is just small.</h3>""")
rows = []
for ctx, b in ((2048, 1), (4096, 1), (6144, 1), (4096, 2)):
    cache = ctx * b * KVB / GIB
    g = G[(ctx, b)]
    rows.append([f"{ctx:,}&nbsp;tokens, batch&nbsp;{b}", num(cache, 3), num(cache / 2, 3), num(g["bf16"]["vram"] - g["int8"]["vram"], 3),
                 num(cache * 0.75, 3), num(g["bf16"]["vram"] - g["int4"]["vram"], 3)])
tbl(["Cell", ("BF16 cache<br>(formula)", "num"), ("INT8<br>should save", "num"), ("INT8 saved<br>(measured)", "num"), ("INT4<br>should save", "num"), ("INT4 saved<br>(measured)", "num")],
    rows, widths=[30, 14, 14, 14, 14, 14])
add(f"""<p class="small">GiB. "Should save" is half (INT8) or three quarters (INT4) of the BF16 cache from the formula in section 2.2. The measured saving is slightly
smaller because the newest 128 tokens stay unquantized.</p>
<p>This table is worth understanding well, because it shows the quantizer is doing its job. The saving is real and matches theory.
It is tiny only because the cache it is applied to is tiny.</p>
<h3>Why everything fails at the same point</h3>""")
fig("breakdown", "Peak GPU memory with the BF16 cache, split into weights, cache and prefill working memory. Slide 13.")
rows = []
for ctx in (1024, 2048, 4096, 6144):
    bd = D["breakdown"][ctx]
    one = 16 * ctx * ctx * 4 / GIB
    rows.append([f"{ctx:,}", num(bd["peak"]), num(bd["weights"]), num(bd["cache"], 3), num(bd["working"]), num(one), (f"{bd['working'] / one:.1f}×", "num")])
tbl(["Context", ("Peak", "num"), ("Weights", "num"), ("Cache (formula)", "num"), ("Working memory", "num"), ("One score matrix", "num"), ("Working ÷ matrix", "num")],
    rows, widths=[13, 12, 13, 16, 17, 15, 14])
add(f"""<p class="small">GiB, BF16 cache, batch 1. Working memory = peak − weights − cache. One score matrix = batch × 16 heads × context² × 4 bytes.</p>
<ul>
<li><b>The weights are fixed</b> at {D['weights_gib']} GiB.</li>
<li><b>The cache grows in a straight line</b> and is still only {D['breakdown'][6144]['cache']:.2f} GiB at 6,144 tokens.</li>
<li><b>The working memory grows with the square of the context.</b> During prefill, attention builds a score for every pair of tokens,
for each of the 16 heads: batch × 16 × context × context numbers of 4 bytes each. At 4,096 tokens one such matrix is 1 GiB. At 8,192 it
is 4 GiB. From 2,048 tokens up, the working memory we measured is about 2.5 times one matrix, which is what you expect if a few
matrices of that size exist at once.</li>
<li><b>The error message confirms it.</b> At 8,192 tokens the allocation that fails is 4,294,967,296 bytes, exactly 4 GiB, and it is the
same for BF16, INT8 and INT4. At 16,384 tokens it is 16 GiB and at 30,720 tokens 56 GiB, each larger than the whole GPU.</li>
<li><b>A quick check:</b> at 8,192 tokens the run would need about {D['weights_gib']} + 2.5 × 4 + 0.3 ≈ 16 GiB. The GPU has {D['gpu_total_gib']} GiB.</li>
</ul>""")
box("Verdict and what to say",
    "<p><b>Does not hold on this setup.</b> \"All three cache types fit and fail together at every size we tried. The cache is "
    "0.14 GiB at 4,096 tokens next to 5.75 GiB of weights and 2.5 GiB of prefill working memory. What runs out is the attention "
    "score matrix, which grows with the square of the context and which no cache setting changes.\"</p>")
box("Careful",
    "<p>This is the standard attention path as it ran on this GPU. A memory-efficient attention kernel or a chunked prefill would shrink the "
    "working memory, the cache would then be a larger share of what is left, and the claim should be re-tested. We did not measure that; "
    "it is listed as next work. Also, this does not contradict Evaluation 1: there the cache per token was ten times larger.</p>", "warn")

pf, ps = D["prefix"]["favorable"], D["prefix"]["stressed"]
add(f"""<h2>6.3 Claim 3: prefix caching</h2><p><b>The claim.</b> Prefix caching makes the first token 3 to 10 times faster on multi-turn or retrieval workloads.</p>
<p><b>How we tested it.</b> Eight turns of 2,048 tokens each. In the favorable case 1,536 of the 2,048 tokens are a shared, unchanged
prefix. In the stressed case the prefix changes at its very start on every turn, as it would if the prompt began with a timestamp or
a request ID. For every turn we measure the time to first token twice: without any cache, and with the previous turn's cache reused up
to the first token that differs. We also check that the first generated token is the same both ways.</p>""")
tbl(["", ("Tokens reused per turn", "num"), ("TTFT without cache", "num"), ("TTFT with cache", "num"), ("Speedup", "num"), "Same first token"], [
    ["Favorable: stable prefix", (f"{pf['mean_reused_tokens']:,.0f}", "num"), (f"{pf['mean_ttft_no_cache_s']:.2f} s", "num"), (f"{pf['mean_ttft_cached_s']:.2f} s", "num"), (f"{pf['ttft_speedup']:.2f}×", "num"), "all 8 turns"],
    ["Stressed: changing prefix", (f"{ps['mean_reused_tokens']:,.0f}", "num"), (f"{ps['mean_ttft_no_cache_s']:.2f} s", "num"), (f"{ps['mean_ttft_cached_s']:.2f} s", "num"), (f"{ps['ttft_speedup']:.2f}×", "num"), "all 8 turns"],
], widths=[26, 16, 16, 15, 11, 16])
fig("prefix", "Time to first token with and without the prefix cache. Slide 16.", 70)
add(f"""<p class="small">Means are over turns 2 to 8. Turn 1 has nothing to reuse.</p>
<ul>
<li>With a stable prefix the model skips {pf['mean_reused_tokens']:,.0f} of 2,048 tokens and only processes the remaining 510. The best possible speedup is
therefore about 2,048 ÷ 510 ≈ 4.0×, and we measured {pf['ttft_speedup']:.2f}×. The measurement sits right at the limit.</li>
<li>That also tells you what the claim's "3–10×" requires: a 10× gain needs about 90% of the prompt to be an unchanged prefix.</li>
<li>With a changing prefix nothing can be reused, because reuse stops at the first token that differs.</li>
</ul>""")
box("Verdict and what to say",
    "<p><b>Holds only with a stable prefix.</b> \"3.9 times faster when three quarters of the prompt is an unchanged prefix, and no gain at "
    "all when the prompt changes at its start. Practical advice: keep the fixed part first and put anything that changes, such as the "
    "time or the user's question, at the end.\"</p>")

pg = D["paging"]
fa, sa = pg["favorable"], pg["stressed"]
add(f"""<h2>6.4 Claim 4: paging</h2><p><b>The claim.</b> Block-based paging cuts wasted cache memory from 60–80% to under 4%.</p>
<p><b>How we tested it.</b> This is an <b>accounting model</b>, not a GPU measurement. We take a set of sequence lengths and compute how
many token slots each allocation policy reserves. The contiguous policy reserves one slot per sequence as long as the longest sequence.
The paged policy gives each sequence whole blocks. Waste is the share of reserved slots that hold no token.</p>""")
tbl(["Sequences", ("Tokens used", "num"), ("Contiguous waste", "num"), ("16-token blocks", "num"), ("64", "num"), ("256", "num"), ("1,024", "num")], [
    [f"Favorable: {fa['num_sequences']} regular lengths (512 to 4,096)", (f"{fa['used_tokens']:,}", "num"), (f"{100 * fa['contiguous_waste']:.1f}%", "num")] +
    [(f"{100 * fa['block_size_ablation'][k]:.1f}%", "num") for k in ("16", "64", "256", "1024")],
    [f"Stressed: {sa['num_sequences']} irregular lengths (100 to 4,123)", (f"{sa['used_tokens']:,}", "num"), (f"{100 * sa['contiguous_waste']:.1f}%", "num")] +
    [(f"{100 * sa['block_size_ablation'][k]:.1f}%", "num") for k in ("16", "64", "256", "1024")],
], widths=[36, 12, 14, 12, 8, 8, 10])
fig("paging", "Reserved but unused memory on the irregular mix, by allocation policy and block size. Slide 17.", 70)
add("""<ul>
<li>Contiguous slots waste more than half the reserved memory even on regular lengths, so the "60–80%" side of the claim is in the right range (we got 53% and 63%).</li>
<li>With 16-token blocks the waste is 0.4% on the irregular mix: the claim's "under 4%" holds, and holds up to 64-token blocks (1.8%).</li>
<li>The block size is the hidden condition. Each sequence wastes on average half a block, so with 1,024-token blocks the waste climbs back to 29%.</li>
</ul>""")
box("Verdict and what to say",
    "<p><b>Holds at small block sizes.</b> \"The saving is real, but it depends on the block size. With 16-token blocks we waste "
    "0.4%, with 1,024-token blocks 29%.\" Always add that this is an accounting model of the allocation policy: we did not run vLLM or "
    "measure GPU memory for this claim.</p>")

# ── 7. Cost and system behaviour ─────────────────────────────────────────
h1(7, "The cost of quantization, and the GPU itself", brk=False)
add("<h2>7.1 Time and energy</h2>")
rows = []
for ctx in (1024, 2048, 4096):
    for dt in ("bf16", "int8", "int4"):
        e = Q[ctx][dt]
        rows.append([f"{ctx:,}", dt.upper(), num(e["prefill"]), num(e["decode"]), (f"{e['lat']:.2f} ± {e['lat_std']:.2f}", "num"),
                     ("–" if dt == "bf16" else f"+{e['lat_over_pct']:.1f}%", "num"), num(e["tps"], 1), (f"{e['energy']:.0f}", "num"),
                     ("–" if dt == "bf16" else f"+{e['energy_over_pct']:.1f}%", "num"), num(e["vram"], 3)])
tbl(["Context", "Cache", ("Prefill s", "num"), ("Decode s", "num"), ("Total s (± sd)", "num"), ("vs BF16", "num"), ("Decode tok/s", "num"),
     ("Energy J", "num"), ("vs BF16", "num"), ("Peak GiB", "num")], rows, widths=[9, 8, 9, 9, 15, 9, 11, 10, 9, 11])
add(f"""<p class="small">Three trials per cell. 32 new tokens at 1,024 and 2,048 tokens, 64 at 4,096.</p>""")
fig("overhead", "Extra latency of INT8 and INT4 compared with BF16 at the same context. Slide 14.<br>* At 1,024 tokens the BF16 cell ran on a cooler, faster GPU, so that gap is overstated (section 7.2).", 66)
add(f"""<ul>
<li><b>The extra time is in prefill and is roughly constant:</b> INT8 adds {Q[4096]['int8']['prefill_extra_s']:.2f} to {Q[1024]['int8']['prefill_extra_s']:.2f} s,
INT4 {Q[4096]['int4']['prefill_extra_s']:.2f} to {Q[1024]['int4']['prefill_extra_s']:.2f} s, at every context. Because it is roughly a fixed amount, its share shrinks as the run gets longer
(from about 20–29% at 1,024 tokens to 5–6% at 4,096).</li>
<li><b>Energy follows time:</b> +{Q[4096]['int8']['energy_over_pct']:.0f}% to +{Q[1024]['int8']['energy_over_pct']:.0f}% for INT8, +{Q[4096]['int4']['energy_over_pct']:.0f}% to +{Q[1024]['int4']['energy_over_pct']:.0f}% for INT4. The GPU draws about the same
power throughout, so a longer run uses proportionally more energy.</li>
<li><b>What it buys:</b> INT8 saves {Q[1024]['int8']['vram_saved']:.2f} to {Q[4096]['int8']['vram_saved']:.2f} GiB. On this model INT8 is safe for quality but buys almost nothing for what it costs.</li>
</ul>
<h2>7.2 The GPU changes during a run</h2>""")
T = D["thermal"]
fig("thermal", "GPU clock and temperature during the first minutes of the quality run. Slide 15.", 70)
tbl(["Same cell: BF16, 2,048 tokens", ("Prefill time", "num"), ("GPU clock in prefill", "num"), ("Temperature", "num"), ("Power", "num"), ("Samples at power cap", "num")], [
    ["Measured on a cool GPU", (f"{T['favorable']['prefill_s']:.2f} s", "num"), (f"{T['favorable']['clock']:,} MHz", "num"), (f"{T['favorable']['temp']} °C", "num"), (f"{T['favorable']['power']:.0f} W", "num"), (f"{T['favorable']['capped_pct']}%", "num")],
    ["Measured on a hot GPU", (f"{T['stressed']['prefill_s']:.2f} s", "num"), (f"{T['stressed']['clock']:,} MHz", "num"), (f"{T['stressed']['temp']} °C", "num"), (f"{T['stressed']['power']:.0f} W", "num"), (f"{T['stressed']['capped_pct']}%", "num")],
], widths=[30, 13, 17, 13, 10, 17])
add(f"""<ul>
<li>The T4 was at its power cap for {T['favorable']['capped_pct']}–{T['stressed']['capped_pct']}% of prefill samples, drawing about 67 W. Its clock can reach 1,590 MHz, but under the cap it ran
at about {T['favorable']['clock']:,} MHz cool and {T['stressed']['clock']} MHz hot.</li>
<li>The same cell took {T['favorable']['prefill_s']:.2f} s of prefill cool and {T['stressed']['prefill_s']:.2f} s hot: 18% slower, on a clock 18% lower.</li>
<li><b>Consequence for our own numbers.</b> In the quality run, the very first cell (BF16 at 1,024 tokens) was measured while the GPU was
still cool and fast. INT8 and INT4 at 1,024 tokens were measured after it had heated up. So the +20% and +29% at 1,024 tokens are
overstated. At 2,048 and 4,096 tokens all three cache types ran hot, and the overhead there (+5% to +15%) is the trustworthy range.</li>
</ul>""")
box("What to say", "<p>\"Timing differences under about 20% on this GPU need the clock data next to them. Our monitor records clock, power and "
    "temperature for every sample, which is how we caught that our own 1,024-token comparison was affected.\"</p>")

# ── 8. Inside the GPU ────────────────────────────────────────────────────
K = D["kernels"]
h1(8, "Inside the GPU: timeline and kernel counters", brk=False)
add(f"""<h2>8.1 Profiler timeline (Run 2)</h2>
<p>One INT8 generation at 2,048 tokens with 32 new tokens, recorded with the PyTorch profiler. The harness marks a <code>prefill</code>
range and a <code>decode</code> range inside the trace, so kernels can be assigned to a phase.</p>""")
rows = []
for ph in ("prefill", "decode"):
    k = K[ph]
    top = sorted(k["share"].items(), key=lambda kv: -kv[1])
    rows.append([ph.capitalize(), (f"{k['range_s']:.2f} s", "num"), (f"{k['kernel_s']:.2f} s", "num"), (f"{k['launches']:,}", "num"),
                 "; ".join(f"{name} {v:.0f}%" for name, v in top if v >= 1)])
tbl(["Phase", ("Duration", "num"), ("GPU kernels busy", "num"), ("Kernel launches", "num"), "Where the kernel time goes"], rows, widths=[10, 11, 14, 13, 52])
fig("kernels", "Share of GPU kernel time by kernel type in each phase. Slide 18.", 72)
add(f"""<ul>
<li><b>Prefill is one kind of work.</b> {K['prefill']['share']['BF16 matrix multiply (GEMM)']:.0f}% of prefill kernel time is the BF16 matrix multiply, in only
{K['prefill']['count']['BF16 matrix multiply (GEMM)']} launches. That is 36 layers × 7 linear layers per layer (four in attention, three in the feed-forward block).
The float32 matrix multiplies ({K['prefill']['count']['Float32 matrix multiply (attention)']} launches, two per layer) are the attention scores themselves.</li>
<li><b>Decode is many tiny launches.</b> {K['decode']['launches']:,} launches to produce 31 tokens, about 2,300 per token. With one new token per step, the
linear layers become matrix-vector multiplies (GEMV).</li>
<li><b>In decode the GPU is waiting more than half the time.</b> Kernels were busy for {K['decode']['kernel_s']:.1f} s of the {K['decode']['range_s']:.1f} s. The rest is the gap
between launches: Python and framework overhead for each small step.</li>
</ul>
<h2>8.2 Nsight Compute counters (Run 3)</h2>
<p>Nsight Compute ran on Colab and profiled 15 kernel launches of the matrix-multiply kernels, for INT8 at 2,048 tokens.</p>""")
tbl(["Kernel", ("Launches", "num"), ("Warps active", "num"), ("Registers per thread", "num"), ("Memory throughput", "num"), ("L1 hit rate", "num")], [
    ["BF16 matrix multiply<br><span class='mono'>magma_sgemmEx_kernel&lt;float, bfloat16, bfloat16&gt;</span>", ("13", "num"), ("34–50%", "num"), ("110", "num"), ("5–18%", "num"), ("1–7%", "num")],
    ["Float32 matrix multiply<br><span class='mono'>volta_sgemm_128x64</span>", ("2", "num"), ("46–50%", "num"), ("122", "num"), ("17–31%", "num"), ("under 1%", "num")],
], widths=[40, 10, 13, 13, 14, 10])
add("""<p class="small">Warps active and memory throughput are percentages of the kernel's sustained peak.</p>
<ul>
<li><b>Warps active</b> is how many of the GPU's thread groups were running, as a share of the maximum. Under 50% means the kernel is
not filling the GPU's cores.</li>
<li><b>Memory throughput</b> of 5–18% means the kernel is far from the limit of how fast the GPU can move data. So the BF16 multiply is
limited by computation, not by memory bandwidth.</li>
<li><b>The kernel name matters.</b> The BF16 multiply runs as a generic templated kernel, not one of the tuned half-precision kernels.
The T4 is an older GPU generation, and BF16 is not a format it is tuned for. This is why "FP16 weights on the T4" is on our list of
next steps: it may run a faster kernel. We have not measured it.</li>
</ul>""")
box("Careful",
    "<p>All 15 profiled launches are from the <b>prefill</b> stage. The file named <code>ncu/decode_int8.csv</code> also holds prefill "
    "kernels: the command skips only 8 launches, and prefill has thousands. A decode-only profile needs the phase markers as a filter, which "
    "is future work. So say \"kernel counters for prefill\", never \"for decode\".</p>", "warn")

# ── 9. What we fixed ─────────────────────────────────────────────────────
h1(9, "We stress-tested our own harness first", brk=False)
F = D["fix"]
add(f"""<p>Before trusting any result we reviewed the harness itself, and found problems that would have made several results wrong. This is
slide 20, and it is a strength of the work, not a weakness: say it with confidence.</p>""")
tbl(["Area", "What was wrong", "What it does now"], [
    ["Timing", f"To mark the prefill phase, every measured call ran prefill twice. A cell that takes {F['after']['lat']:.2f} s was reported as {F['before']['lat']:.2f} s, "
     f"and {F['after']['tps']:.1f} tokens/s as {F['before']['tps']:.1f}.", "Prefill and decode are marked inside a single generation."],
    ["Token count", "A run could stop early at the end-of-sequence token, so cache types generated different numbers of tokens.", "Every run generates exactly the requested number."],
    ["Quality scoring", "Only a late needle was used. The newest 128 tokens are never quantized, so that needle never touched quantized entries: the test could not fail.", "Needle early, in the middle and late, with a column for each."],
    ["Favorable vs stressed", "Raw averages were compared, which mostly showed that longer contexts are slower.", "Each cell is compared with BF16 at the same context and batch."],
    ["Prefix caching", "No cache was actually reused between turns, so the vector measured nothing.", "Real reuse up to the first differing token, checked against the uncached answer."],
    ["Paging", "Paged blocks were compared with a perfect allocator, so paging always looked worse.", "Compared with a max-length slot per sequence, plus a block-size study."],
    ["Failure prompts", "The prompts were written to a file but never run.", "Each prompt is run with all three cache types and scored."],
    ["Throttling", "Every monitor sample was counted as throttled, because the text \"Not Active\" matched the search pattern.", "Read from the GPU's throttle-reason bits."],
    ["Memory split", "Memory was read after it had been freed, so the split showed zeros.", "Uses the allocator's peak."],
], widths=[16, 48, 36])
add("""<p>There were also plain bugs that stopped the code from running at all (leftover merge text in two files, a duplicated argument, an
unquoted shell pattern, a deadlock in the monitor). The full list is in <code>CHANGES.md</code>. Every number in the deck was measured
after these fixes.</p>""")

# ── 10. Limits ───────────────────────────────────────────────────────────
h1(10, "Limits: what these results do not show", brk=False)
tbl(["Limit", "What it means for what you can say"], [
    ["One model, one GPU, one quantizer backend", "Say \"on Qwen2.5-3B on a T4 with the HQQ backend\". Do not generalise to all models or all quantizers."],
    ["Eight failure prompts, substring scoring", "The INT8 result (identical text on 8 of 8) is strong. The INT4 result is a large effect, not a precise rate. Substring matching is lenient: it can mark a garbled answer correct."],
    ["Timing at 1,024 tokens", "The BF16 cell ran on a cooler, faster GPU. Quote the 2,048 and 4,096-token overheads (+5% to +15%) as the reliable ones."],
    ["Memory run: one trial, no warmup", "Use it for memory and fit or fail only. Do not quote its latencies."],
    ["Standard attention path only", "The memory wall is the attention score matrix as it ran here. Memory-efficient attention was not measured."],
    ["Kernel counters cover prefill only", "15 launches, all in prefill."],
    ["Paging is an accounting model", "No serving engine was run and no GPU memory was measured for claim 4."],
    ["Prefix caching used BF16 only", "We did not combine prefix caching with a quantized cache."],
    ["Monitor phase labels in the quality run", "In those result files, needle scoring is tagged <code>idle</code>, so \"idle\" power there (about 65 W) includes scoring. The code now tags it <code>quality</code> for future runs."],
], widths=[34, 66])
add("""<p><b>Next steps we name on slide 21:</b> decode-only kernel counters, using the phase markers as a filter; memory-efficient attention
or chunked prefill, then a re-test of the memory claim; FP16 weights on the T4; a large-cache model in the same harness, to reproduce the
Evaluation 1 crossover next to these results; the Quanto backend, and more prompts.</p>""")

# ── 11. Slide by slide ───────────────────────────────────────────────────
h1(11, "Presenting: slide by slide")
add("""<p>The deck has 22 slides. The right-hand column is a pace for a 10-minute slot (the times add up to exactly 10 minutes); if you have
longer, spend the extra time on slides 9 to 13 and 19. If you are short of time, slides 5, 7, 11, 17 and 18 can be shown for a few seconds each.</p>""")
tbl(["#", "Slide", "The point to make", ("Time", "num")], [
    ["1", "Title", "We re-test published KV-cache claims under realistic conditions.", ("0:10", "num")],
    ["2", "Recap of Evaluation 1", "We found crossovers on three setups and promised three things: prefill/decode split, another architecture, energy. All three are delivered.", ("0:30", "num")],
    ["3", "The question", "Published numbers come from favorable conditions. Serving looks different: long contexts, hard prompts, changing prefixes, irregular lengths.", ("0:30", "num")],
    ["4", "Four claims", "Name the four claims and the two condition sets for each. One harness, one GPU, so results are comparable.", ("0:30", "num")],
    ["5", "What we added", "Eight additions on top of the Evaluation 1 sweep. Do not read them all; point at stress vectors, scored prompts and the monitor.", ("0:15", "num")],
    ["6", "How one cell is measured", "Warmup, three trials, quality, save. Prefill and decode are separated, and the GPU is watched throughout.", ("0:25", "num")],
    ["7", "Three runs", "What changed, when and in which kernels, and why.", ("0:15", "num")],
    ["8", "Setup and formula", "T4, Qwen2.5-3B. 36,864 bytes per token against 393,216 for Phi-3-mini: a tenth of the cache. That is the stress on the memory claim.", ("0:35", "num")],
    ["9", "Claim 1: quality", "INT8 matches BF16 at every length. INT4 loses 0.15 to 0.33 points at every needle position.", ("0:35", "num")],
    ["10", "Failure prompts", "Show two rows: the exact code and the JSON. INT8 identical on 8 of 8, INT4 on 1.", ("0:35", "num")],
    ["11", "Configuration check", "We tried the quantizer setting the documentation recommends. Same result.", ("0:15", "num")],
    ["12", "Claim 2: memory", "Read one row: at 6,144 tokens all fit, at 8,192 all fail. No crossover anywhere.", ("0:30", "num")],
    ["13", "Why", "Weights 5.75, working memory 2.5, cache 0.14 GiB. The failing allocation is 4 GiB for every cache type: the attention score matrix.", ("0:45", "num")],
    ["14", "The cost", "0.5 to 0.8 s more prefill and 5–15% more time and energy, for 0.02 to 0.06 GiB saved.", ("0:30", "num")],
    ["15", "System behaviour", "The GPU sits at its power cap and slows as it heats: the same run is 18% slower hot. This affects our 1,024-token comparison.", ("0:30", "num")],
    ["16", "Claim 3: prefix caching", "3.9× with a stable prefix, 1.0× when the prompt changes at its start.", ("0:30", "num")],
    ["17", "Claim 4: paging", "63% waste to 0.4% with small blocks, 29% with large ones. It is an accounting model.", ("0:25", "num")],
    ["18", "Timeline and kernel counters", "81% of prefill is one BF16 multiply kernel running at under half occupancy. Decode is 72,000 small launches.", ("0:30", "num")],
    ["19", "At a glance", "No claim holds unconditionally. Read the verdict column. Evaluation 1 and 2 agree: the benefit scales with cache per token.", ("0:40", "num")],
    ["20", "Validity", "We found and fixed measurement problems in our own harness first. One example: 5.21 s reported for a 2.98 s run.", ("0:30", "num")],
    ["21", "Limits and next steps", "One model, one GPU, one backend. Next: decode counters, memory-efficient attention, FP16, a large-cache model.", ("0:25", "num")],
    ["22", "Closing", "A claim is only as strong as the conditions it was measured under.", ("0:10", "num")],
], widths=[4, 20, 69, 7], cls="tight")


# ── 12. Q&A ──────────────────────────────────────────────────────────────
h1(12, "Questions you may get")
QA = [
    ("Evaluation 1 found a crossover. Now you say there is none. Which is right?",
     "Both. The memory benefit is proportional to the cache size. Phi-3-mini stores 393,216 bytes per token, so at 3,072 tokens and batch 2 its "
     "BF16 cache is about 2.25 GiB and INT8 frees over 1 GiB, enough to move the limit. Qwen2.5-3B stores 36,864 bytes per token, so its cache "
     "at 4,096 tokens is 0.14 GiB and there is almost nothing to free."),
    ("Why did you choose this model?",
     "It was on our Evaluation 1 roadmap as the next architecture, it fits a free T4, and it uses grouped-query attention, which most current "
     "models use. Its small cache is the condition where the memory claim is weakest."),
    ("Why does INT4 fail so badly when papers report good results at 4 bits or fewer?",
     "Those papers use their own quantization schemes. We tested the quantized cache as it ships in Hugging Face Transformers with the HQQ "
     "backend, in its default setting and in the setting the documentation recommends. On this model INT4 failed in both. One possible reason "
     "is that with only 2 key/value heads, each stored vector serves 8 attention heads, so an error in it spreads further. That is a "
     "hypothesis; we did not test it."),
    ("Why is the BF16 needle score 0.963 and not 1.0?",
     "With the needle early in the context, BF16 misses one of the nine questions (8 of 9). INT8 misses the same one. Middle and late are 9 of 9."),
    ("The stressed quality run uses hard needles, yet BF16 scores 1.0. Was it harder?",
     "The hard set is the two multi-word and two calculation questions. BF16 and INT8 answered all 12 at 4,096 tokens. INT4 answered 8 of 12. "
     "So the stress did separate INT4 from the others, while the base model handled it."),
    ("What exactly ran out of memory at 8,192 tokens?",
     "A single allocation of 4 GiB, identical for BF16, INT8 and INT4. Its size is batch × 16 heads × 8,192 × 8,192 × 4 bytes: the attention score "
     "matrix built during prefill. With the 5.75 GiB of weights and the other working memory, the run needs about 16 GiB and the GPU has 14.56."),
    ("Would FlashAttention or a memory-efficient attention fix it?",
     "It should reduce the working memory, because it avoids building the full score matrix. Then the cache would be a larger share of memory "
     "and the claim might partly recover. We did not measure it, and it is the first item in our next steps."),
    ("Why does batch 2 fit at 4,096 tokens but not at 6,144?",
     "Working memory scales with batch × context². At 4,096 tokens and batch 2 the peak was 11.0 GiB. At 6,144 tokens batch 1 already uses "
     "5.5 GiB of working memory; doubling that for batch 2 plus the weights is about 17 GiB."),
    ("How do you measure energy? Is it accurate?",
     "From the GPU's own total-energy counter, read before and after each full run. It covers the GPU only. It is consistent for comparing "
     "cache types on the same GPU; it is not a wall-socket measurement."),
    ("Where does the extra time for INT8 and INT4 come from?",
     "It appears in prefill: 0.5 to 0.8 seconds at every context length. Quantizing the cache entries and converting them back is extra "
     "work. Decode speed is nearly the same. We did not break the extra prefill time down further."),
    ("The overhead falls from 20% to 5% as context grows. Does quantization get cheaper?",
     "The absolute cost stays about the same; the run gets longer, so the share shrinks. Also, the 20% and 29% at 1,024 tokens are overstated "
     "because the BF16 cell there ran on a cooler, faster GPU."),
    ("Is the GPU throttling a problem with Colab?",
     "No, it is normal for a T4. The card is limited to about 70 W and lowers its clock to stay under that, more so when hot. The point is that "
     "it changes timing by up to about 18%, so small timing differences need the clock data beside them."),
    ("Is 3.89× for prefix caching a good result?",
     "It is the expected one. Three quarters of the prompt is reused, so at best the model does a quarter of the work: about 4×. A 10× speedup "
     "needs about 90% of the prompt to be an unchanged prefix."),
    ("Why exactly zero reuse in the stressed case?",
     "Reuse works from the start of the prompt up to the first token that differs. In the stressed case the first tokens differ on every turn, "
     "as with a timestamp at the top, so the common prefix has length zero."),
    ("Is the paging result a real measurement?",
     "No. It is arithmetic on sequence lengths that models the two allocation policies. It shows how the waste depends on block size and on how "
     "irregular the lengths are. It does not run a serving engine."),
    ("How many trials? How stable are the numbers?",
     "Three trials after one warmup for the quality and prefix runs; the standard deviation of total latency is 0.05 to 0.3 s. The memory run "
     "used one trial, which is enough for fit or fail and peak memory."),
    ("Did Nsight Compute work on Colab? What did it show?",
     "Yes. It profiled 15 launches of the matrix-multiply kernels during prefill. The BF16 multiply runs at 34–50% of peak occupancy and uses "
     "5–18% of peak memory throughput, so it is limited by computation and is not filling the GPU."),
    ("Why BF16 weights on a T4?",
     "For continuity with Evaluation 1. The profiler shows the cost: BF16 multiplies run as a generic kernel on this GPU. Trying FP16 weights "
     "is a listed next step."),
    ("What did you change in the code since Evaluation 1?",
     "The Evaluation 1 sweep is still the core. We added stress vectors, scored failure prompts, like-for-like comparison, a real prefix-cache "
     "probe, paging accounting, a phase-aware system monitor, a profiler export and an Nsight Compute helper, and we fixed the measurement "
     "problems listed on slide 20."),
    ("What would you recommend to someone deploying this model?",
     "Keep the cache in BF16: quantizing it saves under 0.2 GiB and costs time. If a quantized cache is needed on a larger-cache model, INT8 is "
     "the safe choice; validate INT4 on your own prompts first. Use prefix caching with the fixed text first. Use small blocks for paging."),
    ("Is eight prompts enough to conclude anything?",
     "For INT8, identical text on all eight is strong evidence that it does not change the output. For INT4 the effect is large, not marginal: "
     "seven of eight outputs changed, several into text that is not a sentence. We do not claim a precise failure rate."),
]
for q, a in QA:
    add(f'<div class="qa"><div class="q">{esc(q)}</div><p class="a">{a}</p></div>')

# ── 13. Reproduce ────────────────────────────────────────────────────────
h1(13, "Reproducing the results", brk=False)
add("""<p>The step-by-step runbook, including the Colab cells and notes for other GPUs, is in <code>docs/SESSION_RECORD.md</code>.
The table below is the short version: which command produced which result files (all under <code>eval2_results/</code>).</p>""")
tbl(["Result files", "Command"], [
    ["<code>quant_quality_claim_*</code>", "<code>python stress_runner.py --vector quant_quality_claim --real --stressed-contexts 4096,8192 --stressed-batch-sizes 1</code>"],
    ["<code>memory_crossover_claim_*</code>", "<code>python stress_runner.py --vector memory_crossover_claim --real --trials 1 --warmup 0 --max-new-tokens 16 --stressed-contexts 4096,6144,16384,30720 --stressed-batch-sizes 1,2</code>"],
    ["<code>prefix_caching_claim_*</code>", "<code>python stress_runner.py --vector prefix_caching_claim --real</code>"],
    ["<code>paged_attention_claim_summary.json</code>", "<code>python paged_experiment.py</code>"],
    ["<code>prompt_results.csv</code>, <code>prompt_scores.json</code>", "<code>python prompt_eval.py --failure-prompts --out results</code>"],
    ["<code>axis1/</code>", "<code>python axis_check.py</code>"],
    ["<code>profiler/kernel_summary.json</code>", "<code>python profiler_export.py --dtype int8 --context 2048 --max-new 32</code>, then summarised"],
    ["<code>ncu/</code>", "<code>kvstress_api.run_ncu_separately()</code>"],
    ["<code>vram_split.json</code>", "<code>runtime.vram_split(context_len=4096, dtype=\"bf16\")</code>"],
    ["<code>report_t4_Qwen25-3B-Instruct/</code>", "<code>python report.py --dtypes bf16,int8 --contexts 1024 --n-trials 1 --max-new-tokens 16</code>"],
    ["<code>why_assessment.md</code>, <code>*_deltas.png</code>, <code>dashboard.html</code>", "<code>python assess_why.py results</code>, <code>python visualize_deltas.py results</code>, <code>python dashboard.py</code>"],
], widths=[32, 68])
add("""<h2>Where things are in the code</h2>""")
tbl(["File", "What it does"], [
    ["<code>stress_runner.py</code>", "Runs one stress vector, favorable then stressed, with the monitor attached."],
    ["<code>vectors.py</code>", "The four claim definitions."],
    ["<code>sweep.py</code>", "Measures one cell: warmup, trials, quality, CSV row."],
    ["<code>runtime.py</code>", "Loads the model, runs a generation, marks prefill and decode."],
    ["<code>quality.py</code>, <code>perplexity.py</code>", "Needle test and perplexity."],
    ["<code>prompt_eval.py</code>, <code>failure_prompts.py</code>", "Runs and scores the failure prompts."],
    ["<code>axis_check.py</code>", "Repeats the failure prompts with the other HQQ axis."],
    ["<code>prefix_stress.py</code>", "Prefix-cache probe."],
    ["<code>paged_accounting.py</code>, <code>paged_experiment.py</code>", "Paging model and its experiment."],
    ["<code>background_monitor.py</code>, <code>system_monitor.py</code>", "GPU sampling and phase tags."],
    ["<code>profiler_export.py</code>, <code>ncu_profile.py</code>", "Timeline trace and Nsight Compute commands."],
    ["<code>claim_compare.py</code>, <code>assess_why.py</code>, <code>dashboard.py</code>", "Like-for-like comparison, written assessment, HTML dashboard."],
    ["<code>kvstress.py</code>, <code>kvstress_api.py</code>", "One-command and notebook entry points."],
    ["<code>report.py</code>, <code>feasibility.py</code>", "The Evaluation 1 feasibility report, unchanged."],
], widths=[40, 60])

# ── 14. Glossary ─────────────────────────────────────────────────────────
h1(14, "Glossary", brk=False)
tbl(["Term", "Meaning"], [
    ["BF16", "bfloat16, a 16-bit floating-point format. The default for weights and cache here."],
    ["INT8, INT4", "Cache entries stored in 8 or 4 bits."],
    ["KV cache", "Stored keys and values of all earlier tokens, per layer, so they are not recomputed at each step."],
    ["GQA", "Grouped-query attention: several attention heads share one key/value head, which shrinks the cache."],
    ["HQQ", "Half-Quadratic Quantization, the quantizer used as the backend of the Hugging Face quantized cache."],
    ["Residual length", "Number of newest tokens kept unquantized in the quantized cache (128)."],
    ["Prefill", "The first forward pass over the whole prompt."],
    ["Decode", "Generating tokens one at a time after prefill."],
    ["TTFT", "Time to first token."],
    ["NIAH", "Needle in a haystack: a retrieval test with one fact hidden in filler text."],
    ["Perplexity", "How well the model predicts a text; lower is better."],
    ["Crossover", "The context and batch size where BF16 runs out of memory and a quantized cache still fits."],
    ["Stress vector", "One claim with its favorable and stressed conditions."],
    ["Cell", "One cache type at one context length and batch size."],
    ["OOM", "Out of memory."],
    ["GiB", "1,024³ bytes. The harness labels these values \"GB\"."],
    ["Prefix caching", "Reusing the cache of an earlier request for the shared beginning of a new one."],
    ["PagedAttention", "Allocating the cache in fixed-size blocks instead of one contiguous slot per sequence (vLLM)."],
    ["Kernel", "A program launched on the GPU."],
    ["GEMM, GEMV", "Matrix-matrix and matrix-vector multiply."],
    ["Warps active", "Share of the GPU's thread groups that were running; a measure of occupancy."],
    ["NVML", "NVIDIA's library for reading GPU power, temperature, clock and energy."],
    ["NVTX", "NVIDIA's markers for naming ranges of work so profilers can show them."],
    ["Nsight Compute (ncu)", "NVIDIA's kernel-level profiler."],
    ["Power cap", "The limit on the power a GPU may draw; the GPU lowers its clock to stay under it."],
], widths=[24, 76])


def build():
    body = "".join(parts)

    def render(toc_html):
        OUT_HTML.write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body.replace("<!--TOC-->", toc_html)}</body></html>')
        from playwright.sync_api import sync_playwright
        footer = ('<div style="width:100%;padding:0 17mm;font-family:Inter,sans-serif;font-size:7.5pt;color:#9aa1ad;display:flex;justify-content:space-between">'
                  '<span>kv-cache-quant-harness · Evaluation 2 · Understanding Guide</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>')
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
            page = b.new_page()
            page.goto(f"file://{OUT_HTML}")
            page.wait_for_load_state("networkidle")
            page.pdf(path=OUT_PDF, format="A4", print_background=True, prefer_css_page_size=True, display_header_footer=True,
                     header_template="<span></span>", footer_template=footer)
            b.close()

    def toc_html(pages):
        return '<table class="toc">' + "".join(
            f'<tr><td class="n">{n_}</td><td>{t}</td><td class="p">{pages.get(n_, "")}</td></tr>' for n_, t in toc) + "</table>"

    render(toc_html({}))
    npages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", OUT_PDF], capture_output=True, text=True).stdout).group(1))
    pages = {}
    for p in range(3, npages + 1):
        txt = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), OUT_PDF, "-"], capture_output=True, text=True).stdout
        flat = " ".join(txt.split())
        for n_, t in toc:
            plain = " ".join(html.unescape(re.sub(r"<[^>]+>", "", t)).split())
            if n_ not in pages and (flat.startswith(f"{n_} {plain}") or f" {n_} {plain} " in flat):
                pages[n_] = p
    render(toc_html(pages))
    print("pages:", npages, "| toc:", pages, "| missing:", [n_ for n_, _ in toc if n_ not in pages])


if __name__ == "__main__":
    build()
