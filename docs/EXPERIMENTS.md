# Hands-on Experiments — kv-cache-quant-harness

Purpose of the harness: show the **optimization** under favorable conditions and the **hidden tradeoff** under stress.

All commands assume you are in the project root.

---

## Experiment 1 — Quantization quality cliff

**Purpose:** Show that INT4/INT8 quality claims hold on easy prompts and break on hard ones.

**What it highlights:** Optimization (memory) vs hidden tradeoff (quality).

**Run:**
```python
from failure_prompts import get_local_prompt_strings
from kvstress_api import run_kv_cache_quant_harness

run_kv_cache_quant_harness(
    model="Qwen/Qwen2.5-3B-Instruct",
    prompts=get_local_prompt_strings(6),
    run_ncu=False,
)
```

**Where to look:**
- `results/kv-cache-quant-harness_*/baseline/quant_quality_claim_*.csv`
- `results/.../baseline/why_assessment.md` (after `python assess_why.py .../baseline`)
- `results/.../baseline/*_deltas.png`

**Expect:** BF16/INT8 correct on retrieval prompts; INT4 fails on precision or late needle.

---

## Experiment 2 — Length accumulation

**Purpose:** Show error and cost grow with context length.

**What it highlights:** Short-context papers hide long-context cost.

**Run:**
```python
run_kv_cache_quant_harness()   # built-in vectors include length sweep
```

**Where to look:**
- `memory_crossover_claim_favorable.csv` vs `_stressed.csv`
- Columns: `context`, `peak_vram_gb`, `latency_s`, `quality_score`

**Expect:** VRAM and latency rise with context; quality drops later for INT4.

---

## Experiment 3 — Position sensitivity

**Purpose:** Show primacy vs recency under quantization.

**What it highlights:** Needle position changes failure rate.

**Run:**
```python
from failure_prompts import get_local_prompt_strings
run_kv_cache_quant_harness(
    model="Qwen/Qwen2.5-3B-Instruct",
    prompts=get_local_prompt_strings(category="retrieval"),
    run_ncu=False,
)
```

**Where to look:**
- Prompts used: `prompts_used.txt`
- Per-prompt quality in the baseline CSVs / assessment

**Expect:** End or mid needle fails first at INT4; start may still pass.

---

## Experiment 4 — System behavior under stress

**Purpose:** Tie latency/energy changes to power, util, throttle.

**What it highlights:** Hidden system cost, not just model quality.

**Run:**
```python
run_kv_cache_quant_harness(
    model="Qwen/Qwen2.5-3B-Instruct",
    prompts=get_local_prompt_strings(4),
    run_ncu=False,
)
```

**Where to look:**
- `baseline/monitor/*_samples.csv` (power_w, gpu_util, throttle)
- `baseline/monitor/*_commentary.log`
- After organize: `baseline_organized/plots/*_samples.png`
- `baseline_organized/dashboard.html`

**Expect:** Higher power during prefill; throttle only if the GPU is pushed.

---

## Experiment 5 — PagedAttention accounting

**Purpose:** Show fragmentation claim without a full serving stack.

**What it highlights:** Irregular lengths waste memory; fixed blocks do not.

**Run:**
```bash
python paged_experiment.py
```

**Where to look:**
- Console output (continuous vs paged tokens, fragmentation %)
- `results/paged_attention_claim_summary.json`

**Expect:** Stressed (irregular) lengths show high continuous waste; paged stays efficient.

---

## Experiment 6 (optional) — Kernel “why” with ncu

**Purpose:** Explain bandwidth / occupancy behind the latency.

**Run:**
```python
run_kv_cache_quant_harness(run_ncu=True)
```

**Where to look:**
- `ncu/prefill_int8.csv`, `ncu/decode_int8.csv` (if ncu installed)
- `ncu_commands.txt` if ncu was unavailable

**Expect:** Decode more bandwidth-bound; INT4 moves fewer bytes.

---

## VRAM split (included in every real run)

**Purpose:** Show how VRAM is divided in practice (weights vs KV/activations vs reserved waste).

**Where to look:**
- `results/kv-cache-quant-harness_*/vram_split.json`

**Fields:** `weights_mb`, `prefill_delta_mb`, `decode_delta_mb`, `reserved_unused_mb`, `inactive_split_mb`

---

```bash
python assess_why.py results/kv-cache-quant-harness_*/baseline
python visualize_deltas.py results/kv-cache-quant-harness_*/baseline
python organize_and_dashboard.py results/kv-cache-quant-harness_*/baseline
```

Open `baseline_organized/dashboard.html` for the presentation view.

---

## Theory vs practice

Numbers in papers are often from favorable, controlled runs.  
On real hardware you will also see:

- Different kernel fusion and launch overhead
- Power and thermal throttle
- Allocator fragmentation
- Prompt-dependent quality cliffs

The harness measures the practical behavior. Treat paper numbers as the favorable baseline and your stressed runs as the practical correction.
