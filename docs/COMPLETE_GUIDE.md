# kvstress — Complete Technical Documentation

**A stress harness that re-evaluates published KV-cache optimization claims under realistic conditions and explains the trade-offs.**

Version: Evaluation 2 ready  
License: MIT

---

## 1. Purpose and core idea

Published KV-cache papers and blogs typically report results under favorable conditions (short context, easy prompts, uniform lengths, single request).  
kvstress deliberately contrasts those conditions with stressed, realistic ones and records:

- User-visible metrics (latency, VRAM, energy, quality)
- System symptoms (power, clocks, utilization)
- Phase alignment (prefill vs decode)
- Optional kernel-level counters (occupancy, cache, DRAM)

The goal is to show **where a claim holds and where it breaks**, and to give evidence for the “why”.

---

## 2. What the harness covers

| Aspect | Covered by | How it helps |
|--------|------------|--------------|
| Memory capacity & crossover | Sweep + `memory_crossover_claim` | Shows when INT8/INT4 becomes necessary |
| Quality under quantization | NIAH + perplexity + failure prompts | Exposes accuracy drops hidden by short tests |
| Fragmentation | `paged_attention_claim` (irregular lengths) | Makes PagedAttention-style savings visible |
| Prefix / multi-turn | `prefix_caching_claim` | Measures recompute vs reuse |
| System-level behavior | Background monitor (NVML) | Correlates power/clock changes with phases |
| Phase structure | NVTX ranges | Labels prefill vs decode on timelines |
| Kernel “why” | Paced ncu + PyTorch profiler | Occupancy, registers, cache, fusion effects |
| Reproducibility | Unique run folders + meta.json | Every experiment is self-contained |
| Open-source readiness | MIT license + citations | Safe to publish and cite |

---

## 3. Architecture (incremental)

Original Eval-1 core is untouched. All new capability lives in additional modules:

- `kvstress.py` / `kvstress_api.py` — single entry point
- `vectors.py` — favorable vs stressed definitions
- `failure_prompts.py` — diverse adversarial prompts
- `ruler_loader.py` — optional RULER samples
- `background_monitor.py` — system sampling
- `profiler_export.py` — NVTX + Chrome trace
- `ncu_profile.py` / `paired_profile.py` — paced deep counters
- `dashboard.py` — comparison charts
- `paged_experiment.py` — fragmentation accounting

---

## 4. Feature-by-feature

### 4.1 Stress vectors
**What it does:** Runs the same claim under two condition sets.  
**Favorable:** short context, uniform lengths, easy prompts (paper-like).  
**Stressed:** longer context, irregular lengths, hard prompts.  
**Helps:** Directly shows whether a published claim survives realistic conditions.

### 4.2 Failure-oriented prompts
**What it does:** Supplies diverse prompts (retrieval position, multi-hop, numeric precision, coreference, format, instruction).  
**Helps:** Surfaces failure points quickly instead of relying on a single pattern.

### 4.3 RULER loader (optional)
**What it does:** Pulls a small subset of the NVIDIA RULER benchmark (multi-key, variable tracking, QA).  
**Helps:** Adds a standard, citable long-context pressure test.  
**Reference:** Hsieh et al., 2024, arXiv:2404.06654.

### 4.4 Background system monitor
**What it does:** Samples GPU utilization, power, temperature, SM/memory clocks in a background thread and writes CSV + commentary log.  
**Helps:** Links user-visible latency changes to system behavior (e.g., power spike during prefill).

### 4.5 NVTX phase markers
**What it does:** Inserts named ranges (`prefill`, `decode`) visible in Nsight Systems, Nsight Compute, and PyTorch traces.  
**Helps:** Makes timelines readable and aligns kernel data with phases.

### 4.6 PyTorch profiler export
**What it does:** Writes a Chrome trace (`trace.json`) of every kernel and launch gap.  
**Helps:** Answers “which kernels ran and how long” without full ncu overhead.

### 4.7 Paced ncu helper
**What it does:** Generates ready-to-run Nsight Compute commands for prefill or decode.  
**Helps:** Provides the deep “why” (SM active %, registers, L1/L2, DRAM throughput).  
**Note:** Run separately; do not compare its latency numbers to the baseline.

### 4.8 Dashboard
**What it does:** HTML report with bar charts (favorable vs stressed) and line charts over context length.  
**Helps:** Immediate visual for presentations and faculty review.

### 4.11 CUDA memory stats snapshot
**What it does:** Calls `torch.cuda.memory_stats()` before and after generation.  
**Helps:** Shows allocated vs reserved VRAM, peak, OOM retries, and inactive splits — direct evidence of KV-cache pressure and fragmentation.  
**OS concept:** Allocator accounting (similar to `/proc` memory stats).  

```python
from runtime import generate_with_events_and_memory
print(generate_with_events_and_memory(model, tok, 1024, "int8"))
```

### Related CUDA infrastructure (not yet wired, available if needed)
| Facility | Purpose | Overhead |
|----------|---------|----------|
| CUPTI Activity API | Full kernel + memcpy + alloc trace | Low–medium |
| `torch.cuda.memory._record_memory_history()` | Allocation stack traces | Medium |
| PyTorch profiler `profile_memory=True` | Per-op memory timeline | Medium |
| CUPTI Event/Metric API | Hardware counters (ncu-like) | High |

---

## Improvement log

| Date | Change | OS / systems concept |
|------|--------|----------------------|
| Eval 2 | Background monitor thread + lock + stop event | Concurrency, mutual exclusion |
| Eval 2 | NVTX phase markers | Named ranges for tracing |
| Eval 2 | CUDA events for TTFT/ITL | Event-based GPU synchronization |
| Eval 2 | `torch.cuda.memory_stats()` snapshots | Allocator accounting |
| Eval 2 | Reduced monitor commentary (only phase + throttle) | Less IO, cleaner logs |
**What it does:** Prerequisite check, unique folder (`kvstress_YYYYMMDD_HHMMSS_<id>`), baseline + profiler + ncu commands, assessment template.  
**Helps:** One call from Jupyter/Colab; every run is self-contained and labeled.

---

## 5. API parameters (`run_kv_cache_quant_harness`)

```python
from kvstress_api import run_kv_cache_quant_harness

run_kv_cache_quant_harness(
    model="Qwen/Qwen2.5-3B-Instruct",   # HF Hub id or local folder
    prompt="Explain KV cache.",         # single string
    prompts=["p1", "p2"],               # list of strings
    prompt_file="prompts.txt",          # one prompt per line
    prompt_dir="my_prompts/",           # folder of .txt/.jsonl
    dry_run=False,                      # True = synthetic, no GPU work
    run_ncu=True,                       # separate ncu pass after baseline
    interactive=False,                  # kept for compatibility
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | `Qwen/Qwen2.5-3B-Instruct` | Any HF causal LM id **or** local path (`/path/to/model`) |
| `prompt` | str | None | Single prompt |
| `prompts` | list[str] | None | Multiple prompts |
| `prompt_file` | str | None | Text file, one prompt per line |
| `prompt_dir` | str | None | Directory of `.txt` / `.jsonl` files |
| `dry_run` | bool | False | Skip real GPU work |
| `run_ncu` | bool | True | Run separate ncu pass (install attempted if missing) |
| `interactive` | bool | False | Unused (installs are automatic) |

### Local / custom HF model
```python
run_kv_cache_quant_harness(
    model="/path/to/my-custom-model",   # must contain config.json + weights
    prompt="Your prompt here",
)
```
If the model needs `trust_remote_code=True`, load it manually and use the helpers in `runtime.py`.

### What is recorded
- `model_used.txt` — model id or path  
- `prompts_used.txt` — every prompt that was supplied  
- `baseline/`, `ncu/`, `dashboard.html`, `assessment.md`

---

### 5.1 Prerequisites
```bash
pip install torch transformers pandas matplotlib datasets
# optional
pip install pynvml
```

### 5.2 Quick real run (recommended for Evaluation 2)
```bash
# On a T4 or L4
python kvstress.py --vector quant_quality_claim --real --dashboard
```
or in a notebook:
```python
from kvstress_api import kvstress_run
kvstress_run(interactive=False, dry_run=False)
```

### 5.3 Three-run workflow (ncu is mandatory for the deep view)
```bash
# Run 1 — Baseline (what the user sees)
python kvstress.py --vector quant_quality_claim --real --dashboard

# Run 2 — Timeline + NVTX
python profiler_export.py --dtype int8 --context 2048 --max-new 32

# Run 3 — Deep counters with ncu (mandatory)
python ncu_profile.py --phase prefill --dtype int8
python ncu_profile.py --phase decode --dtype int8
# Execute the printed ncu commands. This step is required for the “why”.
```

### 5.4 Using RULER prompts
```python
from ruler_loader import get_ruler_prompts
prompts = get_ruler_prompts(max_samples=6)
# pass individual prompts to kvstress_run(prompt=...)
```

### 5.5 Output layout
```
results/kvstress_YYYYMMDD_HHMMSS_<id>/
  baseline/          # CSVs, summaries
  profiler/          # trace.json
  ncu_commands.txt
  monitor/           # samples.csv + commentary.log
  assessment.md
  dashboard.html
  meta.json
```

---

## 6. References and resources

- RULER: Hsieh et al., “RULER: What’s the Real Context Size of Your Long-Context Language Models?”, arXiv:2404.06654, 2024.  
  Code: https://github.com/NVIDIA/RULER
- PagedAttention / vLLM: Kwon et al., 2023.
- KIVI (KV quantization): Liu et al., 2024.
- SCBench: Microsoft, Hugging Face `microsoft/SCBench`.
- LongBench: THUDM.
- Nsight Compute / NVTX: NVIDIA documentation.
- PyTorch Profiler: official PyTorch docs.

---

## 7. Limitations (set expectations)

- ncu is high-overhead and often unavailable on Colab; use it only for selected kernels.
- Background monitor granularity is ~250 ms; not cycle-accurate.
- Quality metrics (NIAH, perplexity) add significant runtime.
- Results are comparative (favorable vs stressed) rather than absolute throughput claims.

---

## 8. Suggested citation

```bibtex
@misc{kvstress2026,
  title={kvstress: A Stress Harness for KV-Cache Optimization Claims},
  year={2026}
}
```

When using RULER samples, also cite Hsieh et al., 2024.
