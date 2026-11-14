# kv-cache-quant-harness

> **Most published KV-cache optimizations look great on paper.  
> This harness shows you exactly where they break — and how to call the optimized model yourself.**

**What’s included**

- Stress vectors that re-test common claims (quantization quality, prefix-caching TTFT, memory crossover) under favorable vs realistic conditions  
- Side-by-side favorable / stressed CSV + JSON results so you can see where the benefit shrinks or reverses  
- Exact, copy-paste code path to load any Hugging Face model and call it with INT8 or INT4 KV cache  
- Colab- and Jupyter-ready workflow (pick any GPU, dry-run first, then real measurement)  
- Peak VRAM, prefill/decode latency, energy, and quality (Needle-in-a-Haystack + perplexity)  
- Crossover detection and simple dtype recommendation  
- Optional agentic skill (`SKILL.md`) so an LLM can run a claim and write a “holds / breaks” verdict  
- Optional CLEAR-style GPU energy meter for more stable readings (`gpu_energy_meter.py` + `energy_integration.py`)

A lightweight measurement suite that re-evaluates common KV-cache claims (quantization, prefix caching, longer context, etc.) under both *favorable* (paper-like) and *stressed* (realistic) conditions.  
It also shows you the exact code path to load a Hugging Face model with quantized KV cache and call it from your own application or Colab notebook.

## Why this exists

Papers and blogs often report:
- “INT8 KV-cache has <1% quality drop”
- “Prefix caching reduces TTFT by 5–10×”
- “Quantization lets you double context length”

These numbers are frequently true under short contexts, batch size 1, and easy prompts.  
When traffic becomes longer, multi-turn, concurrent, or memory-constrained, the gains shrink or reverse.  
This harness lets you see that difference, then reuse the same loading path in your own code.

## Quick start (any HF model)

```python
from kvstress_api import run_kv_cache_quant_harness

# Hub model
run_kv_cache_quant_harness(model="Qwen/Qwen2.5-3B-Instruct", prompt="Explain KV cache.")

# Local / custom model
run_kv_cache_quant_harness(model="/path/to/my-model", prompts=["p1", "p2"])

# File of prompts
run_kv_cache_quant_harness(model="meta-llama/Llama-3.2-3B-Instruct", prompt_file="prompts.txt")
```

Full parameter list: [docs/COMPLETE_GUIDE.md](docs/COMPLETE_GUIDE.md#5-api-parameters-run_kv_cache_quant_harness).
 (local or Colab)

### Option A — Google Colab (recommended for most people)

1. Open a new Colab notebook.
2. Runtime → Change runtime type → GPU (T4, L4, A100, etc. — your choice).
3. Run the cells below.

```python
# Cell 1 — Install
!pip install -q transformers torch matplotlib pynvml hqq

# Cell 2 — Clone or upload the repo (or just copy the .py files)
# If you uploaded the zip, unzip it first:
# !unzip kv_cache_stress_harness_complete.zip

# Cell 3 — Dry-run a stress vector (no real GPU work yet)
!python stress_runner.py --vector quant_quality_claim --dry-run
```

### Option B — Local

```bash
# One-call entry point
python kvstress.py --all --dry-run --dashboard

# Run negative test cases (robustness)
python negative_tests.py
```

## How to call an optimized Hugging Face model

The harness uses the same path you can copy into your application or notebook.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "Qwen/Qwen2.5-3B-Instruct"   # or any HF causal LM

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# Quantized KV cache (INT8 example)
inputs = tokenizer("Explain KV-cache quantization in one sentence.", return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        cache_implementation="quantized",
        cache_config={"backend": "hqq", "nbits": 8},   # 8 = INT8, 4 = INT4
    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

Change `nbits` to 4 for INT4. Omit the two `cache_*` arguments for normal BF16.

## Project layout

- `stress_runner.py` — run favorable vs stressed claim vectors
- `vectors.py` — claim definitions you can extend
- `runtime.py` — the exact model loading + generate path shown above
- `SKILL.md` — agentic usage instructions
- `docs/KV_Cache_Stress_Harness_Guide.pdf` — full step-by-step guide (Colab + integration)

## Included stress vectors

| Vector | What it tests |
|--------|---------------|
| `quant_quality_claim` | Does INT8/INT4 really keep quality loss <1–2%? |
| `prefix_caching_claim` | How much TTFT do you actually save with a stable shared prefix? |
| `memory_crossover_claim` | At what length does BF16 OOM while quantized still fits? |
| `paged_attention_claim` | How much fragmentation does block-based paging remove under mixed lengths? |

## Making it agentic

See `SKILL.md`. Paste it as a system prompt and an agent can pick a vector, run the comparison, and write a clear “holds / breaks” verdict.

## Three-run workflow (recommended for evaluation)

Run these three under the **same vector and model** to get complete clarity:

### Run 1 — Baseline (what the user experiences)
```bash
python kvstress.py --vector quant_quality_claim --real --dashboard
```
Produces:
- `results/*_favorable.csv` / `*_stressed.csv` (latency, VRAM, energy, quality)
- `results/monitor/*_samples.csv` + `*_commentary.log` (power, clocks, util, phase markers)
- `results/dashboard.html`

### Run 2 — Timeline with NVTX (when and which kernels)
```bash
python profiler_export.py --dtype int8 --context 2048 --max-new 32
```
Produces:
- `results/profiler/trace.json`  
Open in `chrome://tracing` or https://ui.perfetto.dev  
Look for NVTX ranges named `prefill` and `decode`.

### Run 3 — Deep counters with ncu (why)
```bash
python ncu_profile.py --phase prefill --dtype int8
python ncu_profile.py --phase decode --dtype int8
# Copy-paste and run the printed ncu commands (paced, separate from baseline)
```
Produces kernel metrics: SM active %, registers/thread, L1 hit rate, DRAM throughput %.

### One-command helper
```bash
python paired_profile.py --vector quant_quality_claim --dtype int8 --real
```
Runs the baseline and prints the matching ncu commands.  
Then run the profiler export as Run 2.

### What each run answers
| Run | Answers |
|-----|---------|
| 1. Baseline | What changed (latency, memory, energy, quality) |
| 2. Timeline + NVTX | When it changed and which kernels were involved |
| 3. ncu | Why (occupancy, registers, cache, DRAM, fusion effects) |

Do **not** compare latency numbers from Run 3 to Run 1 — ncu distorts timing.

## Limitations (set expectations)

- **Background monitor** (`nvidia-smi` / synthetic) is host-side and low overhead (~1–3%). It shows system-level trends (power, clocks, overall utilization) but not per-SM or cache details.
- **Phase markers** align samples with prefill vs decode at ~100–250 ms granularity. True per-token resolution is not available from NVML counters.
- **ncu (Nsight Compute)** is optional and high-overhead (kernels can slow 2–10× while being profiled). It is the only way to see occupancy, register pressure, L1/L2, and DRAM throughput.  
  - Run it **separately** from normal kvstress measurement runs.  
  - Pace it: profile only a few launches (`--launch-count` / `--launch-skip`).  
  - On Colab / shared platforms, ncu may be restricted or unavailable — the rest of the tool still works.
- **Dry-run / no-GPU** paths produce synthetic monitor values so the flow never breaks; real numbers require an NVIDIA GPU.
- **Energy and power** readings are consistent for comparison but can be slightly inflated by host-side polling.
- The tool measures and explains trade-offs; it does not itself fuse kernels or replace a production serving engine.

## Citation

If you use this harness, please cite:

```bibtex
@misc{kvstress2026,
  title={kvstress: A Stress Harness for KV-Cache Optimization Claims},
  author={Your Name},
  year={2026},
  howpublished={\url{https://github.com/yourname/kvstress}}
}
```

RULER samples (when used) should also cite:

```bibtex
@article{hsieh2024ruler,
  title={RULER: What's the Real Context Size of Your Long-Context Language Models?},
  author={Hsieh, Cheng-Ping and Sun, Simeng and Kriman, Samuel and Acharya, Shantanu and Rekesh, Dima and Jia, Fei and Zhang, Yang and Ginsburg, Boris},
  journal={arXiv preprint arXiv:2404.06654},
  year={2024}
}
```

## License

MIT — see [LICENSE](LICENSE).
