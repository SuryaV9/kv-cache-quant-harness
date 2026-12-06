# kv-cache-quant-harness

Before you deploy an LLM, this harness tells you **which KV-cache setting fits your GPU, whether it
keeps answers right, and what each correct answer costs in energy**, and it predicts the answer
before you spend GPU time.

Course project, *Programming AI Accelerators* (IIIT Hyderabad), Team 16.
Evaluation 1 built the feasibility sweep (memory, latency, quality). Evaluation 2 tested four
published KV-cache claims on three GPUs and four models. **Evaluation 3** fills the GPU to each
cache's own user limit, checks every answer with NVIDIA's RULER, and measures the energy per correct
answer, a number the KV-cache papers do not report.

## Evaluation 3 in one table

NVIDIA L4 (24 GB, Google Colab), Mistral-7B-Instruct, 4,096-token prompts, each cache at its own
largest number of users, 80 RULER requests per cache.

| KV cache | Users that fit | RULER score | Energy per correct answer | vs its 16-bit baseline |
|---|---|---|---|---|
| BF16 | 7 | 0.985 | 186 J | |
| HQQ INT8 (transformers) | 9 | 0.988 | 272 J | +46% |
| HQQ INT4 (transformers) | 11 | 0.988 | 353 J | +90% |
| KIVI 2-bit, our implementation (`kivi_cache.py`) | 10 | 0.921 | 324 J | +74% |
| FP16, KIVI's official code | 4 | 0.985 | 261 J | |
| KIVI 2-bit, official code + fused CUDA kernel | 7 | 0.880 | 211 J | **−19%** |

What it shows:

- **Only a fused kernel makes a correct answer cheaper.** The L4 sits at its ~72 W power cap, so
  energy is power × time. Caches that unpack to 16-bit before attention fit more users but take
  longer per request, so each correct answer costs 46–186% more (Qwen2.5-3B at 8K: +49% to +186%).
  KIVI's `kivi_gemv` kernel attends on the packed cache: 1.5× faster writing, 19% less energy per
  correct answer. The memory gain comes from the bits; the speed and energy gain comes from the kernel.
- **2-bit KIVI loses on exact recall.** UUID retrieval (RULER `niah_multikey_3`) drops from 0.95 to
  about 0.6. Both KIVI versions fail there and share 64% of their wrong answers. INT8 matches BF16 on
  both models; HQQ INT4 breaks Qwen2.5 (0.20–0.70 against 0.82, key outliers) but not Mistral.
- **Predicted before running.** `predict.py` put 18 / 18 measured user limits inside the range written
  down before the runs (peak-memory error 0.2–1.6%). The break-even rule in `breakeven.py` called
  "does compression pay?" right 15 / 15 times, including 4 serving runs it had never seen (later 3 / 3
  more on Qwen).
- **More users only when the cache is a big share of memory.** Qwen2.5-3B at 16K: 7 → 8 users with
  INT8 (cache about 22% of memory). Phi-3-mini (10.7× more cache per token, about 52%): 3 → 5 → 9
  users at 8K with INT8 and KIVI 2-bit.
- **Long answers survive.** GSM8K on Qwen2.5-3B (40 problems, up to 768 tokens): BF16 31, INT8 31,
  INT4 33, KIVI 28–33 correct; no loss beyond noise, answers at most 8% longer.

About 2,500 answers were checked in Evaluation 3 (2,220 in the serving runs, 270 on day 1). Every
number above is in [`results_eval3/`](results_eval3/) and
[`eval3/NOVELTY_RESULTS_SCORED.md`](eval3/NOVELTY_RESULTS_SCORED.md), which also scores the 10
predictions written before the novelty runs (6 hit; the 4 misses are explained).

## How the harness works (Evaluation 3 flow)

| Step | Script | What it does | GPU |
|---|---|---|---|
| 1. Predict | `predict.py` | Peak memory and user limit per cache from the model config and GPU alone (weights, KV cache, activations, attention scores) | no |
| 2. Find the limit | `capacity_search.py` | Doubles the users until out of memory, then bisects to the exact limit; records peak memory, speed, energy | yes |
| 3. Check answers | `ruler_prepare.py`, `serve_eval.py` | Generates NVIDIA RULER tasks with the model's tokenizer, serves them at a given user count with any cache, reads the GPU energy counter (NVML) per batch, scores every answer | yes |
| 4. Cost | `novelty_report.py` | Energy per correct answer = batch energy ÷ sum of RULER scores; builds `NOVELTY_RESULTS.md` | no |
| 5. KIVI | `kivi_cache.py`, `kivi_setup.py`, `kivi_official.py` | KIVI 2-bit in the harness for any model, and KIVI's official code with its CUDA kernel on the same tests | yes |
| 6. Decide | `breakeven.py`, `pick_setting.py` | Predicts whether a compressed cache can pay, then names the cheapest setting per correct answer for your users and quality bar | no |

Try the steps that need no GPU, on the measured results in this repository:

```bash
pip install -r requirements.txt
python predict.py --model mistralai/Mistral-7B-Instruct-v0.3 --gpu L4 --contexts 4096 --max-users
python breakeven.py results_eval3
python pick_setting.py results_eval3 --users 7      # -> bf16
python pick_setting.py results_eval3 --users 10     # -> int4, the only cache that fits 10 users at the quality bar
python predict.py --validate                        # memory model against all Evaluation 1 and 2 rows
```

## Reproduce Evaluation 3 on a GPU

On a Google Colab **L4** session (secrets: `HF_TOKEN` for the gated Mistral weights):

```bash
pip install -r requirements.txt
python run_eval3.py --list          # steps for this GPU
python run_eval3.py --novelty       # RULER at each cache's limit, official KIVI, GSM8K
python run_eval3.py --novelty2      # RULER QA task and Qwen2.5-3B at 8K
python run_eval3.py                 # the capacity experiments (feedback 1 and 2)
```

`run_eval3.py` runs a preflight, cools the GPU before each measurement, retries, writes
`results_eval3/progress.log` and `logs/<step>.log`, and resumes after a disconnect
(`--only`, `--redo`). One step by hand, for example Mistral-7B at each cache's own limit:

```bash
python ruler_prepare.py --model mistralai/Mistral-7B-Instruct-v0.3 --length 4096 --n 20 --out ruler_data/mistral_4096
python serve_eval.py --model mistralai/Mistral-7B-Instruct-v0.3 --ruler-dir ruler_data/mistral_4096 --n 20 \
    --dtypes bf16,int8,int4,kivi2 --batches bf16=7,int8=9,int4=11,kivi2=10 --out results_eval3/e2_mistral_4k
python novelty_report.py results_eval3
```

KIVI's official code needs its own environment (CUDA 12.4 and gcc 11 from conda, transformers 4.36):
`python kivi_setup.py --require-kernel` builds it, `python kivi_official.py` runs it. On Colab, set
`KVH_KIVI_PACK=torch` if Triton cannot find `libcuda.so`. Details:
[`eval3/EVAL3_RUN_GUIDE.md`](eval3/EVAL3_RUN_GUIDE.md).

## Where the Evaluation 3 results live

| Path | What |
|---|---|
| `results_eval3/e2_mistral_4k/` | RULER at each cache's limit and at 7 users, Mistral-7B 4K: `serve_samples.csv` (every answer), `serve_batches.csv` (energy per batch), `serve_summary.json` |
| `results_eval3/kivi_official_mistral*/` | KIVI's official code: batched energy, 1-user quality (`_b1`), QA (`_b1_qa`) |
| `results_eval3/e2_qwen_8k/`, `e2_qwen_8k_axis/` | Qwen2.5-3B at 8K, and the INT4 checks (1 user, grouping axis 1) |
| `results_eval3/e2_mistral_4k_qa/` | RULER QA (SQuAD) |
| `results_eval3/e3_qwen_gsm8k/` | GSM8K long answers, KIVI with 32 / 128 / 512-token windows |
| `results_eval3/*capacity*/` | Capacity searches (limits, peak memory, probes) |
| `results_eval3/ruler_data/` | The exact RULER prompts used |
| `results_eval3/NOVELTY_RESULTS.md`, `novelty_results.json` | All results in one report |
| `results_eval3/logs/` | Every step's log |
| `eval3/PREDICTIONS_BEFORE_RUNS.md`, `eval3/PREDICTIONS_NOVELTY.md` | Predictions, committed before the runs |
| `eval3/NOVELTY_RESULTS_SCORED.md` | Results, predictions scored, corrections |
| `eval3/VALIDATION.md`, `eval3/KIVI_CHECK.md` | Memory model validation; our KIVI = official KIVI, token for token |
| `tests/kivi_equivalence.py` | The KIVI equivalence test |

Settings such as FP16 weights or a forced attention kernel are environment variables
(`KVH_WEIGHTS_DTYPE`, `KVH_SDPA_BACKEND`, `KVH_KV_*`, `KVH_KIVI_RESIDUAL`); see
[`eval3/EVAL3_RUN_GUIDE.md`](eval3/EVAL3_RUN_GUIDE.md).

## Evaluation 2 results in one table

Tesla T4 (Google Colab), `Qwen/Qwen2.5-3B-Instruct`, BF16 weights, KV cache in BF16 / INT8 / INT4
through the Hugging Face quantized cache with the HQQ backend.

| Claim | Favorable | Stressed | Verdict |
|---|---|---|---|
| INT8 / INT4 lose under 1-2% quality | INT8 equals BF16 (needle score 0.96). INT4 loses 0.15 to 0.26. | INT8 equals BF16 (1.00). INT4 loses 0.33. On 8 failure prompts INT8 gives the BF16 output on 8, INT4 on 1. | Holds for INT8, breaks for INT4 |
| A quantized cache fits longer contexts | Saves 0.02 to 0.10 GiB of 6 to 8 GiB. | BF16, INT8 and INT4 fit and fail together at every context and batch tried, up to 30,720 tokens. | Does not hold on this setup |
| Prefix caching cuts time to first token 3-10x | 3.89x with a stable 1,536-token prefix. | 1.0x when the prefix changes at its start. | Holds only with a stable prefix |
| Paging cuts waste from 60-80% to under 4% | Contiguous slots waste 53%, 16-token blocks 0%. | Contiguous 63%, 16-token blocks 0.4%, 1,024-token blocks 29%. | Holds at small block sizes (accounting model) |

Why the memory claim fails here: this model uses grouped-query attention and stores only
36,864 bytes of cache per token (0.14 GiB at 4,096 tokens), next to 5.75 GiB of weights. What runs
the GPU out of memory is the attention score matrix during prefill (4 GiB at 8,192 tokens), which
no cache setting changes.

Everything behind these numbers is in [`eval2_results/`](eval2_results/README.md).

## Where to read more

| Document | What it is |
|---|---|
| [`docs/KV-Cache_Stress_Harness_Evaluation_2.pdf`](docs/KV-Cache_Stress_Harness_Evaluation_2.pdf) | The Evaluation 2 presentation (22 slides) |
| [`docs/KV-Cache_Stress_Harness_Understanding_Guide.pdf`](docs/KV-Cache_Stress_Harness_Understanding_Guide.pdf) | Background, how each number was measured, what each result means, likely questions |
| [`docs/SESSION_RECORD.md`](docs/SESSION_RECORD.md) | Runbook: every step and command used to produce the results, and how to repeat them on another GPU |
| [`docs/COMPLETE_GUIDE.md`](docs/COMPLETE_GUIDE.md) | Technical reference for every module and option |
| [`eval3/NOVELTY_RESULTS_SCORED.md`](eval3/NOVELTY_RESULTS_SCORED.md) | Evaluation 3: every result, predictions scored, corrections |
| [`eval3/EVAL3_RUN_GUIDE.md`](eval3/EVAL3_RUN_GUIDE.md) | Evaluation 3: how each experiment runs, settings, what was tested |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Each experiment: command, where to look, what we measured |
| [`CHANGES.md`](CHANGES.md) | What changed in the harness for Evaluation 2, and why |
| [`run_gpu.ipynb`](run_gpu.ipynb) | Colab notebook that runs everything |

## Quick start

### On Google Colab (GPU)

Open [`run_gpu.ipynb`](run_gpu.ipynb) in Colab, choose *Runtime > Change runtime type > T4 GPU*,
and run the cells in order. The notebook installs the requirements, runs a dry run, then each
experiment, and zips the results. `docs/SESSION_RECORD.md` explains every cell and how long it takes.

### On any machine, without a GPU

```bash
pip install -r requirements.txt
python kvstress.py --all --dry-run --dashboard   # synthetic numbers, checks the whole flow
python negative_tests.py                         # failure paths
```

Dry-run numbers are synthetic and are labelled as such in the dashboard.

### One claim on a GPU

```bash
python stress_runner.py --list
python stress_runner.py --vector quant_quality_claim --real
python assess_why.py results
python dashboard.py
```

Useful options of `stress_runner.py`: `--model`, `--trials`, `--warmup`, `--max-new-tokens`,
`--stressed-contexts`, `--stressed-batch-sizes`. Overrides are recorded in the vector's
`*_summary.json`.

### From a notebook

```python
from kvstress_api import run_kv_cache_quant_harness

# All built-in vectors
run_kv_cache_quant_harness(model="Qwen/Qwen2.5-3B-Instruct", run_ncu=False)

# Your own prompts: each is run with BF16, INT8 and INT4 and compared with the BF16 output
run_kv_cache_quant_harness(model="Qwen/Qwen2.5-3B-Instruct", prompts=["p1", "p2"], run_ncu=False)
```

Each call writes a self-contained folder `results/kv-cache-quant-harness_<date>_<time>_<id>/`.

## Stress vectors

| Vector | Claim it tests |
|---|---|
| `quant_quality_claim` | INT8 / INT4 KV cache has under 1-2% quality drop compared with BF16 |
| `memory_crossover_claim` | A quantized KV cache allows a much longer context before running out of memory |
| `prefix_caching_claim` | Prefix caching gives 3-10x lower time to first token on multi-turn or retrieval workloads |
| `paged_attention_claim` | Block-based paging cuts wasted cache memory from 60-80% to under 4% |

Vectors are defined in `vectors.py`. Adding a claim means adding one entry there.

## Three runs, three questions

| Run | Command | Answers |
|---|---|---|
| 1. Baseline | `python stress_runner.py --vector <name> --real` | What changed: latency, memory, energy, quality |
| 2. Timeline | `python profiler_export.py --dtype int8 --context 2048 --max-new 32`, then `python summarize_trace.py` | When, and in which kernels |
| 3. Kernel counters | `python ncu_profile.py --phase prefill --dtype int8` prints the Nsight Compute command | Why: occupancy, registers, cache hits, memory throughput |

Nsight Compute slows the kernels it profiles. Never compare Run 3 timings with Run 1.

## How to call a model with a quantized KV cache

This is the same path the harness uses (`runtime.py`).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

inputs = tokenizer("Explain the KV cache in one sentence.", return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        cache_implementation="quantized",
        cache_config={"backend": "hqq", "nbits": 8},   # 8 = INT8, 4 = INT4
    )
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

Leave out the two `cache_*` arguments for the normal BF16 cache. On Qwen2.5-3B, INT4 changed the
output on 7 of our 8 test prompts; check your own prompts before using it.

## Project layout

```
stress_runner.py        run one vector, favorable then stressed, with the monitor attached
vectors.py              the claim definitions
sweep.py                measure one cell: warmup, trials, quality, CSV row
runtime.py              load the model, run a generation, mark prefill and decode
quality.py              needle test (early, middle, late)        perplexity.py   perplexity
prompt_eval.py          run and score prompts with BF16 / INT8 / INT4
failure_prompts.py      the eight failure prompts                axis_check.py   same prompts, HQQ axis 1
prefix_stress.py        prefix-cache probe
paged_accounting.py     paging model                             paged_experiment.py   its experiment
background_monitor.py   GPU sampling with phase tags             system_monitor.py     NVML reader
profiler_export.py      profiler trace                           summarize_trace.py    trace summary
ncu_profile.py          Nsight Compute commands                  paired_profile.py     baseline + ncu commands
claim_compare.py        quantized vs BF16 at the same context and batch
assess_why.py           written assessment                       dashboard.py          HTML dashboard
visualize_deltas.py, visualize_csv.py, analyze_csv.py, organize_and_dashboard.py   plots and summaries
kvstress.py             one-command entry point                  kvstress_api.py       notebook entry point
report.py, feasibility.py, plot.py, config.py, environment.py    Evaluation 1 feasibility report
ruler_loader.py         optional RULER prompts
gpu_energy_meter.py, cpu_energy_meter.py, energy_integration.py  optional energy meters
negative_tests.py       failure-path tests
predict.py              Evaluation 3: memory and user-limit prediction       capacity_search.py   exact user limit
ruler_prepare.py        NVIDIA RULER tasks                                   serve_eval.py        serve + energy + scoring
kivi_cache.py           KIVI 2-bit cache (ours)                              kivi_setup.py, kivi_official.py, kivi_compare.py   official KIVI
breakeven.py            break-even rule                                      pick_setting.py      cheapest setting per correct answer
novelty_report.py       Evaluation 3 report                                  analyze_eval3.py     capacity charts
run_eval3.py            every Evaluation 3 step, unattended                  thermal.py           cooling and clock logging
results_eval3/          measured results for Evaluation 3                    eval3/               predictions, validation, scored results
eval2_results/          measured results for Evaluation 2
docs/                   presentation, understanding guide, runbook, technical guide
```

## Limitations

Evaluation 3:

- One GPU type (L4) for the serving runs. The break-even rule assumes a GPU at its power cap; an A100
  rerun is the next test.
- 20 samples per RULER task (one sample = 0.05 of a task score), and one measured run per serving
  row after a warm-up. Differences under about 0.1 per task are not claimed.
- GPU energy only (NVML); CPU and DRAM are not included.
- Official KIVI runs on Mistral only, and its decode cannot take padded batches, so its quality was
  measured one request at a time and its batched energy corrected for padding (about 2%).
- Answers up to about 300 tokens; very long reasoning answers were not tested.

Evaluation 2:

- One model, one GPU and one quantizer backend (HQQ) were measured.
- Eight failure prompts, scored by substring match, which is lenient.
- The T4 runs at its power cap and slows as it heats, so timing differences under about 20% need
  the monitor's clock data beside them. The 1,024-token overheads are overstated for this reason.
- The kernel counters cover prefill only. `ncu_profile.py --phase decode` skips too few launches
  to reach decode; a decode-only profile needs the NVTX range as a filter.
- Paging is an accounting model. No serving engine is run.
- Dry-run and no-GPU paths produce synthetic values so the flow can be checked; real numbers need
  an NVIDIA GPU.

## Citation

```bibtex
@misc{kvstress2026,
  title        = {kv-cache-quant-harness: A Stress Harness for KV-Cache Optimization Claims},
  author       = {Agarwal, Piyush Kumar and Kumar, V Surya Savarni and Sahiti, Y Poorna},
  year         = {2026},
  howpublished = {\url{https://github.com/SuryaV9/kv-cache-quant-harness}}
}
```

If you use the RULER prompts, also cite Hsieh et al., "RULER: What's the Real Context Size
of Your Long-Context Language Models?", arXiv:2404.06654, 2024; and for KIVI, Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
ICML 2024.

## License

MIT. See [LICENSE](LICENSE).
