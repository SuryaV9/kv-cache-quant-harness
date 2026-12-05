# kv-cache-quant-harness: technical guide

Reference for the code: what each module does, how a measurement is taken, every command-line
option, and the output files. For the results see `eval2_results/README.md`; for the ideas and the
interpretation see `KV-Cache_Stress_Harness_Understanding_Guide.pdf`; for the exact steps that
produced the results see `SESSION_RECORD.md`.

Contents

1. Purpose
2. Architecture
3. How one cell is measured
4. Stress vectors
5. Quality measurement
6. Prefix-cache probe
7. Paging model
8. System monitor
9. Timeline and kernel counters
10. Comparison, assessment and dashboard
11. Entry points and options
12. Output files
13. Extending the harness
14. Requirements
15. Limitations
16. References

---

## 1. Purpose

Published KV-cache results are usually measured under favorable conditions: short contexts, easy
prompts, a stable shared prefix, uniform sequence lengths, one request at a time. The harness runs
the same claim under those conditions and under stressed ones, and records

- what the user sees: latency (prefill and decode separately), peak memory, energy, quality;
- what the GPU was doing: power, temperature, clock, throttling, tagged by phase;
- optionally which kernels ran and how well they used the GPU.

The Evaluation 1 sweep (`sweep.py`, `report.py`, `feasibility.py`) is still the core. Evaluation 2
adds the stress vectors and everything in sections 4 to 10 on top of it.

## 2. Architecture

```
kvstress.py / kvstress_api.py            entry points
        │
stress_runner.py ── vectors.py           one claim: favorable conditions, stressed conditions
        │
        ├─ background_monitor.py ── system_monitor.py      GPU samples with phase tags
        ├─ sweep.py                                        one cell: warmup, trials, quality, CSV row
        │     ├─ runtime.py                                load model, generate, mark prefill / decode
        │     └─ quality.py                                needle test, early / middle / late
        └─ prefix_stress.py                                prefix-cache probe (prefix vector only)

paged_experiment.py ── paged_accounting.py                 paging vector (accounting, no GPU)
prompt_eval.py ── failure_prompts.py                       prompts with BF16 / INT8 / INT4
axis_check.py                                              the same prompts with HQQ axis 1

profiler_export.py → summarize_trace.py                    timeline and its summary
ncu_profile.py, paired_profile.py                          Nsight Compute commands

claim_compare.py ← assess_why.py, visualize_deltas.py, dashboard.py, organize_and_dashboard.py
analyze_csv.py, visualize_csv.py                           CSV summaries and monitor plots

report.py ── feasibility.py, perplexity.py, plot.py        Evaluation 1 feasibility report
config.py, environment.py                                  configuration, environment metadata
ruler_loader.py                                            optional RULER prompts
gpu_energy_meter.py, cpu_energy_meter.py, energy_integration.py   optional energy meters
negative_tests.py                                          failure-path tests
```

## 3. How one cell is measured

A cell is one cache type (`bf16`, `int8`, `int4`) at one context length and batch size.
`sweep.measure_trials` does this for each cell:

1. **Warmup.** `n_warmup` runs (default 1) that are not counted.
2. **Trials.** `n_trials` measured trials (default 3). Each trial is two generations:
   - a prefill probe with `max_new_tokens=1`; its wall-clock time is `prefill_s` (time to first token);
   - the full run. Its time is `latency_s`; `decode_s = latency_s − prefill_s`;
     `decode_tok_per_s = (max_new_tokens − 1) / decode_s`. Peak memory
     (`torch.cuda.max_memory_allocated`, in GiB) and energy (NVML total-energy counter read before
     and after) are taken around the full run only.
3. **Quality.** If the vector sets `measure_quality`, the needle questions are scored with the
   needle early, in the middle and late (section 5). The monitor tags this work as `quality`.
4. **Save.** The CSV is rewritten after every cell, so a run that is cut off keeps what it finished.

An out-of-memory error marks the cell `fitted = False` and the sweep continues.

`runtime.generate` runs every generation:

- greedy decoding, `min_new_tokens = max_new_tokens`, so every run produces exactly the same number
  of tokens and cache types are compared like for like;
- for `int8` / `int4`: `cache_implementation="quantized"`,
  `cache_config={"backend": "hqq", "nbits": 8 or 4}`. The quantized cache keeps the newest 128 tokens
  (`residual_length`) unquantized;
- prefill and decode are marked inside the single generation by a logits processor
  (`runtime._PhaseMarker`): generation calls it once per step right after the forward pass, so the
  first call is the end of prefill. Each phase is marked as an NVTX range, a profiler range, and a
  call to the phase hook that the monitor listens to.

Other helpers in `runtime.py`: `generate_with_events` (GPU-side timing with CUDA events: TTFT and
inter-token latency), `vram_split` (weights, added during prefill, added during decode, using the
allocator's peak), `snapshot_memory`, `set_phase_hook`, `mark_phase`.

## 4. Stress vectors

`vectors.py` holds one `StressVector` per claim: `name`, `claim`, `model_id`, and two dictionaries of
conditions, `favorable` and `stressed`.

| Vector | Favorable | Stressed (defaults in `vectors.py`) |
|---|---|---|
| `quant_quality_claim` | contexts 1,024 and 2,048; batch 1; 32 new tokens; all needles | contexts 4,096, 8,192, 16,384; batch 1 and 2; 64 new tokens; hard needles |
| `memory_crossover_claim` | contexts 2,048, 4,096, 8,192; batch 1 | contexts 8,192, 16,384, 32,768; batch 1, 2, 4 |
| `prefix_caching_claim` | 2,048 tokens; 1,536 shared and stable; 8 turns | 2,048 tokens; prefix changes every turn; 8 turns |
| `paged_attention_claim` | 4 regular sequence lengths; 16-token blocks | 12 irregular lengths; 16-token blocks |

The stressed defaults are sized for a larger GPU than a T4. For the Evaluation 2 runs they were
narrowed on the command line with `--stressed-contexts` and `--stressed-batch-sizes` so that some
cells fit and some do not; the values used are recorded in each `*_summary.json` under
`stressed_overrides` and listed in `eval2_results/README.md`.

`stress_runner.run_favorable_vs_stressed` runs the favorable sweep, then the stressed sweep, each
inside a `BackgroundMonitor`, and writes `<vector>_favorable.csv`, `<vector>_stressed.csv` and
`<vector>_summary.json`. `"needles_override": "hard"` selects the multi-word and calculation needles.
For the prefix vector it also runs the prefix-cache probe.

## 5. Quality measurement

**Needle test** (`quality.py`). A fact is placed in filler text and the model is asked for it. Nine
needles in three tiers: recall (5, a short literal value), multiword (2), reasoning (2, the answer
must be calculated from the stated facts). `score_niah_positions` scores all needles with the fact
early, in the middle and late, and returns the three scores and their mean. The CSV columns are
`quality_early`, `quality_middle`, `quality_late`, `quality_score`. A needle counts as answered when
the expected value appears in the output.

The three positions matter: the newest 128 tokens are never quantized, so a late needle alone reads
only unquantized entries.

**Scored prompts** (`prompt_eval.py`). Every prompt is generated once per cache type. For each the
CSV records the output, `correct` (expected value found in the output, when one is known) and
`matches_bf16` (output identical to the BF16 output). Sources of prompts: `--failure-prompts` (the
eight in `failure_prompts.py`: retrieval at three positions, a two-step calculation, an exact code,
coreference, strict JSON, a distractor instruction), `--prompt-file`, `--prompts-json`.

**Perplexity** (`perplexity.py`, run from `report.py`). Teacher-forced perplexity with a running KV
cache, BF16 against a quantized cache.

**HQQ axis** (`axis_check.py`). Repeats the failure prompts with `axis_key=1, axis_value=1` in the
cache config, the grouping axis the Transformers documentation recommends for HQQ; the library
default is 0. Writes `results/axis1/`.

**RULER** (`ruler_loader.py`, optional). Loads a small subset of the RULER benchmark as extra
prompts. Needs the `datasets` package and network access.

## 6. Prefix-cache probe

`prefix_stress.run_prefix_probe` builds `num_turns` prompts of `context_len` tokens. With
`prefix_stable=True` they share their first `shared_prefix_tokens` tokens; with `False` the prefix
differs from its first token on every turn. For each turn it measures time to first token

- without a cache: one generation over the whole prompt;
- with the cache: the previous turn's cache is copied, cropped to the longest common token prefix
  with the new prompt, and the model runs only over the remaining tokens.

It also checks that the first generated token is the same both ways. Output:
`<vector>_<mode>_prefix.json` with per-turn values and the means over the turns after the first
(`mean_reused_tokens`, `mean_ttft_no_cache_s`, `mean_ttft_cached_s`, `ttft_speedup`,
`same_first_token_all_turns`).

Implementation note: in Transformers 5.x `DynamicCache.crop()` accepts only a negative argument
(tokens to remove from the end), so the probe calls `cache.crop(-(length − reused))`.

## 7. Paging model

`paged_accounting.compare_continuous_vs_paged(seq_lengths, block_size, reserve_len)` counts token
slots under two policies:

- contiguous: every sequence reserves `reserve_len` slots (default: the longest sequence);
- paged: every sequence gets `ceil(length / block_size)` blocks.

Waste is `1 − used / reserved`. `paged_experiment.py` runs the favorable and stressed length sets,
adds a block-size study (16, 64, 256, 1,024 tokens) and writes `paged_attention_claim_summary.json`.
This is arithmetic on sequence lengths. It does not allocate GPU memory or run a serving engine.

## 8. System monitor

`system_monitor.SystemMonitor` reads the GPU with `nvidia-smi` (and returns synthetic values when
there is no GPU): utilisation, memory utilisation, power, temperature, core and memory clock,
throttle reasons.

`background_monitor.BackgroundMonitor` samples it in a thread (interval 0.25 s, about three samples a
second in practice) and writes

- `monitor/<tag>_samples.csv`: one row per sample with a `phase` column (`prefill`, `decode`,
  `quality`, `idle`);
- `monitor/<tag>_commentary.log`: throttle changes and a per-phase summary.

`stress_runner.py` connects the monitor to the generation code with `runtime.set_phase_hook`.
`phase_summary()` gives mean power and utilisation per phase and is stored in the vector summary.

Throttling is decoded from the throttle-reason bit mask that `nvidia-smi` reports: `0x4` software power cap, `0x8` hardware
slowdown, `0x20` and `0x40` thermal slowdown, `0x80` power-brake slowdown. `0x1` (GPU idle) is not
throttling.

## 9. Timeline and kernel counters

**Profiler** (`profiler_export.py`). Runs one generation under `torch.profiler` and writes a Chrome
trace (`results/profiler/trace.json`, about 230 MB for 2,048 tokens and 32 new tokens). Open it in
https://ui.perfetto.dev. The `prefill` and `decode` ranges appear on the CPU and GPU tracks.

**Trace summary** (`summarize_trace.py`). Reduces the trace to `kernel_summary.json`: per phase, the
range duration, the summed kernel time, the number of launches, and the share by kernel type (BF16
GEMM, float32 GEMM, GEMV, elementwise, other), plus the ten largest kernels.

**Nsight Compute** (`ncu_profile.py`). `build_command(vector, phase, dtype)` returns an `ncu` command
that profiles a few launches of the matrix-multiply and attention kernels and collects warps active,
registers per thread, L1 hit rate and DRAM throughput. `kvstress_api.run_ncu_separately(run_dir)`
runs it for prefill and decode and saves `ncu/<phase>_<dtype>.csv` and `.ncu-rep`.
`paired_profile.py` runs a baseline and prints the matching commands.

Two cautions. Profiled kernels run much slower, so ncu timings are never compared with the baseline.
And `--phase decode` only skips 8 launches, which is still inside prefill (prefill launches thousands
of kernels); a decode-only profile needs ncu's NVTX range filter on the `decode` range.

## 10. Comparison, assessment and dashboard

`claim_compare.py` is the single place where favorable and stressed results are compared:

- `relative_to_baseline(df)`: one row per quantized cell, measured against the BF16 cell at the same
  context and batch: `vram_saving_pct`, `latency_overhead_pct`, `energy_overhead_pct`, `quality_drop`,
  `only_quantized_fits`;
- `summarize(rel)`: the mean per cache type and the cell counts;
- `compare_conditions(fav, stressed)`: the two summaries side by side.

Comparing raw averages of the two CSVs would mostly show that longer contexts are slower.

`assess_why.py <folder>` writes `why_assessment.md` from the CSVs, the monitor samples and the prompt
scores. `visualize_deltas.py <folder>` draws `<vector>_deltas.png`. `dashboard.py` writes a
self-contained `dashboard.html` (it loads Chart.js from a CDN) and labels dry-run numbers as
synthetic. `organize_and_dashboard.py <folder>` sorts a results folder into `raw/`, `metrics/`,
`system/`, `plots/` and builds a dashboard there. `analyze_csv.py` and `visualize_csv.py` print and
plot individual CSVs.

## 11. Entry points and options

### `stress_runner.py`

| Option | Meaning |
|---|---|
| `--list` | print the vector names |
| `--vector NAME` | vector to run (required unless `--list`) |
| `--dry-run` (default) / `--real` | synthetic numbers / measured on the GPU |
| `--model ID` | Hugging Face id or local path; replaces the model in the vector |
| `--trials N`, `--warmup N` | measured trials (default 3) and warmup runs (default 1) per cell |
| `--max-new-tokens N` | tokens generated per run; replaces the vector's value |
| `--stressed-contexts A,B` | context lengths that replace the vector's stressed ones |
| `--stressed-batch-sizes A,B` | batch sizes that replace the vector's stressed ones |

### `kvstress.py`

`--all` (paging experiment, the three GPU vectors, dashboard), `--vector NAME`, `--dry-run` /
`--real`, `--dashboard`, `--dashboard-only`, `--model ID`.

### `kvstress_api.run_kv_cache_quant_harness`

```python
run_kv_cache_quant_harness(
    prompt=None, prompt_file=None, prompt_dir=None, prompts=None,
    model="Qwen/Qwen2.5-3B-Instruct", interactive=True, dry_run=False, run_ncu=True)
```

Installs missing packages, creates `results/kv-cache-quant-harness_<date>_<time>_<id>/`, then

- with no prompts: runs all built-in vectors (`kvstress.py --all`);
- with prompts (`prompt`, `prompts`, `prompt_file` with one prompt per line, or `prompt_dir`): scores
  them with `prompt_eval.py`, runs `quant_quality_claim`, and records a profiler trace.

Then it writes `assessment.md` and `dashboard.html`, records the memory split and, with
`run_ncu=True`, runs the Nsight Compute pass. `dry_run=True` skips all GPU work. `interactive` is
kept for compatibility and has no effect. Entries of `prompts` may be strings or dictionaries with
`prompt` and optionally `expected`, `id`, `category`.

### Other scripts

| Script | Options |
|---|---|
| `prompt_eval.py` | `--model`, `--failure-prompts`, `--category`, `--max-samples`, `--prompt-file`, `--prompts-json`, `--dtypes`, `--max-new-tokens`, `--cache-backend`, `--out` |
| `axis_check.py` | optional model id as the first argument |
| `paged_experiment.py` | `--vector`, `--block-size`, `--reserve-len` |
| `profiler_export.py` | `--model`, `--dtype`, `--context`, `--max-new`, `--out` |
| `summarize_trace.py` | trace path, `--out` |
| `ncu_profile.py` | `--vector`, `--phase` (`prefill` or `decode`), `--dtype` |
| `paired_profile.py` | `--vector`, `--dtype`, `--dry-run` / `--real` |
| `report.py` | `--model`, `--dtypes`, `--contexts`, `--batch-sizes`, `--max-new-tokens`, `--cache-backend`, `--n-warmup`, `--n-trials`, `--quality-threshold`, `--needles`, `--out-dir`, `--gpu-tag`, `--skip-quality`, `--skip-perplexity` |
| `feasibility.py` | `--systems`, `--quality`, `--gpu`, `--model`, `--out`, `--batch`, `--baseline`, `--context`, `--quality-threshold` |
| `assess_why.py`, `visualize_deltas.py`, `organize_and_dashboard.py`, `analyze_csv.py`, `visualize_csv.py` | results folder as the first argument (default `results`) |
| `dashboard.py` | `--results-dir`, `--out` |

## 12. Output files

Everything goes to `results/` unless stated.

| File | Content |
|---|---|
| `<vector>_favorable.csv`, `<vector>_stressed.csv` | one row per cell: `model, dtype, context, batch, gpu, n_warmup, n_trials, peak_vram_gb, latency_s, energy_j, prefill_s, decode_s, decode_tok_per_s`, the `_std` columns, `fitted, quality_score, quality_early, quality_middle, quality_late` |
| `<vector>_summary.json` | claim, model, overrides, system summary and per-phase power for each mode, paths |
| `prefix_caching_claim_<mode>_prefix.json` | prefix probe, per turn and means |
| `paged_attention_claim_summary.json` | waste per policy and block size |
| `prompt_results.csv`, `prompt_scores.json` | scored prompts |
| `axis1/` | the same with HQQ axis 1 |
| `monitor/<vector>_<mode>_samples.csv`, `_commentary.log` | GPU samples and log |
| `profiler/trace.json`, `profiler/kernel_summary.json` | timeline and its summary |
| `ncu/<phase>_<dtype>.csv`, `.ncu-rep`, `ncu_commands.txt` | Nsight Compute |
| `vram_split.json` | weights, prefill and decode memory |
| `why_assessment.md`, `<vector>_deltas.png`, `dashboard.html` | assessment, plots, dashboard |
| `report_<gpu>_<model>/` | Evaluation 1 report: `systems.csv`, `quality.csv`, `quality_by_position.csv`, `perplexity.csv`, plots, `feasibility_summary.*` |

`peak_vram_gb` is in GiB (1024^3 bytes) despite its name.

## 13. Extending the harness

- **A new claim.** Add a `StressVector` to `VECTORS` in `vectors.py`. If the standard sweep is enough
  it runs as is; a claim that needs its own probe follows the pattern of `prefix_stress.py`.
- **A new model.** Pass `--model` to `stress_runner.py`. For the cache-size formula you need its
  number of layers, key/value heads and head size (`config.json`).
- **A new quantization level.** Add it to `QUANT_LEVELS` in `config.py` (name → bits).
- **Another quantizer backend.** `cache_backend` in `ExperimentConfig`; `prompt_eval.py` and
  `report.py` accept `--cache-backend quanto`. Only `hqq` was measured.
- **New needles or prompts.** `quality.BASE_NEEDLES`, `failure_prompts.py`, or a file passed to
  `prompt_eval.py`.

## 14. Requirements

`requirements.txt`: `transformers`, `torch`, `accelerate`, `matplotlib`, `pandas`, `datasets`,
`pynvml`, `hqq`. `accelerate` is needed for `device_map="auto"`, `hqq` for every INT8 / INT4 cell.
An NVIDIA GPU is needed for measured runs; without one, dry runs and the paging experiment still
work. Nsight Compute (`ncu`) is optional. The code was run with Transformers 5.x.

## 15. Limitations

- One model, one GPU and one quantizer backend were measured.
- Substring scoring is lenient: a garbled answer that contains the expected word counts as correct.
- The monitor samples about three times a second; it is not a per-token measurement.
- Energy is the GPU's own counter; it does not include the CPU or the rest of the machine.
- On a GPU that runs at its power cap, timing depends on temperature. Compare cells measured in the
  same thermal state, or keep the monitor's clock column beside the timings.
- The Nsight Compute helper does not reach decode (section 9).
- Paging is an accounting model (section 7).
- Dry-run values are synthetic.

## 16. References

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023 (vLLM).
- Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache", ICML 2024.
- Badri and Shaji, "Half-Quadratic Quantization of Large Machine Learning Models" (HQQ), 2023.
- Hsieh et al., "RULER: What's the Real Context Size of Your Long-Context Language Models?", arXiv:2404.06654, 2024.
- Hugging Face Transformers documentation: KV cache strategies (quantized cache).
- NVIDIA Nsight Compute and NVTX documentation; PyTorch Profiler documentation.
