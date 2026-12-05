# Changes for Evaluation 3

| File | Change | Why |
|---|---|---|
| `predict.py` (new) | Peak memory, out-of-memory verdict and "quantize or not" from the model config and GPU; `--validate` against every Evaluation 1 and 2 row | The Evaluation 1 formula missed 2-6 GB; Evaluation 2 found where it goes |
| `capacity_search.py` (new) | Doubling + bisection for the largest batch per cache type, then warmup + trials at those points | Feedback 1: push the L4 until BF16 no longer fits |
| `kv_ablation.py` (new) | INT4 / INT8 quantizer settings on the failure prompts and the needle test | INT4 broke exact answers in Evaluation 2 |
| `analyze_eval3.py` (new) | Charts and a results page from `results_eval3/`, including predicted vs measured | One source for every slide number |
| `eval3_runs.ipynb` (new) | Colab notebook for every Evaluation 3 run | |
| `runtime.py` | `KVH_WEIGHTS_DTYPE`, `KVH_ATTN`, `KVH_SDPA_BACKEND`, `KVH_KV_*`; `load_model` wraps `generate` so every caller gets them; `quant_cache_config()`, `run_settings()` | T4 attention experiment and INT4 settings without new flags in every script |
| `sweep.py` | Every row records `weights_dtype`, `attn`, `sdpa_backend`, `kv_options` | Results say how they were produced |
| `quality.py`, `prompt_eval.py`, `perplexity.py` | Use the shared cache config (and the forced kernel in perplexity) | Same settings everywhere |
| `prompt_eval.py`, `failure_prompts.py` | Strict checker: `exact` prompts must be the answer itself; `reject` lists distractors (coref_long) | Substring scoring passed "XY-99-Z"-style garbage and a hedged coref answer |
| `stress_runner.py` | `--out`, `--conditions`; monitor files go under `--out` | Separate folders per experiment; stressed-only runs |
| `kivi_cache.py` (new) | KIVI as a transformers 5.x cache (`kivi4`, `kivi2` everywhere a cache type is accepted) | Test the published method, not only HQQ, on every model |
| `kivi_setup.py`, `kivi_official.py`, `kivi_compare.py` (new) | Official KIVI in its own environment (its requirements.txt versions), with fallbacks; comparison with ours | Reference implementation and the paper's claims |
| `run_eval3.py`, `eval3_autorun.ipynb` (new) | Orchestrator: preflight, steps per GPU, retries by error type, ntfy notifications, Drive sync, resume | Unattended runs |
| `thermal.py`, `notify.py` (new); `sweep.py`, `capacity_search.py` | Cool the GPU before each measured configuration; record start temperature and clock; shuffled cache-type order; resume capacity searches | Evaluation 2's timings drifted with GPU temperature |
| `runtime.py` | `cache_kwargs()`: one place that picks the cache for bf16 / int8 / int4 / kivi4 / kivi2 | |
| `stress_runner.py` | `--dtypes` | Add KIVI to existing vectors |
| `requirements.txt` | Pinned transformers 5.22.1, accelerate 1.15.0, hqq 0.2.8.post1 (torch left to the platform) | Reproducible quantized-cache behavior |

# Changes for Evaluation 2

What changed in the harness between the first Evaluation 2 commit and this one, and why.
Results from these changes are in `eval2_results/`. The step-by-step record of how they were found
and run is in `docs/SESSION_RECORD.md`.

## Fixes that were needed before anything could run

| File | Problem | Fix |
|---|---|---|
| `kvstress.py`, `kvstress_api.py` | Leftover merge text made both files fail to import. | Removed. |
| `kvstress_api.py` | `prompts=` was documented and used in the body, but missing from the function signature. | Added. |
| `kvstress_api.py` | Each run copied its own run folder into its `baseline/`, recursively. | Run folders are skipped. |
| `runtime.py` | The prefill call passed `do_sample` twice, so every GPU run raised `TypeError`. | One set of arguments. |
| `ncu_profile.py` | The kernel regex was unquoted, so the shell split the command at each `\|`. | Quoted; ncu options now go before the program. |
| `background_monitor.py` | A throttle change made the sampler thread take its own lock twice and hang. | Re-entrant lock. |
| `requirements.txt`, `kvstress_api.py` | `accelerate`, `hqq`, `pandas`, `datasets` were needed but not listed. | Listed. |

## Measurement fixes

| File | Problem | Fix |
|---|---|---|
| `runtime.py` | Phase marking ran a prefill-only generation and then the full generation, so every measured call paid for prefill twice. On the T4 this reported 5.2 s and 5 tokens/s for a run that takes 3.0 s and 18 tokens/s. | Prefill and decode are marked inside one generation. |
| `runtime.py` | A run could stop early at EOS, so token counts differed between dtypes. | Every run generates exactly `max_new_tokens`. |
| `runtime.py` | `vram_split()` read allocated memory after generation had freed it and reported zeros. | Uses the allocator's peak. |
| `background_monitor.py` | Phase marker rows were overwritten and never written by the runner. | Every sample row carries its phase; `stress_runner.py` connects the monitor to `generate()`. |
| `system_monitor.py`, `analyze_csv.py`, `assess_why.py` | Every sample was counted as throttled ("Not Active" matched the pattern). | Throttling is read from the NVML reason bits; idle is not throttling. |
| `sweep.py` | Quality was scored only with a late needle. The quantized cache keeps the newest 128 tokens unquantized, so that needle never read quantized entries. | Scored early, middle and late, with a column for each. |
| `sweep.py` | A cut-off run lost everything. | The CSV is rewritten after every cell. |
| `sweep.py`, `runtime.py`, `background_monitor.py` | The monitor tagged needle scoring as `idle`, so "idle" power included scoring load. | Scoring is tagged `quality`; the phase summary lists every phase it saw. (Added after the Evaluation 2 runs: those result files still show scoring as `idle`.) |
| `assess_why.py`, `claim_compare.py` | "INT8 itself ran out of memory in 5 cells" read as a quantization failure when BF16 failed in the same cells. | The line also says in how many of those cells BF16 ran out of memory. |
| `negative_tests.py` | The contradictory-flags test started a real GPU sweep when a GPU was present. | It names a model that does not exist, so the run stops at model loading. |

## Comparison logic

`claim_compare.py` (new). A favorable CSV and a stressed CSV cover different context lengths, so
"stressed mean minus favorable mean" mostly measured the longer context. Every quantized number is
now measured against BF16 at the same context and batch size, and the favorable and stressed values
are shown side by side. Used by `assess_why.py`, `visualize_deltas.py`, `dashboard.py` and
`organize_and_dashboard.py`. The dashboard also labels dry-run numbers as synthetic.

## Experiments that now test their claim

| Experiment | Before | Now |
|---|---|---|
| Failure prompts | Recorded in a text file, never run. | `prompt_eval.py` (new) runs every prompt with BF16, INT8 and INT4 and scores it against the expected answer and against the BF16 output. |
| Hard needles | `needles_override: "hard"` was never read. | The stressed quality run uses the multi-word and calculation needles. |
| Prefix caching | No cache was reused between turns. | `prefix_stress.run_prefix_probe` reuses the cached prefix by longest common token prefix and reports TTFT with and without it. |
| Paging | Compared paged blocks with the exact sum of lengths, so paging always looked worse. | Compares with a contiguous max-length slot per sequence, plus a block-size ablation. |
| Quantizer setting | Not examined. | `axis_check.py` (new) repeats the failure prompts with the HQQ grouping axis the transformers docs recommend. |

## New files

| File | Purpose |
|---|---|
| `claim_compare.py` | Quantized cell against the BF16 cell at the same context and batch. |
| `prompt_eval.py` | Runs and scores prompts with BF16, INT8 and INT4. |
| `axis_check.py` | Failure prompts with HQQ grouping axis 1. |
| `summarize_trace.py` | Reduces the 230 MB profiler trace to `kernel_summary.json`: time, launches and kernel types per phase. |
| `run_gpu.ipynb` | Colab notebook that runs every experiment in order. The earlier file of this name was empty. |

## New options

- `stress_runner.py --model`, `--trials`, `--warmup`, `--max-new-tokens`, `--stressed-contexts`, `--stressed-batch-sizes`, and a working `--list`.
- `kvstress.py --model`.
- `paged_experiment.py --block-size`, `--reserve-len`.

Overrides are written into each `*_summary.json`.

## Known limitations

- `ncu_profile.py --phase decode` skips only 8 launches, which is still inside prefill. A decode-only profile needs the NVTX range filter.
- Substring scoring is lenient: a garbled answer that happens to contain the expected word is counted correct.
- One model, one GPU, one quantizer backend (HQQ) were measured.
