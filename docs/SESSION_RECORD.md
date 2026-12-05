# Session record and runbook

Project: **kv-cache-quant-harness** (Evaluation 2, course *Programming AI Accelerators*)
Written: 16 November 2026. Results measured: 15 November 2026, 22:05 to 23:15 UTC, on Google Colab.

This file is the memory of the working session in which the harness was reviewed, repaired, run on a
GPU and written up. If the chat history is gone, this file plus the repository is enough to
understand what was done, repeat it, and run it on another GPU.

Contents

1. Snapshot: where the project stands
2. What happened, in order
3. Final results
4. How to run everything again on Google Colab
5. Running on another GPU
6. Problems we hit and how each was solved
7. What changed in the code
8. What is in the final zip
9. Updating the GitHub repository
10. How the PDFs were made and how to rebuild them
11. Open items
12. Facts to keep straight
13. Context to paste into a new chat

---

## 1. Snapshot: where the project stands

| Item | State |
|---|---|
| Goal | Re-test four published KV-cache claims under favorable and stressed conditions and report where each holds |
| Team | Piyush Kumar Agarwal (2025201082), V Surya Savarni Kumar (2026901004), Y Poorna Sahiti (2026901012) |
| Repository | https://github.com/SuryaV9/kv-cache-quant-harness |
| Model and GPU | `Qwen/Qwen2.5-3B-Instruct`, Tesla T4 16 GB, Google Colab free tier |
| Cache types | BF16, INT8, INT4 (Hugging Face quantized cache, HQQ backend) |
| Experiments | All run. Results in `eval2_results/` |
| Code | 37 Python files: 17 changed and 4 added for Evaluation 2 (section 7) |
| Deliverables | Presentation PDF (22 slides), understanding guide PDF (27 pages), this record, the final zip |
| Due | Evaluation 2, 16 November 2026 |

## 2. What happened, in order

1. **Review.** All documents and all code files were read end to end. The code did not run as
   delivered: two files had leftover merge text and failed to import, a duplicated argument made
   every GPU run raise `TypeError`, the Nsight Compute command was broken by an unquoted `|`, and
   the monitor could deadlock. Beyond that, several experiments did not test what they claimed
   (section 7).
2. **Repair, step by step.** Fixed files were returned with the same file names so they could be
   dropped in place. `run_gpu.ipynb` turned out to be an empty file in the source.
3. **Finding a free GPU.** Kaggle: the accelerator option did not appear in the notebook settings
   (on Kaggle this usually means the account's phone number is not verified). Lightning AI could not
   be used either. Google Colab with a T4 worked and was used for everything.
4. **First real run.** A small check (`report.py`, 1,024 tokens) reported 5.21 s and 5.0 tokens/s.
   That was too slow. Cause: to mark the prefill phase, `runtime.generate` ran a prefill-only
   generation and then the full generation, so every measured call paid for prefill twice. After the
   fix the same cell measured 2.98 s and 18.5 tokens/s (`eval2_results/fix_evidence.json`).
5. **Failure prompts.** `prompt_eval.py` ran the eight failure prompts with all three cache types:
   INT8 gave exactly the BF16 output on 8 of 8, INT4 on 1 of 8.
6. **Configuration check.** `axis_check.py` repeated the prompts with the HQQ grouping axis the
   Transformers documentation recommends (axis 1). Same result, so INT4's failure is not our setting.
7. **Main runs**, in this order: prefix caching, quality, memory, then Nsight Compute, the profiler
   trace and the memory split. The paging experiment needs no GPU and was run alongside. The quality
   run looked stuck at the 8,192-token cells; it was not, those cells were running out of memory,
   which is a result. No rerun was needed.
8. **Memory wall.** The quality run had already shown all three cache types failing at 8,192
   tokens, so the memory run used contexts on both sides of the limit (4,096 and 6,144 fit, 8,192
   and above do not) and batch sizes 1 and 2. All three cache types fit and fail together. The out-of-memory message and `vram_split.json` showed why:
   the attention score matrix, not the cache.
9. **Review of the results.** Three things were found in our own numbers and are stated openly:
   the 1,024-token latency overhead is overstated because BF16 was measured on a cooler GPU; one
   failure prompt (`coref_long`) cannot be scored reliably; the Nsight Compute "decode" file holds
   prefill kernels.
10. **Repository.** Upload packages and instructions were prepared (section 9).
11. **Write-up.** The presentation, the understanding guide, this record, updated documents, a
    working `run_gpu.ipynb` and the final zip.

## 3. Final results

All from `eval2_results/`. Memory is in GiB (1024^3 bytes); the harness prints it as "GB".

### The four verdicts

| Claim | Favorable | Stressed | Verdict |
|---|---|---|---|
| Quality: INT8 / INT4 lose under 1-2% | INT8 equals BF16. INT4 loses 0.15 to 0.26 points. | INT8 equals BF16. INT4 loses 0.33 and matches BF16 on 1 of 8 prompts. | Holds for INT8, breaks for INT4 |
| Memory: a quantized cache fits longer contexts | Saves 0.02 to 0.10 GiB of 6 to 8 GiB. | All three fit and fail together, up to 30,720 tokens. | Breaks on this setup |
| Prefix caching: first token 3-10x faster | 3.89x | 1.0x | Holds with a stable prefix |
| Paging: waste from 60-80% to under 4% | 53% → 0% | 63% → 0.4% (16-token blocks), 29% (1,024-token blocks) | Holds at small blocks |

### Quality run (3 trials per cell)

| Context | Cache | Peak GiB | Total s | Prefill s | Decode s | Energy J | Needle score |
|---|---|---|---|---|---|---|---|
| 1,024 | BF16 | 5.985 | 4.155 | 2.242 | 1.913 | 274 | 0.963 |
| 1,024 | INT8 | 5.969 | 4.980 | 2.920 | 2.060 | 326 | 0.963 |
| 1,024 | INT4 | 5.961 | 5.346 | 3.083 | 2.263 | 346 | 0.704 |
| 2,048 | BF16 | 6.503 | 7.815 | 5.864 | 1.951 | 514 | 0.963 |
| 2,048 | INT8 | 6.472 | 8.433 | 6.465 | 1.968 | 548 | 0.963 |
| 2,048 | INT4 | 6.455 | 8.998 | 6.704 | 2.294 | 585 | 0.815 |
| 4,096 (hard needles) | BF16 | 8.409 | 18.345 | 13.392 | 4.952 | 1,214 | 1.000 |
| 4,096 (hard needles) | INT8 | 8.345 | 19.342 | 13.908 | 5.434 | 1,273 | 1.000 |
| 4,096 (hard needles) | INT4 | 8.310 | 19.511 | 14.116 | 5.395 | 1,290 | 0.667 |
| 8,192 | all three | out of memory | | | | | |

Latency added compared with BF16: INT8 +19.9%, +7.9%, +5.4%; INT4 +28.7%, +15.1%, +6.4% (at 1,024,
2,048, 4,096 tokens). The 1,024-token values are overstated (section 6, "GPU temperature").
Perplexity at 1,024 tokens: BF16 11.77, INT8 11.79.

### Failure prompts

| | BF16 | INT8 | INT4 |
|---|---|---|---|
| Same output as BF16 | – | 8 of 8 | 1 of 8 |
| Correct on the 7 reliably scorable prompts | 6 | 6 | 1 |

Identical with HQQ axis 1.

### Memory run (1 trial, no warmup; peak GiB as BF16 / INT8 / INT4)

| Context | Batch 1 | Batch 2 |
|---|---|---|
| 2,048 | 6.50 / 6.47 / 6.46 | not run |
| 4,096 | 8.41 / 8.35 / 8.31 | 11.00 / 10.87 / 10.80 |
| 6,144 | 11.47 / 11.38 / 11.32 | all fail |
| 8,192 | all fail | not run |
| 16,384 | all fail | all fail |
| 30,720 | all fail | all fail |

At 4,096 tokens: weights 5.75 GiB, prefill working memory 2.52 GiB, BF16 cache 0.14 GiB. The
allocation that fails at 8,192 tokens is 4,294,967,296 bytes for every cache type
(batch × 16 heads × context² × 4 bytes).

### Prefix caching, paging, system, kernels

- Prefix: stable prefix 1,538 tokens reused, time to first token 5.25 s → 1.35 s (3.89x). Changing
  prefix: 0 reused, 5.88 s → 5.87 s (1.0x). Same first token on all 16 turns.
- Paging, irregular lengths: contiguous 63.2% waste; blocks of 16 / 64 / 256 / 1,024 tokens waste
  0.4% / 1.8% / 8.8% / 28.8%.
- System: power cap active on 97-100% of prefill samples (about 67 W). Same BF16 2,048-token cell:
  4.80 s prefill at 51 °C and 1,019 MHz, 5.68 s at 75 °C and 838 MHz.
- Profiler (INT8, 2,048 tokens, 32 new): prefill 5.91 s, kernels busy 4.73 s, 14,942 launches, 81%
  BF16 matrix multiply in 252 launches. Decode 3.16 s, kernels busy 1.53 s, 72,216 launches.
- Nsight Compute, 15 prefill launches: BF16 multiply 34-50% warps active, 110 registers per thread,
  5-18% memory throughput; float32 multiply 46-50%, 122, 17-31%.

## 4. How to run everything again on Google Colab

The notebook `run_gpu.ipynb` does all of this. The steps below are the same thing by hand, with the
time each took on a T4. Total: about 75 minutes plus the model download (about 6 GB, first time only).

1. Open https://colab.research.google.com and upload `run_gpu.ipynb` (*File > Upload notebook*).
2. *Runtime > Change runtime type > T4 GPU > Save*.
3. Run the cells in order. When step 3 asks, upload `kv-cache-quant-harness_eval2_final.zip`.
4. After any long step, run cell 5b: it downloads a checkpoint zip of `results/`. Colab deletes all
   files when the runtime disconnects.
5. The last cell downloads `results_final.zip`.

The commands, in the order the notebook runs them:

| # | Step | Command | Time on T4 |
|---|---|---|---|
| 1 | Check the GPU | `nvidia-smi` | – |
| 2 | Install | `pip install -q -r requirements.txt` | 1 min |
| 3 | Dry run | `python kvstress.py --all --dry-run --dashboard`, then move `results/` to `results_dryrun/` | 1 min |
| 4 | Quick check and perplexity | `python report.py --dtypes bf16,int8 --contexts 1024 --n-trials 1 --max-new-tokens 16` | 3 min |
| 5 | Failure prompts | `python prompt_eval.py --failure-prompts --out results` | 5 min |
| 6 | HQQ axis check | `python axis_check.py` | 5 min |
| 7 | Prefix caching | `python stress_runner.py --vector prefix_caching_claim --real` | 5 min |
| 8 | Quality | `python stress_runner.py --vector quant_quality_claim --real --stressed-contexts 4096,8192 --stressed-batch-sizes 1` | 31 min |
| 9 | Memory | `python stress_runner.py --vector memory_crossover_claim --real --trials 1 --warmup 0 --max-new-tokens 16 --stressed-contexts 4096,6144,16384,30720 --stressed-batch-sizes 1,2` | 10 min |
| 10 | Paging | `python paged_experiment.py` | seconds |
| 11 | Memory split | `python -c "import json, runtime; m,t=runtime.load_model('Qwen/Qwen2.5-3B-Instruct'); s=runtime.vram_split(m,t,context_len=4096,dtype='bf16'); json.dump(s,open('results/vram_split.json','w'),indent=2); print(s)"` | 2 min |
| 12 | Timeline | `python profiler_export.py --dtype int8 --context 2048 --max-new 32` then `python summarize_trace.py results/profiler/trace.json` | a few min |
| 13 | Kernel counters | `python -c "from pathlib import Path; from kvstress_api import run_ncu_separately; run_ncu_separately(Path('results'))"` | a few min |
| 14 | Assessment, plots, dashboard | `python assess_why.py results`, `python visualize_deltas.py results`, `python dashboard.py` | under 1 min |
| 15 | Zip | `cd results && zip -q -r ../results_final.zip . -x "profiler/trace.json"` | – |

What to expect while it runs:

- **Step 4** should report about 3 s total and about 18 tokens/s decode for BF16 at 1,024 tokens. If
  it reports about 5 s and 5 tokens/s, an old `runtime.py` is being used.
- **Step 8** prints out-of-memory messages for the three 8,192-token cells and then finishes.
  That is the expected result, not a failure.
- **Step 9** prints out-of-memory messages for most stressed cells. Also expected.
- **Step 13** needs `ncu`. On Colab it was available. If `which ncu` prints nothing the helper tries
  `apt-get install nsight-compute`; we have not verified that this works on other images. Everything
  else works without it.
- In step 8, a cell that prints nothing for a few minutes is scoring quality (27 short generations
  per cell). It has not stopped.
- The times for steps 7, 8 and 9 come from the monitor's timestamps. The other times are approximate.

To check the results against ours, compare with section 3. Memory and fit / fail should match
closely on any T4. Timings can differ by up to about 20% with GPU temperature.

## 5. Running on another GPU

### Another T4 (Kaggle, another Colab account)

Nothing to change. On **Kaggle with "GPU T4 x2"** keep the first notebook cell
(`%env CUDA_VISIBLE_DEVICES=0`): with two GPUs visible, `device_map="auto"` splits the model across
them and the memory results are no longer comparable. On Kaggle, add the zip as a dataset or use
*File > Upload*, and set `USE_ZIP = False` to clone the repository if it is up to date. Internet must
be switched on in the notebook settings to download the model.

### A larger GPU (L4, A10, RTX 3090 / 4090, A100)

Only the stressed context lengths need to change, so that some cells fit and some do not. Estimate
from our T4 measurements:

```
peak GiB ≈ 5.75 + 2.5 × batch × 16 × context² × 4 / 2^30 + context × batch × 36,864 / 2^30
           weights   prefill working memory                 BF16 cache
```

| GPU memory | Largest batch-1 context that should fit | Suggested `MEMORY_STRESSED_CONTEXTS` |
|---|---|---|
| 16 GB (T4) | 6,144 (measured) | `4096,6144,16384,30720` |
| 24 GB (L4, A10, 3090, 4090) | about 9,000 to 10,000 | `8192,10240,12288,16384` |
| 40 GB (A100 40 GB) | about 14,000 | `12288,14336,16384,20480` |
| 80 GB (A100 / H100 80 GB) | about 20,000 to 21,000 | `16384,20480,24576,30720` |

Set them in the first cell of the notebook (`MEMORY_STRESSED_CONTEXTS`, `QUALITY_STRESSED_CONTEXTS`).
For the quality run choose two contexts that fit, or one that fits and one that does not.

These are estimates, not measurements. On a newer GPU the attention path may be different (for
example a native BF16 or memory-efficient kernel), which would change both the working memory and
the kernel names in the profiler. If the peak at a context that fits is far from the estimate, that
difference is itself a finding: record `vram_split.json` at that context.

The model accepts at most 32,768 tokens. 30,720 was used as the largest context to leave room for
the generated tokens.

### A different model

Pass `--model` (the notebook has a `MODEL` variable). For the cache-size formula read
`num_hidden_layers`, `num_key_value_heads` and `hidden_size / num_attention_heads` from the model's
`config.json`. To reproduce the Evaluation 1 crossover, choose a model whose key/value heads equal
its attention heads (for example Phi-3-mini: 393,216 bytes per token).

### A local Linux machine

```bash
git clone https://github.com/SuryaV9/kv-cache-quant-harness.git && cd kv-cache-quant-harness
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python kvstress.py --all --dry-run --dashboard && mv results results_dryrun
```

Then run the commands of section 4 from step 4. Without a GPU only the dry run, the paging
experiment and `negative_tests.py` produce anything.

### Keep timing comparable

The T4 slows by up to about 18% as it heats. For timing runs on any power-capped GPU, either run a
throwaway vector first so the GPU is warm before the first measured cell, or keep the monitor's
`sm_clock` and `temp_c` columns beside every timing you quote.

## 6. Problems we hit and how each was solved

| Problem | Cause | Solution |
|---|---|---|
| Kaggle showed no accelerator option | Usually an unverified phone number on the account | Used Colab |
| `ImportError` / `SyntaxError` on `kvstress.py`, `kvstress_api.py` | Leftover merge text | Removed |
| Every GPU run raised `TypeError` | `do_sample` passed twice in `runtime.py` | One set of generation arguments |
| 5.2 s and 5 tokens/s for a 3 s run | Prefill executed twice per measured call | Phases are marked inside one generation |
| Token counts differed between cache types | Generation stopped early at end-of-sequence | `min_new_tokens = max_new_tokens` |
| Needle score 1.0 for everything | Only a late needle; the newest 128 tokens are never quantized | Needle early, middle and late |
| Prefix vector showed no speedup at all | No cache was reused | Real reuse by longest common prefix |
| `ValueError` from `cache.crop()` | Transformers 5.x accepts only a negative argument | `cache.crop(-(length - reused))` |
| Paging always looked worse than "continuous" | Compared with a perfect allocator | Compared with a max-length slot per sequence |
| Every monitor sample "throttled" | The text "Not Active" matched the pattern | Throttle-reason bits |
| Monitor hung | The sampler thread took its own lock twice | Re-entrant lock |
| `ncu` command ran `gemm`, `fmha` as shell commands | Unquoted pipe characters in the kernel pattern | Quoted |
| Memory split showed zeros | Memory read after it was freed | Allocator peak |
| Quality run looked stuck at 8,192 tokens | The cells were running out of memory and being recorded | Nothing to fix; it is the result |
| First memory run: everything failed | Stressed contexts all above the limit | `--stressed-contexts 4096,6144,16384,30720 --stressed-batch-sizes 1,2` |
| 1,024-token overhead looks large (+20%, +29%) | GPU temperature: BF16 ran first, on a cool GPU | Stated as a caveat; quote the 2,048 and 4,096-token overheads |
| `coref_long` marked correct for a garbled answer | Substring scoring: the output contains "Bob" | Left out of the "reliable" score; stated |
| `ncu/decode_int8.csv` is not decode | `--launch-skip 8` is still inside prefill | Stated; decode-only needs the NVTX range filter |
| `trace.json` is 230 MB | Full profiler trace | Not committed (GitHub rejects files over 100 MB); `summarize_trace.py` writes a small summary |
| Results lost on disconnect | Colab deletes the runtime's files | Checkpoint zips after long steps; the CSV is rewritten after every cell |
| Synthetic and real results mixed | The dry run writes to `results/` too | Move `results/` away after the dry run |
| "GB" in the output | The harness divides by 1024^3 | Documents say GiB |
| `negative_tests.py` started a real sweep on a GPU machine | Test 4 passes `--real` | It now names a model that does not exist |
| Loading the model inside the notebook, then running scripts | The notebook process keeps GPU memory | Every step runs as `!python ...`, never in the notebook process |

## 7. What changed in the code

The full list with reasons is `CHANGES.md`. In short:

- **Changed (17 Python files and `requirements.txt`):** `kvstress.py`, `kvstress_api.py`, `runtime.py`, `sweep.py`, `stress_runner.py`,
  `background_monitor.py`, `system_monitor.py`, `ncu_profile.py`, `prefix_stress.py`,
  `paged_accounting.py`, `paged_experiment.py`, `assess_why.py`, `analyze_csv.py`,
  `visualize_deltas.py`, `dashboard.py`, `organize_and_dashboard.py`, `negative_tests.py`,
  `requirements.txt`.
- **New (4 Python files and the notebook):** `claim_compare.py`, `prompt_eval.py`, `axis_check.py`,
  `summarize_trace.py`, and a working `run_gpu.ipynb`.
- **Unchanged (16 Python files, `LICENSE`, `torch_deps.txt`):** `config.py`, `quality.py`, `perplexity.py`, `report.py`, `feasibility.py`,
  `vectors.py`, `failure_prompts.py`, `environment.py`, `plot.py`, `profiler_export.py`,
  `paired_profile.py`, `ruler_loader.py`, `visualize_csv.py`, `energy_integration.py`,
  `gpu_energy_meter.py`, `cpu_energy_meter.py`, `LICENSE`, `torch_deps.txt`.

Changes made after the GPU runs, which therefore did not affect the measured results: the monitor
tags needle scoring as `quality` instead of `idle`; the assessment says when BF16 failed in the same
cells; `summarize_trace.py`; the safer negative test. They were tested without a GPU (dry run,
negative tests, a small random model on CPU, and `summarize_trace.py` on the real trace, where it
reproduces the published numbers exactly).

## 8. What is in the final zip

`kv-cache-quant-harness_eval2_final.zip` unpacks to one folder, laid out like the repository:

```
kv-cache-quant-harness/
├── README.md                 overview and results table
├── CHANGES.md                what changed for Evaluation 2 and why
├── EXPERIMENTS.md            each experiment: command, output, what we measured
├── SKILL.md                  instructions for an LLM agent that runs the harness
├── LICENSE, requirements.txt, torch_deps.txt
├── run_gpu.ipynb             Colab notebook: every experiment in order
├── *.py                      37 Python files (section 7)
├── docs/
│   ├── KV-Cache_Stress_Harness_Evaluation_2.pdf          the presentation
│   ├── KV-Cache_Stress_Harness_Understanding_Guide.pdf   the team guide
│   ├── SESSION_RECORD.md                                 this file
│   ├── COMPLETE_GUIDE.md                                 technical reference
│   ├── Evaluation2_Speaker_Notes.md                      slide-by-slide notes
│   └── build/                                            scripts and charts that make the two PDFs
└── eval2_results/            measured results (README.md inside lists every file)
```

Not included: `profiler/trace.json` (230 MB). Its summary is
`eval2_results/profiler/kernel_summary.json`.

## 9. Updating the GitHub repository

The simplest way that keeps folders intact is **GitHub Desktop** or the command line. The web page's
*Add file > Upload files* also works, but folders must be dragged in, not picked.

Command line (needs git and a personal access token or SSH key for the account that owns the repository):

```bash
git clone https://github.com/SuryaV9/kv-cache-quant-harness.git
cd kv-cache-quant-harness
# copy everything from the unzipped kv-cache-quant-harness/ folder into this folder, replacing files
git add -A
git status                      # check the list
git commit -m "Evaluation 2: fixes, new experiments, results, documents"
git push
```

Each push or web upload becomes a new commit on top of the old ones; nothing is lost and the history
shows what changed.

Files to delete from the repository if they are there, because they are replaced:

- `docs/KV_Cache_Stress_Harness_Guide.pdf` (replaced by the understanding guide)
- `COMPLETE_GUIDE.md` and `Evaluation2_Speaker_Notes.md` in the repository root, if present (they
  now live in `docs/`)

We could not see the repository's `docs/` folder during the session, so check it after uploading.

## 10. How the PDFs were made and how to rebuild them

Both PDFs are generated by scripts in `docs/build/`, and every number in them is read from
`eval2_results/` by `docs/build/data.py`. Nothing is typed in by hand except the Nsight Compute
ranges and the Evaluation 1 recap.

```bash
pip install matplotlib playwright
cd docs/build
python charts.py            # charts/*.svg and *.png
python build_deck.py        # ../KV-Cache_Stress_Harness_Evaluation_2.pdf
python build_guide.py       # ../KV-Cache_Stress_Harness_Understanding_Guide.pdf
```

Requirements: Google Chrome (set the environment variable `CHROME` to its path if it is not
`/usr/bin/google-chrome`), the fonts Inter, Lora and DejaVu Sans Mono, and `pdfinfo` / `pdftotext`
(poppler) for the guide's page numbers. After new GPU runs, copy the new `results/` over
`eval2_results/` and rebuild; then re-read the text, because sentences that interpret the numbers
(for example "no crossover") are written for the T4 results and will not change by themselves.

To change the names on the title slide, edit `AUTHORS` at the top of `build_deck.py`.

## 11. Open items

- Decode-only kernel counters: use Nsight Compute's NVTX filter on the `decode` range.
- Memory-efficient attention or chunked prefill, then re-test the memory claim.
- FP16 weights on the T4 (the BF16 multiply runs as a generic kernel there).
- A large-cache model (for example Phi-3-mini) in this harness, to show the Evaluation 1 crossover
  next to these results.
- The Quanto backend; more failure prompts; stricter scoring than substring match.
- Re-run the quality vector with a warm GPU so the 1,024-token overhead is clean.
- Combine prefix caching with a quantized cache (only BF16 was measured).
- Not verified in the session: whether the repository upload was completed, and the contents of the
  repository's `docs/` folder.

## 12. Facts to keep straight

| Fact | Value |
|---|---|
| Model shape | 36 layers, 16 attention heads, 2 key/value heads (grouped-query attention), head size 128 |
| Cache per token, BF16 | 2 × 36 × 2 × 128 × 2 bytes = 36,864 bytes (Phi-3-mini: 393,216) |
| Cache formula | KV bytes = 2 × layers × KV heads × head size × sequence length × batch × bytes per number |
| Weights on the GPU | 5.75 GiB (BF16) |
| GPU memory | 16 GB card, 14.56 GiB usable |
| Attention score matrix | batch × 16 × context² × 4 bytes: 1 GiB at 4,096 tokens, 4 GiB at 8,192 |
| Quantized cache | `cache_implementation="quantized"`, `cache_config={"backend": "hqq", "nbits": 8 or 4}`; newest 128 tokens unquantized |
| Needle test | 9 needles × 3 positions = 27 questions per cell; hard set 4 × 3 = 12 |
| Trials | 3 after 1 warmup (quality, prefix); 1 and 0 (memory) |
| New tokens | 32 favorable, 64 stressed quality, 16 memory run |
| Throttle bits | 0x4 power cap, 0x8 hardware slowdown, 0x20 / 0x40 thermal; 0x1 is idle, not throttling |
| Units | The harness prints GiB as "GB" |
| Software | Python 3.13 on Colab at the time. The code was developed against Transformers 5.23; the exact Colab versions were not recorded. The notebook now writes them to `pip_versions.txt` on every run |

## 13. Context to paste into a new chat

> We are finishing a course project, kv-cache-quant-harness (repository
> github.com/SuryaV9/kv-cache-quant-harness). It re-tests four published KV-cache claims (INT8/INT4
> quality, memory crossover, prefix caching, PagedAttention-style paging) under favorable and
> stressed conditions. Everything was measured on a Tesla T4 on Colab with Qwen/Qwen2.5-3B-Instruct
> using the Hugging Face quantized cache with the HQQ backend. Results: INT8 matches BF16 and INT4
> breaks; no memory crossover because the cache is tiny (36,864 bytes per token) and the attention
> score matrix is what runs out of memory; prefix caching gives 3.89x only with a stable prefix;
> paging holds at small block sizes. The file docs/SESSION_RECORD.md in the repository records
> every step, command, problem and fix; eval2_results/ holds the measured files; CHANGES.md lists
> the code changes; run_gpu.ipynb runs everything on a GPU. Please read docs/SESSION_RECORD.md first.
