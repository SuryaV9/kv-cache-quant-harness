# Evaluation 3: running the experiments

**Automatic (recommended):** `eval3_autorun.ipynb` + `run_eval3.py` run every experiment for the GPU
the session has, with a preflight, cooling before each measurement, retries, phone notifications,
results on Google Drive and resume after a disconnect. Step-by-step instructions for a first-time
Colab user are in the beginner guide. The rest of this page is the reference.

## What runs where (`python run_eval3.py --list` on each GPU)

| GPU session | Step | What |
|---|---|---|
| L4 | f1_capacity | Feedback 1: most users per cache type, Qwen2.5-3B, 8K-32K, and the cost there |
| L4 | f1_quality_long | Feedback 1: answer quality at 24K and 32K (BF16, HQQ INT8/INT4, KIVI 4/2-bit) |
| L4 | f1_prompts | Feedback 1: failure prompts, strict checker |
| L4 | f2_capacity | Feedback 2: the same search with Phi-3-mini, including KIVI |
| L4 | f2_quality, f2_prompts, f2_vram_split | Feedback 2: quality, prompts, memory split |
| L4 | kivi_setup | KIVI's own environment, FlashAttention, CUDA kernel |
| L4 | kivi_official | KIVI's official code on Mistral-7B: FP16, 4-bit, 2-bit (needles, prompts, users, speed) |
| L4 | kivi_compare | Our KIVI against the official code, token by token |
| L4 | kivi_ours_mistral | KIVI vs HQQ on Mistral-7B in the harness |
| L4 | kv_ablation | HQQ INT4 settings with KIVI's ideas |
| L4 | kivi_qwen_quality | KIVI on Qwen2.5-3B: needle quality |
| T4 | t4_kernel_check | Which attention kernels the T4 runs with BF16 / FP16 |
| T4 | s0_memory | Evaluation 2's T4 memory sweep again, warmup + 3 trials |
| T4 | t4_fp16_efficient, t4_fp16_math, t4_fp16_quality | The attention-path experiment and its control |
| T4 | f2_t4_phi3 | Phi-3-mini at the Evaluation 1 settings |

Useful commands: `--preflight-only`, `--skip-preflight`, `--only step1,step2`, `--redo step`.
Files on Drive (`kv_eval3/`): `results_eval3/progress.log` (live), `state_<GPU>.json`,
`results_eval3/RUN_SUMMARY_<GPU>.md`, `results_eval3/logs/<step>.log`, `results_eval3/report/`.

## Manual alternative

`eval3_runs.ipynb` runs the core experiments cell by cell (no KIVI). The sections below describe it.


## What is in the zip

`kv-cache-quant-harness_eval3.zip` is the full repository with the Evaluation 3 changes. Nothing from
Evaluation 2 was removed.

| File | What it is | Needs a GPU |
|---|---|---|
| `eval3_runs.ipynb` | Colab notebook: every Evaluation 3 experiment, in order (parts A-F) | yes |
| `capacity_search.py` | Feedback 1 and 2: largest number of users per cache type, then the cost there | yes |
| `kv_ablation.py` | INT4 quantizer settings (KIVI ideas) against BF16 | yes |
| `predict.py` | Prediction tool: memory, out-of-memory points, "quantize or not", from the config alone | no |
| `analyze_eval3.py` | Turns `results_eval3/` into charts and `EVAL3_RESULTS.md` | no |
| `runtime.py` (changed) | `KVH_*` settings: FP16 weights, attention kernel, quantizer options | - |
| `prompt_eval.py`, `failure_prompts.py` (changed) | Strict answer checker | - |
| `stress_runner.py` (changed) | `--out` and `--conditions` options | - |
| `requirements.txt` (changed) | Pinned to the versions of the Evaluation 2 L4 runs | - |
| `eval3/PREDICTIONS_BEFORE_RUNS.md` | What the tool predicts for every Evaluation 3 run, written before the runs | - |
| `eval3/VALIDATION.md`, `eval3/validation/` | Prediction tool checked against all Evaluation 1 and 2 rows, with the chart | - |
| `eval3/EVAL2_CORRECTIONS.md` | Evaluation 2 deck issues, evidence and corrected wording | - |
| `eval3/EVAL3_SLIDE_PLAN.md` | Slide-by-slide plan for the Evaluation 3 deck | - |

## Steps

1. **Commit before running anything.** Unzip over a clean checkout of the repository and commit. Do it
   before the first run, so the commit date shows `eval3/PREDICTIONS_BEFORE_RUNS.md` was written before
   the measurements. Do not edit that file afterwards.
   ```
   git checkout -b eval3
   unzip -o kv-cache-quant-harness_eval3.zip -d ..        # the zip holds the kv-cache-quant-harness/ folder
   git add -A && git commit -m "Evaluation 3: prediction tool, capacity search, INT4 ablation, notebook"
   git push -u origin eval3
   ```
2. **Open `eval3_runs.ipynb` in Colab** (File > Upload notebook).
3. **L4 session (parts A, B, C, about 4 hours in total):**
   1. *Runtime > Change runtime type > L4*.
   2. Run the setup cells. When asked, upload `kv-cache-quant-harness_eval3.zip`.
   3. Run part A, then the Save cell. Send me that zip straight away: I check the first results while
      the rest runs.
   4. Run part B, then Save. Then part C, then Save.
   5. If Colab disconnects: reconnect, run the setup cells again, and re-run the part that was cut off.
4. **T4 session (parts D, E, F, about 2.5 hours):** the same, with *T4* as the runtime. Part E1 runs in
   seconds; send its output (`results_eval3/t4_kernel_check.txt`) as soon as you have it, because it
   decides how slide 12 reads.
5. **If a cell fails** with anything other than "out of memory": copy the last 30 lines of the error and
   send them. Out-of-memory lines are expected in parts A, B, D, E and F: they are the measurements.
6. **Send every `results_eval3_*.zip`.** I merge them, run `analyze_eval3.py`, check every number
   against its source file, and fill the deck.
7. **Laptop (RTX 3050 Ti):** after the GPU runs, rehearse the live demo on the laptop that will be used
   on the day:
   ```
   pip install -r requirements.txt
   python predict.py --model Qwen/Qwen2.5-0.5B-Instruct --gpu RTX3050TI-LAPTOP --max-users --contexts 4096,8192
   python capacity_search.py --model Qwen/Qwen2.5-0.5B-Instruct --contexts 4096 --max-batch 16 --skip-measure --out results_demo
   ```
   Record the screen while it runs: that is the backup if the live demo fails.
8. **Review the deck** when I send it, and rehearse to about 12 minutes.

## Without a GPU (works now)

```
python predict.py --validate                # re-creates eval3/validation/ from the Evaluation 1 and 2 rows
python predict.py --model microsoft/Phi-3-mini-128k-instruct --gpu L4 --max-users --contexts 4096,8192,16384,32768
python predict.py --model Qwen/Qwen2.5-3B-Instruct --gpu T4 --weights fp16 --contexts 4096,8192,16384
```

## Settings added to the harness

Read from environment variables by every script, so no command changes. Unset means Evaluation 2 behavior.
Each sweep row records them (`weights_dtype`, `attn`, `sdpa_backend`, `kv_options` columns).

| Variable | Values | Effect |
|---|---|---|
| `KVH_WEIGHTS_DTYPE` | `bf16` (default), `fp16` | weight precision; the unquantized cache follows it |
| `KVH_ATTN` | `sdpa` (default), `eager` | transformers attention implementation |
| `KVH_SDPA_BACKEND` | `auto` (default), `math`, `efficient`, `flash` | forces one PyTorch attention kernel; raises an error if it cannot run |
| `KVH_KV_AXIS_KEY`, `KVH_KV_AXIS_VALUE` | `0`, `1` | HQQ grouping axis for keys / values |
| `KVH_KV_GROUP_SIZE` | e.g. `32`, `64`, `128` | values per quantization group (default 64) |
| `KVH_KV_RESIDUAL` | e.g. `128`, `512` | newest generated tokens kept in full precision (default 128) |

## What was tested here, and what was not

Tested without a GPU, on a small randomly initialised model: every new setting reaches the cache and the
attention call (including callers that build their own `cache_config`), the strict checker, the batch
search (including the cap), `kv_ablation.py` end to end, `stress_runner.py --out --conditions`,
`predict.py --validate`, and `analyze_eval3.py` on stand-in folders built from the Evaluation 2 files.

Not tested: anything on a GPU. The first Colab run of each part is the real test; send errors as in step 5.
