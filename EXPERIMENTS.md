# Experiments

Each experiment below gives the claim, the command, where the output goes, and what we measured on
a Tesla T4 with `Qwen/Qwen2.5-3B-Instruct` (15 November 2026). The measured files are in
`eval2_results/`. Commands assume you are in the project root and write to `results/`.

Memory is in GiB (1024^3 bytes). The harness prints it with the label "GB".

---

## 1. Quantization quality (needle test)

**Claim.** An INT8 or INT4 KV cache loses under 1-2% quality compared with BF16.

```bash
python stress_runner.py --vector quant_quality_claim --real --stressed-contexts 4096,8192 --stressed-batch-sizes 1
```

About 31 minutes on a T4. Output: `quant_quality_claim_favorable.csv`, `_stressed.csv`,
`_summary.json`, and `monitor/quant_quality_claim_*`.

Columns to read: `quality_score` (mean of `quality_early`, `quality_middle`, `quality_late`),
`latency_s`, `prefill_s`, `decode_s`, `energy_j`, `peak_vram_gb`.

| Context | BF16 | INT8 | INT4 |
|---|---|---|---|
| 1,024 tokens | 0.963 | 0.963 | 0.704 |
| 2,048 tokens | 0.963 | 0.963 | 0.815 |
| 4,096 tokens (hard needles) | 1.000 | 1.000 | 0.667 |
| 8,192 tokens | out of memory | out of memory | out of memory |

INT8 matches BF16 at every length and needle position. INT4 is lower at every length and at every
position, including the late one.

Why three needle positions: the quantized cache keeps the newest 128 tokens unquantized, so a needle
placed only at the end never reads quantized entries and the test cannot fail.

## 2. Quantization quality (failure prompts)

```bash
python prompt_eval.py --failure-prompts --out results
python axis_check.py            # same prompts with HQQ grouping axis 1, writes results/axis1/
```

About 5 minutes each. Output: `prompt_results.csv` (one row per prompt and cache type, with the
output text) and `prompt_scores.json`.

| | BF16 | INT8 | INT4 |
|---|---|---|---|
| Same output as BF16 | – | 8 of 8 | 1 of 8 |
| Correct, as scored by the tool | 7 of 8 | 7 of 8 | 2 of 8 |
| Correct, on the 7 prompts that can be scored reliably | 6 of 7 | 6 of 7 | 1 of 7 |

With HQQ axis 1 the three rows are the same.

Two things to know when reading `prompt_results.csv`:

- `multihop_math`: BF16 itself answers 6 where 7.5 is expected, so this prompt does not test the cache.
- `coref_long`: the BF16 answer hedges and is marked correct only because it contains "Bob". INT4's
  garbled output is marked correct for the same reason. This prompt is left out of the "reliable" row.

To run your own prompts: `python prompt_eval.py --prompt-file my_prompts.txt` (one per line), or
`--prompts-json file.json` with `{"prompt": ..., "expected": ...}` entries.

## 3. Perplexity (second opinion for INT8)

```bash
python report.py --dtypes bf16,int8 --contexts 1024 --n-trials 1 --max-new-tokens 16
```

About 3 minutes. Output: `results/report_<gpu>_<model>/perplexity.csv`. BF16 11.77, INT8 11.79 (+0.2%).

## 4. Memory crossover

**Claim.** A quantized KV cache fits a much longer context before running out of memory.

```bash
python stress_runner.py --vector memory_crossover_claim --real --trials 1 --warmup 0 --max-new-tokens 16 \
    --stressed-contexts 4096,6144,16384,30720 --stressed-batch-sizes 1,2
```

About 10 minutes. Output: `memory_crossover_claim_*.csv`. Column to read: `fitted`, then `peak_vram_gb`.

| Context | Batch 1 | Batch 2 |
|---|---|---|
| 2,048 | all fit (6.50 / 6.47 / 6.46) | not run |
| 4,096 | all fit (8.41 / 8.35 / 8.31) | all fit (11.00 / 10.87 / 10.80) |
| 6,144 | all fit (11.47 / 11.38 / 11.32) | all fail |
| 8,192 | all fail | not run |
| 16,384 | all fail | all fail |
| 30,720 | all fail | all fail |

Peak GiB as BF16 / INT8 / INT4. There is no cell where BF16 fails and a quantized cache fits. The
largest saving is 0.19 GiB of 11.0 GiB.

This run uses one trial and no warmup: use it for memory and fit / fail, not for speed.

For a different GPU, choose stressed contexts around its memory limit. A rough guide from our T4
measurements (the attention path may differ on other GPUs, so treat it as a starting point):

```
peak GiB ≈ 5.75 (weights) + 2.5 × batch × 16 × context² × 4 / 2^30 + cache
```

## 5. Where the memory goes

```bash
python -c "import json, runtime; m,t=runtime.load_model('Qwen/Qwen2.5-3B-Instruct'); s=runtime.vram_split(m,t,context_len=4096,dtype='bf16'); json.dump(s,open('results/vram_split.json','w'),indent=2); print(s)"
```

At 4,096 tokens: weights 5.75 GiB, added during prefill 2.66 GiB, added during decode 0. The BF16
cache at that length is 0.14 GiB by the formula `2 × 36 layers × 2 KV heads × 128 × 2 bytes` per
token, so about 2.52 GiB is prefill working memory. The out-of-memory message at 8,192 tokens asks
for 4,294,967,296 bytes for every cache type: `batch × 16 heads × context² × 4 bytes`, the attention
score matrix.

## 6. Prefix caching

**Claim.** Prefix caching gives 3-10x lower time to first token.

```bash
python stress_runner.py --vector prefix_caching_claim --real
```

About 4 minutes. Output: `prefix_caching_claim_favorable_prefix.json` and `_stressed_prefix.json`.

| | Tokens reused per turn | TTFT without cache | TTFT with cache | Speedup |
|---|---|---|---|---|
| Stable prefix (1,536 of 2,048 tokens shared) | 1,538 | 5.25 s | 1.35 s | 3.89x |
| Prefix changes at its start every turn | 0 | 5.88 s | 5.87 s | 1.0x |

The first generated token is the same with and without the cache on every turn. With 75% of the
prompt reused the most that can be gained is about 4x, so the measurement sits at the limit.

## 7. Paging (accounting model)

**Claim.** Block-based paging cuts wasted cache memory from 60-80% to under 4%.

```bash
python paged_experiment.py
```

Seconds, no GPU needed. Output: `paged_attention_claim_summary.json`.

| Sequence lengths | Contiguous slot per sequence | 16-token blocks | 64 | 256 | 1,024 |
|---|---|---|---|---|---|
| 4 regular (512 to 4,096) | 53.1% | 0.0% | 0.0% | 0.0% | 6.2% |
| 12 irregular (100 to 4,123) | 63.2% | 0.4% | 1.8% | 8.8% | 28.8% |

Share of reserved token slots that hold no token. This models the allocation policy; it does not run
a serving engine or measure GPU memory.

## 8. System behaviour

Written during every vector by the background monitor: `monitor/<vector>_<mode>_samples.csv` (one row
about every 0.3 s: utilisation, power, temperature, clocks, throttle reason, phase) and
`_commentary.log`. The per-phase means are in each `*_summary.json` under `favorable_phases` and
`stressed_phases`.

What we saw: the T4 was at its software power cap (throttle bit 0x4) on 97-100% of prefill samples
at about 67 W. Its clock in prefill was about 1,019 MHz at 51 °C and 838 MHz at 75 °C, and the same
BF16 2,048-token cell took 4.80 s and 5.68 s of prefill in those two states.

## 9. Timeline

```bash
python profiler_export.py --dtype int8 --context 2048 --max-new 32
python summarize_trace.py results/profiler/trace.json
```

A few minutes. `trace.json` (about 230 MB) opens in https://ui.perfetto.dev and shows `prefill` and
`decode` ranges. `kernel_summary.json` is the small summary.

| Phase | Duration | Kernels busy | Launches | Main kernels |
|---|---|---|---|---|
| Prefill | 5.91 s | 4.73 s | 14,942 | BF16 matrix multiply 81% (252 launches), elementwise 11%, float32 matrix multiply 5% |
| Decode | 3.16 s | 1.53 s | 72,216 | matrix-vector multiply 62%, elementwise 35% |

## 10. Kernel counters (Nsight Compute)

```bash
python -c "from pathlib import Path; from kvstress_api import run_ncu_separately; run_ncu_separately(Path('results'))"
```

Needs `ncu` on the PATH (it was available on Colab). Output: `ncu/prefill_int8.csv` and
`ncu/decode_int8.csv`, plus the `.ncu-rep` reports. `ncu_profile.py --phase prefill --dtype int8`
prints the command instead of running it.

| Kernel | Warps active | Registers per thread | Memory throughput |
|---|---|---|---|
| BF16 matrix multiply (`magma_sgemmEx_kernel`) | 34-50% | 110 | 5-18% |
| Float32 matrix multiply (`volta_sgemm_128x64`) | 46-50% | 122 | 17-31% |

All 15 profiled launches are prefill-stage kernels, in both files: `--phase decode` skips only 8
launches and prefill has thousands. Do not compare ncu timings with the baseline.

## 11. Assessment, plots and dashboard

```bash
python assess_why.py results          # results/why_assessment.md
python visualize_deltas.py results    # results/<vector>_deltas.png
python dashboard.py                   # results/dashboard.html
```

All three compare each quantized cell with the BF16 cell at the same context and batch size, and
show the favorable and stressed gaps side by side.

## 12. Dry run and negative tests (no GPU)

```bash
python kvstress.py --all --dry-run --dashboard
python negative_tests.py
```

The dry run writes synthetic numbers so the whole flow can be checked. Move or delete `results/`
afterwards so synthetic files do not mix with measured ones.
