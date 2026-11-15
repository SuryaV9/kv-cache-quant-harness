# Evaluation 2 results

Tesla T4 (Google Colab), `Qwen/Qwen2.5-3B-Instruct`, BF16 weights, KV cache in BF16 / INT8 / INT4
through the Hugging Face quantized cache with the HQQ backend. Run on 15 November 2026 (UTC).

## Files and how each was produced

| Files | Command |
|---|---|
| `quant_quality_claim_*` | `python stress_runner.py --vector quant_quality_claim --real --stressed-contexts 4096,8192 --stressed-batch-sizes 1` |
| `memory_crossover_claim_*` | `python stress_runner.py --vector memory_crossover_claim --real --trials 1 --warmup 0 --max-new-tokens 16 --stressed-contexts 4096,6144,16384,30720 --stressed-batch-sizes 1,2` |
| `prefix_caching_claim_*` | `python stress_runner.py --vector prefix_caching_claim --real` |
| `paged_attention_claim_summary.json` | `python paged_experiment.py` |
| `prompt_results.csv`, `prompt_scores.json` | `python prompt_eval.py --failure-prompts --out results` |
| `axis1/` | `python axis_check.py` |
| `monitor/` | written by `stress_runner.py` during each vector |
| `ncu/`, `ncu_commands.txt` | `kvstress_api.run_ncu_separately()` (Nsight Compute, INT8, context 2048) |
| `profiler/kernel_summary.json` | summary of `python profiler_export.py --dtype int8 --context 2048 --max-new 32`; the 230 MB `trace.json` is not committed |
| `vram_split.json` | `runtime.vram_split(context_len=4096, dtype="bf16")` |
| `report_t4_Qwen25-3B-Instruct/` | `python report.py --dtypes bf16,int8 --contexts 1024 --n-trials 1 --max-new-tokens 16` |
| `why_assessment.md`, `*_deltas.png`, `dashboard.html` | `assess_why.py`, `visualize_deltas.py`, `dashboard.py` on this folder |

## Headline results

| Claim | Favorable | Stressed | Verdict |
|---|---|---|---|
| INT8 / INT4 lose under 1-2% quality | INT8 equals BF16 (NIAH 0.96). INT4 loses 0.15 to 0.26. | INT8 equals BF16 (1.00). INT4 loses 0.33. On the failure prompts INT8 gives the BF16 output on 8 of 8, INT4 on 1 of 8. | Holds for INT8, breaks for INT4. |
| A quantized cache fits longer contexts | Saves 0.02 to 0.10 GB of 6 to 8 GB. | BF16, INT8 and INT4 fit and fail together at every context and batch tried, up to 30,720 tokens. | Does not hold on this setup. |
| Prefix caching cuts TTFT 3-10x | 3.89x with a stable 1,536-token prefix. | 1.0x when the prefix changes at its start. | Holds only with a stable prefix. |
| Paging cuts waste from 60-80% to under 4% | Contiguous slots waste 53%, 16-token blocks 0%. | Contiguous 63%, 16-token blocks 0.4%, 1,024-token blocks 29%. | Holds at small block sizes (accounting model). |

Why the memory claim fails here: peak memory at 4,096 tokens is 8.41 GB, made of 5.75 GB of weights and
2.66 GB of prefill working memory (`vram_split.json`); the BF16 cache at that length is about 0.14 GB.
The allocation that fails at 8,192 tokens is 4,294,967,296 bytes (4 GiB) for every cache type, which is
batch x 16 heads x context^2 x 4 bytes: the attention score matrix.

Memory figures are in GiB (1024^3 bytes), written "GB" as the harness prints them.

## Notes for reading the numbers

- `coref_long` in the prompt results is not a usable test: BF16's answer hedges and is marked correct
  only because it contains "Bob". Leaving it out, the scores are 6 of 7 (BF16, INT8) and 1 of 7 (INT4).
- The T4 ran at its power cap for almost every prefill sample, and its clock fell from about 1,020 MHz
  cool to about 800 MHz hot. The first cell of the quality run (BF16, 1,024 tokens) ran cool, so the
  latency overhead of INT8 and INT4 at 1,024 tokens (+20%, +29%) is overstated. At 2,048 and 4,096
  tokens it is +5% to +15%.
- The memory run used one trial and no warmup. Use it for memory and fit / fail, not for speed.
- In the quality run the monitor's `idle` phase includes quality scoring, which is why it shows 65 W.
- `ncu/decode_int8.csv` holds prefill-stage kernels, not decode (see `CHANGES.md`).
