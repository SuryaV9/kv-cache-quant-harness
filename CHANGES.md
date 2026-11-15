# Changes for Evaluation 2

What changed in the harness between the first Evaluation 2 commit and this one, and why.
Results from these changes are in `eval2_results/`.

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

## New options

- `stress_runner.py --model`, `--trials`, `--warmup`, `--max-new-tokens`, `--stressed-contexts`, `--stressed-batch-sizes`, and a working `--list`.
- `kvstress.py --model`.
- `paged_experiment.py --block-size`, `--reserve-len`.

Overrides are written into each `*_summary.json`.

## Known limitations

- Quality scoring during a sweep is tagged `idle` by the monitor, so "idle" power in the quality run includes scoring load.
- `ncu_profile.py --phase decode` skips only 8 launches, which is still inside prefill. A decode-only profile needs the NVTX range filter.
- Substring scoring is lenient: a garbled answer that happens to contain the expected word is counted correct.
- One model, one GPU, one quantizer backend (HQQ) were measured.
