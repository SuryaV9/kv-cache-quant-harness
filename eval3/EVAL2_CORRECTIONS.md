# Evaluation 2 deck: what to correct, and the evidence

Checked against every results folder (T4 `eval2_results/`, L4 Drive run, L4 `exp1` memory sweep,
L4 `exp3` Mistral report, laptop run). Use this for the "What we fixed since Evaluation 2" slide.

| # | Slide | Evaluation 2 said | What the files show | Corrected wording | Fixed by |
|---|---|---|---|---|---|
| 1 | 27, 33, 34 | Claim 2 (smaller cache fits longer prompts) "does not hold on either GPU" | L4 `exp1`: BF16 runs out of memory at 16K x 8 and 32K x 4, INT8 fits both (18.3 GiB). Laptop: BF16 out of memory at 5K x 8, INT8 fits | "Does not hold at 1-2 users (cache is 2-12% of memory). Holds at 4-8 users on the L4, where the cache is a large share." | Part A re-measures it with 3 trials |
| 2 | 18, 19 | T4 rows 1K x 2, 1K x 4, 2K x 2, 2K x 4 and "4K x 4 crashes" | In no results file. First-token time exactly doubles, tok/s and energy identical between 2 and 4 users | Measure or remove | Part D measures all of them |
| 3 | 3, 5, 6 | "1 warm-up + 3 measured runs" for every row | Memory sweeps (T4, L4 `exp1`, laptop) ran 1 trial, no warm-up. Same 4K x 1 BF16 T4 cell: 11.3, 12.9 and 13.4 s prefill in three runs | Say which rows are single runs, or re-run them | Parts A and D use 1 warm-up + 3 trials |
| 4 | 13 | Profiler numbers labelled "BF16 - 4K tokens" | Nsight Compute ran INT8 at 2K; the profiler trace is a 2K run (prefill 5.9 s) | "Profiled at 2K tokens; Nsight Compute with the INT8 cache" | Label only |
| 5 | 13, 30 | Decode Nsight Compute file | `ncu/decode_int8.csv` holds prefill kernels (launch-skip 8 is still inside prefill); the repo's own CHANGES.md says so | Do not present it as decode | Not re-run (not needed for Evaluation 3) |
| 6 | 32 | "the extra work made it slower: 5.87 s" | Same run: no cache 5.88 s, cache 5.87 s (1.0x). The gap to 5.25 s is a hotter GPU (75 vs 50 C, lower clock) | "No gain when the start changes" | Wording only |
| 7 | 25, 33 | "INT8 matched BF16 in all 11 tests" | T4 3 lengths + L4 5 lengths = 8 needle comparisons | "in all 8 prompt lengths tested (both GPUs)" | Wording only |
| 8 | 34 | "the 8-bit cache never changed a score" | True for scores. On the L4 the INT8 output text differed from BF16 on 2 of 6 prompts (both still correct) | Keep "never changed a score"; do not say "same output" for the L4 | Part A3 re-runs prompts on the L4 |
| 9 | 26 | coref_long counted correct | BF16's answer hedges and names both people; INT4's garbled answer also "passes" because it contains "Bob" | Drop it, or use the strict checker | `prompt_eval.py` strict checker (exact answers, rejected distractors) |
| 10 | 38 | "One model ... on two GPUs"; "The L4 ran the quality test only" | Slide 5 and Demos 1-4: three GPUs, three models in Phase 2; full L4 memory and Mistral runs | Rewrite the Limits slide | Wording only |
| 11 | 16 | 24K and 32K rows show quality 0.9 | The L4 quality run stopped at 16K; no file has 24K or 32K quality | Remove, or measure | Part A2 measures 24K and 32K |
| 12 | 26, 32, 35-39 | Footer numbers "2426", "2532" ... | Old and new slide numbers stacked | Remove the old numbers | Deck only |
| 13 | 13, 28, 30 | "The T4 supports only vanilla attention" | It is the BF16 weights: PyTorch's memory-efficient kernel does not run BF16 on the T4 (to be confirmed by Part E1) | "With BF16 weights the T4 falls back to attention that stores the score matrix" | Part E tests it |

Numbers that **do** match their files (keep them): Demo 1 (L4 `exp1`), Demo 2's single-user rows,
Demo 3 (Mistral `exp3`, including perplexity 1.113), Demo 4 (laptop), Claim 1 bars, the memory split
(5.75 + 0.14 + 2.52 = 8.41 GiB), the time-cost percentages, prefix caching 3.89x and 2.83x (laptop),
paging (63.2 / 0.4 / 1.8 / 8.8 / 28.8%), prompt results 8/8 and 1/8, 81% of prefill in one kernel,
10.45 ms (T4) and 0.43 ms (L4).
