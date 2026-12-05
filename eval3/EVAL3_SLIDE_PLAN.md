# Evaluation 3 deck: slide plan

Story: **Evaluation 1 asked "does it fit?". Evaluation 2 found the published claims break under real
conditions, and why. Evaluation 3 closes the faculty's two feedback points and turns the "why" into a
tool that predicts the answer before anything runs, then proves it.**

`[R: ...]` marks a number that comes from the Evaluation 3 runs; `analyze_eval3.py` puts each of them
in `results_eval3/report/EVAL3_RESULTS.md` with its source file. Everything else is already measured.

---

### 1. Title
KV-Cache Harness - Evaluation 3. *Predict it, then prove it.* Team, repo link.

### 2. Your Evaluation 2 feedback, and what we did
| Feedback | What we did | Result |
|---|---|---|
| Extend the L4 runs until the normal cache no longer fits | Searched the most users each cache type fits at 8K-32K, then measured the cost there | [R: "at 16K, INT8 serves X users where BF16 serves Y; total tokens/s Z vs W"] |
| Repeat with a model with a larger KV cache | Ran the full study on Phi-3-mini (384 KiB/token, 10.7x Qwen2.5-3B) | [R: which conclusions held, which flipped] |
Also: what we corrected in the Evaluation 2 numbers (next slide).

### 3. What we corrected since Evaluation 2
Three lines from `EVAL2_CORRECTIONS.md`: single-run sweeps re-run with 1 warm-up + 3 trials (and the five
T4 rows that had no file now measured); Claim 2 verdict made conditional on users; strict answer checker.
Shows rigor; keep it to one slide.

### 4. Recap in one picture
Evaluation 2's key finding: on Qwen2.5-3B the KV cache is 0.14 GiB of 8.41 GiB at 4K; on the T4 the
attention score matrix (2.52 GiB) fills memory. Reuse the Evaluation 2 memory-split bar.

### 5. Feedback 1: pushing the L4 to the limit (chart `f1_capacity.png`)
Bars: users that fit per cache type at 8K / 16K / 24K / 32K. Black lines: what `predict.py` said
before the run. [R: max users table]

### 6. Feedback 1: more users is not more output (chart `f1_tradeoff.png`)
Total tokens/s against users. Evaluation 2's `exp1` already hinted at it: INT8 at 16K x 8 gave 38.8 tok/s
in total, BF16 at 16K x 4 gave 72. [R: confirm with 3 trials; first-token time and energy per request at
the limit; quality at 24K and 32K from A2]
Takeaway line: INT8 buys capacity, not throughput; use it when the users must fit, not to go faster.

### 7. Feedback 2: a model with a 10x larger cache (chart `f2_capacity_vs_qwen.png`)
Same search, Phi-3-mini next to Qwen2.5-3B on the same L4. Predicted: at 8K, BF16 3-4 users,
INT8 4-6, INT4 7-9 (Qwen: 14-17 / 16-20 / 18-22). [R: measured]

### 8. Feedback 2: do the Evaluation 2 conclusions hold? (table from EVAL3_RESULTS.md)
| Evaluation 2 conclusion | Qwen2.5-3B | Phi-3-mini |
|---|---|---|
| INT8 keeps answers | yes | [R] |
| INT4 breaks exact answers | yes (1/8 same as BF16) | [R] |
| A smaller cache saves little memory | yes (at most 5.6%) | [R: expected no] |
| A smaller cache costs 5-30% time | yes | [R] |
Takeaway: quality conclusions carry over; the memory conclusion depends on the cache's share of memory.

### 9. The rule behind it: check the cache's share first
Cache share of memory decides whether quantizing helps. Qwen2.5-3B at 8K x 1: 4%. Phi-3 at 8K x 1:
[from predict.py: about 30%]. This is what the tool computes.

### 10. The prediction tool (`predict.py`) - the headline
From the model config and GPU only: weights, cache, activations, attention scores, out-of-memory points,
and a verdict ("quantize", "don't bother", "nothing fits: the attention scores fill memory").
Show one terminal output (e.g. Phi-3 on L4).

### 11. How accurate is it? (chart `validation/predicted_vs_measured.png`)
Left: Evaluation 1 formula against measured (23% off on held-out rows). Right: the Evaluation 3 model
(0.3% off on held-out rows; worst row 1.1%), on 3 GPUs and 4 models, fitted on Qwen2.5-3B only.
148/148 clear fit / out-of-memory calls right; 13 borderline (85-100% of memory) flagged "probe it".
[R: add the Evaluation 3 rows - predictions written before the runs, `PREDICTIONS_BEFORE_RUNS.md`]

### 12. Proving the T4 explanation (chart `t4_attention.png`)
One change, FP16 weights: [R: kernel check output - BF16 memory-efficient refused, FP16 runs]
[R: 8K and beyond fit; control run with the math kernel goes back to the quadratic curve]
[R: FP16 quality unchanged or not - E4]
If it holds: the T4 "memory wall" was a kernel choice, not the GPU's memory.

### 13. Fixing INT4 with KIVI's ideas (chart `kv_ablation.png`) - bonus
Eight quantizer settings against BF16. [R: best setting, needle score and prompts kept, memory cost]
Say honestly how far it gets; transformers quantizes the whole prompt at prefill, so the full-precision
window only covers generated tokens.

### 14. Live demo
1. `python predict.py --model Qwen/Qwen2.5-0.5B-Instruct --gpu RTX3050TI-LAPTOP --max-users --contexts 4096,8192`
2. `python capacity_search.py --model Qwen/Qwen2.5-0.5B-Instruct --contexts 4096 --max-batch 16 --skip-measure --out results_demo`
   (prediction, then the GPU confirms it, in about two minutes)
3. Show the README quickstart and `eval3_runs.ipynb`. Backup: screen recording.

### 15. What we learned
1. INT8 is safe for answers; INT4 needs care [R: unless a setting fixes it].
2. Whether a smaller cache helps depends on the cache's share of memory: compute it before quantizing.
3. On a T4 the limit was the attention kernel, not the cache [R].
4. Memory is predictable to within about 1%; the last 10% of a card is not, so probe it.

### 16. Limits and next steps
HQQ backend only (transformers also offers quanto and FP8); paging still an accounting model; one
large-cache model; the borderline band is empirical.

---

**Timing (about 12 minutes):** slides 1-4: 2 min, 5-9: 4 min, 10-12: 3 min, 13: 1 min, 14: 2 min.
