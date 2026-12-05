# Predictions for the novelty runs (written before any of these runs)

Written 2026-12-04 13:01 IST, before the GPU runs of ruler_data, e2_*, e3_*. Not edited afterwards;
misses are reported in NOVELTY_RESULTS.md.

## E1: break-even rule
Rule: energy per request at a cache's user limit equals (within 10%) its energy per request at the
16-bit user count; a compressed cache lowers energy per request only if it is faster than 16-bit at
equal users.
- Retrospective (Eval 3 capacity runs, rule written after seeing them): 11 of 11 called right, mean error 3.6%.
- Prospective, Mistral-7B 4K, RULER, L4:
  1. int8, int4, our kivi2 at their limits (9 / 11 / 10 users): J per request within 10% of their
     7-user runs, and higher than BF16 at 7 users -> "does not pay" for all three.
  2. official kivi2 at 7 users: J per request below official FP16 at 4 users -> "pays".

## E2: energy per correct RULER answer at the user limit (Mistral-7B, 4K, L4)
3. Ranking by J per correct, lowest first: official KIVI < official FP16, and BF16 < our KIVI < INT8 < INT4.
4. Official KIVI at 7 users: at least 15% less J per correct than official FP16 at 4 users.
5. RULER score: INT8 within 0.03 of BF16; INT4 within 0.05; KIVI (ours and official) loses more than
   0.03 against its 16-bit on at least one of vt or cwe.
6. Our KIVI and official KIVI fail on mostly the same samples (at least half of each one's misses shared).

## E3: long answers (Qwen2.5-3B, GSM8K, 40 problems, up to 768 tokens)
7. INT8 within 1 problem of BF16; INT4 within 3.
8. Our KIVI with a 32-token full-precision window loses at least 3 problems against BF16; with 512 it
   is within 2 of BF16.
9. Answers are not shorter under any compressed cache; at least one compressed cache's mean answer is
   at least 10% longer than BF16's.
10. J per correct: every compressed cache is above BF16 (no fused kernel).
