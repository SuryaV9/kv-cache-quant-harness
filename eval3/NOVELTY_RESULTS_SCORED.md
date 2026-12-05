# Novelty runs: results and scored predictions

NVIDIA L4 (24 GB, Colab), 4 Dec 2026. Predictions: `PREDICTIONS_NOVELTY.md` (written 13:01 IST, before the runs).
Raw files: `results_eval3/e2_mistral_4k`, `kivi_official_mistral/serve`, `kivi_official_mistral_b1/serve`,
`e3_qwen_gsm8k`, `NOVELTY_RESULTS.md`.

## E1: break-even rule

Energy per request at a cache's user limit is predicted from its run at the 16-bit user count; the cache
pays only if it is faster than 16-bit at equal users.

| Set | Cases | Pays called right | Mean error |
|---|---|---|---|
| Eval 3 capacity runs (rule written after seeing them) | 11 | 11 | 3.6% |
| New RULER serving runs (prospective) | 4 | 4 | 6.2% |

New runs: INT8 7->9 users 273 -> 268 J/request (pred / meas), INT4 7->11 340 -> 348, our KIVI 7->10 274 -> 299,
official KIVI 4->7 208 -> 186 (padding-corrected). Only official KIVI pays.

## E2: energy per correct RULER answer at the user limit (Mistral-7B, 4K, 4 tasks x 20)

| Cache | Users | RULER score | J per request | J per correct | vs own 16-bit |
|---|---|---|---|---|---|
| Our BF16 | 7 | 0.985 | 183 | 186 | |
| HQQ INT8 | 9 | 0.988 | 268 | 272 | +46% |
| HQQ INT4 | 11 | 0.988 | 348 | 353 | +90% |
| Our KIVI 2-bit | 10 | 0.921 | 299 | 324 | +74% |
| Official FP16 | 4 | 0.985* | 258** | 261 | |
| Official KIVI 2-bit (fused kernel) | 7 | 0.880* | 186** | 211 | **-19%** |

\* Official scores from the 1-user run (no padding). KIVI's FlashAttention decode cannot take a padded batch;
the batched runs filled shorter prompts with attended newlines (up to ~600 tokens), which lowered FP16 from
0.985 to 0.893. Unpadded, official FP16 matches our BF16 task for task, and both miss the same 2 samples.
\** Batched energy minus the share spent on padding tokens (about 2%).

- Energy per request falls 28% with the fused kernel; the quality loss takes back about a third: energy per
  correct answer falls 19%.
- At 1 user, official KIVI uses more energy than FP16 (321 vs 276 J/request): the kernel pays only once the
  freed memory is filled with users.
- 2-bit KIVI loses accuracy on multi-key UUID retrieval (niah_multikey_3): 0.95 -> 0.60-0.70 in both
  implementations; other tasks within 0.02. HQQ INT8 and INT4 lose nothing.

## E2, part 2 (4 Dec evening): RULER QA, and Qwen2.5-3B at 8K

**QA (SQuAD), Mistral-7B 4K, 20 questions.** No cache loses accuracy beyond noise (+-0.1 on 20):

| Cache | Users | Score | J per correct | vs 16-bit |
|---|---|---|---|---|
| Our BF16 / HQQ INT8 / HQQ INT4 / our KIVI | 7 / 9 / 11 / 10 | 0.75 / 0.75 / 0.75 / 0.85 | 163 / 243 / 375 / 202 | +49% / +130% / +24% |
| Official FP16 / KIVI, 1 user | 1 / 1 | 0.80 / 0.80 | 161 / 171 | +6% |

**Qwen2.5-3B 8K, 5 RULER tasks x 20, tasks served in one stream.** L4 limits: BF16 14, INT8 14 (no gain:
Qwen's KV cache is small), INT4 17 (ran at 16 after one out-of-memory retry), our KIVI 18.

| Cache | Users | RULER score | J per correct | vs BF16 |
|---|---|---|---|---|
| BF16 | 14 | 0.824 | 282 | |
| HQQ INT8 | 14 | 0.820 | 419 | +49% |
| HQQ INT4 | 16 | 0.702 | 510 | +81% |
| HQQ INT4, at 14 users | 14 | 0.266 | 1,583 | +462% |
| Our KIVI 2-bit | 18 | 0.562 | 805 | +186% |

E1 rule on Qwen: 3 of 3 called right (none pays); errors -15% to +18%, larger than on Mistral because broken
INT4 / KIVI answers run longer. Over all new runs: 7 of 7.

**Finding: HQQ INT4 is broken on Qwen2.5-3B, and its score is not repeatable.** The same 100 requests:

| HQQ INT4 setting | Users per batch | RULER score (BF16: 0.824) |
|---|---|---|
| default (axis 0) | 1 | 0.204 |
| default (axis 0) | 14 | 0.266 |
| default (axis 0) | 16 | 0.702 |
| axis 1 | 14 | 0.049 |

With the default axis 0, transformers' HQQ cache reshapes the whole [users, heads, tokens, dim] tensor into
groups of 64 values that mix different users, so a request's answer depends on which requests share its batch:
the score moves from 0.20 to 0.70 with the batch size alone. That mixing is not the cause of the failure:
one request at a time scores 0.20, and axis 1 (groups within one user's values) scores 0.05, with most answers
running to the 128-token limit. Qwen2.5's keys have a few channels with very large values that 4-bit groups
cannot hold; Mistral-7B shows no such loss (0.988). HQQ INT8 holds on both models. Result files:
`e2_qwen_8k`, `e2_qwen_8k_axis`.

## E3: long answers (Qwen2.5-3B, GSM8K, 40 problems, up to 768 tokens, 8 users)

| Cache | Correct | vs BF16 (lost / gained) | Mean answer tokens | J per correct | vs BF16 |
|---|---|---|---|---|---|
| BF16 | 31 | | 286 | 227 | |
| HQQ INT8 | 31 | 1 / 1 | 292 | 262 | +16% |
| HQQ INT4 | 33 | 1 / 3 | 292 | 284 | +25% |
| Our KIVI, 32-token window | 33 | 3 / 5 | 295 | 297 | +31% |
| Our KIVI, 128-token window | 28 | 5 / 2 | 310 | 367 | +62% |
| Our KIVI, 512-token window | 31 | 0 / 0 | 288 | 244 | +8% |

At ~270-token answers no cache loses accuracy beyond noise (+-3 of 40). The 512-token window keeps almost
every answer in full precision, so it matches BF16 exactly. Kitty's long-reasoning loss (answers up to 4,096
tokens, harder tasks) is not reproduced at this length; testing it needs longer answers.

## E5: the tool picks the cache (pick_setting.py, feasibility.recommend_serving)

Given the users to serve and a quality bar (default: at most 0.02 below 16-bit on RULER), it picks the
lowest energy per correct answer, and skips caches that the E1 rule says cannot pay when 16-bit fits.

| Users needed | Harness caches (Mistral-7B 4K) | Official KIVI code |
|---|---|---|
| 4 | BF16 (INT8 / INT4 cannot pay; KIVI below the bar) | FP16 (KIVI below the bar) |
| 7 | BF16 | none: FP16 fits 4, KIVI scores 0.88 |
| 7, bar 0.11 below 16-bit | BF16 (all others cannot pay) | KIVI 2-bit, 211 J per correct (-19%) |
| 10 or 11 | INT4, 353 J per correct (+89%): the only cache that fits at the bar | none |

With a strict quality bar the tool never picks 2-bit KIVI, because of its UUID-retrieval loss; official
KIVI is the cheapest choice only if a RULER drop of about 0.1 is acceptable. When more users are needed
than 16-bit fits, the tool names the cheapest cache that fits and says what it costs.

## Predictions

| # | Prediction | Result | Hit |
|---|---|---|---|
| 1 | INT8 / INT4 / our KIVI at their limits: J/request within 10% of the 7-user runs, above BF16 | 1.8%, 2.6%, 8.4%; all above BF16 | yes |
| 2 | Official KIVI at 7 users below official FP16 at 4 in J/request | 186 vs 258 | yes |
| 3 | J/correct order: official KIVI < official FP16; BF16 < our KIVI < INT8 < INT4 | official order right; ours BF16 < INT8 < our KIVI < INT4 | no |
| 4 | Official KIVI at 7 users at least 15% below official FP16 in J/correct | -19% | yes |
| 5 | INT8 within 0.03, INT4 within 0.05 of BF16; KIVI loses > 0.03 on vt or cwe | INT8/INT4 yes; KIVI's loss is on UUID retrieval, not vt/cwe | no |
| 6 | Our KIVI and official KIVI share at least half of each one's misses | 64% / 64% (7 of 11 each, same user count) | yes |
| 7 | INT8 within 1 problem of BF16, INT4 within 3 | 0 and +2 | yes |
| 8 | KIVI 32-token window loses >= 3 problems; 512 within 2 | 32: +2 (no loss); 512: 0 | no |
| 9 | No compressed cache gives shorter answers; one >= 10% longer | none shorter; longest +8% | no |
| 10 | Every compressed cache above BF16 in J/correct (no fused kernel) | +8% to +62% | yes |

Prediction 5 of the plan doc ("BF16 everywhere except official KIVI on Mistral") holds only with a loose quality bar; see E5.

6 of 10 hit. The misses are reported as they are: the predictions file was not edited after the runs.
