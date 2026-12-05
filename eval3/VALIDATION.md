# Does `predict.py` work? Checked against every measured row we have

`python predict.py --validate` predicts the peak memory of every configuration measured in
Evaluation 1 and Evaluation 2, from the model config and the GPU alone, and compares.
Files: `validation/predicted_vs_measured.csv`, `.png`, `validation_summary.json`.

## What the model adds to the Evaluation 1 formula

Evaluation 1 (slide 20) predicted memory as weights + KV cache, and its own tables showed the
actual memory 2-6 GB higher. Evaluation 2 measured what was missing. The prediction now has four parts:

| Part | Formula | Where it came from |
|---|---|---|
| Weights | parameters x 2 bytes | Evaluation 1 |
| KV cache | 2 x layers x KV heads x head dim x users x tokens x bytes per value (BF16 2, HQQ INT8 1.0625, INT4 0.5625), plus one layer in flight | Evaluation 1, with HQQ's per-group scale and zero (4 bytes per 64 values) |
| Activations | 3.11 x users x prompt x (hidden + MLP size) x 2 bytes | Evaluation 2 (prefill memory grows linearly on the L4 and laptop) |
| Attention scores | 2.21 x users x heads x prompt² x 4 bytes, only when the kernel stores the score matrix | Evaluation 2 (the T4 failure: 4 GiB at 8,192 tokens) |

The two coefficients (3.11 and 2.21) were fitted **only on Qwen2.5-3B rows** (T4 and L4).
Mistral-7B, Phi-3-mini and Qwen2.5-0.5B were then predicted without refitting ("held out").

## Result

| Model | GPU | Rows | Role | Memory error | Evaluation 1 formula error | Fit / OOM called right | Borderline |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | T4 | 37 | fitted on | 0.4% | 28.2% | 37/37 | 0 |
| Qwen2.5-3B | L4 | 63 | fitted on | 0.1% | 22.8% | 61/61 | 2 |
| Mistral-7B | L4 | 12 | held out | 0.3% | 14.9% | 8/8 | 4 |
| Phi-3-mini (Eval 1 slides) | T4 | 6 | held out | 0.9% | 40.6% | 2/2 | 4 |
| Qwen2.5-0.5B | RTX 3050 Ti laptop | 43 | held out | 0.2% | 23.6% | 40/40 | 3 |
| **All held-out rows** | | | | **0.3%** | **23.2%** | | |

Largest single error: 1.1%. Every clear "fits" or "out of memory" call was right (148/148).

## What the tool cannot tell you, and how it says so

The memory estimate is accurate; the last few percent of a card is not predictable. A Phi-3 run on the
T4 used 95% of the card and fitted; a Qwen2.5-3B run on the L4 failed at 92%. So any configuration
predicted between 85% and 100% of usable memory is reported as **borderline: probe it**
(`capacity_search.py` does exactly that). 13 rows land there.

**Laptop:** its GPU also drives the display, so the usable memory is not the card's 4 GB. 2.7 GiB is
where the Evaluation 2 laptop run stopped fitting; it is calibrated on that run, so the laptop's
fit / OOM calls are not an independent test (its memory estimates are). On a new machine pass
`--usable-gib` (`capacity_search.py` records the free memory after loading).

**Excluded:** Evaluation 1's laptop rows at 5,120 x 2 (BF16 and INT8 out of memory). Evaluation 2
fitted 16,384 x 1 and 4,096 x 8 on the same card and model, which use more memory, so those failures
did not reproduce with the fixed harness.

## Assumption the T4 experiment tests

The attention term applies on the T4 with BF16 weights because PyTorch's memory-efficient attention
kernel does not run BF16 there, so attention falls back to the math path, which stores the score
matrix. With FP16 weights the tool predicts the term disappears (8K: 15.5 GiB, out of memory, becomes
6.7 GiB). Part E of `eval3_runs.ipynb` measures it.
