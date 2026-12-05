# Evaluation 2: speaker notes

For the deck `KV-Cache_Stress_Harness_Evaluation_2.pdf` (22 slides). The times are a pace for a
10-minute slot and add up to 10:00. Background for every statement is in the understanding guide,
at the section given in brackets.

All numbers: Tesla T4 on Google Colab, `Qwen/Qwen2.5-3B-Instruct`, Hugging Face quantized cache with
the HQQ backend.

## Slide by slide

| # | Slide | Say | Time |
|---|---|---|---|
| 1 | Title | We re-test published KV-cache claims under realistic conditions. | 0:10 |
| 2 | Recap | In Evaluation 1 we found the crossover on three setups and promised three things: a prefill/decode split, another architecture, energy. All three are delivered. [3] | 0:30 |
| 3 | The question | Published numbers come from favorable conditions. Serving looks different: long contexts, hard prompts, changing prefixes, irregular lengths. | 0:30 |
| 4 | Four claims | The four claims and the two condition sets for each. One harness, one GPU, so the results are comparable. [5.4] | 0:30 |
| 5 | What we added | Eight additions on top of the Evaluation 1 sweep. Point at stress vectors, scored prompts and the monitor; do not read them all. | 0:15 |
| 6 | One cell | Warmup, three trials, quality, save. Prefill and decode are separated. The GPU is watched throughout. [5.1] | 0:25 |
| 7 | Three runs | What changed; when and in which kernels; why. | 0:15 |
| 8 | Setup | T4 and Qwen2.5-3B. 36,864 bytes of cache per token against 393,216 for Phi-3-mini: a tenth. That is the stress on the memory claim. [2.2, 2.3] | 0:35 |
| 9 | Quality | INT8 matches BF16 at every length. INT4 loses 0.15 to 0.33 points, at every needle position. [6.1] | 0:35 |
| 10 | Failure prompts | Read two rows: the exact code and the JSON. INT8 gave exactly the BF16 output on 8 of 8 prompts, INT4 on 1. [6.1] | 0:35 |
| 11 | Configuration check | We repeated it with the quantizer setting the documentation recommends. Same result. | 0:15 |
| 12 | Memory | Read one row: at 6,144 tokens all three fit, at 8,192 all three fail. There is no crossover anywhere. [6.2] | 0:30 |
| 13 | Why | Weights 5.75 GiB, prefill working memory 2.5, cache 0.14. The allocation that fails is 4 GiB for every cache type: the attention score matrix. [6.2] | 0:45 |
| 14 | The cost | 0.5 to 0.8 s more prefill and 5 to 15% more time and energy, for 0.02 to 0.06 GiB saved. [7.1] | 0:30 |
| 15 | System behaviour | The GPU sits at its power cap and slows as it heats: the same run is 18% slower hot. That affects our own 1,024-token comparison. [7.2] | 0:30 |
| 16 | Prefix caching | 3.9x with a stable prefix, 1.0x when the prompt changes at its start. [6.3] | 0:30 |
| 17 | Paging | 63% waste down to 0.4% with small blocks, 29% with large ones. It is an accounting model. [6.4] | 0:25 |
| 18 | Kernels | 81% of prefill is one BF16 multiply kernel running at under half occupancy. Decode is 72,000 small launches. [8] | 0:30 |
| 19 | At a glance | No claim holds unconditionally. Read the verdict column. Evaluation 1 and 2 agree: the benefit scales with the cache per token. | 0:40 |
| 20 | Validity | We found and fixed measurement problems in our own harness first. One example: 5.21 s reported for a run that takes 2.98 s. [9] | 0:30 |
| 21 | Limits and next | One model, one GPU, one backend. Next: decode counters, memory-efficient attention, FP16 weights, a large-cache model. [10] | 0:25 |
| 22 | Closing | A claim is only as strong as the conditions it was measured under. | 0:10 |

If time is short, show slides 5, 7, 11, 17 and 18 for a few seconds each. If there is more time,
spend it on slides 9 to 13 and 19.

## The four verdicts, in one breath

- **Quality.** Holds for INT8, breaks for INT4.
- **Memory.** Does not hold on this setup: all three cache types fit and fail together.
- **Prefix caching.** Holds only with a stable prefix: 3.89x against 1.0x.
- **Paging.** Holds at small block sizes: 0.4% waste with 16-token blocks, 29% with 1,024.

## What not to say

- Not "INT4 never works". One model, one quantizer backend, eight prompts.
- Not "quantization is useless". On large-cache models (Evaluation 1) it buys real headroom.
- Not "kernel counters for decode". The Nsight Compute launches are all from prefill.
- Not "we measured paging on the GPU". It is an accounting model.
- Do not quote the +20% and +29% overhead at 1,024 tokens without the caveat: BF16 there was
  measured on a cooler, faster GPU. The reliable range is +5% to +15% (2,048 and 4,096 tokens).

## Short answers to the most likely questions

**Evaluation 1 found a crossover and now there is none?** Both are right. The saving is
proportional to the cache size. Phi-3-mini stores 393,216 bytes per token; this model 36,864.

**What ran out of memory at 8,192 tokens?** One 4 GiB allocation, the same for all three cache
types: batch × 16 heads × 8,192² × 4 bytes, the attention score matrix in prefill.

**Why does INT4 fail when papers report good 4-bit results?** They use their own quantization
schemes. We tested the cache as shipped in Transformers with HQQ, in two settings.

**Is 3.89x good?** It is the limit. Three quarters of the prompt is reused, so at best a quarter of
the work remains: about 4x.

**Is the throttling a Colab problem?** No. A T4 is limited to about 70 W and lowers its clock to
stay under it, more when hot.

The full list of 21 questions and answers is section 12 of the understanding guide.

## Closing sentence

"We built a harness that measures KV-cache optimizations where they are claimed to work and where
they are actually used. On this model INT8 is safe but buys almost nothing, INT4 breaks the answers,
the memory limit is the attention matrix and not the cache, and prefix caching and paging work only
under the conditions their claims assume."
