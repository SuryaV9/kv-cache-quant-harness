# Why assessment

Evidence-based notes from the collected CSVs and monitor samples.

## memory_crossover_claim

Favorable contexts: 2048, 4096, 8192. Stressed contexts: 4096, 6144, 16384, 30720.

### int4 vs bf16 (same context and batch)
- Peak VRAM saved vs BF16 (%): favorable +1.0% → stressed +1.4%
- Latency added vs BF16 (%): favorable +19.1% → stressed +8.7%
- Energy added vs BF16 (%): favorable +17.2% → stressed +8.4%
- favorable: int4 ran out of memory in 1 cell(s); BF16 also ran out of memory in 1 of them
- stressed: int4 ran out of memory in 5 cell(s); BF16 also ran out of memory in 5 of them

### int8 vs bf16 (same context and batch)
- Peak VRAM saved vs BF16 (%): favorable +0.6% → stressed +0.9%
- Latency added vs BF16 (%): favorable +13.0% → stressed +7.4%
- Energy added vs BF16 (%): favorable +11.4% → stressed +7.1%
- favorable: int8 ran out of memory in 1 cell(s); BF16 also ran out of memory in 1 of them
- stressed: int8 ran out of memory in 5 cell(s); BF16 also ran out of memory in 5 of them

## prefix_caching_claim

Favorable contexts: 2048. Stressed contexts: 2048.

No quantized dtype to compare with BF16.

## quant_quality_claim

Favorable contexts: 1024, 2048. Stressed contexts: 4096, 8192.

### int4 vs bf16 (same context and batch)
- Peak VRAM saved vs BF16 (%): favorable +0.6% → stressed +1.2%
- Latency added vs BF16 (%): favorable +21.9% → stressed +6.4%
- Energy added vs BF16 (%): favorable +19.9% → stressed +6.2%
- NIAH score lost vs BF16 (points, 0-1 scale): favorable +0.204 → stressed +0.333
- stressed: int4 ran out of memory in 1 cell(s); BF16 also ran out of memory in 1 of them

### int8 vs bf16 (same context and batch)
- Peak VRAM saved vs BF16 (%): favorable +0.4% → stressed +0.8%
- Latency added vs BF16 (%): favorable +13.9% → stressed +5.4%
- Energy added vs BF16 (%): favorable +12.7% → stressed +4.8%
- NIAH score lost vs BF16 (points, 0-1 scale): favorable +0.000 → stressed +0.000
- stressed: int8 ran out of memory in 1 cell(s); BF16 also ran out of memory in 1 of them

### NIAH score by needle position (mean over cells)
- favorable bf16: early 0.889, middle 1.0, late 1.0
- favorable int4: early 0.722, middle 0.778, late 0.778
- favorable int8: early 0.889, middle 1.0, late 1.0
- stressed bf16: early 1.0, middle 1.0, late 1.0
- stressed int4: early 0.75, middle 0.5, late 0.75
- stressed int8: early 1.0, middle 1.0, late 1.0

## Prompt results

- bf16: 7/8 correct
- int8: 7/8 correct, same output as bf16 on 8/8
- int4: 2/8 correct, same output as bf16 on 1/8

- bf16 correct, int4 wrong: format_json, needle_end, needle_mid, needle_start, precision_code

## Prefix caching (TTFT with and without reusing the cached prefix)

- favorable: 1536 shared tokens of 2048, stable prefix. Reused 1538.0 tokens per turn; TTFT 5.2503s → 1.3483s (3.89x). Same first token with and without cache: True.
- stressed: 512 shared tokens of 2048, prefix changes at its start every turn. Reused 0.0 tokens per turn; TTFT 5.875s → 5.8695s (1.0x). Same first token with and without cache: True.

## Paged allocation (accounting model, not a GPU measurement)

- favorable: 4 sequences, 7680 tokens in use. Contiguous 4096-token slots waste 53.1%; 16-token blocks waste 0.00%.
  - paged waste by block size: 16: 0.0%, 64: 0.0%, 256: 0.0%, 1024: 6.2%
- stressed: 12 sequences, 18221 tokens in use. Contiguous 4123-token slots waste 63.2%; 16-token blocks waste 0.37%.
  - paged waste by block size: 16: 0.4%, 64: 1.8%, 256: 8.8%, 1024: 28.8%

## System behavior

- memory_crossover_claim_favorable_samples: power≈64.02W, gpu_util≈92.75%, throttle_samples=375
  - decode: power≈65.14W, gpu_util≈91.14% (22 samples)
  - idle: power≈16.71W, gpu_util≈6.86% (22 samples)
  - prefill: power≈66.88W, gpu_util≈98.18% (355 samples)
- memory_crossover_claim_stressed_samples: power≈65.25W, gpu_util≈98.98%, throttle_samples=1352
  - decode: power≈65.73W, gpu_util≈98.72% (69 samples)
  - idle: power≈44.72W, gpu_util≈47.93% (14 samples)
  - prefill: power≈65.44W, gpu_util≈99.56% (1279 samples)
- prefix_caching_claim_favorable_samples: power≈60.02W, gpu_util≈83.01%, throttle_samples=134
  - decode: power≈65.71W, gpu_util≈79.92% (25 samples)
  - idle: power≈15.76W, gpu_util≈7.1% (21 samples)
  - prefill: power≈66.87W, gpu_util≈97.54% (115 samples)
- prefix_caching_claim_stressed_samples: power≈64.23W, gpu_util≈94.22%, throttle_samples=157
  - decode: power≈63.95W, gpu_util≈93.21% (24 samples)
  - idle: power≈37.6W, gpu_util≈26.1% (10 samples)
  - prefill: power≈66.3W, gpu_util≈99.57% (132 samples)
- quant_quality_claim_favorable_samples: power≈64.97W, gpu_util≈92.75%, throttle_samples=3348
  - decode: power≈64.39W, gpu_util≈72.46% (167 samples)
  - idle: power≈64.91W, gpu_util≈93.23% (2583 samples)
  - prefill: power≈65.35W, gpu_util≈96.13% (631 samples)
- quant_quality_claim_stressed_samples: power≈65.69W, gpu_util≈98.61%, throttle_samples=2699
  - decode: power≈65.35W, gpu_util≈95.42% (204 samples)
  - idle: power≈65.63W, gpu_util≈98.58% (1554 samples)
  - prefill: power≈65.86W, gpu_util≈99.35% (951 samples)

## How to read this
- Each quantized number is relative to BF16 at the same context and batch size.
- A claim holds under stress if the favorable and stressed values stay close; it weakens if the saving shrinks or the overhead / quality loss grows.
- VRAM saved is a share of total peak VRAM (weights included), so a small percentage means the KV cache is a small part of the total.
- Throttle samples > 0 can explain latency spikes; they count power-cap and thermal slowdowns only.
- For kernel-level why, add the ncu CSV exports.