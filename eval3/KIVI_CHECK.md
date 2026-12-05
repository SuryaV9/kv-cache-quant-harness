# KIVI in this harness: what runs, and how we know it is KIVI

Paper: Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache", ICML 2024
(arXiv 2402.02750). Code: github.com/jy-yuan/KIVI, commit `876b4d2` (2025-11-20).

## Two implementations, both run

| | Official (`kivi_official.py`) | Ours (`kivi_cache.py`) |
|---|---|---|
| Code | KIVI's `models/mistral_kivi.py` | A transformers 5.22 cache in plain PyTorch |
| Environment | Its own (`kivi_setup.py`): Python 3.11, torch 2.1.2, transformers 4.36.2, triton 2.1.0, flash-attn 2.5.6 = KIVI's `requirements.txt` | The harness's (transformers 5.22.1) |
| Models | Mistral family only | Any model the harness loads (Qwen2.5-3B, Phi-3-mini, Mistral-7B) |
| Decode attention | KIVI's CUDA kernel on the packed cache (PyTorch stand-in if the kernel cannot be compiled) | Dequantizes the packed cache, then attention |
| Use it for | KIVI's speed, memory and quality, the paper's claims | KIVI on the Feedback 1 and 2 models, next to HQQ INT8 / INT4 |

Settings in both: 2 and 4 bits, group size 32, 128 most recent tokens in FP16 (the paper's).
Stored memory is the same in both (same packed int32 codes, FP16 scales and minimums). Our version
also holds one dequantized layer while attending, and is slower: its speed is not KIVI's.

## Equivalence check (`tests/kivi_equivalence.py`)

Same small random Mistral (2 layers, 4 heads, 2 KV heads, head dim 64), float32, 2 prompts of 300
tokens, 200 generated tokens (crossing several key-block and value-window quantization points).
Official side: KIVI's model code with PyTorch stand-ins for its kernels.

| Mode | Identical tokens | Largest logit difference |
|---|---|---|
| FP16 (no quantization) | 100% | 7.2e-7 |
| KIVI 4-bit | 100% | 7.2e-7 |
| KIVI 2-bit | 100% | 7.2e-7 |

As a sanity check, KIVI 2-bit changes 42% of the generated tokens against FP16 on the same model,
so the quantization is really applied. On the L4, `kivi_compare.py` repeats the check on
Mistral-7B with KIVI's CUDA kernel.

## Two things found in KIVI's code while setting it up

1. `pyproject.toml` pins transformers 4.43.1, but `models/mistral_kivi.py` is written against 4.36:
   with 4.43 it fails (`MistralRotaryEmbedding.forward() got an unexpected keyword argument 'seq_len'`).
   We use the versions in its `requirements.txt` (transformers 4.36.2, torch 2.1.2).
2. Its Mistral model keeps the cache as a tuple per layer; transformers' `generate()` would pass a
   `DynamicCache` instead (`KeyError: 'Cache only has 0 layers'`). `kivi_official.py` sets
   `_supports_cache_class = False` on the model class, which makes `generate()` keep the tuple.

Also note for the slides: transformers' own quantized cache (HQQ, used for INT8 / INT4) says in its
documentation that it quantizes keys and values per channel, "in contrast to what was described in
the paper". So Evaluation 2's INT4 was not KIVI; Evaluation 3 adds KIVI itself.
