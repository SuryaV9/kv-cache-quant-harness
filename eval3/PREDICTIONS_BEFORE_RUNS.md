# Predictions made before the Evaluation 3 runs

Written 2026-12-02 by `predict.py` (coefficients fitted on Evaluation 2 Qwen2.5-3B rows only), before any Evaluation 3 GPU run. Compare these with the measured results; do not edit them afterwards.

## `python predict.py --model Qwen/Qwen2.5-3B-Instruct --gpu L4 --max-users --contexts 8192,16384,24576,32768`

```
Qwen/Qwen2.5-3B-Instruct on L4 (22.03 GiB, compute 8.9), weights bf16, attention sdpa
weights 5.75 GiB; KV cache 36 KiB per token in BF16; score matrix stored: False

 context     bf16     int8     int4   largest number of users: clearly fits-up to 100% of memory
    8192    14-17    16-20    18-22
   16384     7-8      8-10     9-11
   24576     4-5      5-6      6-7 
   32768     3-4      4-5      4-5 
```

## `python predict.py --model microsoft/Phi-3-mini-128k-instruct --gpu L4 --max-users --contexts 4096,8192,16384,32768`

```
microsoft/Phi-3-mini-128k-instruct on L4 (22.03 GiB, compute 8.9), weights bf16, attention sdpa
weights 7.12 GiB; KV cache 384 KiB per token in BF16; score matrix stored: False

 context     bf16     int8     int4   largest number of users: clearly fits-up to 100% of memory
    4096     6-8      9-12    14-18
    8192     3-4      4-6      7-9 
   16384     1-2      2-3      3-4 
   32768     0-1         1     1-2 
```

## `python predict.py --model microsoft/Phi-3-mini-128k-instruct --gpu L4 --contexts 4096,8192,16384,32768 --batches 1,2,4,8`

```
microsoft/Phi-3-mini-128k-instruct on L4 (22.03 GiB, compute 8.9), weights bf16, attention sdpa
weights 7.12 GiB; KV cache 384 KiB per token in BF16; score matrix stored: False

 context users   bf16 GiB   int8 GiB   int4 GiB  verdict
    4096     1      8.94       8.28       7.90   BF16 fits; INT8 would free 0.66 GiB for more users
    4096     2     10.77       9.45       8.69   BF16 fits; INT8 would free 1.32 GiB for more users
    4096     4     14.42      11.78      10.27   BF16 fits; INT8 would free 2.65 GiB for more users
    4096     8     21.73?     16.44      13.41   BF16 is borderline (85-100% of memory): probe it; INT8 fits comfortably
    8192     1     10.76       9.44       8.69   BF16 fits; INT8 would free 1.32 GiB for more users
    8192     2     14.40      11.76      10.26   BF16 fits; INT8 would free 2.63 GiB for more users
    8192     4     21.68?     16.41      13.40   BF16 is borderline (85-100% of memory): probe it; INT8 fits comfortably
    8192     8     36.24*     25.70*     19.68?  only INT4 might fit (borderline): probe it, and check answer quality
   16384     1     14.39      11.76      10.25   BF16 fits; INT8 would free 2.63 GiB for more users
   16384     2     21.66?     16.39      13.39   BF16 is borderline (85-100% of memory): probe it; INT8 fits comfortably
   16384     4     36.19*     25.67*     19.66?  only INT4 might fit (borderline): probe it, and check answer quality
   16384     8     65.27*     44.23*     32.20*  nothing fits, even with INT4: fewer users or a shorter prompt
   32768     1     21.64?     16.39      13.38   BF16 is borderline (85-100% of memory): probe it; INT8 fits comfortably
   32768     2     36.17*     25.66*     19.65?  only INT4 might fit (borderline): probe it, and check answer quality
   32768     4     65.22*     44.20*     32.19*  nothing fits, even with INT4: fewer users or a shorter prompt
   32768     8    123.32*     81.28*     57.26*  nothing fits, even with INT4: fewer users or a shorter prompt

* predicted to run out of memory   ? borderline (85-100% of usable memory): probe it
bf16 = the unquantized cache, stored at the weights' precision
```

## `python predict.py --model microsoft/Phi-3-mini-128k-instruct --gpu T4 --max-users --contexts 2048,3072,4096`

```
microsoft/Phi-3-mini-128k-instruct on T4 (14.56 GiB, compute 7.5), weights bf16, attention sdpa
weights 7.12 GiB; KV cache 384 KiB per token in BF16; score matrix stored: True

 context     bf16     int8     int4   largest number of users: clearly fits-up to 100% of memory
    2048     2-3      3-4      3-4 
    3072        1     1-2      1-2 
    4096     0-1      0-1         1
```

## `python predict.py --model Qwen/Qwen2.5-3B-Instruct --gpu T4 --contexts 4096,8192,16384,32768 --batches 1,2`

```
Qwen/Qwen2.5-3B-Instruct on T4 (14.56 GiB, compute 7.5), weights bf16, attention sdpa
weights 5.75 GiB; KV cache 36 KiB per token in BF16; score matrix stored: True

 context users   bf16 GiB   int8 GiB   int4 GiB  verdict
    4096     1      8.41       8.35       8.32   BF16 fits; cache is 2% of memory, INT8 would save only 0.06 GiB: don't bother
    4096     2     11.08      10.95      10.88   BF16 fits; cache is 3% of memory, INT8 would save only 0.12 GiB: don't bother
    8192     1     15.50*     15.37*     15.30*  nothing fits; attention scores fill most of memory, so quantizing the cache will not help
    8192     2     25.25*     25.00*     24.86*  nothing fits; attention scores fill most of memory, so quantizing the cache will not help
   16384     1     42.93*     42.68*     42.54*  nothing fits; attention scores fill most of memory, so quantizing the cache will not help
   16384     2     80.11*     79.61*     79.33*  nothing fits; attention scores fill most of memory, so quantizing the cache will not help
   32768     1    150.82*    150.33*    150.05*  nothing fits; attention scores fill most of memory, so quantizing the cache will not help
   32768     2    295.90*    294.91*    294.34*  nothing fits; attention scores fill most of memory, so quantizing the cache will not help

* predicted to run out of memory   ? borderline (85-100% of usable memory): probe it
bf16 = the unquantized cache, stored at the weights' precision
```

## `python predict.py --model Qwen/Qwen2.5-3B-Instruct --gpu T4 --weights fp16 --contexts 4096,8192,16384,32768 --batches 1,2`

```
Qwen/Qwen2.5-3B-Instruct on T4 (14.56 GiB, compute 7.5), weights fp16, attention sdpa
weights 5.75 GiB; KV cache 36 KiB per token in BF16; score matrix stored: False

 context users   bf16 GiB   int8 GiB   int4 GiB  verdict
    4096     1      6.20       6.14       6.11   BF16 fits; cache is 2% of memory, INT8 would save only 0.06 GiB: don't bother
    4096     2      6.66       6.53       6.46   BF16 fits; cache is 4% of memory, INT8 would save only 0.12 GiB: don't bother
    8192     1      6.66       6.53       6.46   BF16 fits; cache is 4% of memory, INT8 would save only 0.12 GiB: don't bother
    8192     2      7.57       7.32       7.18   BF16 fits; cache is 8% of memory, INT8 would save only 0.25 GiB: don't bother
   16384     1      7.57       7.32       7.18   BF16 fits; cache is 8% of memory, INT8 would save only 0.25 GiB: don't bother
   16384     2      9.38       8.89       8.61   BF16 fits; cache is 12% of memory, INT8 would save only 0.50 GiB: don't bother
   32768     1      9.38       8.89       8.61   BF16 fits; cache is 12% of memory, INT8 would save only 0.50 GiB: don't bother
   32768     2     13.02?     12.03      11.46   BF16 is borderline (85-100% of memory): probe it; INT8 fits comfortably

* predicted to run out of memory   ? borderline (85-100% of usable memory): probe it
bf16 = the unquantized cache, stored at the weights' precision
```


## Added 2026-12-03: KIVI (our implementation, `kivi_cache.py`) and Mistral-7B, before any run

### `python predict.py --model microsoft/Phi-3-mini-128k-instruct --gpu L4 --max-users --contexts 4096,8192,16384,32768 --dtypes bf16,int8,int4,kivi4,kivi2`

```
microsoft/Phi-3-mini-128k-instruct on L4 (22.03 GiB, compute 8.9), weights bf16, attention sdpa
weights 7.12 GiB; KV cache 384 KiB per token in BF16; score matrix stored: False

 context     bf16     int8     int4    kivi4    kivi2   largest number of users: clearly fits-up to 100% of memory
    4096     6-8      9-12    14-18    13-17    17-23
    8192     3-4      4-6      7-9      6-8      9-11
   16384     1-2      2-3      3-4      3-4      4-5 
   32768     0-1         1     1-2      1-2         2
```

### `python predict.py --model mistralai/Mistral-7B-Instruct-v0.3 --gpu L4 --max-users --contexts 4096,8192,16384 --dtypes bf16,int8,int4,kivi4,kivi2`

```
mistralai/Mistral-7B-Instruct-v0.3 on L4 (22.03 GiB, compute 8.9), weights bf16, attention sdpa
weights 13.50 GiB; KV cache 128 KiB per token in BF16; score matrix stored: False

 context     bf16     int8     int4    kivi4    kivi2   largest number of users: clearly fits-up to 100% of memory
    4096     5-8      7-11     8-13     8-13     9-15
    8192     2-4      3-5      4-6      4-6      4-7 
   16384     1-2      1-2      2-3      2-3      2-3 
```

