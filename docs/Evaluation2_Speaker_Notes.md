# Evaluation 2 — Speaker Notes (10 min)

## 1. What has been implemented (≈2.5 min)
- Baseline harness (Eval 1): dtype / context / batch sweeps, VRAM, latency, energy, quality, crossover detection.
- Incremental additions (original code untouched):
  - Stress vectors (favorable vs stressed)
  - Paging accounting experiment
  - Background system monitor + phase markers
  - NVTX + PyTorch profiler export
  - Paced ncu helper
  - Single `kvstress_run` API + unique run folders
  - Dashboard with favorable-vs-stressed bar charts
  - Failure-oriented prompts designed to break retrieval / reasoning under quantization or long context

## 2. Initial results vs baseline (≈3 min)
- Show dashboard bar charts: favorable (paper-like) vs stressed.
- One real GPU CSV: memory win of INT8/INT4 and where latency or quality degrades.
- Paging experiment: non-multiple lengths produce visible internal fragmentation.
- Failure prompts: cases where BF16 succeeds and INT4/INT8 fails (or vice versa).

## 3. What I learned (≈2 min)
- Published claims hold under short context / easy prompts.
- Under longer context, mixed lengths, or adversarial needles, memory wins remain but quality or latency trade-offs appear.
- System monitor shows power/clock changes aligned with prefill vs decode.
- Paging helps most when sequence lengths are irregular.
- The harness makes these failure points reproducible.

## 4. Remaining plan (≈2 min)
- More failure prompts and harder multi-hop needles.
- Block-size ablation for paging.
- Paced ncu on decode attention to explain occupancy / DRAM trade-offs.
- Optional energy-precision comparison with the CLEAR meter.

## Closing sentence
“I built a stress harness that can both measure and break KV-cache optimizations. Real GPU runs show where claims hold and where they fail. Remaining work is deeper kernel-level explanation and more adversarial prompts.”
