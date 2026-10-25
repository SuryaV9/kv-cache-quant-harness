# KV-Cache Quantization Feasibility Harness

Reusable measurement harness that shows where KV-cache quantization (INT8/INT4) becomes beneficial versus BF16 across peak memory, latency, and energy.

## Quick start (local dry-run)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python sweep.py                 # writes results/sweep.csv
python plot.py                  # writes plots/vram_tradeoff.png