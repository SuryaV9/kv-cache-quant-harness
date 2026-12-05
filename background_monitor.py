"""Background system monitor that dumps raw CSV + commentary.

Runs entirely on the host CPU (nvidia-smi / NVML reads).
Uses a dedicated thread so it does not block the main measurement.

Every sample row carries the phase that was current when it was taken
("prefill", "decode" or "idle"), so power and utilization can be grouped by
phase afterwards. The phase is set through mark_phase(), which
stress_runner.py connects to runtime.generate().

Usage:
    from background_monitor import BackgroundMonitor
    with BackgroundMonitor(tag="quant_int8") as mon:
        # ... run generate or stress vector ...
    print(mon.csv_path, mon.log_path)
    print(mon.phase_summary())
"""

import csv
import threading
import time
from pathlib import Path
from typing import Optional
from system_monitor import SystemMonitor, is_throttled, throttle_reasons


class BackgroundMonitor:
    def __init__(
        self,
        tag: str = "run",
        interval: float = 0.2,
        out_dir: str = "results/monitor",
    ):
        self.tag = tag
        self.interval = interval
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out_dir / f"{tag}_samples.csv"
        self.log_path = self.out_dir / f"{tag}_commentary.log"
        self._monitor = SystemMonitor(interval=interval)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        # Re-entrant: _sample_loop holds this lock when it calls _log(), which
        # takes it again. With a plain Lock the first throttle change hung the
        # sampler thread, and then __exit__ hung the main thread on the same lock.
        self._lock = threading.RLock()
        self._phase = "idle"

    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        with self._lock:
            with open(self.log_path, "a") as f:
                f.write(line)
        print(line, end="")

    def _sample_loop(self):
        # Quiet by default: only log start, stop and throttle changes
        fieldnames = [
            "timestamp", "gpu_util", "mem_util", "power_w",
            "temp_c", "sm_clock", "mem_clock", "throttle", "phase"
        ]
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            written = 0
            while True:
                sample = self._monitor._sample_once()
                sample["phase"] = self._phase
                writer.writerow({"timestamp": round(time.time(), 3), **sample})
                written += 1
                # Flush every 10 samples to reduce IO
                if written % 10 == 0:
                    f.flush()
                with self._lock:
                    prev = self._monitor.samples[-1] if self._monitor.samples else None
                    # Log only when real throttling starts or its reason changes
                    if is_throttled(sample.get("throttle")) and (
                        prev is None or prev.get("throttle") != sample.get("throttle")
                    ):
                        reasons = ", ".join(throttle_reasons(sample["throttle"]))
                        self._log(f"THROTTLE: {sample['throttle']} ({reasons})")
                    self._monitor.samples.append(sample)
                # Sleeps for one interval, but returns at once when stopped
                if self._stop.wait(self.interval):
                    break
        self._log(f"Monitor stopped ({len(self._monitor.samples)} samples)")

    def __enter__(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        # Single summary line instead of multiple path prints
        self._log(f"Done: {self.csv_path.name} ({len(self._monitor.samples)} samples)")
        phases = self.phase_summary()
        if set(phases) - {"idle"}:
            parts = [f"{name} {p['power_w_mean']} W / {p['gpu_util_mean']}% util (n={p['samples']})"
                     for name, p in phases.items()]
            self._log("By phase: " + "; ".join(parts))

    def summary(self):
        return self._monitor.summary()

    def phase_summary(self) -> dict:
        """Mean power and GPU utilization per phase, e.g.
        {"prefill": {"samples": 12, "power_w_mean": 68.1, "gpu_util_mean": 97.0}, ...}"""
        with self._lock:
            samples = list(self._monitor.samples)
        out = {}
        seen = {s.get("phase") for s in samples}
        # prefill, decode, idle first; then any other phase (e.g. "quality")
        names = [n for n in ("prefill", "decode", "idle") if n in seen]
        names += sorted(n for n in seen if n and n not in names)
        for name in names:
            rows = [s for s in samples if s.get("phase") == name]
            out[name] = {
                "samples": len(rows),
                "power_w_mean": round(sum(r["power_w"] for r in rows) / len(rows), 1),
                "gpu_util_mean": round(sum(r["gpu_util"] for r in rows) / len(rows), 1),
            }
        return out

    def mark_phase(self, phase: str):
        """Set the current phase. Every sample taken from now on is tagged
        with it. Called from the main thread at each prefill / decode / idle
        change (many times per run, so it does not write to the log)."""
        self._phase = phase
