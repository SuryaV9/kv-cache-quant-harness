"""Background system monitor that dumps raw CSV + commentary.

Runs entirely on the host CPU (nvidia-smi / NVML reads).
Uses a dedicated thread so it does not block the main measurement.

Usage:
    from background_monitor import BackgroundMonitor
    with BackgroundMonitor(tag="quant_int8") as mon:
        # ... run generate or stress vector ...
    print(mon.csv_path, mon.log_path)
"""

import csv
import threading
import time
from pathlib import Path
from typing import Optional
from system_monitor import SystemMonitor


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
        self._lock = threading.Lock()
        self._writer = None
        self._csv_file = None

    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        with self._lock:
            with open(self.log_path, "a") as f:
                f.write(line)
        print(line, end="")

    def _sample_loop(self):
        # Quiet by default: only log start, stop, phase, and throttle
        fieldnames = [
            "timestamp", "gpu_util", "mem_util", "power_w",
            "temp_c", "sm_clock", "mem_clock", "throttle", "phase"
        ]
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            while not self._stop.is_set() or len(self._monitor.samples) == 0:
                sample = self._monitor._sample_once()
                row = {"timestamp": round(time.time(), 3), **sample, "phase": ""}
                writer.writerow(row)
                # Flush every ~10 samples to reduce IO
                if len(self._monitor.samples) % 10 == 0:
                    f.flush()
                with self._lock:
                    if self._monitor.samples:
                        prev = self._monitor.samples[-1]
                        # Only log meaningful changes
                        if sample.get("throttle") and "Not Active" not in str(sample.get("throttle")) and sample.get("throttle") != "0x0000000000000000":
                            if prev.get("throttle") != sample.get("throttle"):
                                self._log(f"THROTTLE: {sample['throttle']}")
                    self._monitor.samples.append(sample)
                if self._stop.is_set():
                    break
                time.sleep(self.interval)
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

    def summary(self):
        return self._monitor.summary()

    def mark_phase(self, phase: str):
        """Call from the main thread to mark prefill / decode boundaries."""
        self._log(f"PHASE → {phase}")
        # Also write a marker row into the CSV for easy alignment
        marker = {
            "timestamp": round(time.time(), 3),
            "gpu_util": -1,
            "mem_util": -1,
            "power_w": -1,
            "temp_c": -1,
            "sm_clock": -1,
            "mem_clock": -1,
            "phase": phase,
        }
        # Append marker if file is open; otherwise just log
        try:
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "timestamp", "gpu_util", "mem_util", "power_w",
                    "temp_c", "sm_clock", "mem_clock", "phase"
                ])
                writer.writerow(marker)
        except Exception:
            pass
