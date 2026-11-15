"""Lightweight system-level GPU monitoring for kvstress.

Samples nvidia-smi (or falls back to synthetic values) while a workload runs.
Captures utilization, power, temperature, and clocks so trade-offs become visible.

Usage:
    from system_monitor import SystemMonitor
    with SystemMonitor(interval=0.5) as mon:
        # ... run stress vector or generate ...
    print(mon.summary())
"""

import subprocess
import threading
import time
from typing import List, Dict, Optional


# nvidia-smi's clocks_throttle_reasons.active is a bitmask (NVML
# nvmlClocksThrottleReason*). Only these bits mean the GPU is being slowed
# down. 0x1 (GPU idle), 0x2 (application clock setting), 0x10 (sync boost) and
# 0x100 (display clock setting) are normal states and are not counted.
THROTTLE_BITS = {
    0x04: "sw_power_cap",
    0x08: "hw_slowdown",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
}


def throttle_reasons(value) -> List[str]:
    """Names of the real throttle reasons set in a clocks_throttle_reasons
    value such as "0x0000000000000004". Anything that is not a hex bitmask
    ("Not Active", "[N/A]", empty, NaN) means no throttling."""
    try:
        bits = int(str(value).strip(), 16)
    except ValueError:
        return []
    return [name for bit, name in THROTTLE_BITS.items() if bits & bit]


def is_throttled(value) -> bool:
    return bool(throttle_reasons(value))


class SystemMonitor:
    def __init__(self, interval: float = 0.5, device: int = 0):
        self.interval = interval
        self.device = device
        self.samples: List[Dict] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._use_smi = self._check_nvidia_smi()

    def _check_nvidia_smi(self) -> bool:
        try:
            subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=3, check=True)
            return True
        except Exception:
            return False

    def _sample_once(self) -> Dict:
        if self._use_smi:
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--id={self.device}",
                        "--query-gpu=utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.sm,clocks.mem,clocks_throttle_reasons.active",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                ).strip()
                parts = [p.strip() for p in out.split(",")]
                return {
                    "gpu_util": float(parts[0]),
                    "mem_util": float(parts[1]),
                    "power_w": float(parts[2]),
                    "temp_c": float(parts[3]),
                    "sm_clock": float(parts[4]),
                    "mem_clock": float(parts[5]),
                    "throttle": parts[6] if len(parts) > 6 else "0x0000000000000000",
                }
            except Exception:
                pass
        # Synthetic fallback (useful for dry-run / Colab CPU / no GPU)
        return {
            "gpu_util": 45.0,
            "mem_util": 60.0,
            "power_w": 120.0,
            "temp_c": 65.0,
            "sm_clock": 1400.0,
            "mem_clock": 5000.0,
            "throttle": "Not Active",
        }

    def _loop(self):
        while not self._stop.is_set():
            self.samples.append(self._sample_once())
            time.sleep(self.interval)

    def __enter__(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def summary(self) -> Dict:
        if not self.samples:
            return {"samples": 0, "note": "no samples collected"}
        keys = ["gpu_util", "mem_util", "power_w", "temp_c", "sm_clock", "mem_clock"]
        out = {"samples": len(self.samples), "source": "nvidia-smi" if self._use_smi else "synthetic"}
        for k in keys:
            vals = [s[k] for s in self.samples if k in s]
            if vals:
                out[f"{k}_mean"] = round(sum(vals) / len(vals), 2)
                out[f"{k}_max"] = round(max(vals), 2)
        return out
