"""
gpu_energy_meter.py — GPU energy measurement via NVIDIA NVML.

Adapted for teaching from CLEAR ("Dissecting Transformers: A CLEAR
Perspective towards Green AI"), Goyal et al. The original ships as a
small pip package (meter.py + utils.py); this is a single-file version
with two correctness fixes described in ENERGY_PROFILING_GUIDE.md.

Requirements:
    pip install torch nvidia-ml-py
    (nvidia-ml-py is NVIDIA's maintained package; the older nvidia-ml-py3
    also provides the `pynvml` module used below, but is unmaintained.)

Hardware requirement: nvmlDeviceGetTotalEnergyConsumption is only
implemented on Volta-or-newer NVIDIA GPUs (V100, A100, H100, RTX 20-series
and up). On older GPUs it raises NVML_ERROR_NOT_SUPPORTED, which this
module surfaces as a printed warning and a 0.0 mJ reading — check for
that explicitly rather than trusting a suspiciously small number.

Basic usage:
    from gpu_energy_meter import measure_energy
    with measure_energy() as m:
        y = model(x)
    print(m.energy_mj)

Statistics over many trials:
    from gpu_energy_meter import GPUEnergyMeter
    with GPUEnergyMeter() as meter:
        results = meter.measure_function(my_func, num_trials=50, repeat_count=1000)
        print(results["mean_mJ"], results["std_mJ"])
"""
import json
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, List

import torch
from pynvml import (
    NVMLError,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetTotalEnergyConsumption,
    nvmlInit,
    nvmlShutdown,
)


class GPUEnergyMeter:
    """
    Measures GPU energy consumption using NVML's cumulative energy counter.

    Example:
        >>> meter = GPUEnergyMeter(device_index=0)
        >>> with meter.measure() as m:
        ...     model(inputs)
        >>> print(f"Energy used: {m.energy_mj} mJ")
        >>> meter.shutdown()
    """

    def __init__(self, device_index: int = 0):
        """
        Args:
            device_index: CUDA device index to monitor (default: 0).
                Note: this selects which GPU NVML reads from. It does NOT
                retroactively restrict which GPU your own tensors run on —
                if you need that, set CUDA_VISIBLE_DEVICES before importing
                torch, since CUDA reads that variable only once at process
                start.
        """
        self.device_index = device_index
        self.initialized = False
        self._initialize_nvml()

    def _initialize_nvml(self):
        if not self.initialized:
            try:
                nvmlInit()
                self.handle = nvmlDeviceGetHandleByIndex(self.device_index)
                self.initialized = True
            except NVMLError as err:
                raise RuntimeError(f"Failed to initialize NVML: {err}")

    def get_energy_mj(self) -> float:
        """
        Total GPU energy consumption in millijoules since the NVIDIA driver
        was last loaded (a monotonically increasing counter — take two
        readings and subtract; don't treat the absolute value as meaningful).
        """
        if not self.initialized:
            raise RuntimeError("NVML not initialized.")
        try:
            return float(nvmlDeviceGetTotalEnergyConsumption(self.handle))
        except NVMLError as err:
            print(
                f"NVML Error: {err}. If this is unexpected, confirm your GPU "
                "is Volta or newer (V100/A100/H100/RTX 20-series+) — older "
                "GPUs don't support this counter and will always read 0."
            )
            return 0.0

    @contextmanager
    def measure(self):
        """
        Context manager measuring energy consumption of a code block.

        Synchronizes the GPU before taking the end reading, so any CUDA
        work you launched inside the `with` block is guaranteed to have
        finished before the window closes — you do not need to call
        torch.cuda.synchronize() yourself.

        Yields:
            An object with one attribute, `.energy_mj`, valid after the
            `with` block exits.
        """

        class Measurement:
            energy_mj = 0.0

        measurement = Measurement()
        start_energy = self.get_energy_mj()
        try:
            yield measurement
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_energy = self.get_energy_mj()
            measurement.energy_mj = end_energy - start_energy

    def measure_function(
        self,
        func: Callable,
        *args,
        num_trials: int = 1,
        repeat_count: int = 1,
        warmup: bool = True,
        sleep_between_trials: float = 0.0,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Measure energy consumption of `func` over multiple trials.

        This is "execution amplification": a single call to most GPU ops
        finishes far faster than NVML's sampling interval, so its energy
        is unmeasurable directly. Calling `func` `repeat_count` times back
        to back amplifies the signal enough to measure reliably, then
        divides by `repeat_count` to get a per-call estimate. Use
        `num_trials` independent trials on top of that for statistics.

        `func` is called exactly the same way during warmup and during
        measurement — if you want gradient-free inference timing, wrap
        your own function body in `torch.no_grad()` (see quickstart_demo.py
        for an example); this meter does not silently add or remove
        gradient tracking for you.

        Args:
            func: Zero/no-side-effect-order callable to measure.
            num_trials: Number of independent measurement trials.
            repeat_count: Repetitions of `func` per trial (the amplification factor).
            warmup: Run one untimed warmup call first (avoids cold-start bias).
            sleep_between_trials: Optional pause between trials.

        Returns:
            dict with all_trials_mJ, mean_mJ, variance_mJ2, std_mJ, min_mJ, max_mJ, num_trials.
        """
        if warmup:
            func(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            time.sleep(1)  # let clocks/power settle after the warmup burst

        energy_usages = []
        for trial in range(num_trials):
            if sleep_between_trials > 0 and trial > 0:
                time.sleep(sleep_between_trials)

            start_energy = self.get_energy_mj()
            for _ in range(repeat_count):
                func(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_energy = self.get_energy_mj()

            energy_per_iter = (end_energy - start_energy) / repeat_count
            energy_usages.append(energy_per_iter)
            print(f"Trial {trial + 1}/{num_trials}: {energy_per_iter:.4f} mJ")

        return calculate_energy_stats(energy_usages)

    def shutdown(self):
        """Shutdown NVML. Safe to call more than once."""
        if self.initialized:
            nvmlShutdown()
            self.initialized = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass


@contextmanager
def measure_energy(device_index: int = 0):
    """
    One-shot convenience context manager — construct a meter, measure once,
    shut down. For repeated measurements, use GPUEnergyMeter directly so
    you're not paying NVML init/shutdown cost on every call.

    Example:
        >>> with measure_energy() as m:
        ...     model(inputs)
        >>> print(f"Energy: {m.energy_mj} mJ")
    """
    meter = GPUEnergyMeter(device_index=device_index)
    try:
        with meter.measure() as measurement:
            yield measurement
    finally:
        meter.shutdown()


class EnergyStats:
    """Container for energy measurement statistics."""

    def __init__(self, measurements: List[float]):
        self.measurements = measurements
        if measurements:
            vals = torch.tensor(measurements, dtype=torch.float64)
            self.mean_mj = float(vals.mean().item())
            self.variance_mj2 = float(vals.var(unbiased=False).item())
            self.std_mj = float(vals.std(unbiased=False).item())
            self.min_mj = float(vals.min().item())
            self.max_mj = float(vals.max().item())
        else:
            self.mean_mj = self.variance_mj2 = self.std_mj = self.min_mj = self.max_mj = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "all_trials_mJ": [round(x, 4) for x in self.measurements],
            "mean_mJ": round(self.mean_mj, 4),
            "variance_mJ2": round(self.variance_mj2, 4),
            "std_mJ": round(self.std_mj, 4),
            "min_mJ": round(self.min_mj, 4),
            "max_mJ": round(self.max_mj, 4),
            "num_trials": len(self.measurements),
        }

    def save(self, filepath: str, name: str = "Energy Measurement"):
        data = self.to_dict()
        data["measurement_name"] = name
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n=== {name} Results ===")
        for k, v in data.items():
            if k != "all_trials_mJ":
                print(f"{k:20}: {v}")
        print(f"Saved results to {filepath}\n")

    def __repr__(self):
        return f"EnergyStats(mean={self.mean_mj:.2f}mJ, std={self.std_mj:.2f}mJ, n={len(self.measurements)})"


def calculate_energy_stats(energy_values: List[float]) -> Dict[str, Any]:
    return EnergyStats(energy_values).to_dict()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to torch — nothing to measure.")

    def toy_matmul():
        x = torch.randn(2000, 2000, device="cuda")
        return x @ x

    with GPUEnergyMeter() as meter:
        stats = meter.measure_function(toy_matmul, num_trials=10, repeat_count=200)
        print("\nSummary:", stats)
