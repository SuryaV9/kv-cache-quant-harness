"""
cpu_energy_meter.py — CPU energy measurement via Intel RAPL (powercap).

Methodology adapted for teaching from PowerLens (from "EnCoDe: Energy
Estimation of Source Code At Design-Time", Goyal et al.). The original
PowerLens is a C extension reading RAPL's MSRs directly for lowest
overhead; this is a pure-Python version reading the same counter through
the kernel's powercap sysfs interface, so it needs no compiler and
(usually) no root — a better fit for a classroom laptop.

Requires:
    - Linux, with an Intel CPU that exposes RAPL (Sandy Bridge, 2011, or newer)
    - Read access to /sys/class/powercap/intel-rapl:0/energy_uj
      (world-readable on most distros; if not, see ENERGY_PROFILING_GUIDE.md)

Will NOT work on Windows, macOS, non-Intel CPUs, or most container/VM
sandboxes that don't pass through the host's powercap sysfs tree
(this commonly includes WSL2). Check RAPL_AVAILABLE before using this
module — see quickstart_demo.py for the pattern.

Basic usage:
    from cpu_energy_meter import measure_energy
    with measure_energy() as m:
        do_cpu_work()
    print(m.energy_j, "J")

Measuring something too fast to see directly ("tiny blocks", lecture
panel (a)-(b)):
    from cpu_energy_meter import CPUEnergyMeter
    with CPUEnergyMeter() as meter:
        results = meter.measure_function(lambda: x + y, num_trials=10, repeat_count=100_000)
        print(results["mean_uJ"], "microjoules per call")
"""
import os
import statistics
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, List

RAPL_PACKAGE_DIR = "/sys/class/powercap/intel-rapl:0"
ENERGY_UJ_PATH = f"{RAPL_PACKAGE_DIR}/energy_uj"
MAX_RANGE_UJ_PATH = f"{RAPL_PACKAGE_DIR}/max_energy_range_uj"

RAPL_AVAILABLE = os.path.exists(ENERGY_UJ_PATH) and os.access(ENERGY_UJ_PATH, os.R_OK)


class CPUEnergyMeter:
    """
    Measures CPU package energy consumption using Intel RAPL's cumulative
    energy_uj counter, exposed via powercap sysfs.

    RAPL only updates this counter roughly once per millisecond. A single
    call to a fast Python function finishes long before the counter ticks,
    which is exactly the "unmeasurable block" problem (lecture panel a).
    This class handles that the same way CLEAR's GPU meter does: repeat
    the call many times (execution amplification), and calibrate out the
    fixed cost of waiting for the counter itself (calibrated subtraction).

    Example:
        >>> meter = CPUEnergyMeter()
        >>> with meter.measure() as m:
        ...     do_work()
        >>> print(m.energy_j, "J")
        >>> meter.shutdown()
    """

    def __init__(self, calibrate: bool = True, calibration_samples: int = 30):
        if not RAPL_AVAILABLE:
            raise RuntimeError(
                f"{ENERGY_UJ_PATH} is not readable. This module needs Linux "
                "with Intel RAPL exposed via powercap. If the path exists but "
                "reading it fails with PermissionError, see "
                "ENERGY_PROFILING_GUIDE.md for the one-line permission fix."
            )
        with open(MAX_RANGE_UJ_PATH) as f:
            self.max_range_uj = int(f.read().strip())

        self.pad_overhead_uj = 0.0
        if calibrate:
            self.pad_overhead_uj = self._calibrate(calibration_samples)

    # -- low-level counter access -----------------------------------

    def _read_uj(self) -> int:
        with open(ENERGY_UJ_PATH) as f:
            return int(f.read().strip())

    def _diff_uj(self, start: int, end: int) -> float:
        if end >= start:
            return float(end - start)
        return float((self.max_range_uj - start) + end)  # counter wrapped around

    def _wait_for_tick(self, previous: int, timeout_s: float = 2.0) -> int:
        """
        Busy-wait until the counter changes from `previous`. This is
        "temporal synchronization" (lecture panel c): it aligns the moment
        we consider the window started/ended with RAPL's own update
        boundary, instead of an arbitrary point partway through a tick.
        """
        deadline = time.monotonic() + timeout_s
        current = previous
        while current == previous:
            current = self._read_uj()
            if time.monotonic() > deadline:
                raise RuntimeError(
                    "RAPL counter did not update within timeout — "
                    "check that energy_uj is a live counter, not a stale read."
                )
        return current

    def read_energy_aligned(self) -> int:
        """Block until the next RAPL tick, then return that fresh value."""
        return self._wait_for_tick(self._read_uj())

    # -- calibration ---------------------------------------------------

    def _calibrate(self, samples: int) -> float:
        """
        Estimate the energy cost of one tail synchronization wait: the
        busy-loop in read_energy_aligned() that spins until the next tick.
        That spin happens *inside* every measured window (right after your
        code finishes, while we wait for a clean boundary to read the end
        value), so its energy contaminates every measurement unless
        subtracted — this is "calibrated subtraction" (lecture panel d).

        Estimated by doing nothing but back-to-back aligned reads and
        averaging the energy each one costs.
        """
        value = self.read_energy_aligned()
        costs = []
        for _ in range(samples):
            start = value
            value = self.read_energy_aligned()
            costs.append(self._diff_uj(start, value))
        return statistics.mean(costs)

    # -- measurement -----------------------------------------------------

    @contextmanager
    def measure(self, subtract_overhead: bool = True):
        """
        Context manager measuring energy of a single code block. Only
        useful for blocks that take multiple milliseconds; for anything
        shorter, use measure_function() with repeat_count > 1.
        """

        class Measurement:
            energy_j = 0.0

        measurement = Measurement()
        start = self.read_energy_aligned()
        try:
            yield measurement
        finally:
            end = self.read_energy_aligned()
            net_uj = self._diff_uj(start, end)
            if subtract_overhead:
                net_uj = max(net_uj - self.pad_overhead_uj, 0.0)
            measurement.energy_j = net_uj / 1e6

    def measure_function(
        self,
        func: Callable,
        *args,
        num_trials: int = 1,
        repeat_count: int = 1000,
        warmup: bool = True,
        subtract_overhead: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Measure energy consumption of `func` over multiple trials, using
        execution amplification (lecture panel b) to make a fast block
        visible to a ~1ms-granularity counter.

        Args:
            func: Callable to measure, with no relevant side effects
                (it will run `repeat_count` times per trial).
            num_trials: Independent measurement trials.
            repeat_count: Repetitions per trial. Default is high (1000)
                because CPU-bound Python statements are typically much
                faster than a single RAPL tick — tune down for genuinely
                slow blocks, or measurements take unnecessarily long.
            warmup: Run one untimed call first.
            subtract_overhead: Subtract the calibrated tail-wait cost.

        Returns:
            dict with all_trials_J, mean_J, std_J, min_J, max_J, mean_uJ, num_trials.
        """
        if warmup:
            func(*args, **kwargs)

        energies_j = []
        for trial in range(num_trials):
            start = self.read_energy_aligned()
            for _ in range(repeat_count):
                func(*args, **kwargs)
            end = self.read_energy_aligned()

            net_uj = self._diff_uj(start, end)
            if subtract_overhead:
                net_uj = max(net_uj - self.pad_overhead_uj, 0.0)
            energy_per_call_j = net_uj / 1e6 / repeat_count
            energies_j.append(energy_per_call_j)
            print(f"Trial {trial + 1}/{num_trials}: {energy_per_call_j * 1e6:.4f} uJ/call")

        return calculate_energy_stats(energies_j)

    def shutdown(self):
        """No resources to release; kept for API symmetry with GPUEnergyMeter."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


@contextmanager
def measure_energy():
    """One-shot convenience context manager. See CPUEnergyMeter for repeated use."""
    meter = CPUEnergyMeter()
    with meter.measure() as measurement:
        yield measurement


class EnergyStats:
    """Container for energy measurement statistics, in Joules per call."""

    def __init__(self, measurements_j: List[float]):
        self.measurements_j = measurements_j
        if measurements_j:
            self.mean_j = statistics.mean(measurements_j)
            self.std_j = statistics.pstdev(measurements_j)
            self.min_j = min(measurements_j)
            self.max_j = max(measurements_j)
        else:
            self.mean_j = self.std_j = self.min_j = self.max_j = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "all_trials_J": [round(x, 12) for x in self.measurements_j],
            "mean_J": self.mean_j,
            "std_J": self.std_j,
            "min_J": self.min_j,
            "max_J": self.max_j,
            "mean_uJ": round(self.mean_j * 1e6, 4),
            "num_trials": len(self.measurements_j),
        }

    def __repr__(self):
        return f"EnergyStats(mean={self.mean_j * 1e6:.4f}uJ, std={self.std_j * 1e6:.4f}uJ, n={len(self.measurements_j)})"


def calculate_energy_stats(energy_values_j: List[float]) -> Dict[str, Any]:
    return EnergyStats(energy_values_j).to_dict()


if __name__ == "__main__":
    if not RAPL_AVAILABLE:
        raise SystemExit(
            f"{ENERGY_UJ_PATH} not readable on this machine — this demo needs "
            "Linux + Intel RAPL. See ENERGY_PROFILING_GUIDE.md."
        )

    def tiny_block():
        return sum(range(1000))

    with CPUEnergyMeter() as meter:
        print(f"Calibrated tail-wait overhead: {meter.pad_overhead_uj:.2f} uJ")
        stats = meter.measure_function(tiny_block, num_trials=10, repeat_count=50_000)
        print("\nSummary:", stats)
