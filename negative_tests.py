"""Negative test cases for kvstress.

These exercise failure paths, invalid inputs, and edge conditions
so you can show robustness in Evaluation 2.

Usage:
    python negative_tests.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def run(cmd, expect_fail=False):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    failed = result.returncode != 0
    status = "FAIL (expected)" if failed and expect_fail else ("PASS" if not failed else "UNEXPECTED FAIL")
    print(f"  return code: {result.returncode}  →  {status}")
    if result.stderr and len(result.stderr) < 400:
        print(f"  stderr: {result.stderr.strip()[:300]}")
    return failed == expect_fail


def main():
    print("=== kvstress negative test cases ===\n")
    passed = 0
    total = 0

    cases = [
        # 1. Unknown vector name
        ([sys.executable, "stress_runner.py", "--vector", "this_vector_does_not_exist", "--dry-run"], True),

        # 2. Missing required argument
        ([sys.executable, "stress_runner.py"], True),

        # 3. Dashboard with empty/missing results dir
        ([sys.executable, "dashboard.py", "--results-dir", "results_that_do_not_exist"], True),

        # 4. kvstress with contradictory flags (still should not crash hard).
        #    --real wins over --dry-run, so a model that does not exist is named:
        #    the run stops at model loading instead of starting a real GPU sweep.
        ([sys.executable, "kvstress.py", "--vector", "quant_quality_claim", "--dry-run", "--real",
          "--model", "kvstress-negative-test/no-such-model"], False),

        # 5. Paged experiment is resilient (always synthetic)
        ([sys.executable, "paged_experiment.py"], False),
    ]

    for cmd, expect_fail in cases:
        total += 1
        if run(cmd, expect_fail):
            passed += 1

    print(f"\n=== Summary: {passed}/{total} negative cases behaved as expected ===")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
