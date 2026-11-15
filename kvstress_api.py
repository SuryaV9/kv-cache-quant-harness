"""kv-cache-quant-harness — single entry point for Jupyter and scripts.

Main API
--------
run_kv_cache_quant_harness(...)
    One-call entry. Installs prerequisites, runs baseline, optional ncu,
    writes assessment and dashboard.

ensure_prerequisites()
    Mandatory install-if-missing step for pip packages and ncu.

run_ncu_separately(run_dir)
    Separate ncu pass (does not affect baseline numbers).

Accepted inputs
---------------
model       : HF Hub id or local folder path
prompt      : single string
prompts     : list of strings
prompt_file : text file (one prompt per line)
prompt_dir  : folder of .txt / .jsonl

Each call creates:
    results/kv-cache-quant-harness_YYYYMMDD_HHMMSS_<run_id>/
        baseline/
        profiler/
        ncu_commands.txt
        monitor/
        assessment.md
        dashboard.html
"""

import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, List

# ---------------------------------------------------------------------------
# Prerequisites
# ---------------------------------------------------------------------------

# accelerate: load_model() uses device_map="auto", which transformers refuses without it.
# hqq:        backend of the quantized KV cache (every int8 / int4 cell needs it).
# pynvml:     sweep.py imports it at module level, so it is not optional in practice.
REQUIRED = ["torch", "transformers", "accelerate", "pandas", "matplotlib",
            "datasets", "pynvml", "hqq"]
OPTIONAL = {}


def _check_import(pkg: str) -> bool:
    try:
        __import__(pkg)
        return True
    except ImportError:
        return False


def _check_binary(name: str) -> bool:
    return shutil.which(name) is not None


def ensure_prerequisites(interactive: bool = False) -> dict:
    """
    Mandatory prerequisite step.
    Attempts to install every missing package / tool before continuing.
    """
    status = {"required_ok": True, "optional": {}, "ncu": "missing"}

    # 1. Required pip packages
    missing = [p for p in REQUIRED if not _check_import(p)]
    if missing:
        print(f"Installing required: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)
        for p in missing:
            if not _check_import(p):
                status["required_ok"] = False
                print(f"ERROR: failed to install {p}")

    # 2. Optional pip packages (auto-install, no prompt)
    for name, desc in OPTIONAL.items():
        if _check_import(name):
            status["optional"][name] = "available"
            continue
        print(f"Installing optional: {name} ({desc})")
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", name])
        status["optional"][name] = "available" if _check_import(name) else "failed"

    # 3. ncu (mandatory attempt)
    if _check_binary("ncu"):
        status["ncu"] = "available"
    else:
        print("ncu not found — attempting install...")
        if try_install_ncu():
            status["ncu"] = "available"
            print("ncu installed")
        else:
            status["ncu"] = "failed"
            print("NOTE: ncu install failed — deep-counter reports will be skipped")

    print(f"Prerequisites: required_ok={status['required_ok']}, ncu={status['ncu']}")
    return status


# ---------------------------------------------------------------------------
# Run folder
# ---------------------------------------------------------------------------

def make_run_dir(base: str = "results", project: str = "kv-cache-quant-harness") -> Path:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # simple incrementing run id inside the same second is unlikely; use short random
    import random
    run_id = f"{random.randint(1000, 9999)}"
    path = Path(base) / f"{project}_{ts}_{run_id}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "baseline").mkdir()
    (path / "profiler").mkdir()
    (path / "monitor").mkdir()
    return path


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def run_kv_cache_quant_harness(
    prompt: Optional[str] = None,
    prompt_file: Optional[str] = None,
    prompt_dir: Optional[str] = None,
    model: str = "Qwen/Qwen2.5-3B-Instruct",
    interactive: bool = True,
    dry_run: bool = False,
    run_ncu: bool = True,
    prompts: Optional[List[str]] = None,
) -> Path:
    """
    Single call that:
      1. Checks / installs prerequisites (prompts on optional missing)
      2. Creates a unique run folder
      3. Runs baseline + profiler + (ncu commands) on the given prompt(s)
         or on all built-in stress vectors if no prompt supplied
      4. Writes assessment.md and dashboard.html
    """
    print("=== kv-cache-quant-harness ===")
    status = ensure_prerequisites(interactive=interactive)
    if not status["required_ok"]:
        raise RuntimeError("Required packages missing — cannot continue")

    run_dir = make_run_dir()
    print(f"Run folder: {run_dir}")

    meta = {
        "model": model,
        "prompt": prompt,
        "prompts": prompts,
        "prompt_file": prompt_file,
        "prompt_dir": prompt_dir,
        "dry_run": dry_run,
        "prerequisites": status,
        "timestamp": datetime.datetime.now().isoformat(),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    # Decide what to run
    if prompt or prompt_file or prompt_dir or prompts:
        _run_custom(run_dir, prompt, prompt_file, prompt_dir, prompts, model, dry_run, status)
    else:
        _run_builtin_vectors(run_dir, dry_run, status, model)

    _write_assessment(run_dir)
    _try_dashboard(run_dir)

    # VRAM split (weights / prefill / decode / reserved) — practical view
    if not dry_run:
        _try_vram_split(run_dir, model)

    # Separate ncu pass (does not distort baseline)
    if run_ncu and not dry_run:
        print("\n=== Separate ncu run ===")
        run_ncu_separately(run_dir)
    else:
        _write_ncu_commands(run_dir, status)

    print(f"\nDone. All artifacts in {run_dir}")
    return run_dir


def _run_custom(run_dir, prompt, prompt_file, prompt_dir, prompts, model, dry_run, status):
    collected = _collect_prompts(prompt, prompt_file, prompt_dir, prompts)
    texts = [p["prompt"] if isinstance(p, dict) else p for p in collected]
    (run_dir / "prompts_used.txt").write_text("\n".join(texts))
    # Exact record (prompts can contain newlines, which the .txt cannot keep
    # apart). prompt_eval.py reads this file.
    (run_dir / "prompts_used.json").write_text(json.dumps(collected, indent=2))
    (run_dir / "model_used.txt").write_text(model)
    print(f"Model: {model}")
    print(f"Custom prompts: {len(collected)}")
    # The prompts are run first: it takes minutes, the vector sweep can take
    # hours, and this way the prompt results exist even if the sweep is cut off.
    if dry_run:
        print("NOTE: dry-run — prompts recorded, not run through the model")
    else:
        _call_prompt_eval(run_dir, model)
    _call_kvstress(run_dir / "baseline", dry_run, model=model)
    if not dry_run:
        _call_profiler(run_dir / "profiler", model)
    _write_ncu_commands(run_dir, status)


def _run_builtin_vectors(run_dir, dry_run, status, model=None):
    print("No custom prompt — running all built-in stress vectors")
    _call_kvstress(run_dir / "baseline", dry_run, all_vectors=True, model=model)
    _write_ncu_commands(run_dir, status)


def _collect_prompts(prompt, prompt_file, prompt_dir, prompts=None) -> list:
    """Prompts as a list of strings, or dicts with "prompt" (and optionally
    "expected", "id", "category") when passed that way through `prompts`."""
    collected = []
    if prompts:
        collected.extend(prompts)
    if prompt:
        collected.append(prompt)
    if prompt_file and Path(prompt_file).exists():
        collected.extend(Path(prompt_file).read_text().splitlines())
    if prompt_dir and Path(prompt_dir).exists():
        for p in Path(prompt_dir).glob("*"):
            if p.suffix in {".txt", ".jsonl", ".md"}:
                collected.extend(p.read_text().splitlines())
    out = []
    for p in collected:
        if isinstance(p, dict):
            if str(p.get("prompt", "")).strip():
                out.append(p)
        elif p and p.strip():
            out.append(p.strip())
    return out


def _call_prompt_eval(run_dir: Path, model: str):
    """Run every supplied prompt with BF16 / INT8 / INT4 caches and score it.
    Results go to baseline/prompt_results.csv and prompt_scores.json."""
    cmd = [
        sys.executable, "prompt_eval.py",
        "--model", model,
        "--prompts-json", str(run_dir / "prompts_used.json"),
        "--out", str(run_dir / "baseline"),
    ]
    print(">>>", " ".join(cmd))
    subprocess.run(cmd, check=False)


def _call_kvstress(dest: Path, dry_run: bool, all_vectors: bool = False, model: str = None):
    cmd = [sys.executable, "kvstress.py"]
    if all_vectors:
        cmd.append("--all")
    else:
        cmd.extend(["--vector", "quant_quality_claim"])
    cmd.append("--dry-run" if dry_run else "--real")
    if model:
        cmd.extend(["--model", model])
    cmd.append("--dashboard")
    print(">>>", " ".join(cmd))
    subprocess.run(cmd, check=False)
    # Move / copy results into the run folder if they landed in ./results
    src = Path("results")
    if src.exists():
        dest_abs = dest.resolve()
        for item in src.glob("*"):
            # Skip run folders. The old check only skipped "kvstress_*", but run
            # folders are named "kv-cache-quant-harness_*", so each run copied
            # itself into its own baseline/ until the path got too long.
            if item.name.startswith(("kvstress_", "kv-cache-quant-harness_")):
                continue
            if item.resolve() in dest_abs.parents or item.resolve() == dest_abs:
                continue
            target = dest / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)


def _call_profiler(dest: Path, model: str):
    cmd = [
        sys.executable, "profiler_export.py",
        "--model", model,
        "--out", str(dest / "trace.json"),
    ]
    print(">>>", " ".join(cmd))
    subprocess.run(cmd, check=False)


def _write_ncu_commands(run_dir: Path, status: dict):
    from ncu_profile import build_command
    lines = [
        "# ncu commands — run separately from baseline",
        "",
    ]
    if shutil.which("ncu") is None:
        lines.append("# WARNING: ncu not in PATH")
        lines.append("")
    for phase in ("prefill", "decode"):
        lines.append(f"# {phase}")
        lines.append(build_command("quant_quality_claim", phase, "int8"))
        lines.append("")
    (run_dir / "ncu_commands.txt").write_text("\n".join(lines))
    print(f"ncu commands → {run_dir / 'ncu_commands.txt'}")


def try_install_ncu() -> bool:
    """Best-effort install of Nsight Compute CLI. Returns True if ncu is usable."""
    if shutil.which("ncu"):
        return True
    print("NOTE: ncu not found — attempting install...")
    # Common paths; Colab / Ubuntu
    cmds = [
        ["apt-get", "update"],
        ["apt-get", "install", "-y", "nsight-compute"],
    ]
    for c in cmds:
        try:
            subprocess.run(c, check=False, capture_output=True, timeout=120)
        except Exception:
            pass
    return shutil.which("ncu") is not None


def run_ncu_separately(run_dir: Path, dtype: str = "int8") -> None:
    """
    Separate ncu pass. Does not affect baseline numbers.
    Writes reports under run_dir/ncu/.
    """
    ncu_dir = run_dir / "ncu"
    ncu_dir.mkdir(exist_ok=True)
    if not try_install_ncu():
        print("NOTE: ncu still unavailable — commands written, reports skipped")
        _write_ncu_commands(run_dir, {})
        return
    from ncu_profile import build_command
    for phase in ("prefill", "decode"):
        out = ncu_dir / f"{phase}_{dtype}"
        # ncu options go before the program (anything after it is passed to
        # python). -o writes the .ncu-rep report; the CSV page is printed to
        # stdout, so that is saved next to it as <phase>_<dtype>.csv.
        cmd = build_command("quant_quality_claim", phase, dtype,
                            extra_opts=f"--csv --page raw -o {out}")
        print(f">>> ncu {phase}")
        try:
            with open(f"{out}.csv", "w") as csv_out:
                subprocess.run(cmd, shell=True, check=False, timeout=600, stdout=csv_out)
        except Exception as e:
            print(f"NOTE: ncu {phase} skipped ({e})")
    print(f"ncu reports (if any) in {ncu_dir}")
    _write_ncu_commands(run_dir, {})


def _write_assessment(run_dir: Path):
    text = f"""# Trade-off Assessment
Run folder: {run_dir.name}

## What was measured
- Baseline metrics (latency, VRAM, energy, quality)
- System monitor samples + commentary (power, clocks, utilization)
- NVTX + PyTorch profiler timeline (if GPU available)
- ncu commands for deep counters (occupancy, cache, DRAM)

## How to read
1. Open baseline CSVs for user-visible numbers.
2. Open profiler/trace.json in chrome://tracing for phase and kernel timeline.
3. Run the commands in ncu_commands.txt separately for causal counters.
4. Feed the CSVs + commentary + ncu summary to an LLM for a narrative assessment.

## Notes
- ncu runs are intentionally separate so they do not distort baseline latency.
- Missing optional tools were skipped without stopping the other measurements.
"""
    (run_dir / "assessment.md").write_text(text)


def _try_vram_split(run_dir: Path, model_id: str):
    """Record practical VRAM split. Never fails the run."""
    try:
        from runtime import load_model, vram_split
        print("Recording VRAM split...")
        model, tok = load_model(model_id)
        split = vram_split(model, tok, context_len=512, dtype="bf16", max_new_tokens=16)
        out = run_dir / "vram_split.json"
        out.write_text(json.dumps(split, indent=2))
        print(f"VRAM split → {out}")
        print(f"  weights={split.get('weights_mb')} MB, "
              f"prefillΔ={split.get('prefill_delta_mb')} MB, "
              f"decodeΔ={split.get('decode_delta_mb')} MB, "
              f"reserved_unused={split.get('reserved_unused_mb')} MB")
        # Release the GPU: the ncu pass that follows loads the model again
        # in a separate process and needs the memory.
        import gc
        import torch
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"NOTE: VRAM split skipped ({e})")


def _try_dashboard(run_dir: Path):
    """Generate dashboard; never fail the run if plotting has issues."""
    baseline = run_dir / "baseline"
    if not any(baseline.glob("*.csv")):
        print("NOTE: no CSVs yet — dashboard skipped")
        return
    try:
        subprocess.run(
            [sys.executable, "dashboard.py", "--results-dir", str(baseline),
             "--out", str(run_dir / "dashboard.html")],
            check=False,
            timeout=60,
        )
        print(f"dashboard: {run_dir / 'dashboard.html'}")
    except Exception as e:
        print(f"NOTE: dashboard generation skipped ({e})")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default=None)
    p.add_argument("--prompt-file", default=None)
    p.add_argument("--prompt-dir", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-interactive", action="store_true")
    args = p.parse_args()
    run_kv_cache_quant_harness(
        prompt=args.prompt,
        prompt_file=args.prompt_file,
        prompt_dir=args.prompt_dir,
        interactive=not args.no_interactive,
        dry_run=args.dry_run,
    )
