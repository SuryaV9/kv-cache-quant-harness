"""Set up the official KIVI code (github.com/jy-yuan/KIVI) in its own Python environment.

KIVI's Mistral model (models/mistral_kivi.py) is written against transformers 4.36; its
requirements.txt pins torch 2.1.2, transformers 4.36.2, triton 2.1.0 and flash-attn 2.5.6, and
those are the versions installed here (the newer 4.43 pin in pyproject.toml only fits its Llama
file: with 4.43 the Mistral file fails on the rotary embedding call). The harness runs on
transformers 5.22, so KIVI gets a separate environment (Python 3.11 through uv) and is run as a
subprocess (kivi_official.py). Nothing in the main environment changes.

FlashAttention (for the prompt pass, as in KIVI's examples) is installed from its prebuilt
wheel. KIVI's custom CUDA kernel (quant/csrc, module kivi_gemv) has to be compiled with a CUDA 12
compiler to match torch 2.1.2 (built for CUDA 12.1). Tried in order:
  1. the machine's own CUDA 12.x toolkit, if it has one (Colab usually has one in /usr/local)
  2. NVIDIA's CUDA 12.1 compiler from its conda channel, installed with micromamba into the
     environment folder (the pip packages of nvcc 12.1-12.6 ship only ptxas, not nvcc)
If both fail, kivi_official.py runs KIVI's own model code with the same packed 2/4-bit cache
and a PyTorch matrix multiply in place of the custom kernel: identical results, slower decode.
Which one was used is written to the status file and into every result row.

Usage:  python kivi_setup.py --env /content/kivi_env --src /content/KIVI --status kivi_env_status.json
Re-running skips whatever is already done.
"""
import argparse
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

KIVI_REPO = "https://github.com/jy-yuan/KIVI.git"
KIVI_COMMIT = "876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6"   # main on 2025-11-20, the version tested against kivi_cache.py
PACKAGES = ["torch==2.1.2", "transformers==4.36.2", "triton==2.1.0", "accelerate==0.25.0", "tokenizers==0.15.0",
            "sentencepiece", "protobuf", "pynvml", "numpy<2", "packaging", "ninja", "setuptools<70", "wheel"]
FLASH_WHEEL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.6/"
               "flash_attn-2.5.6+cu122torch2.1cxx11abiFALSE-cp311-cp311-linux_x86_64.whl")
MICROMAMBA = "https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64"
# CUDA 12.4 with gcc 11 is what built kivi_gemv on Colab (3 Dec): CUDA 12.1's headers clash with the
# glibc there (_Float32), and Colab's gcc 13 is too new for torch 2.1's headers.
CONDA_TOOLCHAINS = [
    ("cuda124_gcc11", "CUDA 12.4 + gcc 11",
     ["-c", "nvidia/label/cuda-12.4.1", "-c", "conda-forge", "cuda-nvcc", "cuda-cudart-dev", "cuda-cccl", "gcc=11", "gxx=11"]),
    ("cuda12", "CUDA 12.1",
     ["-c", "nvidia/label/cuda-12.1.1", "cuda-nvcc", "cuda-cudart-dev", "cuda-cccl"]),
]


def run(cmd, log, env=None, cwd=None, check=True):
    print("$ " + " ".join(map(str, cmd)))
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        r = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    if check and r.returncode:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(map(str, cmd))} - see {log}")
    return r.returncode == 0


def uv():
    exe = shutil.which("uv")
    if exe:
        return exe
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return shutil.which("uv") or str(Path(sys.executable).parent / "uv")


def gpu_arch() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.split()
        return out[0] if out else "8.9"
    except FileNotFoundError:
        return os.environ.get("KVH_KIVI_ARCH", "8.9")


def kernel_imports(py, src) -> bool:
    code = f"import torch, sys; sys.path.insert(0, {str(Path(src) / 'quant')!r}); import kivi_gemv"
    return subprocess.run([py, "-c", code], capture_output=True).returncode == 0


def build(py, src, cuda_home, arch, log) -> bool:
    quant = Path(src) / "quant"
    shutil.rmtree(quant / "build", ignore_errors=True)
    for so in quant.glob("kivi_gemv*.so"):
        so.unlink()
    env = {**os.environ, "CUDA_HOME": str(cuda_home), "TORCH_CUDA_ARCH_LIST": arch, "MAX_JOBS": "4",
           "PATH": f"{cuda_home}/bin:{os.environ.get('PATH', '')}",
           "NVCC_APPEND_FLAGS": "-allow-unsupported-compiler"}
    gxx = Path(cuda_home) / "bin" / "g++"
    if gxx.exists():   # the toolchain's own gcc for both the C++ and the CUDA compile
        env.update(CC=str(Path(cuda_home) / "bin" / "gcc"), CXX=str(gxx),
                   NVCC_PREPEND_FLAGS=f"-ccbin {gxx}")
    ok = run([py, "setup.py", "build_ext", "--inplace"], log, env=env, cwd=quant, check=False)
    return ok and kernel_imports(py, src)


def conda_cuda_home(envdir, log, name="cuda12", packages=CONDA_TOOLCHAINS[1][2]) -> Path:
    """A CUDA 12 compiler and headers (and optionally gcc) from conda, in <env>/<name>."""
    import urllib.request
    mm = Path(envdir) / "micromamba"
    if not mm.exists():
        urllib.request.urlretrieve(MICROMAMBA, mm)
        mm.chmod(0o755)
    home = Path(envdir) / name
    if not (home / "bin" / "nvcc").exists():
        run([mm, "create", "-y", "-q", "-p", home, "-r", Path(envdir) / "mamba_root", *packages], log)
    # torch looks for CUDA_HOME/include and CUDA_HOME/lib64; conda puts them under targets/
    target = home / "targets" / "x86_64-linux"
    for name, src in (("include", target / "include"), ("lib64", target / "lib")):
        dst = home / name
        if src.exists():
            dst.mkdir(exist_ok=True)
            for f in src.iterdir():
                if not (dst / f.name).exists():
                    (dst / f.name).symlink_to(f, target_is_directory=f.is_dir())
    return home


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="/content/kivi_env")
    p.add_argument("--src", default="/content/KIVI")
    p.add_argument("--status", default="kivi_env_status.json")
    p.add_argument("--log", default="kivi_setup.log")
    p.add_argument("--skip-kernel", action="store_true", help="no CUDA kernel and no FlashAttention (CPU tests)")
    p.add_argument("--require-kernel", action="store_true", help="exit with an error if the CUDA kernel was not built")
    a = p.parse_args()
    t0 = time.time()
    status = {"env": a.env, "src": a.src, "commit": KIVI_COMMIT, "kernel": "torch", "attempts": []}
    py = str(Path(a.env) / "bin" / "python")

    if not Path(py).exists():
        run([uv(), "venv", "-q", a.env, "--python", "3.11"], a.log)
    run([uv(), "pip", "install", "-q", "--python", py, *PACKAGES], a.log)
    if not (Path(a.src) / ".git").exists():
        run(["git", "clone", "-q", KIVI_REPO, a.src], a.log)
    if not run(["git", "-C", a.src, "checkout", "-q", KIVI_COMMIT], a.log, check=False):
        status["attempts"].append("could not check out the pinned commit; using the clone as it is")
    status["python"] = py
    status["versions"] = subprocess.run(
        [py, "-c", "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__)"],
        capture_output=True, text=True).stdout.strip()
    flash_ok = subprocess.run([py, "-c", "import flash_attn"], capture_output=True).returncode == 0
    if not flash_ok and not a.skip_kernel:
        run([uv(), "pip", "install", "-q", "--python", py, FLASH_WHEEL], a.log, check=False)
        flash_ok = subprocess.run([py, "-c", "import flash_attn"], capture_output=True).returncode == 0
    status["flash_attn"] = flash_ok

    if not a.skip_kernel:
        arch = gpu_arch()
        status["arch"] = arch
        if kernel_imports(py, a.src):
            status["kernel"] = "cuda"
            status["attempts"].append("kernel already built")
        else:
            for home in sorted(glob.glob("/usr/local/cuda-12*")) + ["/usr/local/cuda"]:
                nvcc = Path(home) / "bin" / "nvcc"
                if nvcc.exists() and "release 12" in subprocess.run([str(nvcc), "--version"], capture_output=True, text=True).stdout:
                    ok = build(py, a.src, home, arch, a.log)
                    status["attempts"].append(f"system CUDA {home}: {'built' if ok else 'failed'}")
                    if ok:
                        status["kernel"] = "cuda"
                        break
            else:
                status["attempts"].append("no CUDA 12 toolkit on the machine")
            for name, about, packages in CONDA_TOOLCHAINS:
                if status["kernel"] == "cuda":
                    break
                try:
                    home = conda_cuda_home(a.env, a.log, name, packages)
                    ok = build(py, a.src, home, arch, a.log)
                    status["attempts"].append(f"conda {about}: {'built' if ok else 'failed'}")
                    if ok:
                        status["kernel"] = "cuda"
                        status["toolchain"] = about
                except Exception as e:
                    status["attempts"].append(f"conda {about}: {e}")
    status["seconds"] = round(time.time() - t0)
    Path(a.status).write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))
    if status["kernel"] != "cuda":
        print("KIVI kernel not built: kivi_official.py will use the PyTorch matrix multiply (same results, slower decode).")
        if a.require_kernel:
            raise SystemExit(f"KIVI kernel required but not built; build log: {a.log}")


if __name__ == "__main__":
    main()
