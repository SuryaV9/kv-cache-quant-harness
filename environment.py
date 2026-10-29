"""Runtime environment inspection and recommended sweep limits."""
import sys
import datetime
import torch

def inspect_environment():
    info = {
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": None,
        "total_vram_gb": 0.0,
        "free_vram_gb": 0.0,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        info.update({
            "gpu_name": props.name,
            "total_vram_gb": round(total / 1024**3, 2),
            "free_vram_gb": round(free / 1024**3, 2),
        })
    return info

def collect_metadata():
    """Snapshot the software versions and GPU clock speeds at experiment time.

    All fields are strings or numbers so the result serialises cleanly to JSON.
    Any field that cannot be read is recorded as None rather than crashing the
    sweep.
    """
    import importlib

    def pkg_version(name):
        try:
            return importlib.import_module(name).__version__
        except Exception:
            return None

    meta = {
        "collected_at": datetime.datetime.utcnow().isoformat() + "Z",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,           # e.g. "12.1"
        "transformers": pkg_version("transformers"),
        "pynvml": pkg_version("pynvml"),
        "gpu_name": None,
        "driver_version": None,
        "gpu_sm_clock_mhz": None,
        "gpu_mem_clock_mhz": None,
        "total_vram_gb": None,
        "cudnn_version": None,
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        _, total = torch.cuda.mem_get_info(0)
        meta["gpu_name"] = props.name
        meta["total_vram_gb"] = round(total / 1024 ** 3, 2)
        try:
            v = torch.backends.cudnn.version()
            meta["cudnn_version"] = str(v)
        except Exception:
            pass

        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            meta["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
            meta["gpu_sm_clock_mhz"] = pynvml.nvmlDeviceGetClockInfo(
                handle, pynvml.NVML_CLOCK_SM
            )
            meta["gpu_mem_clock_mhz"] = pynvml.nvmlDeviceGetClockInfo(
                handle, pynvml.NVML_CLOCK_MEM
            )
        except Exception:
            pass  # pynvml unavailable or no GPU — meta fields stay None

    return meta


def recommend_contexts(model, dtype="bf16", batch_size=1, mem_fraction=0.75):
    """Suggest context lengths that approach the memory wall on this GPU."""
    if not torch.cuda.is_available():
        return [512, 2048, 4096]

    free, total = torch.cuda.mem_get_info(0)
    available = free * mem_fraction

    cfg = model.config
    layers = cfg.num_hidden_layers
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    bytes_per = {"bf16": 2, "int8": 1, "int4": 0.5}.get(dtype.lower(), 2)

    bytes_per_token = 2 * layers * kv_heads * head_dim * bytes_per * batch_size
    if bytes_per_token <= 0:
        return [512, 2048, 4096]

    max_ctx = int(available / bytes_per_token)
    max_ctx = max(512, min(max_ctx, 32768))

    # return a few points: short, mid, near-wall
    return sorted(set([
        512,
        2048,
        max(1024, int(max_ctx * 0.5)),
        max(2048, int(max_ctx * 0.8)),
        max_ctx,
    ]))