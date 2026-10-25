"""Runtime environment inspection and recommended sweep limits."""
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