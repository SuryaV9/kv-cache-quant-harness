"""KIVI (Liu et al., ICML 2024) as a transformers 5.x cache, in plain PyTorch.

Same quantization as the official code (github.com/jy-yuan/KIVI, models/mistral_kivi.py):
  keys    per channel: each channel quantized in groups of `group_size` consecutive tokens
  values  per token:   each token quantized in groups of `group_size` consecutive channels
  asymmetric min-max, scale = (max - min) / (2^bits - 1), codes packed into int32
  recent tokens in full precision:
    prefill  keys: the last (L mod R) tokens stay full, the rest is quantized
             values: the last R tokens stay full (all of them if L <= R)
    decode   keys: new keys collect in a full-precision block; at R tokens the block is quantized
             values: the newest R stay full; the oldest leaves the window and is quantized
  The prompt pass itself attends over full-precision keys and values, as in the official code.

The official code multiplies directly against the packed codes with a CUDA kernel. Here the
stored cache is the same packed tensors, but attention dequantizes them first, so the stored
memory matches KIVI while speed and the transient memory of one layer do not. Speed numbers
for KIVI come from the official code (kivi_official.py).
"""
import torch

from transformers.cache_utils import BaseQuantizedLayer, Cache


def quantize_pack_last_dim(x: torch.Tensor, group_size: int, bits: int):
    """(..., N) -> codes int32 (..., N * bits / 32), scale and min (..., N / group_size).
    Same layout as KIVI's triton_quantize_and_pack_along_last_dim: value j of an int32 sits at bit j*bits."""
    *lead, n = x.shape
    g = x.reshape(*lead, n // group_size, group_size)
    mn = g.amin(dim=-1)
    mx = g.amax(dim=-1)
    scale = (mx - mn) / (2 ** bits - 1)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = ((g - mn.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp_(0, 2 ** bits - 1).round_().to(torch.int32)
    per_int = 32 // bits
    codes = codes.reshape(*lead, n // per_int, per_int)
    shifts = torch.arange(per_int, device=x.device, dtype=torch.int32) * bits
    packed = (codes << shifts).sum(dim=-1, dtype=torch.int32)
    return packed, scale, mn


def unpack_dequant_last_dim(packed: torch.Tensor, scale: torch.Tensor, mn: torch.Tensor,
                            group_size: int, bits: int, dtype) -> torch.Tensor:
    per_int = 32 // bits
    shifts = torch.arange(per_int, device=packed.device, dtype=torch.int32) * bits
    codes = (packed.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    *lead, n_int, _ = codes.shape
    codes = codes.reshape(*lead, n_int * per_int // group_size, group_size).to(dtype)
    return (codes * scale.unsqueeze(-1) + mn.unsqueeze(-1)).reshape(*lead, n_int * per_int)


def _cat(a, b, dim):
    return b if a is None else torch.cat([a, b], dim=dim)


class KIVILayer(BaseQuantizedLayer):
    def __init__(self, bits: int = 2, group_size: int = 32, residual_length: int = 128):
        super().__init__()
        if residual_length % group_size:
            raise ValueError("residual_length must be a multiple of group_size")
        self.bits, self.group_size, self.residual_length = bits, group_size, residual_length
        self._reset_state()

    def _reset_state(self):
        # keys: packed along tokens, stored transposed (B, H, D, T); values: packed along channels (B, H, T, D)
        self.kq = self.ks = self.km = None
        self.vq = self.vs = self.vm = None
        self.k_full = self.v_full = None

    def reset(self):
        super().reset()
        self._reset_state()

    def _quantize(self, tensor):          # required by BaseQuantizedLayer; KIVI uses the two below
        raise NotImplementedError

    def _dequantize(self, q_tensor):
        raise NotImplementedError

    def _add_keys(self, k):               # k: (B, H, T, D), T a multiple of group_size
        q, s, m = quantize_pack_last_dim(k.transpose(2, 3).contiguous(), self.group_size, self.bits)
        self.kq, self.ks, self.km = _cat(self.kq, q, 3), _cat(self.ks, s, 3), _cat(self.km, m, 3)

    def _add_values(self, v):             # v: (B, H, T, D)
        q, s, m = quantize_pack_last_dim(v.contiguous(), self.group_size, self.bits)
        self.vq, self.vs, self.vm = _cat(self.vq, q, 2), _cat(self.vs, s, 2), _cat(self.vm, m, 2)

    def _keys_dequant(self, dtype):
        if self.kq is None:
            return None
        return unpack_dequant_last_dim(self.kq, self.ks, self.km, self.group_size, self.bits, dtype).transpose(2, 3)

    def _values_dequant(self, dtype):
        if self.vq is None:
            return None
        return unpack_dequant_last_dim(self.vq, self.vs, self.vm, self.group_size, self.bits, dtype)

    def update(self, key_states, value_states, *args, **kwargs):
        n = key_states.shape[-2]
        self.cumulative_length += n
        R = self.residual_length

        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            rem = n % R
            if n - rem:
                self._add_keys(key_states[:, :, : n - rem])
            self.k_full = key_states[:, :, n - rem:].contiguous() if rem else None
            if n > R:
                self._add_values(value_states[:, :, : n - R])
                self.v_full = value_states[:, :, n - R:].contiguous()
            else:
                self.v_full = value_states.contiguous()
            return key_states, value_states

        dtype = key_states.dtype
        self.k_full = _cat(self.k_full, key_states, 2)
        self.v_full = _cat(self.v_full, value_states, 2)
        keys = self.k_full if self.kq is None else torch.cat([self._keys_dequant(dtype), self.k_full], dim=2)
        values = self.v_full if self.vq is None else torch.cat([self._values_dequant(dtype), self.v_full], dim=2)

        full = self.k_full.shape[2]
        if full >= R:
            cut = full - full % R
            self._add_keys(self.k_full[:, :, :cut])
            self.k_full = self.k_full[:, :, cut:].contiguous() if full % R else None
        extra = self.v_full.shape[2] - R
        if extra > 0:
            self._add_values(self.v_full[:, :, :extra])
            self.v_full = self.v_full[:, :, extra:].contiguous()
        return keys, values

    def stored_bytes(self) -> int:
        parts = (self.kq, self.ks, self.km, self.vq, self.vs, self.vm, self.k_full, self.v_full)
        return sum(t.numel() * t.element_size() for t in parts if t is not None)


class KIVICache(Cache):
    def __init__(self, num_layers: int, bits: int = 2, group_size: int = 32, residual_length: int = 128):
        super().__init__(layers=[KIVILayer(bits, group_size, residual_length) for _ in range(num_layers)])

    def stored_bytes(self) -> int:
        return sum(layer.stored_bytes() for layer in self.layers)


def kivi_cache_for(model, bits: int, group_size: int = 32, residual_length: int = 128) -> KIVICache:
    cfg = model.config.get_text_config(decoder=True)
    return KIVICache(cfg.num_hidden_layers, bits, group_size, residual_length)
