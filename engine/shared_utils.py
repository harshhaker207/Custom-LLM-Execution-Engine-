"""
Shared High-Performance Runtime Utilities for 3-Tier LLM Engines:
- ChunkedKVCache (shared across Qwen3-MoE & Mllama runtimes)
- Zero-copy GQA Scaled Dot-Product Attention (`enable_gqa=True` when supported)
- O(top_k) GPU token sampling (avoids O(V log V) full-vocab sort when top_k > 0)
- Amortized O(1) per-token streaming UTF-8 decoder
"""

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


def _check_enable_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 1, 8), dtype=torch.float16)
        k = torch.zeros((1, 1, 1, 8), dtype=torch.float16)
        v = torch.zeros((1, 1, 1, 8), dtype=torch.float16)
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return True
    except TypeError:
        return False
    except Exception:
        return False


_HAS_ENABLE_GQA = _check_enable_gqa()


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bsz, n_kv, slen, hdim = x.shape
    return x[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, hdim).reshape(bsz, n_kv * n_rep, slen, hdim)


def sdpa_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_len: int,
    past_len: int,
    n_kv_rep: int,
) -> torch.Tensor:
    """Executes GQA attention without 8x K/V expansion when PyTorch supports `enable_gqa=True`."""
    use_native_gqa = _HAS_ENABLE_GQA and n_kv_rep > 1
    if not use_native_gqa and n_kv_rep > 1:
        k = repeat_kv(k, n_kv_rep)
        v = repeat_kv(v, n_kv_rep)

    kwargs = {"enable_gqa": True} if use_native_gqa else {}
    if seq_len > 1 and past_len > 0:
        total_len = past_len + seq_len
        attn_mask = torch.ones((seq_len, total_len), dtype=torch.bool, device=q.device).tril(diagonal=past_len)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, **kwargs)
    return F.scaled_dot_product_attention(q, k, v, is_causal=(seq_len > 1), **kwargs)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    in_dtype = x.dtype
    x32 = x.to(torch.float32)
    var = x32.pow(2).mean(-1, keepdim=True)
    return weight * (x32 * torch.rsqrt(var + eps)).to(in_dtype)


class ChunkedKVCache:
    """Chunk-allocated KV-cache shared by Qwen3-MoE and Mllama engines."""

    def __init__(self, num_layers: int, chunk_size: int = 256):
        self.num_layers = num_layers
        self.chunk_size = chunk_size
        self.k_bufs: List[Optional[torch.Tensor]] = [None] * num_layers
        self.v_bufs: List[Optional[torch.Tensor]] = [None] * num_layers
        self.seq_lens: List[int] = [0] * num_layers

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_kv, new_len, head_dim = k_new.shape
        cur_len = self.seq_lens[layer_idx]
        req_len = cur_len + new_len

        bk, bv = self.k_bufs[layer_idx], self.v_bufs[layer_idx]
        if bk is None or req_len > bk.shape[2]:
            new_cap = ((req_len + self.chunk_size - 1) // self.chunk_size) * self.chunk_size
            nk = torch.empty((bsz, n_kv, new_cap, head_dim), dtype=k_new.dtype, device=k_new.device)
            nv = torch.empty((bsz, n_kv, new_cap, head_dim), dtype=v_new.dtype, device=v_new.device)
            if bk is not None and cur_len > 0:
                nk[:, :, :cur_len, :] = bk[:, :, :cur_len, :]
                nv[:, :, :cur_len, :] = bv[:, :, :cur_len, :]
            self.k_bufs[layer_idx] = nk
            self.v_bufs[layer_idx] = nv
            del bk, bv
            bk, bv = nk, nv

        bk[:, :, cur_len:req_len, :] = k_new
        bv[:, :, cur_len:req_len, :] = v_new
        self.seq_lens[layer_idx] = req_len
        return bk[:, :, :req_len, :], bv[:, :, :req_len, :]

    def reserve(
        self,
        min_cap: int,
        bsz: int = 1,
        n_kv: Optional[int] = None,
        head_dim: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ):
        """Pre-allocates KV buffers to at least `min_cap` tokens (rounded up to `chunk_size`)."""
        if min_cap <= 0:
            return
        new_cap = ((min_cap + self.chunk_size - 1) // self.chunk_size) * self.chunk_size
        for i in range(self.num_layers):
            bk, bv = self.k_bufs[i], self.v_bufs[i]
            cur_len = self.seq_lens[i]
            if bk is not None:
                if bk.shape[2] >= new_cap:
                    continue
                b, nk, _, hd = bk.shape
                dt, dev = bk.dtype, bk.device
                nk_buf = torch.empty((b, nk, new_cap, hd), dtype=dt, device=dev)
                nv_buf = torch.empty((b, nk, new_cap, hd), dtype=bv.dtype, device=dev)
                if cur_len > 0:
                    nk_buf[:, :, :cur_len, :] = bk[:, :, :cur_len, :]
                    nv_buf[:, :, :cur_len, :] = bv[:, :, :cur_len, :]
                self.k_bufs[i] = nk_buf
                self.v_bufs[i] = nv_buf
                del bk, bv
            elif n_kv is not None and head_dim is not None:
                dt = dtype if dtype is not None else torch.float16
                dev = device if device is not None else torch.device("cpu")
                self.k_bufs[i] = torch.empty((bsz, n_kv, new_cap, head_dim), dtype=dt, device=dev)
                self.v_bufs[i] = torch.empty((bsz, n_kv, new_cap, head_dim), dtype=dt, device=dev)

    def get_seq_length(self) -> int:
        return self.seq_lens[0] if self.seq_lens else 0

    def reset(self):
        for i in range(self.num_layers):
            self.k_bufs[i] = None
            self.v_bufs[i] = None
            self.seq_lens[i] = 0

    def memory_bytes(self) -> int:
        total = 0
        for bk, bv in zip(self.k_bufs, self.v_bufs):
            if bk is not None:
                total += bk.numel() * bk.element_size()
            if bv is not None:
                total += bv.numel() * bv.element_size()
        return total


def quantize_kv_q8_0(x: torch.Tensor, group_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-group Q8_0 quantization: returns (int8_vals [..., D], fp16_scales [..., D // group_size])."""
    orig_shape = x.shape
    head_dim = orig_shape[-1]
    assert head_dim % group_size == 0, f"head_dim={head_dim} must be divisible by group_size={group_size}"
    xg = x.float().reshape(*orig_shape[:-1], head_dim // group_size, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp(min=1e-8)
    q = torch.round(xg / scale).clamp(-127.0, 127.0).to(torch.int8).reshape(orig_shape)
    s = scale.squeeze(-1).to(torch.float16)
    return q, s


def dequantize_kv_q8_0(
    q: torch.Tensor, s: torch.Tensor, dtype: torch.dtype = torch.float16, group_size: int = 32
) -> torch.Tensor:
    """Inverse of `quantize_kv_q8_0`, reconstructing `[..., D]` in `dtype`."""
    orig_shape = q.shape
    head_dim = orig_shape[-1]
    qg = q.reshape(*orig_shape[:-1], head_dim // group_size, group_size).to(dtype)
    return (qg * s.to(dtype).unsqueeze(-1)).reshape(orig_shape)


class QuantizedKVCache:
    """
    Q8_0 (int8 + fp16 scale per 32-element group) chunk-allocated KV cache.
    Cuts KV VRAM by ~47% vs FP16 (1.0625 B/elem vs 2 B/elem), enabling 2x longer
    context windows in 8 GB VRAM while preserving full compatibility with `sdpa_gqa()`.
    """

    def __init__(self, num_layers: int, chunk_size: int = 256, group_size: int = 32):
        self.num_layers = num_layers
        self.chunk_size = chunk_size
        self.group_size = group_size
        self.is_quantized = True
        self.k_q: List[Optional[torch.Tensor]] = [None] * num_layers
        self.k_s: List[Optional[torch.Tensor]] = [None] * num_layers
        self.v_q: List[Optional[torch.Tensor]] = [None] * num_layers
        self.v_s: List[Optional[torch.Tensor]] = [None] * num_layers
        # Exposed as None so fused FP16 CUDA kernels automatically fall back to Q8 dequant path
        self.k_bufs: List[Optional[torch.Tensor]] = [None] * num_layers
        self.v_bufs: List[Optional[torch.Tensor]] = [None] * num_layers
        self.seq_lens: List[int] = [0] * num_layers
        self._out_dtype: torch.dtype = torch.float16

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_kv, new_len, head_dim = k_new.shape
        self._out_dtype = k_new.dtype
        cur_len = self.seq_lens[layer_idx]
        req_len = cur_len + new_len
        n_grp = head_dim // self.group_size

        kq, ks = self.k_q[layer_idx], self.k_s[layer_idx]
        vq, vs = self.v_q[layer_idx], self.v_s[layer_idx]
        if kq is None or req_len > kq.shape[2]:
            new_cap = ((req_len + self.chunk_size - 1) // self.chunk_size) * self.chunk_size
            nkq = torch.empty((bsz, n_kv, new_cap, head_dim), dtype=torch.int8, device=k_new.device)
            nks = torch.empty((bsz, n_kv, new_cap, n_grp), dtype=torch.float16, device=k_new.device)
            nvq = torch.empty((bsz, n_kv, new_cap, head_dim), dtype=torch.int8, device=v_new.device)
            nvs = torch.empty((bsz, n_kv, new_cap, n_grp), dtype=torch.float16, device=v_new.device)
            if kq is not None and cur_len > 0:
                nkq[:, :, :cur_len, :] = kq[:, :, :cur_len, :]
                nks[:, :, :cur_len, :] = ks[:, :, :cur_len, :]
                nvq[:, :, :cur_len, :] = vq[:, :, :cur_len, :]
                nvs[:, :, :cur_len, :] = vs[:, :, :cur_len, :]
            self.k_q[layer_idx], self.k_s[layer_idx] = nkq, nks
            self.v_q[layer_idx], self.v_s[layer_idx] = nvq, nvs
            kq, ks, vq, vs = nkq, nks, nvq, nvs

        k_new_q, k_new_s = quantize_kv_q8_0(k_new, self.group_size)
        v_new_q, v_new_s = quantize_kv_q8_0(v_new, self.group_size)
        kq[:, :, cur_len:req_len, :] = k_new_q
        ks[:, :, cur_len:req_len, :] = k_new_s
        vq[:, :, cur_len:req_len, :] = v_new_q
        vs[:, :, cur_len:req_len, :] = v_new_s
        self.seq_lens[layer_idx] = req_len

        k_out = dequantize_kv_q8_0(kq[:, :, :req_len, :], ks[:, :, :req_len, :], self._out_dtype, self.group_size)
        v_out = dequantize_kv_q8_0(vq[:, :, :req_len, :], vs[:, :, :req_len, :], self._out_dtype, self.group_size)
        return k_out, v_out

    def reserve(
        self,
        min_cap: int,
        bsz: int = 1,
        n_kv: Optional[int] = None,
        head_dim: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ):
        if min_cap <= 0:
            return
        new_cap = ((min_cap + self.chunk_size - 1) // self.chunk_size) * self.chunk_size
        for i in range(self.num_layers):
            kq, ks = self.k_q[i], self.k_s[i]
            vq, vs = self.v_q[i], self.v_s[i]
            cur_len = self.seq_lens[i]
            if kq is not None:
                if kq.shape[2] >= new_cap:
                    continue
                b, nk, _, hd = kq.shape
                ng = ks.shape[3]
                dev = kq.device
                nkq = torch.empty((b, nk, new_cap, hd), dtype=torch.int8, device=dev)
                nks = torch.empty((b, nk, new_cap, ng), dtype=torch.float16, device=dev)
                nvq = torch.empty((b, nk, new_cap, hd), dtype=torch.int8, device=dev)
                nvs = torch.empty((b, nk, new_cap, ng), dtype=torch.float16, device=dev)
                if cur_len > 0:
                    nkq[:, :, :cur_len, :] = kq[:, :, :cur_len, :]
                    nks[:, :, :cur_len, :] = ks[:, :, :cur_len, :]
                    nvq[:, :, :cur_len, :] = vq[:, :, :cur_len, :]
                    nvs[:, :, :cur_len, :] = vs[:, :, :cur_len, :]
                self.k_q[i], self.k_s[i] = nkq, nks
                self.v_q[i], self.v_s[i] = nvq, nvs
            elif n_kv is not None and head_dim is not None:
                dev = device if device is not None else torch.device("cpu")
                ng = head_dim // self.group_size
                self.k_q[i] = torch.empty((bsz, n_kv, new_cap, head_dim), dtype=torch.int8, device=dev)
                self.k_s[i] = torch.empty((bsz, n_kv, new_cap, ng), dtype=torch.float16, device=dev)
                self.v_q[i] = torch.empty((bsz, n_kv, new_cap, head_dim), dtype=torch.int8, device=dev)
                self.v_s[i] = torch.empty((bsz, n_kv, new_cap, ng), dtype=torch.float16, device=dev)

    def get_seq_length(self) -> int:
        return self.seq_lens[0] if self.seq_lens else 0

    def reset(self):
        for i in range(self.num_layers):
            self.k_q[i] = None
            self.k_s[i] = None
            self.v_q[i] = None
            self.v_s[i] = None
            self.seq_lens[i] = 0

    def memory_bytes(self) -> int:
        total = 0
        for arr in (self.k_q, self.k_s, self.v_q, self.v_s):
            for t in arr:
                if t is not None:
                    total += t.numel() * t.element_size()
        return total


def fast_sample_token(
    logits: torch.Tensor,
    generated_ids: List[int],
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    repetition_penalty: float = 1.05,
    seen_mask: Optional[torch.Tensor] = None,
) -> int:
    """
    Samples a next token without sorting the entire 151k vocabulary when `top_k > 0`.
    Supports an optional persistent boolean `seen_mask` on device for zero-alloc repetition penalty.
    """
    logits = logits.reshape(-1).float()
    if repetition_penalty != 1.0:
        if seen_mask is not None and seen_mask.any():
            sc = logits[seen_mask]
            logits[seen_mask] = torch.where(sc < 0, sc * repetition_penalty, sc / repetition_penalty)
        elif generated_ids:
            u = torch.tensor(list(set(generated_ids)), device=logits.device, dtype=torch.long)
            sc = logits[u]
            logits[u] = torch.where(sc < 0, sc * repetition_penalty, sc / repetition_penalty)

    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.size(-1))
        top_vals, top_idx = torch.topk(logits, k, sorted=True)
        if top_p < 1.0:
            probs = F.softmax(top_vals, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            mask = cum > top_p
            mask[1:] = mask[:-1].clone()
            mask[0] = False
            top_vals = top_vals.masked_fill(mask, float("-inf"))
        choice = int(torch.multinomial(F.softmax(top_vals, dim=-1), 1).item())
        return int(top_idx[choice].item())

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = cum > top_p
        mask[1:] = mask[:-1].clone()
        mask[0] = False
        sorted_logits[mask] = float("-inf")
        choice = int(torch.multinomial(F.softmax(sorted_logits, dim=-1), 1).item())
        return int(sorted_idx[choice].item())

    return int(torch.multinomial(F.softmax(logits, dim=-1), 1).item())


class StreamingTextDecoder:
    """Amortized O(1) incremental BPE stream decoder handling split multi-byte UTF-8 safely."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pending_ids: List[int] = []

    def push(self, token_id: int) -> str:
        self.pending_ids.append(token_id)
        decoded = self.tokenizer.decode(self.pending_ids, skip_special_tokens=True)
        if not decoded or decoded.endswith("\ufffd"):
            return ""
        self.pending_ids.clear()
        return decoded

    def flush(self) -> str:
        if not self.pending_ids:
            return ""
        decoded = self.tokenizer.decode(self.pending_ids, skip_special_tokens=True).replace("\ufffd", "")
        self.pending_ids.clear()
        return decoded
