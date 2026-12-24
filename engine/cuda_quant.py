"""
Python bindings for custom CUDA Q2_K / Q3_K / Q4_K / Q5_K / Q6_K fused GEMV,
small-M quantized GEMM, batched K-expert MoE kernels, and fast dequantization kernels.
Calls `engine/cuda/quant_kernels_v5.dll` directly on PyTorch's active CUDA stream.
"""

import ctypes
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from engine.gguf_loader import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGUFTensorInfo,
    dequantize_tensor,
)
from engine.shared_utils import rms_norm


SUPPORTED_KQUANT_TYPES = {
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
}

_DLL_PATH = Path(__file__).resolve().parent / "cuda" / "quant_kernels_v5.dll"
_LIB = None
_GEMV_FNS = {}
_DEQUANT_FNS = {}
_SMALL_M_FN = None
_MOE_K_FN = None
_MOE_K_MAPPED_FN = None
_QKV_FN = None
_RMS_NORM_FN = None
_QK_ROPE_FN = None
_KV_GQA_FN = None
_ROUTER_TOPK_FN = None
_LAYER_ATTN_FN = None
_CHECK_LAST_ERR_FN = None
_G_ARR = (ctypes.c_uint64 * 8)()
_U_ARR = (ctypes.c_uint64 * 8)()
_D_ARR = (ctypes.c_uint64 * 8)()
_SMALL_M_PAD_BUFS = {}
_DEQUANT_SCRATCH_BUFS = {}


def _get_small_m_pad_buf(device: torch.device, tm: int, cols: int) -> torch.Tensor:
    """Reusable contiguous FP16 padding buffer (up to 8 x max_cols) for small_m_gemm."""
    need = 8 * cols
    buf = _SMALL_M_PAD_BUFS.get(device)
    if buf is None or buf.numel() < need:
        buf = torch.zeros(need, dtype=torch.float16, device=device)
        _SMALL_M_PAD_BUFS[device] = buf
    return buf[: tm * cols].view(tm, cols)


def _get_dequant_scratch(device: torch.device, shape: Tuple[int, ...]) -> torch.Tensor:
    """Reusable contiguous FP16 dequant scratch buffer for immediate F.linear consumption."""
    need = 1
    for dim in shape:
        need *= dim
    buf = _DEQUANT_SCRATCH_BUFS.get(device)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=torch.float16, device=device)
        _DEQUANT_SCRATCH_BUFS[device] = buf
    return buf[:need].view(shape)


class LayerAttnRouterArgs(ctypes.Structure):
    _fields_ = [
        ("hidden", ctypes.c_void_p),
        ("attn_norm_w", ctypes.c_void_p),
        ("Wq", ctypes.c_void_p),
        ("Wk", ctypes.c_void_p),
        ("Wv", ctypes.c_void_p),
        ("q_norm_w", ctypes.c_void_p),
        ("k_norm_w", ctypes.c_void_p),
        ("cos_ptr", ctypes.c_void_p),
        ("sin_ptr", ctypes.c_void_p),
        ("K_buf", ctypes.c_void_p),
        ("V_buf", ctypes.c_void_p),
        ("Wo", ctypes.c_void_p),
        ("ffn_norm_w", ctypes.c_void_p),
        ("W_router", ctypes.c_void_p),
        ("norm_buf", ctypes.c_void_p),
        ("yq", ctypes.c_void_p),
        ("yk", ctypes.c_void_p),
        ("yv", ctypes.c_void_p),
        ("attn_out", ctypes.c_void_p),
        ("o_out", ctypes.c_void_p),
        ("res_buf", ctypes.c_void_p),
        ("router_logits", ctypes.c_void_p),
        ("out_idx_gpu", ctypes.c_void_p),
        ("out_w_gpu", ctypes.c_void_p),
        ("out_idx_host", ctypes.c_void_p),
        ("out_w_host", ctypes.c_void_p),
        ("x_host", ctypes.c_void_p),
        ("stream", ctypes.c_void_p),
        ("hidden_dim", ctypes.c_int),
        ("q_dim", ctypes.c_int),
        ("kv_dim", ctypes.c_int),
        ("num_q_heads", ctypes.c_int),
        ("num_kv_heads", ctypes.c_int),
        ("cap", ctypes.c_int),
        ("cur_len", ctypes.c_int),
        ("num_experts", ctypes.c_int),
        ("top_k", ctypes.c_int),
        ("tq", ctypes.c_int),
        ("tk", ctypes.c_int),
        ("tv", ctypes.c_int),
        ("to", ctypes.c_int),
        ("eps", ctypes.c_float),
        ("inv_sqrt_d", ctypes.c_float),
    ]

_GEMV_MAP = {
    GGML_TYPE_Q2_K: "launch_q2k_gemv_f16",
    GGML_TYPE_Q3_K: "launch_q3k_gemv_f16",
    GGML_TYPE_Q4_K: "launch_q4k_gemv_f16",
    GGML_TYPE_Q5_K: "launch_q5k_gemv_f16",
    GGML_TYPE_Q6_K: "launch_q6k_gemv_f16",
}

_DEQUANT_MAP = {
    GGML_TYPE_Q2_K: ("launch_dequant_q2k_f16", 84),
    GGML_TYPE_Q3_K: ("launch_dequant_q3k_f16", 110),
    GGML_TYPE_Q4_K: ("launch_dequant_q4k_f16", 144),
    GGML_TYPE_Q5_K: ("launch_dequant_q5k_f16", 176),
    GGML_TYPE_Q6_K: ("launch_dequant_q6k_f16", 210),
}


def _load_cuda_lib():
    global _LIB, _SMALL_M_FN, _MOE_K_FN, _MOE_K_MAPPED_FN, _QKV_FN, _RMS_NORM_FN, _QK_ROPE_FN, _KV_GQA_FN, _ROUTER_TOPK_FN, _LAYER_ATTN_FN, _CHECK_LAST_ERR_FN
    if _LIB is not None:
        return _LIB
    if not _DLL_PATH.exists() or not torch.cuda.is_available():
        return None
    lib = ctypes.CDLL(str(_DLL_PATH))

    abi_fn = getattr(lib, "get_quant_kernels_abi_version", None)
    if abi_fn is not None:
        abi_fn.argtypes = []
        abi_fn.restype = ctypes.c_int
        ver = abi_fn()
        if ver != 501:
            raise RuntimeError(
                f"CUDA quant_kernels ABI version mismatch: expected 501, got {ver} ({_DLL_PATH})"
            )

    args_sz_fn = getattr(lib, "get_layer_attn_args_size", None)
    if args_sz_fn is not None:
        args_sz_fn.argtypes = []
        args_sz_fn.restype = ctypes.c_int
        actual_sz = args_sz_fn()
        expected_sz = ctypes.sizeof(LayerAttnRouterArgs)
        if actual_sz != expected_sz:
            raise RuntimeError(
                f"LayerAttnRouterArgs size mismatch: DLL expects {actual_sz} bytes, Python defines {expected_sz} bytes"
            )

    _CHECK_LAST_ERR_FN = getattr(lib, "check_cuda_last_error", None)
    if _CHECK_LAST_ERR_FN is not None:
        _CHECK_LAST_ERR_FN.argtypes = []
        _CHECK_LAST_ERR_FN.restype = ctypes.c_int
    for tt, fn in _GEMV_MAP.items():
        f = getattr(lib, fn)
        f.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        _GEMV_FNS[tt] = f
    for tt, (fn, blk_bytes) in _DEQUANT_MAP.items():
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        _DEQUANT_FNS[tt] = (f, blk_bytes)

    _SMALL_M_FN = lib.launch_kquant_small_m_f16
    _SMALL_M_FN.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]

    _MOE_K_FN = lib.launch_moe_k_experts_f16
    _MOE_K_FN.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]

    _MOE_K_MAPPED_FN = getattr(lib, "launch_moe_k_experts_mapped_f16", None)
    if _MOE_K_MAPPED_FN is not None:
        _MOE_K_MAPPED_FN.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]

    _QKV_FN = lib.launch_qkv_gemv_f16
    _QKV_FN.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]

    _RMS_NORM_FN = lib.launch_rms_norm_f16
    _RMS_NORM_FN.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]

    _QK_ROPE_FN = lib.launch_qk_norm_rope_neox_f16
    _QK_ROPE_FN.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]

    _KV_GQA_FN = lib.launch_kv_append_gqa_decode_f16
    _KV_GQA_FN.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]

    _ROUTER_TOPK_FN = lib.launch_router_topk_f16
    _ROUTER_TOPK_FN.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]

    _LAYER_ATTN_FN = lib.launch_layer_attn_and_router_f16
    _LAYER_ATTN_FN.argtypes = [ctypes.POINTER(LayerAttnRouterArgs)]
    _LAYER_ATTN_FN.restype = ctypes.c_int

    _LIB = lib
    return _LIB


def has_cuda_kernels() -> bool:
    return (_LIB if _LIB is not None else _load_cuda_lib()) is not None


def cuda_check_last_error() -> int:
    """Returns cudaGetLastError() as int (0 == cudaSuccess), or 0 if DLL is not loaded."""
    lib = _LIB if _LIB is not None else _load_cuda_lib()
    if lib is None or _CHECK_LAST_ERR_FN is None:
        return 0
    return int(_CHECK_LAST_ERR_FN())


def cuda_rms_norm_f16(x: torch.Tensor, weight: torch.Tensor, eps: float, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Single-launch CUDA FP16 RMSNorm (falls back safely on CPU or missing DLL)."""
    lib = _LIB if _LIB is not None else _load_cuda_lib()
    if lib is not None and _RMS_NORM_FN is not None and x.is_cuda and x.dtype == torch.float16:
        orig = x.shape
        x2d = x.reshape(-1, orig[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        if out is None:
            out = torch.empty_like(x2d)
        _RMS_NORM_FN(
            x2d.data_ptr(), weight.data_ptr(), out.data_ptr(),
            x2d.shape[0], orig[-1], eps, torch.cuda.current_stream().cuda_stream,
        )
        return out.view(orig)
    return rms_norm(x, weight, eps)


def cuda_qk_norm_rope_neox_f16(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """
    In-place fused per-head Q-Norm + K-Norm + NEOX RoPE for single-token decode (head_dim == 128).
    Returns None when applied in-place on CUDA, or (q_out, k_out) when using PyTorch fallback.
    """
    lib = _LIB if _LIB is not None else _load_cuda_lib()
    head_dim = q.numel() // num_q_heads
    if lib is not None and _QK_ROPE_FN is not None and q.is_cuda and head_dim == 128:
        _QK_ROPE_FN(
            q.data_ptr(), k.data_ptr(), q_norm_w.data_ptr(), k_norm_w.data_ptr(),
            cos.data_ptr(), sin.data_ptr(), num_q_heads, num_kv_heads, eps, torch.cuda.current_stream().cuda_stream,
        )
        return None

    q4 = rms_norm(q.view(1, 1, num_q_heads, head_dim), q_norm_w, eps).transpose(1, 2)
    k4 = rms_norm(k.view(1, 1, num_kv_heads, head_dim), k_norm_w, eps).transpose(1, 2)
    d2 = head_dim // 2
    q_out = torch.cat([q4[..., :d2] * cos - q4[..., d2:] * sin, q4[..., d2:] * cos + q4[..., :d2] * sin], dim=-1)
    k_out = torch.cat([k4[..., :d2] * cos - k4[..., d2:] * sin, k4[..., d2:] * cos + k4[..., :d2] * sin], dim=-1)
    return q_out, k_out


def cuda_dequantize_f16(raw_gpu: torch.Tensor, info: GGUFTensorInfo, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fast CUDA dequantization into FP16 using custom warp kernels."""
    lib = _LIB if _LIB is not None else _load_cuda_lib()
    t = info.ttype
    shape = info.torch_shape
    if lib is not None and raw_gpu.is_cuda and t in _DEQUANT_FNS:
        fn, blk_bytes = _DEQUANT_FNS[t]
        if out is None:
            out = torch.empty(shape, dtype=torch.float16, device=raw_gpu.device)
        fn(raw_gpu.data_ptr(), out.data_ptr(), raw_gpu.numel() // blk_bytes, torch.cuda.current_stream().cuda_stream)
        return out
    return dequantize_tensor(raw_gpu, info, dtype=torch.float16)


def quant_linear(x: torch.Tensor, w_raw: torch.Tensor, info: GGUFTensorInfo, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Executes y = x @ W^T directly on compressed Q2_K/Q3_K/Q4_K/Q5_K/Q6_K weights:
    - M == 1 (decode): fused CUDA GEMV kernel (zero FP16 weight allocation).
    - 2 <= M <= 8 (MoE prefill buckets): zero-alloc small-M quantized CUDA GEMM kernel.
    - M > 8 (large prefill): fast CUDA dequantization + cuBLAS Tensor Core F.linear.
    """
    t = info.ttype
    shape = info.torch_shape
    if t == GGML_TYPE_F16:
        return F.linear(x, w_raw.view(torch.float16).view(shape))
    if t == GGML_TYPE_F32:
        return F.linear(x, w_raw.view(torch.float32).view(shape).to(x.dtype))

    orig_shape = x.shape
    rows, cols = shape
    x_2d = x.reshape(-1, cols)
    m = x_2d.shape[0]

    lib = _LIB if _LIB is not None else _load_cuda_lib()
    if m == 1 and lib is not None and x_2d.is_cuda and w_raw.is_cuda and t in _GEMV_FNS:
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        y = out.reshape(1, rows) if out is not None else torch.empty((1, rows), dtype=torch.float16, device=x_2d.device)
        _GEMV_FNS[t](w_raw.data_ptr(), x_2d.data_ptr(), y.data_ptr(), rows, cols, torch.cuda.current_stream().cuda_stream)
        return y.view(*orig_shape[:-1], rows)

    if 2 <= m <= 8 and lib is not None and _SMALL_M_FN is not None and x_2d.is_cuda and w_raw.is_cuda and t in _GEMV_FNS:
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        # small_m_gemm_f16_kernel<TM> reads TM rows (2, 4, or 8) unconditionally; pad X when m < TM
        tm = 2 if m <= 2 else (4 if m <= 4 else 8)
        if m < tm:
            x_in = _get_small_m_pad_buf(x_2d.device, tm, cols)
            x_in[:m].copy_(x_2d)
            x_in[m:tm].zero_()
        else:
            x_in = x_2d
        y = out.reshape(m, rows) if out is not None else torch.empty((m, rows), dtype=torch.float16, device=x_2d.device)
        _SMALL_M_FN(w_raw.data_ptr(), x_in.data_ptr(), y.data_ptr(), m, rows, cols, t, torch.cuda.current_stream().cuda_stream)
        return y.view(*orig_shape[:-1], rows)

    if x_2d.is_cuda and w_raw.is_cuda and t in _DEQUANT_FNS:
        w_scratch = _get_dequant_scratch(w_raw.device, shape)
        w_fp16 = cuda_dequantize_f16(w_raw, info, out=w_scratch)
    else:
        w_fp16 = cuda_dequantize_f16(w_raw, info)
    return F.linear(x_2d, w_fp16).view(*orig_shape[:-1], rows)


def qkv_gemv_f16(
    x: torch.Tensor,
    wq: Tuple[GGUFTensorInfo, torch.Tensor],
    wk: Tuple[GGUFTensorInfo, torch.Tensor],
    wv: Tuple[GGUFTensorInfo, torch.Tensor],
    yq: Optional[torch.Tensor] = None,
    yk: Optional[torch.Tensor] = None,
    yv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch fused Q, K, V GEMV for M == 1 decode."""
    lib = _LIB if _LIB is not None else _load_cuda_lib()
    iq, rq_raw = wq
    ik, rk_raw = wk
    iv, rv_raw = wv
    rq = iq.torch_shape[0]
    rk = ik.torch_shape[0]
    rv = iv.torch_shape[0]
    cols = iq.torch_shape[1]

    if (
        lib is not None
        and _QKV_FN is not None
        and x.is_cuda
        and iq.ttype in _GEMV_FNS
        and ik.ttype in _GEMV_FNS
        and iv.ttype in _GEMV_FNS
    ):
        x_c = x.reshape(1, cols)
        if not x_c.is_contiguous():
            x_c = x_c.contiguous()
        if yq is None:
            yq = torch.empty((1, 1, rq), dtype=torch.float16, device=x.device)
        if yk is None:
            yk = torch.empty((1, 1, rk), dtype=torch.float16, device=x.device)
        if yv is None:
            yv = torch.empty((1, 1, rv), dtype=torch.float16, device=x.device)
        _QKV_FN(
            rq_raw.data_ptr(), iq.ttype, rq, yq.data_ptr(),
            rk_raw.data_ptr(), ik.ttype, rk, yk.data_ptr(),
            rv_raw.data_ptr(), iv.ttype, rv, yv.data_ptr(),
            x_c.data_ptr(), cols, torch.cuda.current_stream().cuda_stream,
        )
        return yq, yk, yv

    return (
        quant_linear(x, rq_raw, iq, out=yq),
        quant_linear(x, rk_raw, ik, out=yk),
        quant_linear(x, rv_raw, iv, out=yv),
    )


def cuda_kv_append_gqa_decode_f16(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    out: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    cur_len: int,
    inv_sqrt_d: float,
) -> bool:
    """Single-launch KV-cache append + GQA online-softmax decode attention (head_dim == 128)."""
    lib = _LIB if _LIB is not None else _load_cuda_lib()
    if lib is not None and _KV_GQA_FN is not None and q.is_cuda and k_buf.shape[3] == 128:
        _KV_GQA_FN(
            q.data_ptr(), k_new.data_ptr(), v_new.data_ptr(),
            k_buf.data_ptr(), v_buf.data_ptr(), out.data_ptr(),
            num_q_heads, num_kv_heads, k_buf.shape[2], cur_len, inv_sqrt_d,
            torch.cuda.current_stream().cuda_stream,
        )
        return True
    return False


def cuda_router_topk_f16(
    x_flat: torch.Tensor,
    w_router: torch.Tensor,
    logits_buf: torch.Tensor,
    idx_gpu: torch.Tensor,
    w_gpu: torch.Tensor,
    idx_host: Optional[torch.Tensor],
    w_host: Optional[torch.Tensor],
    num_experts: int,
    hidden_dim: int,
    top_k: int,
    sync: bool = True,
) -> bool:
    """Fused router GEMV + softmax + top-k + normalization + optional pinned D2H readback."""
    lib = _LIB if _LIB is not None else _load_cuda_lib()
    if (
        lib is not None
        and _ROUTER_TOPK_FN is not None
        and x_flat.is_cuda
        and num_experts <= 128
        and 1 <= top_k <= 8
    ):
        _ROUTER_TOPK_FN(
            x_flat.data_ptr(),
            w_router.data_ptr(),
            logits_buf.data_ptr(),
            idx_gpu.data_ptr(),
            w_gpu.data_ptr(),
            idx_host.data_ptr() if idx_host is not None else 0,
            w_host.data_ptr() if w_host is not None else 0,
            num_experts,
            hidden_dim,
            top_k,
            1 if sync else 0,
            torch.cuda.current_stream().cuda_stream,
        )
        return True
    return False


def cuda_layer_attn_and_router_f16(args: LayerAttnRouterArgs) -> bool:
    """Executes complete layer Attention + KV Append + GQA + O_proj + AddRMSNorm + RouterTopK in 1 C call."""
    lib = _LIB if _LIB is not None else _load_cuda_lib()
    if lib is not None and _LAYER_ATTN_FN is not None:
        rc = _LAYER_ATTN_FN(ctypes.byref(args))
        return rc == 0 or rc is None
    return False


def moe_k_experts_f16(
    x_flat: torch.Tensor,
    expert_triples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    router_weights_gpu: torch.Tensor,
    gate_type: int,
    up_type: int,
    down_type: int,
    hidden_dim: int,
    inter_dim: int,
    scratch_act: torch.Tensor,
    out_y: torch.Tensor,
    slot_map: int = 0x76543210,
) -> torch.Tensor:
    """
    Executes up to 8 active MoE experts in 2 fused CUDA kernel launches, reading
    router_weights directly from GPU memory via `slot_map` (zero router-weight D2H/H2D sync).
    """
    if (
        gate_type not in SUPPORTED_KQUANT_TYPES
        or up_type not in SUPPORTED_KQUANT_TYPES
        or down_type not in SUPPORTED_KQUANT_TYPES
    ):
        raise ValueError(
            f"Unsupported K-quant type(s) for moe_k_experts_f16: "
            f"gate={gate_type}, up={up_type}, down={down_type}. "
            f"Supported: {sorted(SUPPORTED_KQUANT_TYPES)}"
        )
    n_exp = len(expert_triples)
    if _LIB is None:
        _load_cuda_lib()
    for i in range(n_exp):
        g, u, d = expert_triples[i]
        _G_ARR[i] = g.data_ptr()
        _U_ARR[i] = u.data_ptr()
        _D_ARR[i] = d.data_ptr()

    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()
    rw = router_weights_gpu.reshape(-1)
    if rw.dtype != torch.float32 or not rw.is_contiguous():
        rw = rw.float().contiguous()

    stream_ptr = torch.cuda.current_stream().cuda_stream
    if _MOE_K_MAPPED_FN is not None:
        _MOE_K_MAPPED_FN(
            _G_ARR, _U_ARR, _D_ARR, rw.data_ptr(),
            x_flat.data_ptr(), scratch_act.data_ptr(), out_y.data_ptr(),
            hidden_dim, inter_dim,
            gate_type, up_type, down_type,
            n_exp,
            slot_map,
            stream_ptr,
        )
    else:
        _MOE_K_FN(
            _G_ARR, _U_ARR, _D_ARR, rw.data_ptr(),
            x_flat.data_ptr(), scratch_act.data_ptr(), out_y.data_ptr(),
            hidden_dim, inter_dim,
            gate_type, up_type, down_type,
            n_exp,
            stream_ptr,
        )
    return out_y


def moe_8_experts_f16(
    x_flat: torch.Tensor,
    expert_triples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    router_weights_gpu: torch.Tensor,
    gate_type: int,
    up_type: int,
    down_type: int,
    hidden_dim: int,
    inter_dim: int,
    scratch_act: torch.Tensor,
    out_y: torch.Tensor,
) -> torch.Tensor:
    """Backward-compatible wrapper around `moe_k_experts_f16`."""
    return moe_k_experts_f16(
        x_flat,
        expert_triples,
        router_weights_gpu,
        gate_type,
        up_type,
        down_type,
        hidden_dim,
        inter_dim,
        scratch_act,
        out_y,
    )
