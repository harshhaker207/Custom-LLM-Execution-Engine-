"""
Python bindings for custom C++ AVX2+FMA+OpenMP K-Quant CPU MoE Execution (`cpu_quant_avx2.dll`).
Executes missed Warm/Cold MoE experts in-place on DDR system memory without shipping 2.15 MB
expert weights over PCIe or evicting Hot GPU VRAM experts.
"""

import ctypes
from pathlib import Path
from typing import List, Tuple

import torch


_SUPPORTED_KQUANT_TYPES = {10, 11, 12, 13, 14}
_CPU_DLL_PATH = Path(__file__).resolve().parent / "cpu" / "cpu_quant_avx2.dll"
_CPU_LIB = None
_CPU_MOE_FN = None
_CPU_PREAD_FN = None

_CPU_G_ARR = (ctypes.c_uint64 * 8)()
_CPU_U_ARR = (ctypes.c_uint64 * 8)()
_CPU_D_ARR = (ctypes.c_uint64 * 8)()
_CPU_W_ARR = (ctypes.c_float * 8)()
_MAX_PREAD = 256
_PREAD_OFF = (ctypes.c_uint64 * _MAX_PREAD)()
_PREAD_SZ = (ctypes.c_uint32 * _MAX_PREAD)()
_PREAD_DST = (ctypes.c_uint64 * _MAX_PREAD)()


def _load_cpu_lib():
    global _CPU_LIB, _CPU_MOE_FN, _CPU_PREAD_FN
    if _CPU_LIB is not None:
        return _CPU_LIB
    if not _CPU_DLL_PATH.exists():
        return None
    lib = ctypes.CDLL(str(_CPU_DLL_PATH))
    abi_fn = getattr(lib, "cpu_quant_abi_version", None)
    if abi_fn is not None:
        abi_fn.argtypes = []
        abi_fn.restype = ctypes.c_int
        ver = abi_fn()
        if ver != 201:
            raise RuntimeError(
                f"cpu_quant_avx2 ABI version mismatch: expected 201, got {ver} ({_CPU_DLL_PATH})"
            )
    fn = lib.cpu_moe_batch_f16
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    _CPU_MOE_FN = fn

    pfn = getattr(lib, "cpu_parallel_pread_batch", None)
    if pfn is not None:
        pfn.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
        ]
        pfn.restype = ctypes.c_int
        _CPU_PREAD_FN = pfn

    _CPU_LIB = lib
    return _CPU_LIB


def has_cpu_avx2() -> bool:
    return (_CPU_LIB if _CPU_LIB is not None else _load_cpu_lib()) is not None


def cpu_parallel_pread(path: str, reads: List[Tuple[int, int, int]], num_threads: int = 0) -> bool:
    """
    Executes N (file_offset, nbytes, dst_data_ptr) random GGUF reads concurrently
    across Win32 OpenMP worker handles to saturate NVMe queue depth.
    """
    lib = _CPU_LIB if _CPU_LIB is not None else _load_cpu_lib()
    if lib is None or _CPU_PREAD_FN is None or not reads:
        return False
    n = len(reads)
    if n <= _MAX_PREAD:
        off_a, sz_a, dst_a = _PREAD_OFF, _PREAD_SZ, _PREAD_DST
    else:
        off_a = (ctypes.c_uint64 * n)()
        sz_a = (ctypes.c_uint32 * n)()
        dst_a = (ctypes.c_uint64 * n)()
    for i, (off, sz, ptr) in enumerate(reads):
        off_a[i] = off
        sz_a[i] = sz
        dst_a[i] = ptr
    return _CPU_PREAD_FN(path, n, off_a, sz_a, dst_a, num_threads) == 0


def cpu_moe_batch_f16(
    expert_triples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    router_weights: List[float],
    x_f16_cpu: torch.Tensor,
    out_f16_cpu: torch.Tensor,
    gate_type: int,
    up_type: int,
    down_type: int,
    hidden_dim: int,
    inter_dim: int,
    num_threads: int = 12,
) -> torch.Tensor:
    """
    Executes up to 8 MoE experts directly on CPU RAM via AVX2+FMA+OpenMP, accumulating
    the router-weighted FP16 output into `out_f16_cpu`.
    """
    if (
        gate_type not in _SUPPORTED_KQUANT_TYPES
        or up_type not in _SUPPORTED_KQUANT_TYPES
        or down_type not in _SUPPORTED_KQUANT_TYPES
    ):
        raise ValueError(
            f"Unsupported K-quant type(s) for cpu_moe_batch_f16: "
            f"gate={gate_type}, up={up_type}, down={down_type}. "
            f"Supported: {sorted(_SUPPORTED_KQUANT_TYPES)}"
        )

    lib = _CPU_LIB if _CPU_LIB is not None else _load_cpu_lib()
    if lib is None or _CPU_MOE_FN is None:
        raise RuntimeError(f"Missing CPU AVX2 DLL: {_CPU_DLL_PATH}")

    n_exp = len(expert_triples)
    for i in range(n_exp):
        g, u, d = expert_triples[i]
        _CPU_G_ARR[i] = g.data_ptr()
        _CPU_U_ARR[i] = u.data_ptr()
        _CPU_D_ARR[i] = d.data_ptr()
        _CPU_W_ARR[i] = router_weights[i]

    _CPU_MOE_FN(
        _CPU_G_ARR,
        _CPU_U_ARR,
        _CPU_D_ARR,
        _CPU_W_ARR,
        x_f16_cpu.data_ptr(),
        out_f16_cpu.data_ptr(),
        n_exp,
        hidden_dim,
        inter_dim,
        gate_type,
        up_type,
        down_type,
        num_threads,
    )
    return out_f16_cpu
