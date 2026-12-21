"""
Pure-Python / PyTorch GGUF Mmap Reader & Vectorized GPU Dequantizer:
- Zero-copy mmap access to GGUF files (Cold SSD Tier 0).
- Vectorized PyTorch CUDA/CPU dequantizers for GGML Q4_K, Q6_K, Q8_0, F16, F32.
- Builds a fast HuggingFace Rust `tokenizers.Tokenizer` directly from GGUF embedded vocab & merges.
"""

import mmap
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers


# GGML Tensor Type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

# Bytes per element or per block
GGML_BLOCK_INFO = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
}


@dataclass
class GGUFTensorInfo:
    name: str
    dims: Tuple[int, ...]   # GGUF dims [ne0, ne1, ...]
    ttype: int
    offset: int             # Relative to data_start
    nbytes: int

    @property
    def torch_shape(self) -> Tuple[int, ...]:
        # GGUF dims are reversed relative to PyTorch row-major order
        return tuple(reversed(self.dims))


def dequantize_q4_k(raw_bytes: torch.Tensor, target_shape: Tuple[int, ...], dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """
    Vectorized PyTorch dequantization of GGML Q4_K (256 weights / 144 bytes).
    raw_bytes: uint8 tensor of shape [n_blocks * 144] on target compute device (CUDA or CPU).
    """
    blocks = raw_bytes.view(-1, 144)
    n_blocks = blocks.shape[0]
    work_dtype = torch.float32

    d = blocks[:, 0:2].contiguous().view(torch.float16).to(work_dtype).unsqueeze(-1)
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).to(work_dtype).unsqueeze(-1)
    scales = blocks[:, 4:16]
    qs = blocks[:, 16:144]

    sc_low = scales[:, 0:4] & 63
    m_low = scales[:, 4:8] & 63
    sc_high = (scales[:, 8:12] & 0x0F) | ((scales[:, 0:4] >> 6) << 4)
    m_high = (scales[:, 8:12] >> 4) | ((scales[:, 4:8] >> 6) << 4)

    sc = torch.cat([sc_low, sc_high], dim=1).to(work_dtype).unsqueeze(-1)
    m = torch.cat([m_low, m_high], dim=1).to(work_dtype).unsqueeze(-1)

    qs_chunks = qs.view(n_blocks, 4, 32)
    q_8 = torch.stack([(qs_chunks & 0x0F), (qs_chunks >> 4)], dim=2).view(n_blocks, 8, 32).to(work_dtype)

    return ((d * sc) * q_8 - (dmin * m)).reshape(target_shape).to(dtype)


def dequantize_q6_k(raw_bytes: torch.Tensor, target_shape: Tuple[int, ...], dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """
    Vectorized PyTorch dequantization of GGML Q6_K (256 weights / 210 bytes).
    raw_bytes: uint8 tensor of shape [n_blocks * 210] on target compute device (CUDA or CPU).
    """
    blocks = raw_bytes.view(-1, 210)
    n_blocks = blocks.shape[0]
    work_dtype = torch.float32

    ql = blocks[:, 0:128].view(n_blocks, 2, 2, 32)
    qh = blocks[:, 128:192].view(n_blocks, 2, 32)
    scales = blocks[:, 192:208].view(torch.int8).view(n_blocks, 2, 8).to(work_dtype).unsqueeze(-1)
    d = blocks[:, 208:210].contiguous().view(torch.float16).to(work_dtype).view(n_blocks, 1, 1, 1)

    ql_0 = ql[:, :, 0, :]
    ql_1 = ql[:, :, 1, :]

    q1 = ((ql_0 & 0x0F) | ((qh & 3) << 4)).to(torch.int8) - 32
    q2 = ((ql_1 & 0x0F) | (((qh >> 2) & 3) << 4)).to(torch.int8) - 32
    q3 = ((ql_0 >> 4) | (((qh >> 4) & 3) << 4)).to(torch.int8) - 32
    q4 = ((ql_1 >> 4) | (((qh >> 6) & 3) << 4)).to(torch.int8) - 32

    qs = torch.stack([q1, q2, q3, q4], dim=2).view(n_blocks, 2, 8, 16).to(work_dtype)
    return (d * scales * qs).reshape(target_shape).to(dtype)


def dequantize_q8_0(raw_bytes: torch.Tensor, target_shape: Tuple[int, ...], dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Vectorized PyTorch dequantization of GGML Q8_0 (32 weights / 34 bytes)."""
    blocks = raw_bytes.view(-1, 34)
    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    qs = blocks[:, 2:34].view(torch.int8).to(torch.float32)
    return (d * qs).reshape(target_shape).to(dtype)


def dequantize_q2_k(raw_bytes: torch.Tensor, target_shape: Tuple[int, ...], dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Vectorized PyTorch dequantization of GGML Q2_K (256 weights / 84 bytes)."""
    blocks = raw_bytes.view(-1, 84)
    n_blocks = blocks.shape[0]
    scales = blocks[:, 0:16].view(n_blocks, 2, 8)
    qs = blocks[:, 16:80].view(n_blocks, 2, 32)
    d = blocks[:, 80:82].contiguous().view(torch.float16).to(torch.float32).view(n_blocks, 1, 1, 1)
    dmin = blocks[:, 82:84].contiguous().view(torch.float16).to(torch.float32).view(n_blocks, 1, 1, 1)

    sc = (scales & 0x0F).to(torch.float32)  # [N, 2, 8]
    mn = (scales >> 4).to(torch.float32)    # [N, 2, 8]

    steps = []
    for shift in (0, 2, 4, 6):
        q_step = ((qs >> shift) & 3).to(torch.float32)  # [N, 2, 32]
        steps.append(q_step.view(n_blocks, 2, 2, 16))
    # [N, 2, 8, 16]
    q_all = torch.cat(steps, dim=2)
    out = (d * sc.unsqueeze(-1) * q_all - dmin * mn.unsqueeze(-1)).reshape(target_shape).to(dtype)
    return out


def dequantize_q3_k(raw_bytes: torch.Tensor, target_shape: Tuple[int, ...], dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Vectorized PyTorch dequantization of GGML Q3_K (256 weights / 110 bytes)."""
    blocks = raw_bytes.view(-1, 110)
    n_blocks = blocks.shape[0]
    hmask = blocks[:, 0:32].to(torch.int32)                  # [N, 32]
    qs = blocks[:, 32:96].view(n_blocks, 2, 32).to(torch.int32)
    s = blocks[:, 96:108].to(torch.int32)                    # [N, 12]
    d = blocks[:, 108:110].contiguous().view(torch.float16).to(torch.float32).view(n_blocks, 1, 1, 1)

    sc0_3 = (s[:, 0:4] & 0x0F) | ((s[:, 8:12] & 0x03) << 4)
    sc4_7 = (s[:, 4:8] & 0x0F) | (((s[:, 8:12] >> 2) & 0x03) << 4)
    sc8_11 = (s[:, 0:4] >> 4) | (((s[:, 8:12] >> 4) & 0x03) << 4)
    sc12_15 = (s[:, 4:8] >> 4) | (((s[:, 8:12] >> 6) & 0x03) << 4)
    sc = (torch.cat([sc0_3, sc4_7, sc8_11, sc12_15], dim=1) - 32).to(torch.float32).view(n_blocks, 2, 8, 1)

    halves = []
    for h in range(2):
        qh = qs[:, h, :]  # [N, 32]
        steps = []
        for step in range(4):
            shift = step * 2
            bit_mask = 1 << (h * 4 + step)
            low2 = (qh >> shift) & 3
            sub_hi = torch.where((hmask & bit_mask) != 0, 0, 4)
            w = (low2 - sub_hi).to(torch.float32).view(n_blocks, 2, 16)
            steps.append(w)
        halves.append(torch.cat(steps, dim=1))  # [N, 8, 16]
    q_all = torch.stack(halves, dim=1)  # [N, 2, 8, 16]
    return (d * sc * q_all).reshape(target_shape).to(dtype)


def dequantize_q5_k(raw_bytes: torch.Tensor, target_shape: Tuple[int, ...], dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Vectorized PyTorch dequantization of GGML Q5_K (256 weights / 176 bytes)."""
    blocks = raw_bytes.view(-1, 176)
    n_blocks = blocks.shape[0]
    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32).unsqueeze(-1)
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32).unsqueeze(-1)
    scales = blocks[:, 4:16].to(torch.int32)
    qh = blocks[:, 16:48].to(torch.int32)                  # [N, 32]
    qs = blocks[:, 48:176].view(n_blocks, 4, 32).to(torch.int32)

    sc_low = scales[:, 0:4] & 63
    m_low = scales[:, 4:8] & 63
    sc_high = (scales[:, 8:12] & 0x0F) | ((scales[:, 0:4] >> 6) << 4)
    m_high = (scales[:, 8:12] >> 4) | ((scales[:, 4:8] >> 6) << 4)
    sc = torch.cat([sc_low, sc_high], dim=1).to(torch.float32).unsqueeze(-1)
    m = torch.cat([m_low, m_high], dim=1).to(torch.float32).unsqueeze(-1)

    subblocks = []
    for il in range(4):
        u1 = 1 << (2 * il)
        u2 = 1 << (2 * il + 1)
        qb = qs[:, il, :]
        q_lo = (qb & 0x0F) + torch.where((qh & u1) != 0, 16, 0)
        q_hi = (qb >> 4) + torch.where((qh & u2) != 0, 16, 0)
        subblocks.append(q_lo.to(torch.float32))
        subblocks.append(q_hi.to(torch.float32))
    q_8 = torch.stack(subblocks, dim=1)  # [N, 8, 32]
    return ((d * sc) * q_8 - (dmin * m)).reshape(target_shape).to(dtype)


def dequantize_tensor(raw_bytes: torch.Tensor, tinfo: GGUFTensorInfo, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Dequantizes raw tensor bytes on whatever device `raw_bytes` currently resides on."""
    t = tinfo.ttype
    shape = tinfo.torch_shape
    if t == GGML_TYPE_F32:
        return raw_bytes.view(torch.float32).view(shape).to(dtype)
    if t == GGML_TYPE_F16:
        return raw_bytes.view(torch.float16).view(shape).to(dtype)
    if t == GGML_TYPE_BF16:
        return raw_bytes.view(torch.bfloat16).view(shape).to(dtype)
    if t == GGML_TYPE_Q2_K:
        return dequantize_q2_k(raw_bytes, shape, dtype=dtype)
    if t == GGML_TYPE_Q3_K:
        return dequantize_q3_k(raw_bytes, shape, dtype=dtype)
    if t == GGML_TYPE_Q4_K:
        return dequantize_q4_k(raw_bytes, shape, dtype=dtype)
    if t == GGML_TYPE_Q5_K:
        return dequantize_q5_k(raw_bytes, shape, dtype=dtype)
    if t == GGML_TYPE_Q6_K:
        return dequantize_q6_k(raw_bytes, shape, dtype=dtype)
    if t == GGML_TYPE_Q8_0:
        return dequantize_q8_0(raw_bytes, shape, dtype=dtype)
    raise NotImplementedError(f"Unsupported GGML tensor type {t} for {tinfo.name}")


class GGUFMmapFile:
    """
    Zero-copy mmap reader for GGUF files (Cold SSD Tier 0).
    Parses header metadata and tensor table without reading weights into RAM.
    """
    _FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, path: Path):
        self.path = Path(path)
        self._file = open(self.path, "rb")
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        self.data_start: int = 0
        self._parse_header()
        # Close mmap immediately after header parse to prevent 13.7 GB Windows VA/page-fault overhead
        self._mmap.close()
        self._mmap = None
        self._file.close()
        self._file = None
        self._raw_fd = open(self.path, "rb", buffering=0)
        self._fd_lock = threading.Lock()

    def _read_exact_into(self, offset: int, mv: memoryview):
        with self._fd_lock:
            self._raw_fd.seek(offset)
            pos = 0
            total = len(mv)
            while pos < total:
                n = self._raw_fd.readinto(mv[pos:])
                if not n:
                    raise EOFError(f"Unexpected EOF reading {total} bytes at {offset + pos} in {self.path}")
                pos += n

    def _read_u64(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<Q", self._mmap, pos)[0], pos + 8

    def _read_u32(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<I", self._mmap, pos)[0], pos + 4

    def _read_str(self, pos: int) -> Tuple[str, int]:
        length, pos = self._read_u64(pos)
        s = self._mmap[pos : pos + length].decode("utf-8", errors="replace")
        return s, pos + length

    def _read_val(self, vtype: int, pos: int) -> Tuple[Any, int]:
        if vtype in self._FMT:
            fmt = "<" + self._FMT[vtype]
            size = struct.calcsize(fmt)
            return struct.unpack_from(fmt, self._mmap, pos)[0], pos + size
        if vtype == 8:
            return self._read_str(pos)
        if vtype == 9:
            etype, count = struct.unpack_from("<IQ", self._mmap, pos)
            pos += 12
            if etype in self._FMT:
                fmt_char = self._FMT[etype]
                elem_size = struct.calcsize("<" + fmt_char)
                arr = list(struct.unpack_from(f"<{count}{fmt_char}", self._mmap, pos))
                return arr, pos + count * elem_size
            out = []
            for _ in range(count):
                val, pos = self._read_val(etype, pos)
                out.append(val)
            return out, pos
        raise ValueError(f"Unknown GGUF metadata type: {vtype}")

    def _parse_header(self):
        magic = self._mmap[0:4]
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {self.path}")
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", self._mmap, 4)
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver} in {self.path} (expected 2 or 3)")
        pos = 24

        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            val, pos = self._read_val(vtype, pos)
            self.metadata[key] = val

        alignment = self.metadata.get("general.alignment", 32)
        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            ndim, pos = self._read_u32(pos)
            dims = struct.unpack_from(f"<{ndim}Q", self._mmap, pos)
            pos += 8 * ndim
            ttype, offset = struct.unpack_from("<IQ", self._mmap, pos)
            pos += 12

            numel = 1
            for d in dims:
                numel *= d
            blk_size, type_bytes = GGML_BLOCK_INFO[ttype]
            nbytes = (numel // blk_size) * type_bytes
            self.tensors[name] = GGUFTensorInfo(
                name=name, dims=dims, ttype=ttype, offset=offset, nbytes=nbytes
            )

        self.data_start = ((pos + alignment - 1) // alignment) * alignment

    def read_tensor_bytes(self, name: str, pin_memory: bool = False) -> torch.Tensor:
        """Reads raw quantized/unquantized bytes directly via unbuffered FileIO into CPU tensor."""
        info = self.tensors[name]
        start = self.data_start + info.offset
        out = torch.empty(info.nbytes, dtype=torch.uint8)
        self._read_exact_into(start, memoryview(out.numpy()))
        if pin_memory and torch.cuda.is_available():
            out = out.pin_memory()
        return out

    def get_expert_slice_info(self, name: str) -> GGUFTensorInfo:
        """Returns GGUFTensorInfo for a single 2D expert sliced from a 3D stacked MoE tensor (ne0, ne1, n_experts)."""
        info = self.tensors[name]
        ne0, ne1, n_experts = info.dims
        return GGUFTensorInfo(
            name=name,
            dims=(ne0, ne1),
            ttype=info.ttype,
            offset=info.offset,
            nbytes=info.nbytes // n_experts,
        )

    def read_expert_slice_into(self, name: str, expert_idx: int, dst_u8: torch.Tensor) -> int:
        """Zero-alloc unbuffered NVMe read of one expert slice directly into a CPU/pinned buffer."""
        info = self.tensors[name]
        n_experts = info.dims[2]
        expert_nbytes = info.nbytes // n_experts
        start = self.data_start + info.offset + expert_idx * expert_nbytes
        mv = memoryview(dst_u8.numpy())[:expert_nbytes]
        self._read_exact_into(start, mv)
        return expert_nbytes

    def read_expert_slice_bytes(self, name: str, expert_idx: int, pin_memory: bool = False) -> torch.Tensor:
        """Reads ONLY the requested expert's bytes via direct unbuffered FileIO."""
        info = self.tensors[name]
        n_experts = info.dims[2]
        expert_nbytes = info.nbytes // n_experts
        out = torch.empty(expert_nbytes, dtype=torch.uint8)
        self.read_expert_slice_into(name, expert_idx, out)
        if pin_memory and torch.cuda.is_available():
            out = out.pin_memory()
        return out

    def read_row_slice_bytes(self, name: str, row_indices: List[int]) -> torch.Tensor:
        """Reads specific rows from a 2D tensor via direct FileIO into a single tensor."""
        info = self.tensors[name]
        blk_size, type_bytes = GGML_BLOCK_INFO[info.ttype]
        row_bytes = (info.dims[0] // blk_size) * type_bytes
        out = torch.empty(len(row_indices) * row_bytes, dtype=torch.uint8)
        mv = memoryview(out.numpy())
        for i, idx in enumerate(row_indices):
            start = self.data_start + info.offset + idx * row_bytes
            self._read_exact_into(start, mv[i * row_bytes : (i + 1) * row_bytes])
        return out

    def load_tensor(self, name: str, device: str = "cpu", dtype: torch.dtype = torch.float16) -> torch.Tensor:
        """Convenience helper: reads from mmap, moves to device, and dequantizes."""
        info = self.tensors[name]
        raw = self.read_tensor_bytes(name, pin_memory=(device == "cuda")).to(device, non_blocking=(device == "cuda"))
        return dequantize_tensor(raw, info, dtype=dtype)

    def build_tokenizer(self) -> Any:
        """Constructs a Rust BPE Tokenizer directly from GGUF embedded vocab, merges, and pre-tokenizer metadata."""
        tokens: List[str] = self.metadata["tokenizer.ggml.tokens"]
        merges_raw: List[str] = self.metadata["tokenizer.ggml.merges"]
        token_types: Optional[List[int]] = self.metadata.get("tokenizer.ggml.token_type")
        pre_kind = str(self.metadata.get("tokenizer.ggml.pre", "")).lower()

        vocab = {tok: idx for idx, tok in enumerate(tokens)}
        merges = [tuple(m.split(" ", 1)) for m in merges_raw]

        qwen_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        llama_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        gpt2_pat = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

        if hasattr(pre_tokenizers, "ByteLevel"):
            tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
            if "qwen" in pre_kind:
                tok.pre_tokenizer = pre_tokenizers.Sequence([
                    pre_tokenizers.Split(Regex(qwen_pat), behavior="isolated", invert=False),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ])
            elif "llama" in pre_kind:
                tok.pre_tokenizer = pre_tokenizers.Sequence([
                    pre_tokenizers.Split(Regex(llama_pat), behavior="isolated", invert=False),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ])
            else:
                tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        else:
            tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_level=True))
            if "qwen" in pre_kind:
                pat = qwen_pat
            elif "llama" in pre_kind:
                pat = llama_pat
            else:
                pat = gpt2_pat
            tok.pre_tokenizer = pre_tokenizers.Split(Regex(pat), behavior="isolated", invert=False)
        tok.decoder = decoders.ByteLevel()

        # Register control/special tokens (token_type == 3 in GGUF)
        special_tokens = []
        if token_types is not None:
            for idx, (t_str, t_type) in enumerate(zip(tokens, token_types)):
                if t_type == 3:
                    special_tokens.append(AddedToken(t_str, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True))
        else:
            for t_str in tokens:
                if t_str.startswith("<|") and t_str.endswith("|>"):
                    special_tokens.append(AddedToken(t_str, special=True))

        if special_tokens:
            tok.add_special_tokens(special_tokens)
        if hasattr(tok, "compile"):
            return tok.compile()
        return tok

    def close(self):
        if getattr(self, "_raw_fd", None) is not None:
            self._raw_fd.close()
            self._raw_fd = None
        if getattr(self, "_mmap", None) is not None:
            self._mmap.close()
            self._mmap = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None
