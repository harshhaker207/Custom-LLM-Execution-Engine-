"""
3-Tier Quantized Streaming Qwen3-30B-A3B MoE Engine:
Runs 30.5B-parameter Qwen3-30B-A3B-Instruct (3.3B active / 128 experts x 48 layers = 6,144 experts)
on 8 GB VRAM + 15.5 GB RAM systems via:
- Shared Trunk (48 Attention layers, QK-Norms, Routers, Q6_K lm_head, KV-cache) pinned in Hot VRAM (~0.8 GB).
- Tier 2 (Hot Quantized VRAM): Active syntactic working-set experts with slot recycling & scan-resistant admission.
- Tier 1 (Warm Host RAM): Staging experts with tiny fixed 8-slot pinned CPU staging ring for non-blocking PCIe DMA.
- Tier 0 (Cold NVMe SSD): Zero-copy GGUF mmap slicing ONLY the exact bytes per missing expert.
- Fused CUDA K-Quant GEMV, Small-M GEMM, Fused QKV, QK-Norm+RoPE, and K-Expert MoE kernels (`quant_kernels_v5.dll`).
"""

import math
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import torch
import torch.nn.functional as F

from engine.cpu_quant import cpu_moe_batch_f16, cpu_parallel_pread, has_cpu_avx2
from engine.expert_pack import ExpertPackReader, try_open_epack
from engine.cuda_quant import (
    LayerAttnRouterArgs,
    cuda_dequantize_f16,
    cuda_kv_append_gqa_decode_f16,
    cuda_layer_attn_and_router_f16,
    cuda_qk_norm_rope_neox_f16,
    cuda_rms_norm_f16,
    cuda_router_topk_f16,
    has_cuda_kernels,
    moe_k_experts_f16,
    qkv_gemv_f16,
    quant_linear,
)
from engine.gguf_loader import GGML_TYPE_F32, GGUFMmapFile, GGUFTensorInfo, dequantize_tensor
from engine.shared_utils import ChunkedKVCache, QuantizedKVCache, fast_sample_token, rms_norm, sdpa_gqa


Qwen3KVCache = ChunkedKVCache


@dataclass
class Qwen3MoeConfig:
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_experts: int
    top_k: int
    expert_ffn_dim: int
    rope_theta: float
    rms_eps: float
    vocab_size: int
    eos_token_ids: List[int]

    @property
    def eos_token_id(self) -> int:
        return self.eos_token_ids[0]

    @classmethod
    def from_gguf(cls, gf: GGUFMmapFile) -> "Qwen3MoeConfig":
        m = gf.metadata
        primary_eos = int(m.get("tokenizer.ggml.eos_token_id", 151645))
        eos_raw = m.get("tokenizer.ggml.eos_token_ids")
        if eos_raw:
            eos_list = [int(x) for x in eos_raw]
        else:
            eos_list = [primary_eos]
        # On real Qwen3 models (vocab > 100k, primary EOS 151645), also stop on <|endoftext|> (151643)
        tokens = m.get("tokenizer.ggml.tokens", [])
        if len(tokens) > 100000 and primary_eos == 151645:
            if 151643 not in eos_list:
                eos_list.append(151643)
        return cls(
            num_layers=int(m["qwen3moe.block_count"]),
            hidden_size=int(m["qwen3moe.embedding_length"]),
            num_heads=int(m["qwen3moe.attention.head_count"]),
            num_kv_heads=int(m["qwen3moe.attention.head_count_kv"]),
            head_dim=int(m.get("qwen3moe.attention.key_length", 128)),
            num_experts=int(m["qwen3moe.expert_count"]),
            top_k=int(m["qwen3moe.expert_used_count"]),
            expert_ffn_dim=int(m["qwen3moe.expert_feed_forward_length"]),
            rope_theta=float(m["qwen3moe.rope.freq_base"]),
            rms_eps=float(m["qwen3moe.attention.layer_norm_rms_epsilon"]),
            vocab_size=int(m.get("qwen3moe.vocab_size", len(tokens))),
            eos_token_ids=eos_list,
        )


ExpertKey = Tuple[int, int]  # (layer_idx, expert_idx)
ExpertRawTriple = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (gate_raw, up_raw, down_raw)
LayerSig = Tuple[int, int, int]


class Qwen3ExpertTierStore:
    """
    3-Tier (Hot Quantized VRAM <-> Warm RAM <-> Cold SSD mmap) store for MoE experts.
    Uses GPU slot recycling + a fixed 8-slot pinned CPU staging ring so async `prefetch_stream`
    overlaps PCIe DMA without fragmenting PyTorch's CUDA Caching Allocator.
    """
    _STAGING_RING_SLOTS = 16

    def __init__(
        self,
        gf: GGUFMmapFile,
        cfg: Qwen3MoeConfig,
        hot_capacity: int = 2000,
        warm_capacity: int = 2000,
        device: str = "cuda",
        enable_lookahead: bool = False,
        lookahead_k: int = 4,
        prewarm: bool = False,
    ):
        self.gf = gf
        self.cfg = cfg
        self.hot_capacity = hot_capacity
        self.warm_capacity = warm_capacity
        self.device = device if torch.cuda.is_available() else "cpu"
        self.is_cuda = self.device == "cuda"
        self.enable_lookahead = enable_lookahead
        self.lookahead_k = lookahead_k

        # Per-layer 2D slice metadata for (gate, up, down)
        self.layer_infos: List[Tuple[GGUFTensorInfo, GGUFTensorInfo, GGUFTensorInfo]] = []
        self.layer_sigs: List[LayerSig] = []
        for l in range(cfg.num_layers):
            triple = (
                gf.get_expert_slice_info(f"blk.{l}.ffn_gate_exps.weight"),
                gf.get_expert_slice_info(f"blk.{l}.ffn_up_exps.weight"),
                gf.get_expert_slice_info(f"blk.{l}.ffn_down_exps.weight"),
            )
            self.layer_infos.append(triple)
            self.layer_sigs.append((triple[0].nbytes, triple[1].nbytes, triple[2].nbytes))

        # Exact average expert footprint across ALL layers (accurate under mixed Q4_K/Q5_K quantizations!)
        self.expert_mb = sum(sum(sig) for sig in self.layer_sigs) / (len(self.layer_sigs) * (1024 ** 2))
        self.max_sig: LayerSig = (
            max(s[0] for s in self.layer_sigs),
            max(s[1] for s in self.layer_sigs),
            max(s[2] for s in self.layer_sigs),
        )
        self._gguf_path_str = str(gf.path)
        self._epack: Optional[ExpertPackReader] = try_open_epack(gf.path, cfg.num_layers, cfg.num_experts)
        if self._epack is not None:
            print(f"[TierStore] Using contiguous EPACK: {self._epack.path.name} (1-seek Cold reads enabled!)")
        self._layer_base_offsets: List[Tuple[int, int, int, int, int, int]] = []
        for l in range(cfg.num_layers):
            tg = gf.tensors[f"blk.{l}.ffn_gate_exps.weight"]
            tu = gf.tensors[f"blk.{l}.ffn_up_exps.weight"]
            td = gf.tensors[f"blk.{l}.ffn_down_exps.weight"]
            sg, su, sd = self.layer_sigs[l]
            self._layer_base_offsets.append((
                gf.data_start + tg.offset, sg,
                gf.data_start + tu.offset, su,
                gf.data_start + td.offset, sd,
            ))

        self.hot_pool: OrderedDict[ExpertKey, ExpertRawTriple] = OrderedDict()
        self.warm_pool: OrderedDict[ExpertKey, ExpertRawTriple] = OrderedDict()

        # Contiguous 32-expert VRAM slabs keyed by (gate_bytes, up_bytes, down_bytes) -> eliminates CachingAllocator fragmentation!
        self._slab_chunk = 32
        self._gpu_slabs: List[torch.Tensor] = []
        self._free_gpu_slots: Dict[LayerSig, List[ExpertRawTriple]] = defaultdict(list)
        # Recycle CPU Warm RAM buffers (up to 32 spare slots) -> eliminates VirtualAlloc zero-page faults on Cold reads!
        self._free_cpu_slots: Dict[LayerSig, List[ExpertRawTriple]] = defaultdict(list)

        # Fixed small pinned CPU staging ring (~18 MB total) + per-slot completion events
        self._pin_ring: List[ExpertRawTriple] = []
        self._pin_events: List[Optional[torch.cuda.Event]] = [None] * self._STAGING_RING_SLOTS
        self._ring_cursor = 0
        for _ in range(self._STAGING_RING_SLOTS):
            pg = torch.empty(self.max_sig[0], dtype=torch.uint8)
            pu = torch.empty(self.max_sig[1], dtype=torch.uint8)
            pd = torch.empty(self.max_sig[2], dtype=torch.uint8)
            if self.is_cuda:
                pg, pu, pd = pg.pin_memory(), pu.pin_memory(), pd.pin_memory()
            self._pin_ring.append((pg, pu, pd))

        # Transient GPU scratch slots (scan-resistant compute without evicting Hot experts)
        self._transient_decode_slots: List[ExpertRawTriple] = [
            tuple(torch.empty(sz, dtype=torch.uint8, device=self.device) for sz in self.max_sig)
            for _ in range(max(1, cfg.top_k))
        ]
        self._transient_prefill_slots: List[ExpertRawTriple] = [
            tuple(torch.empty(sz, dtype=torch.uint8, device=self.device) for sz in self.max_sig)
            for _ in range(2)
        ]
        self._transient_prefill_events: List[Optional[torch.cuda.Event]] = [None, None]
        self._transient_prefill_cursor = 0
        self._transient_prefill_slot: ExpertRawTriple = self._transient_prefill_slots[0]

        # Dedicated 2-bank non-evicting Lookahead Scratch Ring (allocated ONLY when enable_lookahead=True)
        self._lookahead_slot_count = max(1, min(4, lookahead_k)) if enable_lookahead else 0
        self._lookahead_banks: List[List[ExpertRawTriple]] = []
        self._lookahead_map: Dict[ExpertKey, Tuple[ExpertRawTriple, Optional[torch.cuda.Event]]] = {}
        if enable_lookahead:
            self.ensure_lookahead_banks()

        self.step_counter = 0
        self.access_freq: Dict[ExpertKey, int] = defaultdict(int)
        self.last_step: Dict[ExpertKey, int] = defaultdict(int)
        self.turn_activations: Dict[ExpertKey, int] = defaultdict(int)

        # Online Layer L -> Layer L+1 transition tracker
        self.transitions: Dict[int, Dict[int, Dict[int, float]]] = {
            l: defaultdict(lambda: defaultdict(float)) for l in range(cfg.num_layers - 1)
        }
        self.prefetch_stream = torch.cuda.Stream() if self.is_cuda else None
        self._inflight_events: Dict[ExpertKey, torch.cuda.Event] = {}

        self.stats = {
            "hot_hits": 0,
            "warm_hits": 0,
            "cold_misses": 0,
            "prefetch_hits": 0,
            "cpu_warm_hits": 0,
            "cpu_cold_hits": 0,
            "evictions_hot_to_warm": 0,
            "evictions_warm_to_cold": 0,
        }

        if prewarm:
            self._prewarm_initial()
        else:
            total_exp = cfg.num_layers * cfg.num_experts
            print(f"[TierStore] Demand-driven mode: 0 Hot VRAM | 0 Warm RAM | {total_exp} Cold SSD (waiting for query...)")

    @staticmethod
    def _align256(n: int) -> int:
        return (n + 255) & ~255

    def _alloc_or_reuse_gpu_slot(self, lid: int) -> ExpertRawTriple:
        sig = self.layer_sigs[lid]
        bucket = self._free_gpu_slots[sig]
        if bucket:
            return bucket.pop()
        if not self.is_cuda:
            return tuple(torch.empty(sz, dtype=torch.uint8, device=self.device) for sz in sig)
        g_b, u_b, d_b = sig
        ga, ua, da = self._align256(g_b), self._align256(u_b), self._align256(d_b)
        slot_bytes = ga + ua + da
        # Size chunk <= remaining headroom across ALL LayerSig buckets (avoid multi-signature slab over-allocation)
        allocated_slots = len(self.hot_pool) + sum(len(v) for v in self._free_gpu_slots.values())
        rem = self.hot_capacity - allocated_slots
        if rem <= 0:
            n_slots = 1
        else:
            n_sigs = max(1, len(set(self.layer_sigs)))
            per_sig_chunk = max(1, self.hot_capacity // n_sigs) if n_sigs > 1 else self._slab_chunk
            n_slots = min(self._slab_chunk, rem, per_sig_chunk)
        slab = torch.empty(n_slots * slot_bytes, dtype=torch.uint8, device=self.device)
        self._gpu_slabs.append(slab)
        for i in range(n_slots - 1, -1, -1):
            base = slab[i * slot_bytes : (i + 1) * slot_bytes]
            triple = (base[:g_b], base[ga : ga + u_b], base[ga + ua : ga + ua + d_b])
            if i == 0:
                return triple
            bucket.append(triple)
        raise RuntimeError("unreachable")

    def _release_gpu_slot(self, lid: int, gpu_w: ExpertRawTriple):
        self._free_gpu_slots[self.layer_sigs[lid]].append(gpu_w)

    def _next_pin_slot(self) -> Tuple[int, ExpertRawTriple]:
        idx = self._ring_cursor % self._STAGING_RING_SLOTS
        self._ring_cursor += 1
        ev = self._pin_events[idx]
        if ev is not None:
            ev.synchronize()
            self._pin_events[idx] = None
        return idx, self._pin_ring[idx]

    def _fill_pin_slot(
        self,
        pin_triple: ExpertRawTriple,
        lid: int,
        eid: int,
        src_cpu: Optional[ExpertRawTriple] = None,
    ):
        pg, pu, pd = pin_triple
        g_b, u_b, d_b = self.layer_sigs[lid]
        if src_cpu is None:
            self.gf.read_expert_slice_into(f"blk.{lid}.ffn_gate_exps.weight", eid, pg)
            self.gf.read_expert_slice_into(f"blk.{lid}.ffn_up_exps.weight", eid, pu)
            self.gf.read_expert_slice_into(f"blk.{lid}.ffn_down_exps.weight", eid, pd)
        else:
            pg[:g_b].copy_(src_cpu[0])
            pu[:u_b].copy_(src_cpu[1])
            pd[:d_b].copy_(src_cpu[2])

    def _stream_into_gpu_slot(
        self,
        lid: int,
        eid: int,
        dst_gpu: ExpertRawTriple,
        src_cpu: Optional[ExpertRawTriple] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> Optional[torch.cuda.Event]:
        idx, pin_triple = self._next_pin_slot()
        self._fill_pin_slot(pin_triple, lid, eid, src_cpu=src_cpu)
        pg, pu, pd = pin_triple
        g_b, u_b, d_b = self.layer_sigs[lid]
        dg, du, dd = dst_gpu[0][:g_b], dst_gpu[1][:u_b], dst_gpu[2][:d_b]

        if stream is not None and self.is_cuda:
            with torch.cuda.stream(stream):
                dg.copy_(pg[:g_b], non_blocking=True)
                du.copy_(pu[:u_b], non_blocking=True)
                dd.copy_(pd[:d_b], non_blocking=True)
            dma_ev = torch.cuda.Event()
            dma_ev.record(stream)
            self._pin_events[idx] = dma_ev
            return dma_ev

        dg.copy_(pg[:g_b], non_blocking=self.is_cuda)
        du.copy_(pu[:u_b], non_blocking=self.is_cuda)
        dd.copy_(pd[:d_b], non_blocking=self.is_cuda)
        if self.is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            self._pin_events[idx] = ev
        return None

    def _read_cold_cpu(self, lid: int, eid: int) -> ExpertRawTriple:
        if self._epack is not None:
            off, total, _, _, _ = self._epack.expert_span(lid, eid)
            g_t, u_t, d_t = self._alloc_or_reuse_cpu_slot(lid)
            if cpu_parallel_pread(self._epack.path_str, [(off, total, g_t.data_ptr())]):
                return (g_t, u_t, d_t)
            gb, ub, db = self._epack.read_expert_bytes(lid, eid)
            g_t.copy_(torch.frombuffer(bytearray(gb), dtype=torch.uint8))
            u_t.copy_(torch.frombuffer(bytearray(ub), dtype=torch.uint8))
            d_t.copy_(torch.frombuffer(bytearray(db), dtype=torch.uint8))
            return (g_t, u_t, d_t)
        return (
            self.gf.read_expert_slice_bytes(f"blk.{lid}.ffn_gate_exps.weight", eid, pin_memory=False),
            self.gf.read_expert_slice_bytes(f"blk.{lid}.ffn_up_exps.weight", eid, pin_memory=False),
            self.gf.read_expert_slice_bytes(f"blk.{lid}.ffn_down_exps.weight", eid, pin_memory=False),
        )

    def _prewarm_initial(self):
        total = self.cfg.num_layers * self.cfg.num_experts
        t_hot = min(self.hot_capacity, total)
        t_warm = min(self.warm_capacity, total - t_hot)

        print(f"[TierStore] Pre-warming {t_hot} Hot experts to {self.device.upper()} VRAM and {t_warm} Warm experts to RAM...")
        idx = 0
        for e in range(self.cfg.num_experts):
            for l in range(self.cfg.num_layers):
                if idx < t_hot:
                    gpu_slot = self._alloc_or_reuse_gpu_slot(l)
                    self._stream_into_gpu_slot(l, e, gpu_slot, src_cpu=None, stream=None)
                    self.hot_pool[(l, e)] = gpu_slot
                elif idx < t_hot + t_warm:
                    self.warm_pool[(l, e)] = self._read_cold_cpu(l, e)
                else:
                    if self.is_cuda:
                        torch.cuda.synchronize()
                    return
                idx += 1
        if self.is_cuda:
            torch.cuda.synchronize()

    def _select_victim(self, pool: OrderedDict, protected: set) -> ExpertKey:
        sample_limit = min(len(pool), 64)
        best_victim = None
        best_score = float("inf")
        now_step = self.step_counter

        checked = 0
        for key in pool.keys():
            if key in protected:
                continue
            age = max(1, now_step - self.last_step[key])
            score = (self.access_freq[key] + 1.0) / math.sqrt(age)
            if score < best_score:
                best_score = score
                best_victim = key
            checked += 1
            if checked >= sample_limit:
                break

        if best_victim is None:
            for key in pool.keys():
                if key not in protected:
                    return key
            return next(iter(pool.keys()))
        return best_victim

    def _alloc_or_reuse_cpu_slot(self, lid: int) -> ExpertRawTriple:
        sig = self.layer_sigs[lid]
        bucket = self._free_cpu_slots[sig]
        if bucket:
            return bucket.pop()
        g_b, u_b, d_b = sig
        buf = torch.empty(g_b + u_b + d_b, dtype=torch.uint8)
        return (buf[:g_b], buf[g_b : g_b + u_b], buf[g_b + u_b :])

    def _release_cpu_slot(self, lid: int, cpu_w: ExpertRawTriple):
        bucket = self._free_cpu_slots[self.layer_sigs[lid]]
        if len(bucket) < 32:
            bucket.append(cpu_w)

    def _ensure_warm_capacity(self, protected: set, target_cap: Optional[int] = None):
        limit = (self.warm_capacity - 1) if target_cap is None else target_cap
        limit = max(0, limit)
        while len(self.warm_pool) > limit and self.warm_pool:
            victim = self._select_victim(self.warm_pool, protected)
            evicted = self.warm_pool.pop(victim)
            self._release_cpu_slot(victim[0], evicted)
            self.stats["evictions_warm_to_cold"] += 1

    def _ensure_hot_capacity(self, protected: set, target_cap: Optional[int] = None, demote_to_warm: bool = False):
        limit = (self.hot_capacity - 1) if target_cap is None else target_cap
        limit = max(0, limit)
        full_protected = protected | set(self._inflight_events.keys()) if self._inflight_events else protected

        while len(self.hot_pool) > limit and self.hot_pool:
            victim = self._select_victim(self.hot_pool, full_protected)
            ev = self._inflight_events.pop(victim, None)
            if ev is not None:
                ev.synchronize()
            gpu_w = self.hot_pool.pop(victim)
            if demote_to_warm and self.warm_capacity > 0 and victim not in self.warm_pool:
                self._ensure_warm_capacity(full_protected)
                self.warm_pool[victim] = (gpu_w[0].to("cpu"), gpu_w[1].to("cpu"), gpu_w[2].to("cpu"))
                self.warm_pool.move_to_end(victim)
            self._release_gpu_slot(victim[0], gpu_w)
            self.stats["evictions_hot_to_warm"] += 1

    def ensure_lookahead_banks(self):
        """Lazily allocate the 2-bank lookahead scratch ring when lookahead is toggled on at runtime."""
        if self._lookahead_banks:
            return
        slot_count = max(1, min(4, self.lookahead_k))
        self._lookahead_slot_count = slot_count
        self._lookahead_banks = [
            [tuple(torch.empty(sz, dtype=torch.uint8, device=self.device) for sz in self.max_sig) for _ in range(slot_count)],
            [tuple(torch.empty(sz, dtype=torch.uint8, device=self.device) for sz in self.max_sig) for _ in range(slot_count)],
        ]

    def record_and_prefetch(self, layer_idx: int, prev_experts: Optional[List[int]], curr_experts: List[int], is_decode: bool = True):
        if not is_decode or not self.enable_lookahead:
            return
        if not self._lookahead_banks:
            self.ensure_lookahead_banks()
        if not self._lookahead_banks:
            return
        if prev_experts is not None and layer_idx > 0:
            tbl = self.transitions[layer_idx - 1]
            for p in prev_experts:
                row = tbl[p]
                for c in curr_experts:
                    row[c] = row[c] * 0.95 + 1.0

        if layer_idx >= self.cfg.num_layers - 1 or self.hot_capacity <= 0:
            return

        tbl = self.transitions[layer_idx]
        # Fast scan without building full sorted list unless a strong candidate exists (>= 3.0)
        next_l = layer_idx + 1
        scores: Dict[int, float] = defaultdict(float)
        for e in curr_experts:
            for ne, w in tbl.get(e, {}).items():
                if w >= 0.5:
                    scores[ne] += w
        if not scores:
            return

        best_eid = -1
        best_score = 3.0
        for eid, sc in scores.items():
            if sc >= best_score:
                key = (next_l, eid)
                if key not in self.hot_pool and key in self.warm_pool:
                    best_score = sc
                    best_eid = eid
        if best_eid < 0:
            return

        # Prefetch only the single highest-confidence Warm candidate (keeps PCIe free & avoids low-hit overhead)
        bank = self._lookahead_banks[next_l & 1]
        for k in [k for k in self._lookahead_map.keys() if (k[0] & 1) == (next_l & 1)]:
            self._lookahead_map.pop(k, None)

        if self.prefetch_stream is not None and self.is_cuda:
            self.prefetch_stream.wait_stream(torch.cuda.current_stream())

        g_b, u_b, d_b = self.layer_sigs[next_l]
        key = (next_l, best_eid)
        raw_cpu = self.warm_pool[key]
        base_slot = bank[0]
        dst_view = (base_slot[0][:g_b], base_slot[1][:u_b], base_slot[2][:d_b])
        dma_ev = self._stream_into_gpu_slot(next_l, best_eid, dst_view, src_cpu=raw_cpu, stream=self.prefetch_stream)
        self._lookahead_map[key] = (dst_view, dma_ev)

    def _read_cold_batch_cpu(self, keys: List[ExpertKey]) -> List[ExpertRawTriple]:
        """Reads N (layer_idx, expert_idx) experts concurrently via C++ parallel Win32 pread.
        Uses 1 contiguous sequential read per expert when `<model>.epack` is present."""
        if not keys:
            return []
        triples: List[ExpertRawTriple] = []
        reads: List[Tuple[int, int, int]] = []
        if self._epack is not None:
            for lid, eid in keys:
                off, total, _, _, _ = self._epack.expert_span(lid, eid)
                g_t, u_t, d_t = self._alloc_or_reuse_cpu_slot(lid)
                triples.append((g_t, u_t, d_t))
                reads.append((off, total, g_t.data_ptr()))
            if cpu_parallel_pread(self._epack.path_str, reads):
                return triples
            reads.clear()
            for idx, (lid, eid) in enumerate(keys):
                bg, sg, bu, su, bd, sd = self._layer_base_offsets[lid]
                g_t, u_t, d_t = triples[idx]
                reads.append((bg + eid * sg, sg, g_t.data_ptr()))
                reads.append((bu + eid * su, su, u_t.data_ptr()))
                reads.append((bd + eid * sd, sd, d_t.data_ptr()))
        else:
            for lid, eid in keys:
                bg, sg, bu, su, bd, sd = self._layer_base_offsets[lid]
                g_t, u_t, d_t = self._alloc_or_reuse_cpu_slot(lid)
                triples.append((g_t, u_t, d_t))
                reads.append((bg + eid * sg, sg, g_t.data_ptr()))
                reads.append((bu + eid * su, su, u_t.data_ptr()))
                reads.append((bd + eid * sd, sd, d_t.data_ptr()))
        if not cpu_parallel_pread(self._gguf_path_str, reads):
            for idx, (lid, eid) in enumerate(keys):
                g_t, u_t, d_t = triples[idx]
                self.gf.read_expert_slice_into(f"blk.{lid}.ffn_gate_exps.weight", eid, g_t)
                self.gf.read_expert_slice_into(f"blk.{lid}.ffn_up_exps.weight", eid, u_t)
                self.gf.read_expert_slice_into(f"blk.{lid}.ffn_down_exps.weight", eid, d_t)
        return triples

    def classify_and_acquire_hot_decode(
        self, layer_idx: int, eids: List[int]
    ) -> Tuple[List[int], List[ExpertRawTriple], List[int], List[ExpertRawTriple], List[int], List[int]]:
        """
        Pass 1 of Hybrid GPU+CPU+NVMe Decode:
        - Resolves Hot VRAM & Warm RAM hits/promotions in microseconds WITHOUT blocking on Cold SSD.
        - Returns (hot_slots, hot_triples, warm_slots, warm_triples, cold_slots, cold_eids)
          so the caller can launch GPU Hot MoE IMMEDIATELY before parallel Cold SSD reads!
        """
        hot_slots: List[int] = []
        hot_triples: List[ExpertRawTriple] = []
        warm_slots: List[int] = []
        warm_triples: List[ExpertRawTriple] = []
        cold_slots: List[int] = []
        cold_eids: List[int] = []
        protected = None
        warm_promotions = 0
        _max_warm_promotions = 2

        for k_slot, eid in enumerate(eids):
            key = (layer_idx, eid)
            self.step_counter += 1
            self.access_freq[key] += 1
            self.last_step[key] = self.step_counter
            self.turn_activations[key] += 1

            if key in self.hot_pool:
                self.hot_pool.move_to_end(key)
                self.stats["hot_hits"] += 1
                hot_slots.append(k_slot)
                hot_triples.append(self.hot_pool[key])
                continue

            if key in self.warm_pool:
                self.stats["warm_hits"] += 1
                freq = self.access_freq[key]
                promote = False
                if warm_promotions < _max_warm_promotions:
                    promote = len(self.hot_pool) < self.hot_capacity
                    if not promote and freq >= 4 and self.hot_capacity > 0 and self.hot_pool:
                        if protected is None:
                            protected = {(layer_idx, e) for e in eids}
                        victim = self._select_victim(self.hot_pool, protected)
                        v_age = max(1, self.step_counter - self.last_step[victim])
                        v_score = (self.access_freq[victim] + 1.0) / math.sqrt(v_age)
                        if (freq + 1.0) > v_score:
                            promote = True
                if promote:
                    if len(self.hot_pool) >= self.hot_capacity:
                        if protected is None:
                            protected = {(layer_idx, e) for e in eids}
                        self._ensure_hot_capacity(protected)
                    raw_cpu = self.warm_pool.pop(key)
                    gpu_slot = self._alloc_or_reuse_gpu_slot(layer_idx)
                    self._stream_into_gpu_slot(layer_idx, eid, gpu_slot, src_cpu=raw_cpu, stream=None)
                    self._release_cpu_slot(layer_idx, raw_cpu)
                    self.hot_pool[key] = gpu_slot
                    hot_slots.append(k_slot)
                    hot_triples.append(gpu_slot)
                    warm_promotions += 1
                else:
                    self.warm_pool.move_to_end(key)
                    self.stats["cpu_warm_hits"] += 1
                    warm_slots.append(k_slot)
                    warm_triples.append(self.warm_pool[key])
                continue

            self.stats["cold_misses"] += 1
            if len(self.hot_pool) < self.hot_capacity:
                gpu_slot = self._alloc_or_reuse_gpu_slot(layer_idx)
                self._stream_into_gpu_slot(layer_idx, eid, gpu_slot, src_cpu=None, stream=None)
                self.hot_pool[key] = gpu_slot
                hot_slots.append(k_slot)
                hot_triples.append(gpu_slot)
            else:
                self.stats["cpu_cold_hits"] += 1
                cold_slots.append(k_slot)
                cold_eids.append(eid)

        return hot_slots, hot_triples, warm_slots, warm_triples, cold_slots, cold_eids

    def finish_cold_reads_decode(
        self, layer_idx: int, all_eids: List[int], cold_eids: List[int]
    ) -> List[ExpertRawTriple]:
        """Executes parallel NVMe pread batch for Cold misses and admits them to Warm RAM."""
        if not cold_eids:
            return []
        keys = [(layer_idx, eid) for eid in cold_eids]
        triples = self._read_cold_batch_cpu(keys)
        if self.warm_capacity > 0:
            protected = {(layer_idx, e) for e in all_eids}
            for key, raw_cpu in zip(keys, triples):
                self._ensure_warm_capacity(protected)
                self.warm_pool[key] = raw_cpu
                self.warm_pool.move_to_end(key)
        return triples

    def partition_and_acquire_decode(
        self, layer_idx: int, eids: List[int]
    ) -> Tuple[List[int], List[ExpertRawTriple], List[int], List[ExpertRawTriple]]:
        """
        Hybrid GPU+CPU Decode Partitioner:
        - Hot VRAM experts execute on GPU via `moe_k_experts_f16`.
        - Warm RAM / Cold misses execute in-place on DDR RAM via CPU AVX2 without
          shipping 2.15 MB weights over PCIe or evicting Hot VRAM (and with 0 Warm duplication).
        """
        hot_slots, hot_triples, warm_slots, warm_triples, cold_slots, cold_eids = (
            self.classify_and_acquire_hot_decode(layer_idx, eids)
        )
        if cold_eids:
            cold_triples = self.finish_cold_reads_decode(layer_idx, eids, cold_eids)
            if warm_slots:
                warm_slots.extend(cold_slots)
                warm_triples.extend(cold_triples)
                return hot_slots, hot_triples, warm_slots, warm_triples
            return hot_slots, hot_triples, cold_slots, cold_triples
        return hot_slots, hot_triples, warm_slots, warm_triples

    def acquire_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        protected_eids: List[int],
        slot_idx: int = 0,
        is_prefill: bool = False,
    ) -> ExpertRawTriple:
        key = (layer_idx, expert_idx)
        self.step_counter += 1
        self.access_freq[key] += 1
        freq = self.access_freq[key]
        self.last_step[key] = self.step_counter
        self.turn_activations[key] += 1
        protected = {(layer_idx, e) for e in protected_eids}

        if key in self.hot_pool:
            self.hot_pool.move_to_end(key)
            self.stats["hot_hits"] += 1
            return self.hot_pool[key]

        # Non-evicting Lookahead Hit: promote cleanly into Hot VRAM (only once actually needed!)
        if not is_prefill and key in self._lookahead_map:
            la_gpu, la_ev = self._lookahead_map.pop(key)
            if la_ev is not None and self.is_cuda:
                torch.cuda.current_stream().wait_event(la_ev)
            self.stats["prefetch_hits"] += 1
            self.stats["warm_hits"] += 1
            if len(self.hot_pool) < self.hot_capacity or freq >= 2:
                if len(self.hot_pool) >= self.hot_capacity:
                    self._ensure_hot_capacity(protected)
                if key in self.warm_pool:
                    raw_cpu = self.warm_pool.pop(key)
                    self._release_cpu_slot(layer_idx, raw_cpu)
                gpu_slot = self._alloc_or_reuse_gpu_slot(layer_idx)
                gpu_slot[0].copy_(la_gpu[0], non_blocking=self.is_cuda)
                gpu_slot[1].copy_(la_gpu[1], non_blocking=self.is_cuda)
                gpu_slot[2].copy_(la_gpu[2], non_blocking=self.is_cuda)
                self.hot_pool[key] = gpu_slot
                return gpu_slot
            return la_gpu

        # During Prefill when Hot VRAM is already full: execute via transient slot without thrashing Hot decode pool!
        if is_prefill and len(self.hot_pool) >= self.hot_capacity:
            g_b, u_b, d_b = self.layer_sigs[layer_idx]
            dst = (
                self._transient_prefill_slot[0][:g_b],
                self._transient_prefill_slot[1][:u_b],
                self._transient_prefill_slot[2][:d_b],
            )
            if key in self.warm_pool:
                self.stats["warm_hits"] += 1
                self._stream_into_gpu_slot(layer_idx, expert_idx, dst, src_cpu=self.warm_pool[key], stream=None)
            else:
                self.stats["cold_misses"] += 1
                self._stream_into_gpu_slot(layer_idx, expert_idx, dst, src_cpu=None, stream=None)
            return dst

        if key in self.warm_pool:
            self.stats["warm_hits"] += 1
            if len(self.hot_pool) >= self.hot_capacity:
                self._ensure_hot_capacity(protected)
            raw_cpu = self.warm_pool.pop(key)
            gpu_slot = self._alloc_or_reuse_gpu_slot(layer_idx)
            self._stream_into_gpu_slot(layer_idx, expert_idx, gpu_slot, src_cpu=raw_cpu, stream=None)
            self._release_cpu_slot(layer_idx, raw_cpu)
            self.hot_pool[key] = gpu_slot
            return gpu_slot

        self.stats["cold_misses"] += 1

        # Scan-resistant admission: admit straight to Hot if headroom exists OR proven 2-hit expert;
        # first-time Cold outliers during full-VRAM decode compute via transient slot and cache in Warm RAM.
        if len(self.hot_pool) < self.hot_capacity or freq >= 2:
            if len(self.hot_pool) >= self.hot_capacity:
                self._ensure_hot_capacity(protected)
            gpu_slot = self._alloc_or_reuse_gpu_slot(layer_idx)
            self._stream_into_gpu_slot(layer_idx, expert_idx, gpu_slot, src_cpu=None, stream=None)
            self.hot_pool[key] = gpu_slot
            return gpu_slot

        t_slot = self._transient_decode_slots[slot_idx % len(self._transient_decode_slots)]
        g_b, u_b, d_b = self.layer_sigs[layer_idx]
        dst = (t_slot[0][:g_b], t_slot[1][:u_b], t_slot[2][:d_b])
        if self.warm_capacity > 0:
            raw_cpu = self._read_cold_cpu(layer_idx, expert_idx)
            self._stream_into_gpu_slot(layer_idx, expert_idx, dst, src_cpu=raw_cpu, stream=None)
            self._ensure_warm_capacity(protected)
            self.warm_pool[key] = raw_cpu
            self.warm_pool.move_to_end(key)
        else:
            self._stream_into_gpu_slot(layer_idx, expert_idx, dst, src_cpu=None, stream=None)
        return dst

    def get_tier_bytes(self) -> Dict[str, float]:
        total_exp = self.cfg.num_layers * self.cfg.num_experts
        hot_n = len(self.hot_pool)
        warm_n = len(self.warm_pool)
        hot_mb = sum(sum(self.layer_sigs[k[0]]) for k in self.hot_pool.keys()) / (1024 ** 2)
        warm_mb = sum(sum(self.layer_sigs[k[0]]) for k in self.warm_pool.keys()) / (1024 ** 2)
        resident = len(set(self.hot_pool.keys()) | set(self.warm_pool.keys()))
        cold_n = max(0, total_exp - resident)
        return {
            "total_experts": total_exp,
            "hot_count": hot_n,
            "warm_count": warm_n,
            "cold_count": cold_n,
            "hot_vram_mb": hot_mb,
            "warm_ram_mb": warm_mb,
            "cold_ssd_mb": cold_n * self.expert_mb,
        }

    def apply_cpu_plan(self, plan):
        """Executes the CPU Planner's tier placement decision right when a question arrives."""
        self.hot_capacity = plan.hot_budget
        self.warm_capacity = plan.warm_budget
        self._lookahead_map.clear()
        plan_warm_set = set(plan.warm_experts)

        # 1. Evict stale experts marked by CPU Planner (skip redundant D2H copy unless kept in Warm)
        for key in plan.evict_hot_keys:
            if key in self.hot_pool:
                ev = self._inflight_events.pop(key, None)
                if ev is not None:
                    ev.synchronize()
                gpu_w = self.hot_pool.pop(key)
                if (
                    self.warm_capacity > 0
                    and key not in self.warm_pool
                    and (key in plan_warm_set or len(self.warm_pool) < self.warm_capacity)
                ):
                    self._ensure_warm_capacity(plan_warm_set)
                    self.warm_pool[key] = (gpu_w[0].to("cpu"), gpu_w[1].to("cpu"), gpu_w[2].to("cpu"))
                    self.warm_pool.move_to_end(key)
                self._release_gpu_slot(key[0], gpu_w)
                self.stats["evictions_hot_to_warm"] += 1

        # Trim pools exactly to budget (fixed off-by-one!)
        if len(self.hot_pool) > self.hot_capacity:
            self._ensure_hot_capacity(set(plan.hot_experts), target_cap=self.hot_capacity)
        if len(self.warm_pool) > self.warm_capacity:
            self._ensure_warm_capacity(plan_warm_set, target_cap=self.warm_capacity)

        # 2. Promote/Load predicted Active VRAM experts (sorted monotonically by (lid, eid) for sequential SSD reads!)
        protected_hot = set(plan.hot_experts)
        missing_hot = []
        for key in plan.hot_experts:
            if key in self.hot_pool:
                self.hot_pool.move_to_end(key)
                self.last_step[key] = max(self.last_step[key], self.step_counter)
            else:
                missing_hot.append(key)

        missing_hot.sort()  # Sequential file-offset order across layers 0..47 -> cuts NVMe random seek stalls!
        cold_hot_keys = [key for key in missing_hot if key not in self.warm_pool]
        cold_hot_map: Dict[ExpertKey, ExpertRawTriple] = {}
        if len(cold_hot_keys) > 1:
            for start in range(0, len(cold_hot_keys), 64):
                batch_keys = cold_hot_keys[start : start + 64]
                batch_triples = self._read_cold_batch_cpu(batch_keys)
                for key, raw_cpu in zip(batch_keys, batch_triples):
                    cold_hot_map[key] = raw_cpu

        for key in missing_hot:
            if len(self.hot_pool) >= self.hot_capacity:
                self._ensure_hot_capacity(protected_hot)
            gpu_slot = self._alloc_or_reuse_gpu_slot(key[0])
            if key in self.warm_pool:
                raw_cpu = self.warm_pool.pop(key)
                self._stream_into_gpu_slot(key[0], key[1], gpu_slot, src_cpu=raw_cpu, stream=None)
                self._release_cpu_slot(key[0], raw_cpu)
            elif key in cold_hot_map:
                raw_cpu = cold_hot_map.pop(key)
                self._stream_into_gpu_slot(key[0], key[1], gpu_slot, src_cpu=raw_cpu, stream=None)
                self._release_cpu_slot(key[0], raw_cpu)
            else:
                self._stream_into_gpu_slot(key[0], key[1], gpu_slot, src_cpu=None, stream=None)
            self.hot_pool[key] = gpu_slot
            self.last_step[key] = max(self.last_step[key], self.step_counter)

        # 3. Stage predicted Warm RAM backup experts in sequential file-offset order via parallel pread
        if self.warm_capacity > 0:
            missing_warm = sorted(k for k in plan.warm_experts if k not in self.hot_pool and k not in self.warm_pool)
            for start in range(0, len(missing_warm), 64):
                batch_keys = missing_warm[start : start + 64]
                batch_triples = self._read_cold_batch_cpu(batch_keys)
                for key, raw_cpu in zip(batch_keys, batch_triples):
                    if len(self.warm_pool) >= self.warm_capacity:
                        self._ensure_warm_capacity(plan_warm_set)
                    self.warm_pool[key] = raw_cpu
                    self.last_step[key] = max(self.last_step[key], self.step_counter)

        if self.is_cuda:
            torch.cuda.synchronize()

    def reset_stats(self):
        for k in self.stats:
            self.stats[k] = 0
        self.turn_activations.clear()


def apply_rope_neox(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GGUF LLAMA_ROPE_TYPE_NEOX (half-split rotation used by Qwen3)."""
    d2 = q.shape[-1] // 2
    q1, q2 = q[..., :d2], q[..., d2:]
    k1, k2 = k[..., :d2], k[..., d2:]
    q_out = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
    k_out = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
    return q_out, k_out


class Qwen3MoeTieredModel:
    """
    Complete 3-Tier Qwen3-30B-A3B MoE Engine.
    - Shared Trunk (~0.8 GB) pinned in Hot VRAM.
    - Experts across Hot Quantized VRAM <-> Warm RAM <-> Cold SSD GGUF mmap.
    """
    def __init__(
        self,
        gguf_path: Path,
        hot_experts: int = 2000,
        warm_experts: int = 2000,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        prewarm: bool = False,
    ):
        self.gf = GGUFMmapFile(gguf_path)
        self.cfg = Qwen3MoeConfig.from_gguf(self.gf)
        self.tokenizer = self.gf.build_tokenizer()
        self.device = device if torch.cuda.is_available() else "cpu"
        self.is_cuda = self.device == "cuda"
        self.dtype = dtype

        self.inv_freq = 1.0 / (
            self.cfg.rope_theta ** (torch.arange(0, self.cfg.head_dim, 2, dtype=torch.float32, device=self.device) / self.cfg.head_dim)
        )
        # Precompute RoPE cos/sin table once (eliminates 4 kernel launches per decode token!)
        self._rope_max_pos = 16384
        _pos = torch.arange(self._rope_max_pos, dtype=torch.float32, device=self.device)
        _freqs = torch.outer(_pos, self.inv_freq)
        self._rope_cos = _freqs.cos().to(self.dtype).unsqueeze(0).unsqueeze(0).contiguous()
        self._rope_sin = _freqs.sin().to(self.dtype).unsqueeze(0).unsqueeze(0).contiguous()

        # Shared Output Head + Norm pinned in Hot VRAM
        print(f"[Qwen3-30B] Loading Shared Trunk (48 Attention layers, Routers, Output Head) to {self.device.upper()}...")
        self.output_norm = self.gf.load_tensor("output_norm.weight", device=self.device, dtype=self.dtype)
        out_name = "output.weight" if "output.weight" in self.gf.tensors else "token_embd.weight"
        self.output_info = self.gf.tensors[out_name]
        self.output_raw = self.gf.read_tensor_bytes(out_name, pin_memory=self.is_cuda).to(self.device)

        # Pin all 48 Attention + Norm + Router blocks in Hot VRAM
        self.trunk_layers: List[dict] = []
        for l in range(self.cfg.num_layers):
            layer = {}
            for suf in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"):
                tname = f"blk.{l}.{suf}"
                info = self.gf.tensors[tname]
                raw = self.gf.read_tensor_bytes(tname, pin_memory=self.is_cuda).to(self.device, non_blocking=self.is_cuda)
                layer[suf] = (info, raw)
            for suf in ("attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "ffn_norm.weight", "ffn_gate_inp.weight"):
                tname = f"blk.{l}.{suf}"
                layer[suf] = self.gf.load_tensor(tname, device=self.device, dtype=self.dtype)
            self.trunk_layers.append(layer)

        if self.is_cuda:
            torch.cuda.synchronize()

        self.store = Qwen3ExpertTierStore(
            self.gf,
            self.cfg,
            hot_capacity=hot_experts,
            warm_capacity=warm_experts,
            device=self.device,
            prewarm=prewarm,
        )

        # Cache token_embd.weight raw bytes in CPU RAM once (eliminates per-token SSD disk reads!)
        self._emb_info = self.gf.tensors["token_embd.weight"]
        self._emb_raw_cpu = self.gf.read_tensor_bytes("token_embd.weight", pin_memory=False)
        self._emb_row_bytes = self._emb_info.nbytes // self._emb_info.torch_shape[0]
        self._emb_table = self._emb_raw_cpu.view(self._emb_info.torch_shape[0], self._emb_row_bytes)
        self._inv_sqrt_d = 1.0 / (self.cfg.head_dim ** 0.5)

        # Reusable GPU & Pinned CPU scratch buffers for Zero-Alloc Decode & Hybrid GPU+CPU AVX2
        self._scratch_act = torch.empty((self.cfg.top_k, self.cfg.expert_ffn_dim), dtype=self.dtype, device=self.device)
        self._moe_out = torch.empty((1, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
        self._moe_out_3d = self._moe_out.view(1, 1, self.cfg.hidden_size)
        self._norm_buf = torch.empty((1, 1, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
        self._x_flat_buf = self._norm_buf.view(1, self.cfg.hidden_size)
        self._seen_mask = torch.zeros(self.cfg.vocab_size, dtype=torch.bool, device=self.device)
        if self.is_cuda:
            self._emb_pin = torch.empty(self._emb_row_bytes, dtype=torch.uint8).pin_memory()
            self._emb_gpu = torch.empty(self._emb_row_bytes, dtype=torch.uint8, device=self.device)
            self._emb_slice_info = GGUFTensorInfo(
                name="token_embd.slice",
                dims=(self.cfg.hidden_size, 1),
                ttype=self._emb_info.ttype,
                offset=0,
                nbytes=self._emb_row_bytes,
            )
            self._emb_out = torch.empty((1, 1, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
            self._res_buf = torch.empty((1, 1, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
            self._yq = torch.empty((1, 1, self.cfg.num_heads * self.cfg.head_dim), dtype=self.dtype, device=self.device)
            self._yk = torch.empty((1, 1, self.cfg.num_kv_heads * self.cfg.head_dim), dtype=self.dtype, device=self.device)
            self._yv = torch.empty((1, 1, self.cfg.num_kv_heads * self.cfg.head_dim), dtype=self.dtype, device=self.device)
            self._attn_out = torch.empty((1, 1, self.cfg.num_heads * self.cfg.head_dim), dtype=self.dtype, device=self.device)
            self._o_out = torch.empty((1, 1, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
            self._logits_out = torch.empty((1, 1, self.cfg.vocab_size), dtype=self.dtype, device=self.device)
            self._router_logits_buf = torch.empty(self.cfg.num_experts, dtype=torch.float32, device=self.device)
            self._router_idx_gpu = torch.empty(self.cfg.top_k, dtype=torch.int32, device=self.device)
            self._router_w_gpu = torch.empty(self.cfg.top_k, dtype=torch.float32, device=self.device)
            self._router_idx_pin = torch.empty(self.cfg.top_k, dtype=torch.int32).pin_memory()
            self._router_w_pin = torch.empty(self.cfg.top_k, dtype=torch.float32).pin_memory()
        self._use_cpu_hybrid = self.is_cuda and has_cpu_avx2()
        if self._use_cpu_hybrid:
            self._cpu_x_pin = torch.empty(self.cfg.hidden_size, dtype=self.dtype).pin_memory()
            self._cpu_out_pin = torch.empty(self.cfg.hidden_size, dtype=self.dtype).pin_memory()
            self._cpu_out_gpu = torch.empty(self.cfg.hidden_size, dtype=self.dtype, device=self.device)
            self._hot_w_pin = torch.empty(self.cfg.top_k, dtype=torch.float32).pin_memory()
            self._hot_w_gpu = torch.empty(self.cfg.top_k, dtype=torch.float32, device=self.device)

        _fused_qtypes = {10, 11, 12, 13, 14}
        all_attn_supported = all(
            tr[suf][0].ttype in _fused_qtypes
            for tr in self.trunk_layers
            for suf in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")
        )
        self._use_fused_layer_attn = (
            self.is_cuda
            and self.dtype == torch.float16
            and has_cuda_kernels()
            and self.cfg.head_dim == 128
            and self.cfg.hidden_size % 256 == 0
            and self.cfg.expert_ffn_dim % 256 == 0
            and (self.cfg.num_heads * self.cfg.head_dim) <= 4096
            and self.cfg.num_experts <= 128
            and 1 <= self.cfg.top_k <= 8
            and all_attn_supported
        )
        self._layer_args: List[LayerAttnRouterArgs] = []
        if self._use_fused_layer_attn:
            q_dim = self.cfg.num_heads * self.cfg.head_dim
            kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim
            x_host_ptr = self._cpu_x_pin.data_ptr() if self._use_cpu_hybrid else 0
            for l in range(self.cfg.num_layers):
                tr = self.trunk_layers[l]
                a = LayerAttnRouterArgs(
                    hidden=self._emb_out.data_ptr(),
                    attn_norm_w=tr["attn_norm.weight"].data_ptr(),
                    Wq=tr["attn_q.weight"][1].data_ptr(),
                    Wk=tr["attn_k.weight"][1].data_ptr(),
                    Wv=tr["attn_v.weight"][1].data_ptr(),
                    q_norm_w=tr["attn_q_norm.weight"].data_ptr(),
                    k_norm_w=tr["attn_k_norm.weight"].data_ptr(),
                    cos_ptr=0,
                    sin_ptr=0,
                    K_buf=0,
                    V_buf=0,
                    Wo=tr["attn_output.weight"][1].data_ptr(),
                    ffn_norm_w=tr["ffn_norm.weight"].data_ptr(),
                    W_router=tr["ffn_gate_inp.weight"].data_ptr(),
                    norm_buf=self._norm_buf.data_ptr(),
                    yq=self._yq.data_ptr(),
                    yk=self._yk.data_ptr(),
                    yv=self._yv.data_ptr(),
                    attn_out=self._attn_out.data_ptr(),
                    o_out=self._o_out.data_ptr(),
                    res_buf=self._res_buf.data_ptr(),
                    router_logits=self._router_logits_buf.data_ptr(),
                    out_idx_gpu=self._router_idx_gpu.data_ptr(),
                    out_w_gpu=self._router_w_gpu.data_ptr(),
                    out_idx_host=self._router_idx_pin.data_ptr(),
                    out_w_host=self._router_w_pin.data_ptr(),
                    x_host=x_host_ptr,
                    stream=0,
                    hidden_dim=self.cfg.hidden_size,
                    q_dim=q_dim,
                    kv_dim=kv_dim,
                    num_q_heads=self.cfg.num_heads,
                    num_kv_heads=self.cfg.num_kv_heads,
                    cap=0,
                    cur_len=0,
                    num_experts=self.cfg.num_experts,
                    top_k=self.cfg.top_k,
                    tq=tr["attn_q.weight"][0].ttype,
                    tk=tr["attn_k.weight"][0].ttype,
                    tv=tr["attn_v.weight"][0].ttype,
                    to=tr["attn_output.weight"][0].ttype,
                    eps=self.cfg.rms_eps,
                    inv_sqrt_d=self._inv_sqrt_d,
                )
                self._layer_args.append(a)

    def _embed_tokens(self, input_ids: List[int]) -> torch.Tensor:
        """RAM-cached embedding lookup (zero SSD disk read per token)."""
        if len(input_ids) == 1 and self.is_cuda:
            self._emb_pin.copy_(self._emb_table[input_ids[0]])
            self._emb_gpu.copy_(self._emb_pin, non_blocking=True)
            cuda_dequantize_f16(self._emb_gpu, self._emb_slice_info, out=self._emb_out.view(1, self.cfg.hidden_size))
            return self._emb_out

        rows_cpu = self._emb_table[input_ids].reshape(-1).contiguous()
        raw_gpu = rows_cpu.to(self.device)
        slice_info = GGUFTensorInfo(
            name="token_embd.slice",
            dims=(self.cfg.hidden_size, len(input_ids)),
            ttype=self._emb_info.ttype,
            offset=0,
            nbytes=rows_cpu.numel(),
        )
        emb = cuda_dequantize_f16(raw_gpu, slice_info)
        return emb.unsqueeze(0)

    def _compute_rope(self, past_len: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        end = past_len + seq_len
        if end <= self._rope_max_pos:
            return (
                self._rope_cos[:, :, past_len:end, :],
                self._rope_sin[:, :, past_len:end, :],
            )
        pos = torch.arange(past_len, end, dtype=torch.float32, device=self.device)
        freqs = torch.outer(pos, self.inv_freq)
        cos = freqs.cos().to(self.dtype).unsqueeze(0).unsqueeze(0)
        sin = freqs.sin().to(self.dtype).unsqueeze(0).unsqueeze(0)
        return cos, sin

    @torch.no_grad()
    def forward_step(self, token_ids: List[int], kv_cache: Qwen3KVCache) -> torch.Tensor:
        past_len = kv_cache.get_seq_length()
        seq_len = len(token_ids)
        hidden = self._embed_tokens(token_ids)
        cos, sin = self._compute_rope(past_len, seq_len)
        n_kv_rep = self.cfg.num_heads // self.cfg.num_kv_heads
        if seq_len == 1 and self.is_cuda:
            cos_ptr = cos.data_ptr()
            sin_ptr = sin.data_ptr()
            cur_stream = torch.cuda.current_stream().cuda_stream
        else:
            cos_ptr = 0
            sin_ptr = 0
            cur_stream = 0

        prev_experts = None
        for l in range(self.cfg.num_layers):
            tr = self.trunk_layers[l]
            gate_info, up_info, down_info = self.store.layer_infos[l]

            if seq_len == 1:
                cur_len = kv_cache.seq_lens[l]
                k_buf = kv_cache.k_bufs[l]
                if self._use_fused_layer_attn and k_buf is not None and cur_len < k_buf.shape[2]:
                    a = self._layer_args[l]
                    a.cos_ptr = cos_ptr
                    a.sin_ptr = sin_ptr
                    a.K_buf = k_buf.data_ptr()
                    a.V_buf = kv_cache.v_bufs[l].data_ptr()
                    a.cap = k_buf.shape[2]
                    a.cur_len = cur_len
                    a.stream = cur_stream
                    cuda_layer_attn_and_router_f16(a)
                    kv_cache.seq_lens[l] = cur_len + 1
                    residual = self._res_buf
                    x_flat = self._x_flat_buf
                    eids = self._router_idx_pin.tolist()
                    router_w_gpu = self._router_w_gpu
                    router_w_host = self._router_w_pin
                else:
                    # Fallback path for first uncached step or chunk resize boundary
                    residual = hidden
                    if self.is_cuda:
                        h_norm = cuda_rms_norm_f16(hidden, tr["attn_norm.weight"], self.cfg.rms_eps, out=self._norm_buf)
                        q_raw, k_raw, v_raw = qkv_gemv_f16(
                            h_norm, tr["attn_q.weight"], tr["attn_k.weight"], tr["attn_v.weight"],
                            yq=self._yq, yk=self._yk, yv=self._yv,
                        )
                        qk_fb = cuda_qk_norm_rope_neox_f16(
                            q_raw, k_raw, tr["attn_q_norm.weight"], tr["attn_k_norm.weight"],
                            cos, sin, self.cfg.num_heads, self.cfg.num_kv_heads, self.cfg.rms_eps,
                        )
                        if qk_fb is None:
                            q = q_raw.view(1, 1, self.cfg.num_heads, self.cfg.head_dim).transpose(1, 2)
                            k = k_raw.view(1, 1, self.cfg.num_kv_heads, self.cfg.head_dim).transpose(1, 2)
                        else:
                            q, k = qk_fb
                        v = v_raw.view(1, 1, self.cfg.num_kv_heads, self.cfg.head_dim).transpose(1, 2)
                        k, v = kv_cache.update(l, k, v)
                        attn_out = sdpa_gqa(q, k, v, seq_len=seq_len, past_len=past_len, n_kv_rep=n_kv_rep)
                        attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, self.cfg.num_heads * self.cfg.head_dim)
                        o_out = quant_linear(attn_out, tr["attn_output.weight"][1], tr["attn_output.weight"][0], out=self._o_out)
                        torch.add(residual, o_out, out=self._res_buf)
                        hidden = self._res_buf
                        residual = hidden
                        h_norm = cuda_rms_norm_f16(hidden, tr["ffn_norm.weight"], self.cfg.rms_eps, out=self._norm_buf)
                    else:
                        h_norm = rms_norm(hidden, tr["attn_norm.weight"], self.cfg.rms_eps)
                        q = quant_linear(h_norm, tr["attn_q.weight"][1], tr["attn_q.weight"][0]).view(1, 1, self.cfg.num_heads, self.cfg.head_dim)
                        k = quant_linear(h_norm, tr["attn_k.weight"][1], tr["attn_k.weight"][0]).view(1, 1, self.cfg.num_kv_heads, self.cfg.head_dim)
                        v = quant_linear(h_norm, tr["attn_v.weight"][1], tr["attn_v.weight"][0]).view(1, 1, self.cfg.num_kv_heads, self.cfg.head_dim)
                        q = rms_norm(q, tr["attn_q_norm.weight"], self.cfg.rms_eps).transpose(1, 2)
                        k = rms_norm(k, tr["attn_k_norm.weight"], self.cfg.rms_eps).transpose(1, 2)
                        v = v.transpose(1, 2)
                        q, k = apply_rope_neox(q, k, cos, sin)
                        k, v = kv_cache.update(l, k, v)
                        attn_out = sdpa_gqa(q, k, v, seq_len=1, past_len=past_len, n_kv_rep=n_kv_rep)
                        attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, self.cfg.num_heads * self.cfg.head_dim)
                        hidden = residual + quant_linear(attn_out, tr["attn_output.weight"][1], tr["attn_output.weight"][0])
                        residual = hidden
                        h_norm = rms_norm(hidden, tr["ffn_norm.weight"], self.cfg.rms_eps)
                    x_flat = h_norm.view(-1, self.cfg.hidden_size)
                    if self.is_cuda and self._use_cpu_hybrid and 1 <= self.cfg.top_k <= 8:
                        self._cpu_x_pin.copy_(x_flat[0], non_blocking=True)
                    if self.is_cuda and cuda_router_topk_f16(
                        x_flat,
                        tr["ffn_gate_inp.weight"],
                        self._router_logits_buf,
                        self._router_idx_gpu,
                        self._router_w_gpu,
                        self._router_idx_pin,
                        self._router_w_pin,
                        self.cfg.num_experts,
                        self.cfg.hidden_size,
                        self.cfg.top_k,
                        sync=True,
                    ):
                        eids = self._router_idx_pin.tolist()
                        router_w_gpu = self._router_w_gpu
                        router_w_host = self._router_w_pin
                    else:
                        router_logits = F.linear(x_flat, tr["ffn_gate_inp.weight"])
                        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
                        topk_w, topk_idx = torch.topk(probs, self.cfg.top_k, dim=-1)
                        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
                        eids = topk_idx[0].tolist()
                        router_w_gpu = topk_w[0]
                        router_w_host = None

                # Sparse MoE Decode with GPU Hot Launch FIRST + Parallel NVMe Cold Read + CPU AVX2 Overlap
                if self._use_cpu_hybrid and 1 <= self.cfg.top_k <= 8:
                    hot_slots, hot_triples, warm_slots, warm_triples, cold_slots, cold_eids = (
                        self.store.classify_and_acquire_hot_decode(l, eids)
                    )
                    if not warm_triples and not cold_eids:
                        moe_out = moe_k_experts_f16(
                            x_flat,
                            hot_triples,
                            router_w_gpu,
                            gate_info.ttype,
                            up_info.ttype,
                            down_info.ttype,
                            self.cfg.hidden_size,
                            self.cfg.expert_ffn_dim,
                            self._scratch_act,
                            self._moe_out,
                        )
                    else:
                        n_hot = len(hot_triples)
                        if n_hot > 0:
                            slot_map = 0
                            for i, s_idx in enumerate(hot_slots):
                                slot_map |= (s_idx << (i * 4))
                            moe_out = moe_k_experts_f16(
                                x_flat,
                                hot_triples,
                                router_w_gpu,
                                gate_info.ttype,
                                up_info.ttype,
                                down_info.ttype,
                                self.cfg.hidden_size,
                                self.cfg.expert_ffn_dim,
                                self._scratch_act,
                                self._moe_out,
                                slot_map=slot_map,
                            )
                        w_all = router_w_host.tolist() if router_w_host is not None else router_w_gpu.tolist()
                        if cold_eids:
                            cold_triples = self.store.finish_cold_reads_decode(l, eids, cold_eids)
                            if warm_slots:
                                warm_slots.extend(cold_slots)
                                warm_triples.extend(cold_triples)
                                cpu_slots = warm_slots
                                cpu_triples = warm_triples
                            else:
                                cpu_slots = cold_slots
                                cpu_triples = cold_triples
                        else:
                            cpu_slots = warm_slots
                            cpu_triples = warm_triples
                        cpu_w = [w_all[s_idx] for s_idx in cpu_slots]
                        cpu_moe_batch_f16(
                            cpu_triples,
                            cpu_w,
                            self._cpu_x_pin,
                            self._cpu_out_pin,
                            gate_info.ttype,
                            up_info.ttype,
                            down_info.ttype,
                            self.cfg.hidden_size,
                            self.cfg.expert_ffn_dim,
                        )
                        self._cpu_out_gpu.copy_(self._cpu_out_pin, non_blocking=True)
                        if n_hot > 0:
                            moe_out.add_(self._cpu_out_gpu.unsqueeze(0))
                        else:
                            self._moe_out.copy_(self._cpu_out_gpu.unsqueeze(0))
                            moe_out = self._moe_out
                else:
                    triples = [
                        self.store.acquire_expert(l, eid, protected_eids=eids, slot_idx=k_slot, is_prefill=False)
                        for k_slot, eid in enumerate(eids)
                    ]
                    if self.is_cuda and 1 <= len(triples) <= 8:
                        moe_out = moe_k_experts_f16(
                            x_flat,
                            triples,
                            router_w_gpu,
                            gate_info.ttype,
                            up_info.ttype,
                            down_info.ttype,
                            self.cfg.hidden_size,
                            self.cfg.expert_ffn_dim,
                            self._scratch_act,
                            self._moe_out,
                        )
                    else:
                        moe_out = torch.zeros_like(x_flat)
                        topk_w_fp = router_w_gpu.unsqueeze(0).to(x_flat.dtype)
                        for k_pos, (g_raw, u_raw, d_raw) in enumerate(triples):
                            act = F.silu(quant_linear(x_flat, g_raw, gate_info)) * quant_linear(x_flat, u_raw, up_info)
                            e_out = quant_linear(act, d_raw, down_info)
                            moe_out += e_out * topk_w_fp[0, k_pos]
                if self.store.enable_lookahead:
                    self.store.record_and_prefetch(l, prev_experts, eids, is_decode=True)
                prev_experts = eids
                if self.is_cuda:
                    moe_3d = self._moe_out_3d if moe_out is self._moe_out else moe_out.view(1, 1, self.cfg.hidden_size)
                    torch.add(residual, moe_3d, out=self._emb_out)
                    hidden = self._emb_out
                else:
                    hidden = residual + moe_out.view(1, seq_len, self.cfg.hidden_size)
            else:
                # Prefill path (seq_len > 1)
                residual = hidden
                h_norm = rms_norm(hidden, tr["attn_norm.weight"], self.cfg.rms_eps)
                q = quant_linear(h_norm, tr["attn_q.weight"][1], tr["attn_q.weight"][0]).view(1, seq_len, self.cfg.num_heads, self.cfg.head_dim)
                k = quant_linear(h_norm, tr["attn_k.weight"][1], tr["attn_k.weight"][0]).view(1, seq_len, self.cfg.num_kv_heads, self.cfg.head_dim)
                v = quant_linear(h_norm, tr["attn_v.weight"][1], tr["attn_v.weight"][0]).view(1, seq_len, self.cfg.num_kv_heads, self.cfg.head_dim)
                q = rms_norm(q, tr["attn_q_norm.weight"], self.cfg.rms_eps).transpose(1, 2)
                k = rms_norm(k, tr["attn_k_norm.weight"], self.cfg.rms_eps).transpose(1, 2)
                v = v.transpose(1, 2)
                q, k = apply_rope_neox(q, k, cos, sin)
                k, v = kv_cache.update(l, k, v)
                attn_out = sdpa_gqa(q, k, v, seq_len=seq_len, past_len=past_len, n_kv_rep=n_kv_rep)
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, seq_len, self.cfg.num_heads * self.cfg.head_dim)
                hidden = residual + quant_linear(attn_out, tr["attn_output.weight"][1], tr["attn_output.weight"][0])

                residual = hidden
                h_norm = rms_norm(hidden, tr["ffn_norm.weight"], self.cfg.rms_eps)
                x_flat = h_norm.view(-1, self.cfg.hidden_size)
                router_logits = F.linear(x_flat, tr["ffn_gate_inp.weight"])
                probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
                topk_w, topk_idx = torch.topk(probs, self.cfg.top_k, dim=-1)
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
                # Sorted/grouped expert bucketing (eliminates N_unique torch.where launches!)
                topk_w_fp = topk_w.to(x_flat.dtype)
                moe_out = torch.zeros_like(x_flat)

                flat_e = topk_idx.reshape(-1)
                sorted_e, order = torch.sort(flat_e)
                uniq_e, counts = torch.unique_consecutive(sorted_e, return_counts=True)
                tok_order = torch.div(order, self.cfg.top_k, rounding_mode="floor")
                k_order = order % self.cfg.top_k

                uniq_list = uniq_e.tolist()
                counts_list = counts.tolist()
                prev_experts = uniq_list

                # Partition segments so Hot VRAM experts launch on GPU BEFORE blocking on Cold SSD reads
                hot_segs = []
                other_segs = []
                prefill_cold_keys = []
                offset = 0
                for eid, cnt in zip(uniq_list, counts_list):
                    seg = (eid, offset, cnt)
                    offset += cnt
                    key = (l, eid)
                    if key in self.store.hot_pool:
                        hot_segs.append(seg)
                    else:
                        other_segs.append(seg)
                        if key not in self.store.warm_pool:
                            prefill_cold_keys.append(key)

                # 1. Launch all Hot VRAM experts immediately (GPU executes while CPU reads Cold SSD!)
                for eid, seg_off, cnt in hot_segs:
                    seg_tok = tok_order[seg_off : seg_off + cnt]
                    seg_k = k_order[seg_off : seg_off + cnt]
                    key = (l, eid)
                    self.store.step_counter += 1
                    self.store.access_freq[key] += 1
                    self.store.last_step[key] = self.store.step_counter
                    self.store.turn_activations[key] += 1
                    self.store.stats["hot_hits"] += 1
                    self.store.hot_pool.move_to_end(key)
                    g_raw, u_raw, d_raw = self.store.hot_pool[key]
                    x_e = x_flat[seg_tok]
                    act = F.silu(quant_linear(x_e, g_raw, gate_info)) * quant_linear(x_e, u_raw, up_info)
                    e_out = quant_linear(act, d_raw, down_info)
                    scale = topk_w_fp[seg_tok, seg_k].unsqueeze(-1)
                    moe_out.index_add_(0, seg_tok, (e_out * scale).to(x_flat.dtype))

                # 2. Batch-read all Cold missing experts concurrently via Win32 IOPool (and 1-seek EPACK if present)
                prefill_cold_map: Dict[int, ExpertRawTriple] = {}
                if prefill_cold_keys:
                    cold_batch = self.store._read_cold_batch_cpu(prefill_cold_keys)
                    for (_, c_eid), triple in zip(prefill_cold_keys, cold_batch):
                        prefill_cold_map[c_eid] = triple

                # 3. Execute Warm & Cold experts using 2-slot double-buffered transient prefill ring
                pf_stream = self.store.prefetch_stream
                cur_compute_stream = torch.cuda.current_stream() if self.is_cuda else None
                sg, su, sd = self.store.layer_sigs[l]
                for eid, seg_off, cnt in other_segs:
                    seg_tok = tok_order[seg_off : seg_off + cnt]
                    seg_k = k_order[seg_off : seg_off + cnt]

                    p_idx = -1
                    if eid in prefill_cold_map:
                        self.store.step_counter += 1
                        self.store.access_freq[(l, eid)] += 1
                        self.store.last_step[(l, eid)] = self.store.step_counter
                        self.store.turn_activations[(l, eid)] += 1
                        self.store.stats["cold_misses"] += 1
                        raw_cpu = prefill_cold_map[eid]
                        if self.is_cuda:
                            p_idx = self.store._transient_prefill_cursor & 1
                            self.store._transient_prefill_cursor += 1
                            prev_ev = self.store._transient_prefill_events[p_idx]
                            tg, tu, td = self.store._transient_prefill_slots[p_idx]
                            dst = (tg[:sg], tu[:su], td[:sd])
                            if pf_stream is not None:
                                if prev_ev is not None:
                                    pf_stream.wait_event(prev_ev)
                                dma_ev = self.store._stream_into_gpu_slot(l, eid, dst, src_cpu=raw_cpu, stream=pf_stream)
                                if dma_ev is not None:
                                    cur_compute_stream.wait_event(dma_ev)
                            else:
                                self.store._stream_into_gpu_slot(l, eid, dst, src_cpu=raw_cpu, stream=None)
                            g_raw, u_raw, d_raw = dst
                        else:
                            g_raw, u_raw, d_raw = raw_cpu
                    else:
                        g_raw, u_raw, d_raw = self.store.acquire_expert(
                            l, eid, protected_eids=uniq_list, is_prefill=True
                        )
                    x_e = x_flat[seg_tok]
                    act = F.silu(quant_linear(x_e, g_raw, gate_info)) * quant_linear(x_e, u_raw, up_info)
                    e_out = quant_linear(act, d_raw, down_info)
                    scale = topk_w_fp[seg_tok, seg_k].unsqueeze(-1)
                    moe_out.index_add_(0, seg_tok, (e_out * scale).to(x_flat.dtype))
                    if p_idx >= 0 and pf_stream is not None:
                        done_ev = torch.cuda.Event()
                        done_ev.record(cur_compute_stream)
                        self.store._transient_prefill_events[p_idx] = done_ev

                if prefill_cold_map:
                    for triple in prefill_cold_map.values():
                        self.store._release_cpu_slot(l, triple)

                hidden = residual + moe_out.view(1, seq_len, self.cfg.hidden_size)

        if self.is_cuda:
            hidden = cuda_rms_norm_f16(hidden[:, -1:, :], self.output_norm, self.cfg.rms_eps, out=self._norm_buf)
            return quant_linear(hidden, self.output_raw, self.output_info, out=self._logits_out)
        hidden = rms_norm(hidden[:, -1:, :], self.output_norm, self.cfg.rms_eps)
        return quant_linear(hidden, self.output_raw, self.output_info)

    @staticmethod
    def sample_token(
        logits: torch.Tensor,
        generated_ids: List[int],
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
        seen_mask: Optional[torch.Tensor] = None,
    ) -> int:
        return fast_sample_token(
            logits,
            generated_ids,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seen_mask=seen_mask,
        )

    @torch.no_grad()
    def stream_chat_turn(
        self,
        prompt: str,
        kv_cache: Optional[Qwen3KVCache] = None,
        system_prompt: str = "You are a helpful AI assistant.",
        is_first_turn: bool = True,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
    ) -> Generator[Tuple[int, dict], None, None]:
        """Streams a single chat turn while preserving KV-cache state across turns."""
        if kv_cache is None:
            kv_cache = Qwen3KVCache(self.cfg.num_layers)
            is_first_turn = True

        safe_system = system_prompt.replace("<|im_start|>", "").replace("<|im_end|>", "")
        safe_prompt = prompt.replace("<|im_start|>", "").replace("<|im_end|>", "")
        if is_first_turn:
            delta_text = (
                f"<|im_start|>system\n{safe_system}<|im_end|>\n"
                f"<|im_start|>user\n{safe_prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
        else:
            delta_text = (
                f"<|im_end|>\n"
                f"<|im_start|>user\n{safe_prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )

        input_ids = self.tokenizer.encode(delta_text, add_special_tokens=False).ids
        eos_set = set(self.cfg.eos_token_ids)
        self._seen_mask.zero_()

        t0 = time.perf_counter()
        logits = self.forward_step(input_ids, kv_cache)
        if self.is_cuda:
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        generated: List[int] = []
        tok = self.sample_token(logits, generated, temperature, top_p, top_k, repetition_penalty, seen_mask=self._seen_mask)
        if tok in eos_set:
            yield -1, {
                "phase": "prefill",
                "step_ms": prefill_ms,
                "prompt_tokens": len(input_ids),
                "context_tokens": kv_cache.get_seq_length(),
            }
            return
        generated.append(tok)
        self._seen_mask[tok] = True
        yield tok, {
            "phase": "prefill",
            "step_ms": prefill_ms,
            "prompt_tokens": len(input_ids),
            "context_tokens": kv_cache.get_seq_length(),
        }

        for _ in range(max_new_tokens - 1):
            t_s = time.perf_counter()
            logits = self.forward_step([tok], kv_cache)
            tok = self.sample_token(logits, generated, temperature, top_p, top_k, repetition_penalty, seen_mask=self._seen_mask)
            if self.is_cuda:
                torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t_s) * 1000.0
            if tok in eos_set:
                break
            generated.append(tok)
            self._seen_mask[tok] = True
            yield tok, {
                "phase": "decode",
                "step_ms": step_ms,
                "context_tokens": kv_cache.get_seq_length(),
            }

    @torch.no_grad()
    def stream_generate(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful AI assistant.",
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
    ) -> Generator[Tuple[int, dict], None, None]:
        kv_cache = Qwen3KVCache(self.cfg.num_layers)
        yield from self.stream_chat_turn(
            prompt=prompt,
            kv_cache=kv_cache,
            system_prompt=system_prompt,
            is_first_turn=True,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )

    def close(self):
        self.gf.close()
