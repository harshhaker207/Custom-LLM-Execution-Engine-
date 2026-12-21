"""
3-Tier Quantized Streaming Llama / Mllama 11B Runtime Engine:
Runs Llama-3.2-11B-Vision (text backbone, 7.28 GB GGUF) at high speed on 8 GB GPUs using:
- Custom Fused CUDA Q4_K / Q6_K GEMV Kernels (zero intermediate FP16 weight allocation during decode)
- Tier 2 (Hot - GPU VRAM): Compressed Q4_K/Q6_K active layers + Q6_K lm_head (~138.9 MB/layer!)
- Tier 1 (Warm - Host Pinned RAM): Compressed Q4_K/Q6_K overflow layers in pinned CPU memory
- Tier 0 (Cold - NVMe SSD): Zero-copy GGUF mmap for overflow layers + skipped Cross-Attn & Vision blocks
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import torch
import torch.nn.functional as F

from engine.cuda_quant import cuda_dequantize_f16, cuda_rms_norm_f16, qkv_gemv_f16, quant_linear
from engine.gguf_loader import (
    GGML_TYPE_F32,
    GGUFTensorInfo,
    GGUFMmapFile,
    dequantize_tensor,
)
from engine.shared_utils import ChunkedKVCache, fast_sample_token, rms_norm, sdpa_gqa


MllamaKVCache = ChunkedKVCache


@dataclass
class MllamaConfig:
    total_blocks: int
    cross_attn_layers: List[int]
    active_layers: List[int]
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_eps: float
    vocab_size: int
    bos_token_id: int
    eos_token_ids: List[int]

    @classmethod
    def from_gguf(cls, gf: GGUFMmapFile) -> "MllamaConfig":
        m = gf.metadata
        total_blocks = int(m["mllama.block_count"])
        cross = sorted(int(x) for x in m.get("mllama.attention.cross_attention_layers", []))
        cross_set = set(cross)
        active = [i for i in range(total_blocks) if i not in cross_set]
        eos_list = m.get("tokenizer.ggml.eos_token_ids") or [int(m.get("tokenizer.ggml.eos_token_id", 128009))]
        return cls(
            total_blocks=total_blocks,
            cross_attn_layers=cross,
            active_layers=active,
            hidden_size=int(m["mllama.embedding_length"]),
            intermediate_size=int(m["mllama.feed_forward_length"]),
            num_heads=int(m["mllama.attention.head_count"]),
            num_kv_heads=int(m["mllama.attention.head_count_kv"]),
            head_dim=int(m["mllama.rope.dimension_count"]),
            rope_theta=float(m["mllama.rope.freq_base"]),
            rms_eps=float(m["mllama.attention.layer_norm_rms_epsilon"]),
            vocab_size=int(m["mllama.vocab_size"]),
            bos_token_id=int(m.get("tokenizer.ggml.bos_token_id", 128000)),
            eos_token_ids=[int(x) for x in eos_list],
        )


LAYER_TENSOR_SUFFIXES = (
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
)


class MllamaTieredLayerStore:
    """
    Manages the 32 active Mllama decoder layers across Hot Quantized VRAM, Warm Pinned RAM, and Cold SSD mmap.
    Because Hot VRAM stores compressed Q4_K/Q6_K weights (~138.9 MB/layer instead of 432 MB FP16),
    up to all 32 active text layers fit in ~4.44 GB VRAM and execute directly via fused CUDA GEMV kernels.
    """
    def __init__(
        self,
        gf: GGUFMmapFile,
        cfg: MllamaConfig,
        hot_layers: int = 32,
        warm_layers: int = 0,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.gf = gf
        self.cfg = cfg
        self.device = device if torch.cuda.is_available() else "cpu"
        self.is_cuda = self.device == "cuda"
        self.dtype = dtype

        active = cfg.active_layers
        self.hot_ids = set(active[:min(hot_layers, len(active))])
        rem = active[len(self.hot_ids):]
        self.warm_ids = set(rem[:min(warm_layers, len(rem))])
        self.cold_ids = set(rem[len(self.warm_ids):])

        # Tier 2: Hot compressed weights in GPU VRAM: lid -> {suf: (GGUFTensorInfo, raw_gpu_or_fp16_norm)}
        self.hot_pool: Dict[int, Dict[str, Tuple[GGUFTensorInfo, torch.Tensor]]] = {}
        # Tier 1: Warm compressed raw bytes in Pinned Host RAM
        self.warm_pool: Dict[int, Dict[str, Tuple[GGUFTensorInfo, torch.Tensor]]] = {}

        # Async CUDA prefetch stream for streaming Warm/Cold layers
        self.prefetch_stream = torch.cuda.Stream() if self.is_cuda else None
        self._inflight: Dict[int, Tuple[Dict[str, Tuple[GGUFTensorInfo, torch.Tensor]], Optional[torch.cuda.Event]]] = {}

        self.stats = {
            "hot_hits": 0,
            "warm_hits": 0,
            "cold_misses": 0,
            "prefetch_hits": 0,
            "stream_transfer_ms": 0.0,
        }

        self._initialize_tiers()

    def _prepare_gpu_entry(self, info: GGUFTensorInfo, raw_cpu: torch.Tensor) -> torch.Tensor:
        """Moves raw bytes to GPU; pre-converts tiny F32 norm vectors to FP16."""
        gpu_t = raw_cpu.to(self.device, non_blocking=self.is_cuda)
        if info.ttype == GGML_TYPE_F32 and "norm" in info.name:
            return gpu_t.view(torch.float32).view(info.torch_shape).to(self.dtype)
        return gpu_t

    def _initialize_tiers(self):
        print(f"[TierStore] Loading {len(self.hot_ids)} Hot Quantized layers into {self.device.upper()} VRAM...")
        for lid in sorted(self.hot_ids):
            layer_w = {}
            for suf in LAYER_TENSOR_SUFFIXES:
                tname = f"blk.{lid}.{suf}"
                info = self.gf.tensors[tname]
                raw = self.gf.read_tensor_bytes(tname, pin_memory=self.is_cuda)
                layer_w[suf] = (info, self._prepare_gpu_entry(info, raw))
            self.hot_pool[lid] = layer_w

        if self.warm_ids:
            print(f"[TierStore] Staging {len(self.warm_ids)} Warm Quantized layers in Pinned RAM...")
            for lid in sorted(self.warm_ids):
                layer_raw = {}
                for suf in LAYER_TENSOR_SUFFIXES:
                    tname = f"blk.{lid}.{suf}"
                    info = self.gf.tensors[tname]
                    raw = self.gf.read_tensor_bytes(tname, pin_memory=self.is_cuda)
                    layer_raw[suf] = (info, raw)
                self.warm_pool[lid] = layer_raw

        if self.is_cuda:
            torch.cuda.synchronize()

        print(
            f"[TierStore] Active layers -> Hot VRAM: {len(self.hot_ids)} | "
            f"Warm RAM: {len(self.warm_ids)} | Cold SSD: {len(self.cold_ids)} "
            f"(+ {len(self.cfg.cross_attn_layers)} Cross-Attn & 40 Vision blocks Cold on SSD)"
        )

    def _stream_quantized(
        self,
        lid: int,
        use_prefetch_stream: bool = False,
    ) -> Tuple[Dict[str, Tuple[GGUFTensorInfo, torch.Tensor]], Optional[torch.cuda.Event]]:
        """Transfers ONLY compressed quantized bytes (~139 MB) from Warm RAM or Cold SSD to GPU."""
        from_warm = lid in self.warm_pool
        stream = self.prefetch_stream if (use_prefetch_stream and self.prefetch_stream is not None) else None

        if from_warm:
            raw_dict = self.warm_pool[lid]
        else:
            raw_dict = {
                suf: (
                    self.gf.tensors[f"blk.{lid}.{suf}"],
                    self.gf.read_tensor_bytes(f"blk.{lid}.{suf}", pin_memory=False),
                )
                for suf in LAYER_TENSOR_SUFFIXES
            }

        gpu_dict: Dict[str, Tuple[GGUFTensorInfo, torch.Tensor]] = {}
        if stream is not None:
            with torch.cuda.stream(stream):
                for suf, (info, raw_cpu) in raw_dict.items():
                    gpu_dict[suf] = (info, self._prepare_gpu_entry(info, raw_cpu))
            ev = torch.cuda.Event()
            ev.record(stream)
            return gpu_dict, ev
        else:
            for suf, (info, raw_cpu) in raw_dict.items():
                gpu_dict[suf] = (info, self._prepare_gpu_entry(info, raw_cpu))
            return gpu_dict, None

    def prefetch_layer(self, lid: int):
        if lid in self.hot_pool or lid in self._inflight:
            return
        weights, ev = self._stream_quantized(lid, use_prefetch_stream=True)
        self._inflight[lid] = (weights, ev)

    def acquire_layer(self, lid: int) -> Tuple[Dict[str, Tuple[GGUFTensorInfo, torch.Tensor]], bool]:
        if lid in self.hot_pool:
            self.stats["hot_hits"] += 1
            return self.hot_pool[lid], False

        t0 = time.perf_counter()
        if lid in self.warm_pool:
            self.stats["warm_hits"] += 1
        else:
            self.stats["cold_misses"] += 1

        if lid in self._inflight:
            weights, ev = self._inflight.pop(lid)
            if ev is not None and self.is_cuda:
                cur_stream = torch.cuda.current_stream()
                cur_stream.wait_event(ev)
                for _, t in weights.values():
                    t.record_stream(cur_stream)
            self.stats["prefetch_hits"] += 1
            self.stats["stream_transfer_ms"] += (time.perf_counter() - t0) * 1000.0
            return weights, True

        weights, _ = self._stream_quantized(lid, use_prefetch_stream=False)
        self.stats["stream_transfer_ms"] += (time.perf_counter() - t0) * 1000.0
        return weights, True

    def get_tier_bytes(self) -> Dict[str, float]:
        hot_mb = sum(
            sum(t.numel() * t.element_size() for _, t in layer.values())
            for layer in self.hot_pool.values()
        ) / (1024 ** 2)
        warm_mb = sum(
            sum(raw.numel() for _, raw in layer.values())
            for layer in self.warm_pool.values()
        ) / (1024 ** 2)
        cold_active_mb = sum(
            self.gf.tensors[f"blk.{lid}.{suf}"].nbytes
            for lid in self.cold_ids
            for suf in LAYER_TENSOR_SUFFIXES
        ) / (1024 ** 2)
        skipped_mb = sum(
            info.nbytes
            for name, info in self.gf.tensors.items()
            if name.startswith("v.") or any(name.startswith(f"blk.{c}.") for c in self.cfg.cross_attn_layers)
        ) / (1024 ** 2)

        return {
            "hot_vram_mb": hot_mb,
            "warm_ram_mb": warm_mb,
            "cold_active_mb": cold_active_mb,
            "cold_skipped_mb": skipped_mb,
            "total_gguf_mb": self.gf.path.stat().st_size / (1024 ** 2),
        }

    def reset_stats(self):
        for k in self.stats:
            self.stats[k] = 0 if isinstance(self.stats[k], int) else 0.0


def apply_rope_interleaved(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    q0, q1 = q[..., 0::2], q[..., 1::2]
    k0, k1 = k[..., 0::2], k[..., 1::2]
    q_out = torch.stack([q0 * cos - q1 * sin, q0 * sin + q1 * cos], dim=-1).flatten(-2)
    k_out = torch.stack([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=-1).flatten(-2)
    return q_out, k_out


class MllamaTieredModel:
    """
    Complete 3-Tier Quantized Streaming Mllama 11B Text Engine.
    - token_embd stays in CPU/mmap (0 MB VRAM; only requested token rows dequantized on-the-fly).
    - output_norm + output.weight (Q6_K, 431 MB) pinned in Hot VRAM and executed via fused CUDA GEMV.
    - 32 active decoder layers served via MllamaTieredLayerStore (default: all 32 quantized in ~4.44 GB VRAM).
    """
    def __init__(
        self,
        gguf_path: Path,
        hot_layers: int = 32,
        warm_layers: int = 0,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.gf = GGUFMmapFile(gguf_path)
        self.cfg = MllamaConfig.from_gguf(self.gf)
        self.tokenizer = self.gf.build_tokenizer()
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = dtype

        rope_freqs = self.gf.load_tensor("rope_freqs.weight", device=self.device, dtype=torch.float32)
        base_inv = 1.0 / (
            self.cfg.rope_theta ** (torch.arange(0, self.cfg.head_dim, 2, dtype=torch.float32, device=self.device) / self.cfg.head_dim)
        )
        self.inv_freq = base_inv / rope_freqs

        # Zero-VRAM token_embd in CPU RAM
        self.embd_info = self.gf.tensors["token_embd.weight"]
        self.embd_raw_cpu = self.gf.read_tensor_bytes("token_embd.weight", pin_memory=False)
        self.embd_row_bytes = self.embd_info.nbytes // self.embd_info.torch_shape[0]

        # Pin output_norm (FP16) and quantized output.weight (Q6_K, 431 MB!) in Hot VRAM
        print(f"[Mllama] Loading Shared Output Head (Q6_K, 431 MB) onto {self.device.upper()} VRAM...")
        self.output_norm = self.gf.load_tensor("output_norm.weight", device=self.device, dtype=self.dtype)
        self.output_info = self.gf.tensors["output.weight"]
        self.output_raw = self.gf.read_tensor_bytes("output.weight", pin_memory=(self.device == "cuda")).to(self.device)

        self.store = MllamaTieredLayerStore(
            self.gf, self.cfg, hot_layers=hot_layers, warm_layers=warm_layers, device=self.device, dtype=self.dtype
        )
        self.is_cuda = self.device == "cuda"
        self._norm_buf = torch.empty((1, 1, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
        self._seen_mask = torch.zeros(self.cfg.vocab_size, dtype=torch.bool, device=self.device)

    def _embed_tokens(self, input_ids: List[int]) -> torch.Tensor:
        chunks = [
            self.embd_raw_cpu[tid * self.embd_row_bytes : (tid + 1) * self.embd_row_bytes]
            for tid in input_ids
        ]
        raw = torch.cat(chunks, dim=0).to(self.device)
        slice_info = GGUFTensorInfo(
            name=self.embd_info.name,
            dims=(self.cfg.hidden_size, len(input_ids)),
            ttype=self.embd_info.ttype,
            offset=0,
            nbytes=raw.numel(),
        )
        emb = dequantize_tensor(raw, slice_info, dtype=self.dtype)
        return emb.unsqueeze(0)

    def _compute_rope(self, past_len: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(past_len, past_len + seq_len, dtype=torch.float32, device=self.device)
        freqs = torch.outer(pos, self.inv_freq)
        cos = freqs.cos().to(self.dtype).unsqueeze(0).unsqueeze(0)
        sin = freqs.sin().to(self.dtype).unsqueeze(0).unsqueeze(0)
        return cos, sin

    @torch.no_grad()
    def forward_step(self, token_ids: List[int], kv_cache: MllamaKVCache) -> torch.Tensor:
        past_len = kv_cache.get_seq_length()
        seq_len = len(token_ids)
        hidden = self._embed_tokens(token_ids)
        cos, sin = self._compute_rope(past_len, seq_len)

        active = self.cfg.active_layers
        n_kv_rep = self.cfg.num_heads // self.cfg.num_kv_heads

        for active_idx, lid in enumerate(active):
            if active_idx + 1 < len(active):
                self.store.prefetch_layer(active[active_idx + 1])

            w, is_temp = self.store.acquire_layer(lid)

            # Self-Attention block
            residual = hidden
            _, attn_norm_w = w["attn_norm.weight"]
            if seq_len == 1 and self.is_cuda:
                h_norm = cuda_rms_norm_f16(hidden, attn_norm_w, self.cfg.rms_eps, out=self._norm_buf)
                q_raw, k_raw, v_raw = qkv_gemv_f16(h_norm, w["attn_q.weight"], w["attn_k.weight"], w["attn_v.weight"])
                q = q_raw.view(1, 1, self.cfg.num_heads, self.cfg.head_dim).transpose(1, 2)
                k = k_raw.view(1, 1, self.cfg.num_kv_heads, self.cfg.head_dim).transpose(1, 2)
                v = v_raw.view(1, 1, self.cfg.num_kv_heads, self.cfg.head_dim).transpose(1, 2)
            else:
                h_norm = rms_norm(hidden, attn_norm_w, self.cfg.rms_eps)
                q = quant_linear(h_norm, w["attn_q.weight"][1], w["attn_q.weight"][0]).view(1, seq_len, self.cfg.num_heads, self.cfg.head_dim).transpose(1, 2)
                k = quant_linear(h_norm, w["attn_k.weight"][1], w["attn_k.weight"][0]).view(1, seq_len, self.cfg.num_kv_heads, self.cfg.head_dim).transpose(1, 2)
                v = quant_linear(h_norm, w["attn_v.weight"][1], w["attn_v.weight"][0]).view(1, seq_len, self.cfg.num_kv_heads, self.cfg.head_dim).transpose(1, 2)

            q, k = apply_rope_interleaved(q, k, cos, sin)
            k, v = kv_cache.update(active_idx, k, v)
            attn_out = sdpa_gqa(q, k, v, seq_len=seq_len, past_len=past_len, n_kv_rep=n_kv_rep)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, seq_len, self.cfg.hidden_size)
            hidden = residual + quant_linear(attn_out, w["attn_output.weight"][1], w["attn_output.weight"][0])

            # SwiGLU FFN block
            residual = hidden
            _, ffn_norm_w = w["ffn_norm.weight"]
            if seq_len == 1 and self.is_cuda:
                h_norm = cuda_rms_norm_f16(hidden, ffn_norm_w, self.cfg.rms_eps, out=self._norm_buf)
            else:
                h_norm = rms_norm(hidden, ffn_norm_w, self.cfg.rms_eps)
            gate = F.silu(quant_linear(h_norm, w["ffn_gate.weight"][1], w["ffn_gate.weight"][0]))
            up = quant_linear(h_norm, w["ffn_up.weight"][1], w["ffn_up.weight"][0])
            hidden = residual + quant_linear(gate * up, w["ffn_down.weight"][1], w["ffn_down.weight"][0])

            if is_temp:
                del w

        if self.is_cuda:
            hidden = cuda_rms_norm_f16(hidden[:, -1:, :], self.output_norm, self.cfg.rms_eps, out=self._norm_buf)
        else:
            hidden = rms_norm(hidden[:, -1:, :], self.output_norm, self.cfg.rms_eps)
        logits = quant_linear(hidden, self.output_raw, self.output_info)
        return logits

    @staticmethod
    def sample_token(
        logits: torch.Tensor,
        generated_ids: List[int],
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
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
        kv_cache: Optional[MllamaKVCache] = None,
        system_prompt: str = "You are a helpful AI assistant.",
        is_first_turn: bool = True,
        max_new_tokens: int = 256,
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
    ) -> Generator[Tuple[int, dict], None, None]:
        """Streams a single chat turn while preserving KV-cache state across turns."""
        if kv_cache is None:
            kv_cache = MllamaKVCache(len(self.cfg.active_layers))
            is_first_turn = True

        if is_first_turn:
            delta_text = (
                f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{system_prompt}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n"
                f"{prompt}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        else:
            delta_text = (
                f"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                f"{prompt}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            )

        input_ids = self.tokenizer.encode(delta_text, add_special_tokens=False).ids
        eos_set = set(self.cfg.eos_token_ids)
        self._seen_mask.zero_()

        t0 = time.perf_counter()
        logits = self.forward_step(input_ids, kv_cache)
        if self.device == "cuda":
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
            if self.device == "cuda":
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
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
    ) -> Generator[Tuple[int, dict], None, None]:
        kv_cache = MllamaKVCache(len(self.cfg.active_layers))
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
