"""
Pure-PyTorch OLMoE Runtime Engine:
Implements the complete OlmoeForCausalLM Transformer architecture from first principles
with zero `transformers` runtime dependency:
- Shared Trunk (Embeddings, QK-Norm Attention + RoPE + KV Cache, RMSNorm, Routers, LM Head)
  pinned permanently in Hot GPU VRAM.
- Sparse MoE FFN Experts dynamically served via MultiLayerTieredStore (VRAM <-> RAM <-> SSD).
- Streaming autoregressive generator with temperature, top-p, top-k, and repetition penalty.
"""

from dataclasses import dataclass
from typing import Generator, List, Optional, Tuple
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.tiered_moe_store import MultiLayerTieredStore


@dataclass
class OlmoeModelConfig:
    vocab_size: int = 50304
    hidden_size: int = 2048
    intermediate_size: int = 1024
    num_hidden_layers: int = 16
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    num_experts: int = 64
    num_experts_per_tok: int = 8
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    norm_topk_prob: bool = False
    tie_word_embeddings: bool = False
    eos_token_id: int = 50279
    pad_token_id: int = 1
    dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_dict(cls, d: dict, dtype: torch.dtype = torch.bfloat16) -> "OlmoeModelConfig":
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=d["num_attention_heads"],
            num_key_value_heads=d.get("num_key_value_heads", d["num_attention_heads"]),
            num_experts=d.get("num_experts", d.get("num_local_experts", 64)),
            num_experts_per_tok=d["num_experts_per_tok"],
            max_position_embeddings=d.get("max_position_embeddings", 4096),
            rms_norm_eps=d.get("rms_norm_eps", 1e-5),
            rope_theta=d.get("rope_theta", 10000.0),
            norm_topk_prob=d.get("norm_topk_prob", False),
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            eos_token_id=d.get("eos_token_id", 50279),
            pad_token_id=d.get("pad_token_id", 1),
            dtype=dtype,
        )


class OlmoeRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        var = x_fp32.pow(2).mean(-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(var + self.eps)
        return self.weight * normed.to(input_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_pos: int = 4096, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [bsz, seq_len]
        inv_freq_exp = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        pos_exp = position_ids[:, None, :].float()
        freqs = (inv_freq_exp @ pos_exp).transpose(1, 2)  # [bsz, seq_len, head_dim//2]
        emb = torch.cat((freqs, freqs), dim=-1)           # [bsz, seq_len, head_dim]
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [bsz, num_heads, seq_len, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bsz, num_kv_heads, seq_len, head_dim = x.shape
    x = x[:, :, None, :, :].expand(bsz, num_kv_heads, n_rep, seq_len, head_dim)
    return x.reshape(bsz, num_kv_heads * n_rep, seq_len, head_dim)


class DynamicKVCache:
    """Chunk-allocated GPU KV-cache to eliminate repeated tensor reallocations during decode."""
    def __init__(self, num_layers: int, chunk_size: int = 256):
        self.num_layers = num_layers
        self.chunk_size = chunk_size
        self.k_buffers: List[Optional[torch.Tensor]] = [None] * num_layers
        self.v_buffers: List[Optional[torch.Tensor]] = [None] * num_layers
        self.seq_lens: List[int] = [0] * num_layers

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, num_kv_heads, new_len, head_dim = k_new.shape
        cur_len = self.seq_lens[layer_idx]
        req_len = cur_len + new_len

        buf_k = self.k_buffers[layer_idx]
        buf_v = self.v_buffers[layer_idx]

        if buf_k is None or req_len > buf_k.shape[2]:
            new_cap = ((req_len + self.chunk_size - 1) // self.chunk_size) * self.chunk_size
            new_k = torch.empty((bsz, num_kv_heads, new_cap, head_dim), dtype=k_new.dtype, device=k_new.device)
            new_v = torch.empty((bsz, num_kv_heads, new_cap, head_dim), dtype=v_new.dtype, device=v_new.device)
            if buf_k is not None and cur_len > 0:
                new_k[:, :, :cur_len, :] = buf_k[:, :, :cur_len, :]
                new_v[:, :, :cur_len, :] = buf_v[:, :, :cur_len, :]
            self.k_buffers[layer_idx] = new_k
            self.v_buffers[layer_idx] = new_v
            buf_k = new_k
            buf_v = new_v

        buf_k[:, :, cur_len:req_len, :] = k_new
        buf_v[:, :, cur_len:req_len, :] = v_new
        self.seq_lens[layer_idx] = req_len

        return buf_k[:, :, :req_len, :], buf_v[:, :, :req_len, :]

    def get_seq_length(self) -> int:
        return self.seq_lens[0]

    def clear(self):
        self.k_buffers = [None] * self.num_layers
        self.v_buffers = [None] * self.num_layers
        self.seq_lens = [0] * self.num_layers


class OlmoeAttention(nn.Module):
    def __init__(self, config: OlmoeModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        dt = config.dtype
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False, dtype=dt)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=dt)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=dt)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False, dtype=dt)

        self.q_norm = OlmoeRMSNorm(self.hidden_size, eps=config.rms_norm_eps, dtype=dt)
        self.k_norm = OlmoeRMSNorm(self.num_kv_heads * self.head_dim, eps=config.rms_norm_eps, dtype=dt)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        kv_cache: Optional[DynamicKVCache] = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape

        q = self.q_norm(self.q_proj(hidden_states))
        k = self.k_norm(self.k_proj(hidden_states))
        v = self.v_proj(hidden_states)

        q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            past_len = kv_cache.seq_lens[self.layer_idx]
            k, v = kv_cache.update(self.layer_idx, k, v)
        else:
            past_len = 0

        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        # Offset causal bool mask is required for multi-token prefill when past KV entries exist
        if q_len > 1 and past_len > 0:
            total_len = past_len + q_len
            attn_mask = torch.ones((q_len, total_len), dtype=torch.bool, device=q.device).tril(diagonal=past_len)
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=(q_len > 1))
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(attn_output)


class TieredSparseMoEBlock(nn.Module):
    """
    Sparse MoE Block backed by MultiLayerTieredStore.
    Router `gate` lives permanently in Hot VRAM; active experts are dynamically resolved
    across Hot VRAM -> Warm Pinned RAM -> Cold SSD.
    """
    def __init__(self, config: OlmoeModelConfig, layer_idx: int, store: MultiLayerTieredStore):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.store = store
        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False, dtype=config.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_layer_experts: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, List[int]]:
        bsz, seq_len, hidden_dim = hidden_states.shape
        x_flat = hidden_states.view(-1, hidden_dim)

        router_logits = self.gate(x_flat)
        routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)

        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(x_flat.dtype)

        unique_experts = torch.unique(selected_experts).tolist()

        # Record online transition & trigger async lookahead prefetch for Layer L+1
        if prev_layer_experts is not None:
            self.store.lookahead.record_transition(self.layer_idx, prev_layer_experts, unique_experts)
        self.store.async_prefetch_next_layer(self.layer_idx, unique_experts)

        final_hidden = torch.zeros_like(x_flat)
        for expert_idx in unique_experts:
            token_indices, k_positions = torch.where(selected_experts == expert_idx)
            if token_indices.numel() == 0:
                continue

            x_e = x_flat[token_indices]
            expert_out = self.store.execute_expert(
                self.layer_idx,
                expert_idx,
                x_e,
                protected_experts=unique_experts,
            )
            scales = routing_weights[token_indices, k_positions].unsqueeze(-1)
            final_hidden.index_add_(0, token_indices, (expert_out * scales).to(x_flat.dtype))

        return final_hidden.view(bsz, seq_len, hidden_dim), unique_experts


class OlmoeDecoderLayer(nn.Module):
    def __init__(self, config: OlmoeModelConfig, layer_idx: int, store: MultiLayerTieredStore):
        super().__init__()
        self.self_attn = OlmoeAttention(config, layer_idx)
        self.mlp = TieredSparseMoEBlock(config, layer_idx, store)
        self.input_layernorm = OlmoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=config.dtype)
        self.post_attention_layernorm = OlmoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=config.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        kv_cache: Optional[DynamicKVCache] = None,
        prev_layer_experts: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, List[int]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, kv_cache)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, active_experts = self.mlp(hidden_states, prev_layer_experts=prev_layer_experts)
        hidden_states = residual + hidden_states
        return hidden_states, active_experts


class OlmoeEngineModel(nn.Module):
    """Complete OLMoE Causal LM with Shared Trunk in VRAM and Experts in 3-Tier Store."""
    def __init__(self, config: OlmoeModelConfig, store: MultiLayerTieredStore):
        super().__init__()
        self.config = config
        self.store = store
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=config.dtype)
        self.layers = nn.ModuleList(
            [OlmoeDecoderLayer(config, i, store) for i in range(config.num_hidden_layers)]
        )
        self.norm = OlmoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=config.dtype)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=config.dtype)

        head_dim = config.hidden_size // config.num_attention_heads
        self.rotary_emb = RotaryEmbedding(head_dim, config.max_position_embeddings, config.rope_theta)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[DynamicKVCache] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        past_len = kv_cache.get_seq_length() if kv_cache is not None else 0
        position_ids = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

        hidden_states = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(position_ids, hidden_states.dtype)

        prev_experts = None
        for layer in self.layers:
            hidden_states, prev_experts = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                kv_cache=kv_cache,
                prev_layer_experts=prev_experts,
            )

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states[:, -1:, :])
        return logits

    @staticmethod
    def sample_next_token(
        logits: torch.Tensor,
        generated_ids: List[int],
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
    ) -> int:
        logits = logits.squeeze(0).squeeze(0).float()

        if repetition_penalty != 1.0 and generated_ids:
            unique_ids = torch.tensor(list(set(generated_ids)), device=logits.device, dtype=torch.long)
            scores = logits[unique_ids]
            logits[unique_ids] = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)

        if temperature <= 0.0:
            return int(torch.argmax(logits).item())

        logits = logits / temperature

        if top_k > 0:
            top_k_val = min(top_k, logits.size(-1))
            kth = torch.topk(logits, top_k_val).values[-1]
            logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[1:] = remove_mask[:-1].clone()
            remove_mask[0] = False
            sorted_logits[remove_mask] = float("-inf")
            logits = torch.full_like(logits, float("-inf")).scatter_(0, sorted_indices, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    @torch.no_grad()
    def stream_generate(
        self,
        input_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        eos_token_ids: Optional[List[int]] = None,
    ) -> Generator[Tuple[int, dict], None, None]:
        """Yields (token_id, metrics_dict) autoregressively."""
        device = next(self.embed_tokens.parameters()).device
        eos_set = set(eos_token_ids or [self.config.eos_token_id])
        kv_cache = DynamicKVCache(self.config.num_hidden_layers)

        prompt_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

        # Prefill phase
        t0 = time.perf_counter()
        logits = self.forward(prompt_tensor, kv_cache=kv_cache)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        generated: List[int] = []
        next_token = self.sample_next_token(logits, generated, temperature, top_p, top_k, repetition_penalty)
        if next_token in eos_set:
            return
        generated.append(next_token)
        yield next_token, {"phase": "prefill", "step_ms": prefill_ms}

        # Decode phase
        for _ in range(max_new_tokens - 1):
            t_step = time.perf_counter()
            inp = torch.tensor([[next_token]], dtype=torch.long, device=device)
            logits = self.forward(inp, kv_cache=kv_cache)
            next_token = self.sample_next_token(logits, generated, temperature, top_p, top_k, repetition_penalty)
            step_ms = (time.perf_counter() - t_step) * 1000.0

            if next_token in eos_set:
                break
            generated.append(next_token)
            yield next_token, {"phase": "decode", "step_ms": step_ms}
