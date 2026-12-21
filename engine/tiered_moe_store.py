"""
Multi-Layer 3-Tier Expert Store for Real MoE LLMs:
- Tier 2 (Hot - GPU VRAM): Active working-set experts in bfloat16/float16
- Tier 1 (Warm - Host Pinned RAM): Staging cache in pinned CPU memory for fast PCIe DMA
- Tier 0 (Cold - NVMe SSD): Zero-copy memory-mapped Safetensors shards on disk

Includes:
- (layer_idx, expert_idx) addressing across all Transformer layers
- Hybrid LFU+LRU retention scoring for syntactic working-set stickiness
- Online Lookahead Predictor (Layer L -> Layer L+1 transition tracking + async CUDA prefetch)
"""

import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open


ExpertKey = Tuple[int, int]  # (layer_idx, expert_idx)
ExpertWeights = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (gate_proj, up_proj, down_proj)


@dataclass
class TieredStoreConfig:
    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    hot_capacity: int = 256     # Max total experts kept in GPU VRAM (~3.0 GB for OLMoE-7B)
    warm_capacity: int = 192    # Max total experts kept in Pinned Host RAM (~2.25 GB)
    device_hot: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.bfloat16
    pin_memory: bool = True
    enable_lookahead: bool = True
    lookahead_k: int = 4        # How many next-layer experts to asynchronously prefetch


class LookaheadPredictor:
    """
    Learns online transition statistics between Layer L experts and Layer L+1 experts.
    Since hidden states evolve smoothly across adjacent layers, knowing which experts fired
    at Layer L predicts the high-probability working set at Layer L+1.
    """
    def __init__(self, num_layers: int, num_experts: int):
        self.num_layers = num_layers
        self.num_experts = num_experts
        # transition_counts[layer_idx][src_expert][dst_expert] -> float weight
        self.transitions: Dict[int, Dict[int, Dict[int, float]]] = {
            l: defaultdict(lambda: defaultdict(float)) for l in range(num_layers - 1)
        }

    def record_transition(self, layer_idx: int, prev_experts: List[int], curr_experts: List[int]):
        """Updates co-activation transition scores from layer_idx-1 -> layer_idx."""
        if layer_idx <= 0 or layer_idx >= self.num_layers:
            return
        table = self.transitions[layer_idx - 1]
        for p in prev_experts:
            row = table[p]
            # Decay slightly to adapt to prompt/topic shifts
            for c in curr_experts:
                row[c] = row[c] * 0.95 + 1.0

    def predict_next_layer(self, layer_idx: int, active_experts: List[int], top_k: int = 4) -> List[int]:
        """Predicts the most likely experts needed in layer_idx + 1."""
        if layer_idx >= self.num_layers - 1:
            return []
        table = self.transitions[layer_idx]
        scores: Dict[int, float] = defaultdict(float)
        for e in active_experts:
            if e in table:
                for next_e, w in table[e].items():
                    scores[next_e] += w
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [eid for eid, _ in ranked[:top_k]]


class MultiLayerTieredStore:
    """
    Manages (layer_idx, expert_idx) weight triples across Hot VRAM, Warm RAM, and Cold SSD.
    Uses Safetensors safe_open handles for zero-copy on-demand NVMe slice reads.
    """
    def __init__(self, config: TieredStoreConfig):
        self.config = config
        self.is_cuda = config.device_hot == "cuda" and torch.cuda.is_available()

        # Tier 2 (Hot VRAM): key -> (gate, up, down) on device_hot
        self.hot_pool: OrderedDict[ExpertKey, ExpertWeights] = OrderedDict()
        # Tier 1 (Warm Pinned RAM): key -> (gate, up, down) on CPU (pinned if CUDA)
        self.warm_pool: OrderedDict[ExpertKey, ExpertWeights] = OrderedDict()
        # Tier 0 (Cold SSD): key -> (shard_path, tensor_prefix)
        self.cold_locations: Dict[ExpertKey, Tuple[Path, str]] = {}
        # Open safetensors handles (OS mmap, negligible RAM until tensor read)
        self._shard_handles: Dict[Path, object] = {}

        # Optional synthetic fallback generator for unit testing without disk shards
        self._synthetic_mode = False

        # Retention tracking (frequency + recency)
        self.step_counter: int = 0
        self.access_freq: Dict[ExpertKey, int] = defaultdict(int)
        self.last_step: Dict[ExpertKey, int] = defaultdict(int)

        # Lookahead predictor
        self.lookahead = LookaheadPredictor(config.num_layers, config.num_experts)

        # Async CUDA transfer stream for non-blocking PCIe overlap
        self.prefetch_stream = torch.cuda.Stream() if self.is_cuda else None
        self._inflight_events: Dict[ExpertKey, torch.cuda.Event] = {}

        # Telemetry metrics
        self.stats = {
            "hot_hits": 0,
            "warm_hits": 0,
            "cold_misses": 0,
            "prefetch_hits": 0,
            "evictions_hot_to_warm": 0,
            "evictions_warm_to_cold": 0,
            "warm_to_hot_ms": 0.0,
            "cold_to_warm_ms": 0.0,
        }

    def register_cold_expert(self, layer_idx: int, expert_idx: int, shard_path: Path, prefix: str):
        """Registers an expert's tensor location inside a safetensors shard on SSD."""
        shard_path = Path(shard_path)
        if shard_path not in self._shard_handles:
            self._shard_handles[shard_path] = safe_open(str(shard_path), framework="pt", device="cpu")
        self.cold_locations[(layer_idx, expert_idx)] = (shard_path, prefix)

    def enable_synthetic_cold_pool(self):
        """Enables deterministic synthetic weights for testing without downloading a real checkpoint."""
        self._synthetic_mode = True

    def _read_cold_tensors(self, key: ExpertKey) -> ExpertWeights:
        """Tier 0 -> Tier 1: Reads the 3 expert weight tensors from NVMe SSD (mmap)."""
        t0 = time.perf_counter()
        if self._synthetic_mode and key not in self.cold_locations:
            h, m = self.config.hidden_size, self.config.intermediate_size
            dt = self.config.dtype
            # Small deterministic variance
            g = torch.randn(m, h, dtype=dt) * 0.02
            u = torch.randn(m, h, dtype=dt) * 0.02
            d = torch.randn(h, m, dtype=dt) * 0.02
        else:
            shard_path, prefix = self.cold_locations[key]
            handle = self._shard_handles[shard_path]
            g = handle.get_tensor(f"{prefix}.gate_proj.weight").to(self.config.dtype)
            u = handle.get_tensor(f"{prefix}.up_proj.weight").to(self.config.dtype)
            d = handle.get_tensor(f"{prefix}.down_proj.weight").to(self.config.dtype)

        if self.config.pin_memory and self.is_cuda:
            g = g.pin_memory()
            u = u.pin_memory()
            d = d.pin_memory()

        self.stats["cold_to_warm_ms"] += (time.perf_counter() - t0) * 1000.0
        return (g, u, d)

    def _copy_to_hot(self, weights: ExpertWeights, async_stream: Optional[torch.cuda.Stream] = None) -> ExpertWeights:
        """Tier 1 -> Tier 2: Transfers (gate, up, down) from Pinned RAM to GPU VRAM."""
        device = self.config.device_hot
        if async_stream is not None and self.is_cuda:
            with torch.cuda.stream(async_stream):
                g = weights[0].to(device, non_blocking=True)
                u = weights[1].to(device, non_blocking=True)
                d = weights[2].to(device, non_blocking=True)
            return (g, u, d)
        return (
            weights[0].to(device),
            weights[1].to(device),
            weights[2].to(device),
        )

    def _select_victim(self, pool: OrderedDict, protected: set) -> ExpertKey:
        """Selects eviction victim using LFU + Recency hybrid score."""
        # Fast scan over oldest N entries in OrderedDict to keep eviction O(1)-bounded
        sample_limit = min(len(pool), 64)
        best_victim = None
        best_score = float("inf")
        now_step = self.step_counter

        checked = 0
        for key in pool.keys():
            if key in protected:
                continue
            age = max(1, now_step - self.last_step[key])
            freq = self.access_freq[key]
            # Higher score = keep in cache; lower score = evict
            score = (freq + 1.0) / (age ** 0.7)
            if score < best_score:
                best_score = score
                best_victim = key
            checked += 1
            if checked >= sample_limit:
                break

        if best_victim is None:
            # Fallback if all checked were protected
            for key in pool.keys():
                if key not in protected:
                    return key
            return next(iter(pool.keys()))
        return best_victim

    def _ensure_hot_capacity(self, protected: set, target_cap: Optional[int] = None):
        """Evicts from Hot VRAM -> Warm RAM if Hot pool is full."""
        limit = max(0, (self.config.hot_capacity - 1) if target_cap is None else target_cap)
        while len(self.hot_pool) > limit and self.hot_pool:
            victim_key = self._select_victim(self.hot_pool, protected)
            inflight_ev = self._inflight_events.pop(victim_key, None)
            if inflight_ev is not None:
                inflight_ev.synchronize()
            weights_gpu = self.hot_pool.pop(victim_key)

            # Demote back to Warm RAM if Warm has space (or evict from Warm first)
            if self.config.warm_capacity > 0:
                self._ensure_warm_capacity(protected)
                g_cpu = weights_gpu[0].to("cpu")
                u_cpu = weights_gpu[1].to("cpu")
                d_cpu = weights_gpu[2].to("cpu")
                if self.config.pin_memory and self.is_cuda:
                    g_cpu = g_cpu.pin_memory()
                    u_cpu = u_cpu.pin_memory()
                    d_cpu = d_cpu.pin_memory()
                self.warm_pool[victim_key] = (g_cpu, u_cpu, d_cpu)
                self.warm_pool.move_to_end(victim_key)
            del weights_gpu
            self.stats["evictions_hot_to_warm"] += 1

    def _ensure_warm_capacity(self, protected: set, target_cap: Optional[int] = None):
        """Evicts from Warm RAM -> Cold SSD (frees host RAM since weights live on SSD)."""
        limit = max(0, (self.config.warm_capacity - 1) if target_cap is None else target_cap)
        while len(self.warm_pool) > limit and self.warm_pool:
            victim_key = self._select_victim(self.warm_pool, protected)
            weights_cpu = self.warm_pool.pop(victim_key)
            del weights_cpu
            self.stats["evictions_warm_to_cold"] += 1

    def prewarm_initial(self, max_hot: Optional[int] = None, max_warm: Optional[int] = None):
        """Pre-populates initial Hot VRAM and Warm RAM evenly across layers before generation."""
        target_hot = min(max_hot or self.config.hot_capacity, self.config.num_layers * self.config.num_experts)
        target_warm = min(max_warm or self.config.warm_capacity, self.config.num_layers * self.config.num_experts - target_hot)

        # Round-robin across layers so every layer starts with balanced coverage
        all_keys = [
            (l, e)
            for e in range(self.config.num_experts)
            for l in range(self.config.num_layers)
        ]
        for key in all_keys[:target_hot]:
            weights_cpu = self._read_cold_tensors(key)
            self.hot_pool[key] = self._copy_to_hot(weights_cpu)
            del weights_cpu

        for key in all_keys[target_hot : target_hot + target_warm]:
            self.warm_pool[key] = self._read_cold_tensors(key)

    def acquire_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        protected_experts: Optional[List[int]] = None,
    ) -> ExpertWeights:
        """
        Retrieves (gate, up, down) weights on Hot GPU VRAM.
        Resolves Hot Hit -> Warm PCIe Swap -> Cold SSD Mmap Load automatically.
        """
        key = (layer_idx, expert_idx)
        self.step_counter += 1
        self.access_freq[key] += 1
        self.last_step[key] = self.step_counter

        protected = {(layer_idx, e) for e in (protected_experts or [expert_idx])}

        # Tier 2: Hot Hit (VRAM)
        if key in self.hot_pool:
            # If this expert was prefetched asynchronously, wait only for its DMA event
            if key in self._inflight_events:
                ev = self._inflight_events.pop(key)
                cur_stream = torch.cuda.current_stream()
                cur_stream.wait_event(ev)
                for t in self.hot_pool[key]:
                    t.record_stream(cur_stream)
                self.stats["prefetch_hits"] += 1
            self.hot_pool.move_to_end(key)
            self.stats["hot_hits"] += 1
            return self.hot_pool[key]

        # Tier 1: Warm Hit (Pinned Host RAM -> GPU VRAM)
        if key in self.warm_pool:
            self.stats["warm_hits"] += 1
            t0 = time.perf_counter()
            self._ensure_hot_capacity(protected)
            weights_cpu = self.warm_pool.pop(key)
            weights_gpu = self._copy_to_hot(weights_cpu)
            self.hot_pool[key] = weights_gpu
            del weights_cpu
            self.stats["warm_to_hot_ms"] += (time.perf_counter() - t0) * 1000.0
            return weights_gpu

        # Tier 0: Cold Miss (NVMe SSD -> Pinned RAM -> GPU VRAM)
        self.stats["cold_misses"] += 1
        weights_cpu = self._read_cold_tensors(key)

        t0 = time.perf_counter()
        self._ensure_hot_capacity(protected)
        weights_gpu = self._copy_to_hot(weights_cpu)
        self.hot_pool[key] = weights_gpu
        del weights_cpu
        self.stats["warm_to_hot_ms"] += (time.perf_counter() - t0) * 1000.0
        return weights_gpu

    def async_prefetch_next_layer(self, curr_layer_idx: int, curr_experts: List[int]):
        """
        Uses LookaheadPredictor to asynchronously promote predicted Layer L+1 experts
        from Warm RAM -> Hot VRAM over a dedicated CUDA stream while compute continues.
        """
        if not self.config.enable_lookahead or curr_layer_idx >= self.config.num_layers - 1:
            return

        predicted = self.lookahead.predict_next_layer(
            curr_layer_idx, curr_experts, top_k=self.config.lookahead_k
        )
        next_layer = curr_layer_idx + 1
        protected = {(curr_layer_idx, e) for e in curr_experts} | {(next_layer, e) for e in predicted}

        for eid in predicted:
            key = (next_layer, eid)
            if key in self.hot_pool:
                continue
            if key in self.warm_pool:
                self._ensure_hot_capacity(protected)
                weights_cpu = self.warm_pool.pop(key)
                weights_gpu = self._copy_to_hot(weights_cpu, async_stream=self.prefetch_stream)
                if self.prefetch_stream is not None:
                    ev = torch.cuda.Event()
                    ev.record(self.prefetch_stream)
                    self._inflight_events[key] = ev
                self.hot_pool[key] = weights_gpu
                del weights_cpu

    def execute_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        x: torch.Tensor,
        protected_experts: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Acquires expert weights on Hot device and executes SwiGLU MLP."""
        gate_w, up_w, down_w = self.acquire_expert(layer_idx, expert_idx, protected_experts)
        return F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)

    def get_memory_summary(self) -> Dict[str, float]:
        """Returns current MB distribution across Hot, Warm, and Cold tiers."""
        bytes_per_elem = 2 if self.config.dtype in (torch.bfloat16, torch.float16) else 4
        expert_mb = (3 * self.config.hidden_size * self.config.intermediate_size * bytes_per_elem) / (1024 ** 2)
        total_experts = self.config.num_layers * self.config.num_experts
        hot_count = len(self.hot_pool)
        warm_count = len(self.warm_pool)
        cold_count = max(0, total_experts - hot_count - warm_count)

        return {
            "total_experts": total_experts,
            "hot_count": hot_count,
            "warm_count": warm_count,
            "cold_count": cold_count,
            "hot_vram_mb": hot_count * expert_mb,
            "warm_ram_mb": warm_count * expert_mb,
            "cold_ssd_mb": cold_count * expert_mb,
            "total_experts_mb": total_experts * expert_mb,
            "vram_offload_pct": (1.0 - (hot_count / max(1, total_experts))) * 100.0,
        }

    def reset_stats(self):
        for k in self.stats:
            self.stats[k] = 0 if isinstance(self.stats[k], int) else 0.0
