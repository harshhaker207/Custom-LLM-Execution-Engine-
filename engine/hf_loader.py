"""
HuggingFace Safetensors Mmap Loader for the 3-Tier MoE Engine:
- Downloads (or resolves from cache) config, tokenizer, and safetensors shards.
- Loads ONLY the Shared Trunk (~0.9 GB) into Hot GPU VRAM.
- Registers all 1,024+ routed experts in Tier 0 (Cold SSD) via zero-copy mmap `safe_open`.
- Pre-warms Tier 2 (Hot VRAM) and Tier 1 (Warm Pinned RAM) up to configured budgets.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Disable hf-xet by default because it can stall on Windows without feedback
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer

from engine.olmoe_runtime import OlmoeEngineModel, OlmoeModelConfig, RotaryEmbedding
from engine.tiered_moe_store import MultiLayerTieredStore, TieredStoreConfig


DEFAULT_MODEL_ID = "allenai/OLMoE-1B-7B-0125-Instruct"
EXPERT_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def _set_parameter_by_name(model: torch.nn.Module, name: str, tensor: torch.Tensor):
    """Assigns a materialized tensor onto a model parameter (replacing meta tensors cleanly)."""
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    attr = parts[-1]
    setattr(parent, attr, torch.nn.Parameter(tensor, requires_grad=False))


def load_tiered_olmoe(
    model_id: str = DEFAULT_MODEL_ID,
    hot_capacity: int = 256,
    warm_capacity: int = 192,
    device_hot: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
    enable_lookahead: bool = True,
    prewarm: bool = True,
) -> Tuple[OlmoeEngineModel, MultiLayerTieredStore, Any, OlmoeModelConfig]:
    """
    Loads an OLMoE model into the 3-Tier Engine without ever putting all experts into RAM/VRAM.
    """
    device_hot = device_hot or ("cuda" if torch.cuda.is_available() else "cpu")
    if device_hot == "cpu" and dtype == torch.bfloat16:
        dtype = torch.float32

    print(f"[Loader] Resolving model metadata for '{model_id}'...")
    config_path = Path(hf_hub_download(model_id, "config.json"))
    tokenizer_path = Path(hf_hub_download(model_id, "tokenizer.json"))

    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)

    model_cfg = OlmoeModelConfig.from_dict(raw_cfg, dtype=dtype)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()

    # Locate weight shards
    index_path = Path(hf_hub_download(model_id, "model.safetensors.index.json"))
    with open(index_path, "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    unique_shards = sorted(set(weight_map.values()))
    print(f"[Loader] Checking/downloading {len(unique_shards)} safetensors shard(s)...")
    shard_paths: Dict[str, Path] = {}
    for shard_name in unique_shards:
        print(f"  -> Ensuring shard: {shard_name}")
        shard_paths[shard_name] = Path(hf_hub_download(model_id, shard_name))

    # Build 3-Tier Store
    store_cfg = TieredStoreConfig(
        num_layers=model_cfg.num_hidden_layers,
        num_experts=model_cfg.num_experts,
        hidden_size=model_cfg.hidden_size,
        intermediate_size=model_cfg.intermediate_size,
        hot_capacity=hot_capacity,
        warm_capacity=warm_capacity,
        device_hot=device_hot,
        dtype=dtype,
        pin_memory=(device_hot == "cuda"),
        enable_lookahead=enable_lookahead,
    )
    store = MultiLayerTieredStore(store_cfg)

    # Construct skeleton on meta device (0 bytes RAM/VRAM allocated upfront!)
    print("[Loader] Constructing Shared Trunk skeleton on meta device...")
    with torch.device("meta"):
        model = OlmoeEngineModel(model_cfg, store)

    # Materialize rotary_emb buffer on hot device
    head_dim = model_cfg.hidden_size // model_cfg.num_attention_heads
    model.rotary_emb = RotaryEmbedding(
        head_dim, model_cfg.max_position_embeddings, model_cfg.rope_theta
    ).to(device_hot)

    # Open safetensors handles (mmap on SSD)
    handles = {
        shard_name: safe_open(str(path), framework="pt", device="cpu")
        for shard_name, path in shard_paths.items()
    }

    # Load Shared Trunk to Hot VRAM & register Experts in Cold SSD
    print(f"[Loader] Loading Shared Trunk directly to {device_hot.upper()} ({dtype})...")
    registered_experts = set()
    trunk_tensors = 0

    for key, shard_name in weight_map.items():
        match = EXPERT_KEY_RE.match(key)
        if match:
            layer_idx = int(match.group(1))
            expert_idx = int(match.group(2))
            if (layer_idx, expert_idx) not in registered_experts:
                store.register_cold_expert(
                    layer_idx,
                    expert_idx,
                    shard_paths[shard_name],
                    f"model.layers.{layer_idx}.mlp.experts.{expert_idx}",
                )
                registered_experts.add((layer_idx, expert_idx))
            continue

        # Map HuggingFace key names to our OlmoeEngineModel structure
        # HF keys: "model.embed_tokens.weight", "model.layers.0...", "model.norm.weight", "lm_head.weight"
        target_name = key[len("model."):] if key.startswith("model.") else key
        tensor = handles[shard_name].get_tensor(key).to(dtype=dtype, device=device_hot)
        _set_parameter_by_name(model, target_name, tensor)
        trunk_tensors += 1

    model.eval()
    print(f"[Loader] Shared Trunk loaded ({trunk_tensors} tensors). Registered {len(registered_experts)} experts in Tier 0 (Cold SSD).")

    if prewarm:
        print(f"[Loader] Pre-warming {hot_capacity} experts to Hot VRAM and {warm_capacity} experts to Warm Pinned RAM...")
        store.prewarm_initial()

    return model, store, tokenizer, model_cfg
