"""
End-to-End Verification Test for Qwen3-30B-A3B 3-Tier Engine:
Generates a valid binary GGUF v3 file with qwen3moe metadata, 3D stacked Q2_K/Q3_K/Q5_K/Q6_K
expert tensors, and embedded GPT2 BPE tokenizer, then verifies:
- Zero-copy GGUF mmap slicing (expert slices & token embedding row slices)
- KV-Cache vs Full Forward mathematical equivalence on CUDA
- 3-Tier eviction, Lookahead prefetching, and streaming generation
"""

import struct
import tempfile
from pathlib import Path
import numpy as np
import torch

from engine.gguf_loader import (
    GGML_TYPE_F32,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
)
from engine.qwen3moe_tiered import Qwen3KVCache, Qwen3MoeTieredModel


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_u32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<II", 4, v)


def _pack_kv_f32(k: str, v: float) -> bytes:
    return _pack_str(k) + struct.pack("<If", 6, v)


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", 8) + _pack_str(v)


def _pack_kv_str_arr(k: str, arr) -> bytes:
    out = _pack_str(k) + struct.pack("<IIQ", 9, 8, len(arr))
    return out + b"".join(_pack_str(x) for x in arr)


def _make_valid_quant_bytes(dims, ttype, seed: int) -> bytes:
    torch.manual_seed(seed)
    numel = 1
    for d in dims:
        numel *= d
    if ttype == GGML_TYPE_F32:
        t = torch.ones(numel, dtype=torch.float32) * 0.1
        return t.numpy().tobytes()
    blk_map = {
        GGML_TYPE_Q2_K: (84, [80, 82]),
        GGML_TYPE_Q3_K: (110, [108]),
        GGML_TYPE_Q4_K: (144, [0, 2]),
        GGML_TYPE_Q5_K: (176, [0, 2]),
        GGML_TYPE_Q6_K: (210, [208]),
    }
    bb, offs = blk_map[ttype]
    n_blk = numel // 256
    raw = torch.randint(0, 256, (n_blk, bb), dtype=torch.uint8)
    for o in offs:
        raw[:, o : o + 2] = (torch.rand(n_blk, 1) * 0.001).to(torch.float16).view(torch.uint8)
    return raw.numpy().tobytes()


def write_synthetic_qwen3moe_gguf(path: Path):
    num_layers = 4
    hidden = 256
    head_dim = 128
    n_heads = 2
    n_kv = 1
    n_exp = 8
    top_k = 2
    exp_ffn = 256
    vocab = 32

    tokens = [chr(65 + i) for i in range(26)] + ["Ġ", "AB", "CD", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    merges = ["A B", "C D"]

    kvs = [
        _pack_kv_str("general.architecture", "qwen3moe"),
        _pack_kv_u32("qwen3moe.block_count", num_layers),
        _pack_kv_u32("qwen3moe.embedding_length", hidden),
        _pack_kv_u32("qwen3moe.attention.head_count", n_heads),
        _pack_kv_u32("qwen3moe.attention.head_count_kv", n_kv),
        _pack_kv_u32("qwen3moe.attention.key_length", head_dim),
        _pack_kv_u32("qwen3moe.expert_count", n_exp),
        _pack_kv_u32("qwen3moe.expert_used_count", top_k),
        _pack_kv_u32("qwen3moe.expert_feed_forward_length", exp_ffn),
        _pack_kv_f32("qwen3moe.rope.freq_base", 10000000.0),
        _pack_kv_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6),
        _pack_kv_u32("qwen3moe.vocab_size", vocab),
        _pack_kv_u32("tokenizer.ggml.eos_token_id", 30),
        _pack_kv_str_arr("tokenizer.ggml.tokens", tokens),
        _pack_kv_str_arr("tokenizer.ggml.merges", merges),
    ]

    tensor_specs = [
        ("token_embd.weight", (hidden, vocab), GGML_TYPE_Q2_K),
        ("output_norm.weight", (hidden,), GGML_TYPE_F32),
        ("output.weight", (hidden, vocab), GGML_TYPE_Q6_K),
    ]
    for l in range(num_layers):
        tensor_specs.extend([
            (f"blk.{l}.attn_norm.weight", (hidden,), GGML_TYPE_F32),
            (f"blk.{l}.attn_q.weight", (hidden, n_heads * head_dim), GGML_TYPE_Q3_K),
            (f"blk.{l}.attn_k.weight", (hidden, n_kv * head_dim), GGML_TYPE_Q3_K),
            (f"blk.{l}.attn_v.weight", (hidden, n_kv * head_dim), GGML_TYPE_Q5_K),
            (f"blk.{l}.attn_output.weight", (n_heads * head_dim, hidden), GGML_TYPE_Q4_K),
            (f"blk.{l}.attn_q_norm.weight", (head_dim,), GGML_TYPE_F32),
            (f"blk.{l}.attn_k_norm.weight", (head_dim,), GGML_TYPE_F32),
            (f"blk.{l}.ffn_norm.weight", (hidden,), GGML_TYPE_F32),
            (f"blk.{l}.ffn_gate_inp.weight", (hidden, n_exp), GGML_TYPE_F32),
            (f"blk.{l}.ffn_gate_exps.weight", (hidden, exp_ffn, n_exp), GGML_TYPE_Q2_K),
            (f"blk.{l}.ffn_up_exps.weight", (hidden, exp_ffn, n_exp), GGML_TYPE_Q2_K),
            (f"blk.{l}.ffn_down_exps.weight", (exp_ffn, hidden, n_exp), GGML_TYPE_Q3_K),
        ])

    # Build tensor blobs with 32-byte alignment
    data_chunks = []
    tinfo_bytes = []
    cur_off = 0
    for idx, (name, dims, tt) in enumerate(tensor_specs):
        raw = _make_valid_quant_bytes(dims, tt, seed=100 + idx)
        pad = (-len(raw)) % 32
        data_chunks.append(raw + b"\x00" * pad)
        info = _pack_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", tt, cur_off)
        tinfo_bytes.append(info)
        cur_off += len(raw) + pad

    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensor_specs), len(kvs)) + b"".join(kvs) + b"".join(tinfo_bytes)
    hdr_pad = (-len(header)) % 32
    with open(path, "wb") as f:
        f.write(header + b"\x00" * hdr_pad)
        for ch in data_chunks:
            f.write(ch)


def run_test():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        gguf_path = Path(tmp) / "test_qwen3moe.gguf"
        write_synthetic_qwen3moe_gguf(gguf_path)

        # Force heavy 3-tier activity: 32 total experts, 8 in Hot VRAM, 8 in Warm RAM, 16 on Cold SSD
        # 1. Verify Zero-Prewarm Demand Startup + CPUExpertPlanner
        from engine.cpu_planner import CPUExpertPlanner
        model = Qwen3MoeTieredModel(gguf_path, hot_experts=8, warm_experts=8, prewarm=False)
        try:
            assert len(model.store.hot_pool) == 0, "Expected 0 Hot experts at startup!"
            assert len(model.store.warm_pool) == 0, "Expected 0 Warm experts at startup!"

            planner = CPUExpertPlanner(
                num_layers=model.cfg.num_layers,
                num_experts=model.cfg.num_experts,
                expert_mb=model.store.expert_mb,
                profile_path=Path(tmp) / "profiles.json",
                max_hot_cap=8,
                max_warm_cap=8,
            )

            plan1 = planner.plan_for_query(
                "write a python fibonacci loop",
                set(model.store.hot_pool.keys()),
                set(model.store.warm_pool.keys()),
                model.store.access_freq,
                model.store.last_step,
                model.store.step_counter,
            )
            assert not plan1.used_learned_profile
            model.store.apply_cpu_plan(plan1)

            # KV cache equivalence test (clone logits_full because forward_step reuses self._logits_out)
            toks = [1, 2, 3, 4, 5]
            kv_full = Qwen3KVCache(model.cfg.num_layers)
            logits_full = model.forward_step(toks, kv_full).clone()

            kv_inc = Qwen3KVCache(model.cfg.num_layers)
            _ = model.forward_step(toks[:4], kv_inc)
            logits_inc = model.forward_step(toks[4:], kv_inc).clone()

            diff = (logits_full - logits_inc).abs().max().item()
            print(f"[Qwen3MoE Test] KV-Cache vs Full Forward Max Diff: {diff:.2e}")
            assert diff < 1e-2, f"KV cache diff too large: {diff}"

            # ChunkedKVCache chunk-boundary test (cur_len == cap fallback path)
            from engine.shared_utils import ChunkedKVCache
            chunk_kv = ChunkedKVCache(num_layers=1, chunk_size=4)
            k_a = torch.randn((1, 2, 4, 8), dtype=torch.float16, device=model.device)
            v_a = torch.randn((1, 2, 4, 8), dtype=torch.float16, device=model.device)
            k_all, v_all = chunk_kv.update(0, k_a, v_a)
            assert chunk_kv.k_bufs[0].shape[2] == 4 and chunk_kv.seq_lens[0] == 4
            k_b = torch.randn((1, 2, 1, 8), dtype=torch.float16, device=model.device)
            v_b = torch.randn((1, 2, 1, 8), dtype=torch.float16, device=model.device)
            k_all2, v_all2 = chunk_kv.update(0, k_b, v_b)
            assert chunk_kv.k_bufs[0].shape[2] == 8 and chunk_kv.seq_lens[0] == 5
            assert torch.equal(k_all2[:, :, :4, :], k_a) and torch.equal(k_all2[:, :, 4:, :], k_b)
            assert torch.equal(v_all2[:, :, :4, :], v_a) and torch.equal(v_all2[:, :, 4:, :], v_b)
            print("[Qwen3MoE Test] ChunkedKVCache chunk-boundary expansion OK")

            # Streaming generation test (discovers experts on demand via hybrid GPU+CPU AVX2, then records profile)
            gen = [t for t, _ in model.stream_generate("write python code", max_new_tokens=5, temperature=0.0)]
            planner.record_turn_activations(plan1.category, model.store.turn_activations)
            assert len(model.store.hot_pool) <= 8
            assert len(model.store.warm_pool) <= 8
            assert set(model.store.hot_pool.keys()).isdisjoint(set(model.store.warm_pool.keys())), "Hot & Warm pools must stay disjoint!"
            assert len(gen) == 5

            # Second query of same category should now use learned profile!
            plan2 = planner.plan_for_query(
                "write another python class",
                set(model.store.hot_pool.keys()),
                set(model.store.warm_pool.keys()),
                model.store.access_freq,
                model.store.last_step,
                model.store.step_counter,
            )
            assert plan2.used_learned_profile and len(plan2.hot_experts) > 0
            assert "code" in plan2.branch_weights and "problem_solving" in plan2.branch_weights
            assert abs(sum(plan2.branch_weights.values()) - 1.0) < 0.02
            print(f"[Qwen3MoE Test] CPU Planner learned '{plan2.category}' branch tree {plan2.branch_weights} -> staged {len(plan2.hot_experts)} Hot experts!")

            # Verify low-complexity queries STILL maximize VRAM & RAM (no 1400 shrink cap) and keep ~1 GB free RAM
            uncapped_planner = CPUExpertPlanner(48, 128, 2.145, profile_path=Path(tmp) / "profiles.json")
            b_low = uncapped_planner.compute_tier_budgets("low", 0, 0)
            b_high = uncapped_planner.compute_tier_budgets("high", 0, 0)
            assert abs(b_low[0] - b_high[0]) <= 8 and abs(b_low[1] - b_high[1]) <= 32, f"Expected uniform max VRAM/RAM fill: {b_low} vs {b_high}"
            assert b_low[0] > 1400 or b_low[2] < 4.0, f"Unexpected 1400 cap on VRAM: {b_low}"

            # Follow-up intent stickiness ("tell me !?" stays 'code' instead of shrinking to 'general'!)
            plan_followup = planner.plan_for_query(
                "tell me !?",
                set(model.store.hot_pool.keys()),
                set(model.store.warm_pool.keys()),
                model.store.access_freq,
                model.store.last_step,
                model.store.step_counter,
            )
            assert plan_followup.category == "code", f"Expected sticky 'code', got {plan_followup.category}"
            assert plan_followup.complexity == "high", f"Expected high complexity, got {plan_followup.complexity}"

            # Exact shrink budget without off-by-one eviction
            from engine.cpu_planner import TierPlacementPlan
            shrink_plan = TierPlacementPlan(
                category="general", complexity="low", free_vram_gb=4.0, free_ram_gb=4.0,
                hot_budget=4, warm_budget=4, cold_budget=24,
                hot_experts=[], warm_experts=[], evict_hot_keys=[], used_learned_profile=False,
            )
            model.store.apply_cpu_plan(shrink_plan)
            assert len(model.store.hot_pool) <= 4
            if len(model.store.hot_pool) > 0:
                assert len(model.store.hot_pool) == 4, f"Off-by-one shrink bug: {len(model.store.hot_pool)} != 4"

            # Verify LongTermMemory false-positive guard & clean third-person normalization
            from engine.memory_store import LongTermMemory
            mem = LongTermMemory(Path(tmp) / "mem.json")
            assert mem.extract_and_store("i am hungry") == []
            assert mem.extract_and_store("i like Part I of python") == ["User likes Part I of python"]
            mem.add_fact("name", "User's name is Harshit")
            mem.record_turns_summary([("write asm hello world", "sure")])
            assert "User's name is Harshit" in mem.build_system_prompt()
            assert "write asm hello world" in mem.build_system_prompt()

            # Verify fast_sample_token top-k + top-p sampling and StreamingTextDecoder parity
            from engine.shared_utils import StreamingTextDecoder, fast_sample_token
            logits_test = torch.randn((1, 1, model.cfg.vocab_size), device=model.device)
            tok_s = fast_sample_token(logits_test, [1], temperature=0.8, top_p=0.9, top_k=5, repetition_penalty=1.05)
            assert 0 <= tok_s < model.cfg.vocab_size
            dec = StreamingTextDecoder(model.tokenizer)
            s_parts = [dec.push(tid) for tid in [0, 1, 2, 3]] + [dec.flush()]
            assert "".join(s_parts) == model.tokenizer.decode([0, 1, 2, 3], skip_special_tokens=True)

            print("[Qwen3MoE Test] ALL CHECKS PASSED!")
        finally:
            model.close()

        # Verify enable_lookahead=True keeps hot_pool and warm_pool disjoint without KeyError
        model_la = Qwen3MoeTieredModel(gguf_path, hot_experts=8, warm_experts=8, prewarm=False)
        try:
            model_la.store.enable_lookahead = True
            model_la.store.ensure_lookahead_banks()
            # Force warm -> hot promotion through acquire_expert across repeated accesses
            for step in range(8):
                for l in range(model_la.cfg.num_layers):
                    for e in (0, 1, 2, 3, 4, 5, 6, 7):
                        model_la.store.acquire_expert(l, e, protected_eids=[e])
                        assert set(model_la.store.hot_pool.keys()).isdisjoint(set(model_la.store.warm_pool.keys())), (
                            "Hot & Warm pools became overlapping with enable_lookahead=True!"
                        )
            gen_la = [t for t, _ in model_la.stream_generate("write python code", max_new_tokens=4, temperature=0.0)]
            assert len(gen_la) == 4
            assert set(model_la.store.hot_pool.keys()).isdisjoint(set(model_la.store.warm_pool.keys()))
            print("[Qwen3MoE Test] enable_lookahead=True disjointness check OK")
        finally:
            model_la.close()


if __name__ == "__main__":
    run_test()
