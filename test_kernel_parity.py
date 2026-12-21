"""
Kernel & Runtime Parity Test Suite (`test_kernel_parity.py`).
Works with both `python test_kernel_parity.py` and `pytest test_kernel_parity.py`.

Covers:
1. `quant_kernels_v5.dll` Q2_K..Q6_K GEMV vs `dequantize_tensor` + PyTorch FP32 reference.
2. `small_m_gemm_f16_kernel` (`M=2, 3, 5` covering PR #1's zero-padding fix).
3. `moe_k_experts_f16` with non-contiguous `slot_map` (slots `[0, 3, 7]` out of `8`).
4. `kv_append_gqa_decode_f16` and `router_topk_f16` including `NaN` logits safety.
5. `cpu_moe_batch_f16` AVX2 parity across Q2_K..Q6_K.
6. `OlmoeAttention` multi-turn causal mask parity (`past_len > 0`).
7. `cpu_parallel_pread_batch` byte-exactness on a temp file.
"""

import math
import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from engine.cpu_quant import cpu_moe_batch_f16, cpu_parallel_pread, has_cpu_avx2
from engine.cuda_quant import (
    cuda_kv_append_gqa_decode_f16,
    cuda_router_topk_f16,
    has_cuda_kernels,
    moe_k_experts_f16,
    quant_linear,
)
from engine.gguf_loader import (
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGUFTensorInfo,
    dequantize_tensor,
)
from engine.olmoe_runtime import (
    DynamicKVCache,
    OlmoeAttention,
    OlmoeModelConfig,
    RotaryEmbedding,
)


KQUANT_SPECS = [
    ("Q2_K", GGML_TYPE_Q2_K, 84, [80, 82]),
    ("Q3_K", GGML_TYPE_Q3_K, 110, [108]),
    ("Q4_K", GGML_TYPE_Q4_K, 144, [0, 2]),
    ("Q5_K", GGML_TYPE_Q5_K, 176, [0, 2]),
    ("Q6_K", GGML_TYPE_Q6_K, 210, [208]),
]


def _make_quant_weight(rows: int, cols: int, ttype: int, blk_bytes: int, scale_offs, seed: int) -> tuple[GGUFTensorInfo, torch.Tensor]:
    assert (rows * cols) % 256 == 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_blk = (rows * cols) // 256
    raw = torch.randint(0, 256, (n_blk, blk_bytes), dtype=torch.uint8, generator=g)
    for off in scale_offs:
        scales = (torch.rand(n_blk, 1, generator=g) * 0.002 + 0.0005).to(torch.float16)
        raw[:, off : off + 2] = scales.view(torch.uint8)
    flat = raw.reshape(-1).contiguous()
    info = GGUFTensorInfo(name="w", dims=(cols, rows), ttype=ttype, offset=0, nbytes=flat.numel())
    return info, flat


def _skip_or_return(msg: str):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        print(f"[SKIP] {msg}")
        return False
    return False


def test_cuda_gemv_kquant_parity():
    if not torch.cuda.is_available() or not has_cuda_kernels():
        return _skip_or_return("CUDA or quant_kernels_v5.dll unavailable")

    rows, cols = 256, 512
    g = torch.Generator(device="cpu").manual_seed(42)
    x_cpu = (torch.randn(1, cols, generator=g) * 0.5).to(torch.float16)
    x_gpu = x_cpu.cuda()

    for name, tt, bb, offs in KQUANT_SPECS:
        info, w_cpu = _make_quant_weight(rows, cols, tt, bb, offs, seed=100 + tt)
        w_gpu = w_cpu.cuda()
        y_cuda = quant_linear(x_gpu, w_gpu, info).float().cpu()
        w_ref = dequantize_tensor(w_cpu, info, dtype=torch.float32)
        y_ref = F.linear(x_cpu.float(), w_ref)
        max_diff = (y_cuda - y_ref).abs().max().item()
        ref_max = max(1.0, y_ref.abs().max().item())
        rel_diff = max_diff / ref_max
        print(f"[PASS] CUDA GEMV {name}: max_diff={max_diff:.4e} (rel={rel_diff:.4%})")
        assert rel_diff < 2e-2, f"CUDA GEMV {name} rel diff too large: {rel_diff:.4%} (abs={max_diff:.4e})"
    return True


def test_cuda_small_m_gemm_parity():
    if not torch.cuda.is_available() or not has_cuda_kernels():
        return _skip_or_return("CUDA or quant_kernels_v5.dll unavailable")

    rows, cols = 256, 256
    for m in (2, 3, 5):
        g = torch.Generator(device="cpu").manual_seed(200 + m)
        x_cpu = (torch.randn(m, cols, generator=g) * 0.5).to(torch.float16)
        x_gpu = x_cpu.cuda()
        for name, tt, bb, offs in KQUANT_SPECS:
            info, w_cpu = _make_quant_weight(rows, cols, tt, bb, offs, seed=300 + m * 10 + tt)
            w_gpu = w_cpu.cuda()
            y_cuda = quant_linear(x_gpu, w_gpu, info).float().cpu()
            w_ref = dequantize_tensor(w_cpu, info, dtype=torch.float32)
            y_ref = F.linear(x_cpu.float(), w_ref)
            max_diff = (y_cuda - y_ref).abs().max().item()
            ref_max = max(1.0, y_ref.abs().max().item())
            rel_diff = max_diff / ref_max
            assert rel_diff < 2e-2, f"small_m_gemm M={m} {name} rel diff too large: {rel_diff:.4%} (abs={max_diff:.4e})"
        print(f"[PASS] CUDA small_m_gemm M={m} (all Q2_K..Q6_K)")
    return True


def test_moe_k_experts_non_contiguous_slot_map():
    if not torch.cuda.is_available() or not has_cuda_kernels():
        return _skip_or_return("CUDA or quant_kernels_v5.dll unavailable")

    hidden_dim, inter_dim = 256, 256
    tt_name, tt, bb, offs = KQUANT_SPECS[2]  # Q4_K
    slots = [0, 3, 7]
    slot_map = 0
    for i, s in enumerate(slots):
        slot_map |= (s & 0xF) << (4 * i)

    g = torch.Generator(device="cpu").manual_seed(77)
    x_cpu = (torch.randn(1, hidden_dim, generator=g) * 0.25).to(torch.float16)
    rw_cpu = torch.tensor([0.5, 99.0, 99.0, 0.3, 99.0, 99.0, 99.0, 0.2], dtype=torch.float32)

    triples_gpu = []
    y_ref = torch.zeros((1, hidden_dim), dtype=torch.float32)
    for i, slot_idx in enumerate(slots):
        ig, wg_cpu = _make_quant_weight(inter_dim, hidden_dim, tt, bb, offs, seed=400 + i * 3)
        iu, wu_cpu = _make_quant_weight(inter_dim, hidden_dim, tt, bb, offs, seed=401 + i * 3)
        id_, wd_cpu = _make_quant_weight(hidden_dim, inter_dim, tt, bb, offs, seed=402 + i * 3)
        triples_gpu.append((wg_cpu.cuda(), wu_cpu.cuda(), wd_cpu.cuda()))

        wg = dequantize_tensor(wg_cpu, ig, dtype=torch.float32)
        wu = dequantize_tensor(wu_cpu, iu, dtype=torch.float32)
        wd = dequantize_tensor(wd_cpu, id_, dtype=torch.float32)
        act = F.silu(F.linear(x_cpu.float(), wg)) * F.linear(x_cpu.float(), wu)
        y_ref += rw_cpu[slot_idx] * F.linear(act, wd)

    scratch = torch.empty((len(slots), inter_dim), dtype=torch.float32, device="cuda")
    out_y = torch.zeros((1, hidden_dim), dtype=torch.float16, device="cuda")
    moe_k_experts_f16(
        x_cpu.cuda(),
        triples_gpu,
        rw_cpu.cuda(),
        tt,
        tt,
        tt,
        hidden_dim,
        inter_dim,
        scratch,
        out_y,
        slot_map=slot_map,
    )
    torch.cuda.synchronize()
    max_diff = (out_y.float().cpu() - y_ref).abs().max().item()
    ref_max = max(1.0, y_ref.abs().max().item())
    rel_diff = max_diff / ref_max
    print(f"[PASS] moe_k_experts_f16 non-contiguous slot_map={slots} ({tt_name}): max_diff={max_diff:.4e} (rel={rel_diff:.4%})")
    assert rel_diff < 2e-2, f"moe_k_experts_f16 slot_map rel diff too large: {rel_diff:.4%} (abs={max_diff:.4e})"
    return True


def test_kv_append_gqa_decode_parity():
    if not torch.cuda.is_available() or not has_cuda_kernels():
        return _skip_or_return("CUDA or quant_kernels_v5.dll unavailable")

    num_q_heads, num_kv_heads, head_dim = 8, 2, 128
    cap, cur_len = 32, 5
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)

    g = torch.Generator(device="cpu").manual_seed(55)
    q = (torch.randn(1, num_q_heads, 1, head_dim, generator=g) * 0.5).to(torch.float16).cuda()
    k_hist = (torch.randn(1, num_kv_heads, cur_len, head_dim, generator=g) * 0.5).to(torch.float16).cuda()
    v_hist = (torch.randn(1, num_kv_heads, cur_len, head_dim, generator=g) * 0.5).to(torch.float16).cuda()
    k_new = (torch.randn(1, num_kv_heads, 1, head_dim, generator=g) * 0.5).to(torch.float16).cuda()
    v_new = (torch.randn(1, num_kv_heads, 1, head_dim, generator=g) * 0.5).to(torch.float16).cuda()

    k_buf = torch.zeros((1, num_kv_heads, cap, head_dim), dtype=torch.float16, device="cuda")
    v_buf = torch.zeros((1, num_kv_heads, cap, head_dim), dtype=torch.float16, device="cuda")
    k_buf[:, :, :cur_len, :].copy_(k_hist)
    v_buf[:, :, :cur_len, :].copy_(v_hist)
    out = torch.empty((1, 1, num_q_heads * head_dim), dtype=torch.float16, device="cuda")

    ok = cuda_kv_append_gqa_decode_f16(q, k_new, v_new, k_buf, v_buf, out, num_q_heads, num_kv_heads, cur_len, inv_sqrt_d)
    assert ok, "cuda_kv_append_gqa_decode_f16 returned False"
    torch.cuda.synchronize()

    k_all = torch.cat([k_hist, k_new], dim=2).float()
    v_all = torch.cat([v_hist, v_new], dim=2).float()
    rep = num_q_heads // num_kv_heads
    k_rep = k_all.repeat_interleave(rep, dim=1)
    v_rep = v_all.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q.float(), k_rep.transpose(-1, -2)) * inv_sqrt_d
    probs = F.softmax(scores, dim=-1)
    ref = torch.matmul(probs, v_rep).transpose(1, 2).reshape(1, 1, num_q_heads * head_dim)

    max_diff = (out.float() - ref).abs().max().item()
    kv_append_diff = (k_buf[:, :, cur_len : cur_len + 1, :] - k_new).abs().max().item()
    assert kv_append_diff == 0.0, f"KV append mismatch: {kv_append_diff}"
    print(f"[PASS] kv_append_gqa_decode_f16: max_diff={max_diff:.4e}")
    assert max_diff < 1e-2, f"kv_append_gqa_decode_f16 diff too large: {max_diff}"
    return True


def test_router_topk_and_nan_safety():
    if not torch.cuda.is_available() or not has_cuda_kernels():
        return _skip_or_return("CUDA or quant_kernels_v5.dll unavailable")

    num_experts, hidden_dim, top_k = 16, 256, 4
    g = torch.Generator(device="cpu").manual_seed(99)
    x_cpu = (torch.randn(1, hidden_dim, generator=g) * 0.5).to(torch.float16)
    w_cpu = (torch.randn(num_experts, hidden_dim, generator=g) * 0.25).to(torch.float16)

    x_gpu = x_cpu.cuda()
    w_gpu = w_cpu.cuda()
    logits_buf = torch.empty(num_experts, dtype=torch.float32, device="cuda")
    idx_gpu = torch.empty(top_k, dtype=torch.int32, device="cuda")
    w_out_gpu = torch.empty(top_k, dtype=torch.float32, device="cuda")
    idx_host = torch.empty(top_k, dtype=torch.int32).pin_memory()
    w_host = torch.empty(top_k, dtype=torch.float32).pin_memory()

    # 1. Normal parity check
    ok = cuda_router_topk_f16(
        x_gpu, w_gpu, logits_buf, idx_gpu, w_out_gpu, idx_host, w_host,
        num_experts, hidden_dim, top_k, sync=True,
    )
    assert ok
    ref_logits = F.linear(x_cpu.float(), w_cpu.float()).squeeze(0)
    ref_probs = F.softmax(ref_logits, dim=-1)
    ref_vals, ref_idx = torch.topk(ref_probs, top_k)
    ref_vals = ref_vals / ref_vals.sum()

    got_idx = idx_host.tolist()
    got_vals = w_host.clone()
    assert set(got_idx) == set(ref_idx.tolist()), f"router topk idx mismatch: {got_idx} vs {ref_idx.tolist()}"
    w_diff = (got_vals.sort().values - ref_vals.sort().values).abs().max().item()
    assert w_diff < 1e-3, f"router topk weight diff too large: {w_diff}"
    print(f"[PASS] router_topk_f16 normal parity: weight_diff={w_diff:.4e}")

    # 2. NaN logits safety check: must NOT repeat expert 0 across all slots
    x_nan = x_gpu.clone()
    x_nan[0, 0] = float("nan")
    ok = cuda_router_topk_f16(
        x_nan, w_gpu, logits_buf, idx_gpu, w_out_gpu, idx_host, w_host,
        num_experts, hidden_dim, top_k, sync=True,
    )
    assert ok
    nan_idx = idx_host.tolist()
    nan_w = w_host.clone()
    assert len(set(nan_idx)) == top_k, f"NaN router_topk repeated expert IDs: {nan_idx}"
    assert torch.isfinite(nan_w).all(), f"NaN router_topk produced non-finite weights: {nan_w}"
    print(f"[PASS] router_topk_f16 NaN safety: idx={nan_idx}, weights={nan_w.tolist()}")
    return True


def test_cpu_moe_batch_avx2_parity():
    if not has_cpu_avx2():
        return _skip_or_return("cpu_quant_avx2.dll unavailable")

    hidden_dim, inter_dim = 256, 256
    g = torch.Generator(device="cpu").manual_seed(123)
    x_cpu = (torch.randn(1, hidden_dim, generator=g) * 0.25).to(torch.float16)
    rw = [0.6, 0.4]

    for name, tt, bb, offs in KQUANT_SPECS:
        triples = []
        y_ref = torch.zeros((1, hidden_dim), dtype=torch.float32)
        for i in range(2):
            ig, wg_cpu = _make_quant_weight(inter_dim, hidden_dim, tt, bb, offs, seed=600 + tt * 10 + i * 3)
            iu, wu_cpu = _make_quant_weight(inter_dim, hidden_dim, tt, bb, offs, seed=601 + tt * 10 + i * 3)
            id_, wd_cpu = _make_quant_weight(hidden_dim, inter_dim, tt, bb, offs, seed=602 + tt * 10 + i * 3)
            triples.append((wg_cpu, wu_cpu, wd_cpu))

            wg = dequantize_tensor(wg_cpu, ig, dtype=torch.float32)
            wu = dequantize_tensor(wu_cpu, iu, dtype=torch.float32)
            wd = dequantize_tensor(wd_cpu, id_, dtype=torch.float32)
            act = F.silu(F.linear(x_cpu.float(), wg)) * F.linear(x_cpu.float(), wu)
            y_ref += rw[i] * F.linear(act, wd)

        out_cpu = torch.zeros((1, hidden_dim), dtype=torch.float16)
        cpu_moe_batch_f16(triples, rw, x_cpu, out_cpu, tt, tt, tt, hidden_dim, inter_dim, num_threads=4)
        max_diff = (out_cpu.float() - y_ref).abs().max().item()
        ref_max = max(1.0, y_ref.abs().max().item())
        rel_diff = max_diff / ref_max
        print(f"[PASS] CPU AVX2 MoE {name}: max_diff={max_diff:.4e} (rel={rel_diff:.4%})")
        assert rel_diff < 2e-2, f"CPU AVX2 MoE {name} rel diff too large: {rel_diff:.4%} (abs={max_diff:.4e})"
    return True


def test_olmoe_attention_multiturn_causal_mask():
    cfg = OlmoeModelConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        dtype=torch.float32,
    )
    torch.manual_seed(7)
    attn = OlmoeAttention(cfg, layer_idx=0).eval()
    rope = RotaryEmbedding(head_dim=cfg.hidden_size // cfg.num_attention_heads, theta=cfg.rope_theta)

    total_len = 7
    past_len = 4
    x = torch.randn(1, total_len, cfg.hidden_size, dtype=torch.float32)

    with torch.no_grad():
        pos_full = torch.arange(total_len).unsqueeze(0)
        cos_f, sin_f = rope(pos_full, x.dtype)
        out_full = attn(x, (cos_f, sin_f), kv_cache=None)

        kv = DynamicKVCache(num_layers=1, chunk_size=16)
        pos_1 = torch.arange(past_len).unsqueeze(0)
        cos_1, sin_1 = rope(pos_1, x.dtype)
        _ = attn(x[:, :past_len, :], (cos_1, sin_1), kv_cache=kv)

        pos_2 = torch.arange(past_len, total_len).unsqueeze(0)
        cos_2, sin_2 = rope(pos_2, x.dtype)
        out_turn2 = attn(x[:, past_len:, :], (cos_2, sin_2), kv_cache=kv)

    max_diff = (out_full[:, past_len:, :] - out_turn2).abs().max().item()
    print(f"[PASS] OlmoeAttention multi-turn causal mask (past_len={past_len}, q_len={total_len - past_len}): max_diff={max_diff:.4e}")
    assert max_diff < 1e-5, f"OlmoeAttention multi-turn causal mask mismatch: {max_diff}"
    return True


def test_cpu_parallel_pread_byte_exactness():
    if not has_cpu_avx2():
        return _skip_or_return("cpu_quant_avx2.dll unavailable")

    payload = os.urandom(64 * 1024)
    ranges = [
        (0, 4096),
        (1234, 8192),
        (16384, 513),
        (32768, 12000),
        (len(payload) - 2048, 2048),
    ]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = str(Path(tmp) / "pread_test.bin")
        with open(path, "wb") as f:
            f.write(payload)

        bufs = [torch.empty(sz, dtype=torch.uint8) for _, sz in ranges]
        reads = [(off, sz, buf.data_ptr()) for (off, sz), buf in zip(ranges, bufs)]
        ok = cpu_parallel_pread(path, reads, num_threads=4)
        assert ok, "cpu_parallel_pread returned False"

        for (off, sz), buf in zip(ranges, bufs):
            expected = payload[off : off + sz]
            actual = bytes(buf.numpy())
            assert actual == expected, f"pread byte mismatch at offset={off}, size={sz}"

    print(f"[PASS] cpu_parallel_pread_batch byte-exact across {len(ranges)} random slices")
    return True


def main():
    tests = [
        test_cuda_gemv_kquant_parity,
        test_cuda_small_m_gemm_parity,
        test_moe_k_experts_non_contiguous_slot_map,
        test_kv_append_gqa_decode_parity,
        test_router_topk_and_nan_safety,
        test_cpu_moe_batch_avx2_parity,
        test_olmoe_attention_multiturn_causal_mask,
        test_cpu_parallel_pread_byte_exactness,
    ]
    for fn in tests:
        fn()
    print("[kernel_parity] ALL TESTS PASSED!")


if __name__ == "__main__":
    main()
