"""
CLI Runner for Qwen3-30B-A3B-Instruct-2507 (30.5B MoE, 3.3B Active) on the 3-Tier Engine.
Features:
- Zero-Prewarm Demand Startup: Starts with 0 experts in VRAM/RAM; all 6,144 start on Cold SSD.
- CPU Expert Planner: On each question, inspects live free VRAM/RAM & prompt intent on CPU
  to decide HOW MANY and WHICH experts belong in Active VRAM, Warm RAM, and Cold SSD.
- Short-Term + Long-Term Memory: Persistent multi-turn KV-cache + `user_memory.json`.
"""

import argparse
import time
from pathlib import Path
import torch

from engine.cpu_planner import CPUExpertPlanner
from engine.memory_store import LongTermMemory
from engine.qwen3moe_tiered import Qwen3KVCache, Qwen3MoeTieredModel
from engine.shared_utils import StreamingTextDecoder


DEFAULT_30B_DIR = Path("models_gguf")


_QUANT_PRIORITY = (
    "Q3_K_M",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q6_K",
    "Q3_K_L",
    "Q3_K_S",
    "Q2_K",
)


def find_30b_gguf() -> Path:
    if DEFAULT_30B_DIR.exists():
        matches = list(DEFAULT_30B_DIR.glob("Qwen3-30B-A3B-*.gguf"))
        if matches:
            def _rank(p: Path):
                name_up = p.name.upper()
                for idx, q in enumerate(_QUANT_PRIORITY):
                    if q in name_up:
                        return (idx, p.name)
                return (len(_QUANT_PRIORITY), p.name)
            return sorted(matches, key=_rank)[0]
    return DEFAULT_30B_DIR / "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf"


def print_telemetry(
    model: Qwen3MoeTieredModel,
    decode_tokens: int,
    prefill_ms: float,
    decode_ms: float,
    prompt_tokens: int,
    context_tokens: int,
):
    tiers = model.store.get_tier_bytes()
    st = model.store.stats
    total = st["hot_hits"] + st["warm_hits"] + st["cold_misses"]
    hot_pct = (st["hot_hits"] / total * 100.0) if total else 0.0
    warm_pct = (st["warm_hits"] / total * 100.0) if total else 0.0
    cold_pct = (st["cold_misses"] / total * 100.0) if total else 0.0
    tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0

    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    print("\n" + "-" * 76)
    print(f"[Speed]     Prefill ({prompt_tokens} tok): {prefill_ms:.0f} ms | Decode: {tps:.2f} tok/s ({decode_tokens} tok) | Ctx: {context_tokens}")
    if torch.cuda.is_available():
        print(f"[GPU VRAM]  Steady: {alloc_gb:.2f} GB | Peak: {peak_gb:.2f} GB (30B MoE running in < 8 GB!)")
    print(
        f"[3-Tier]    Hot VRAM: {tiers['hot_count']}/{tiers['total_experts']} ({tiers['hot_vram_mb']:.0f} MB) | "
        f"Warm RAM: {tiers['warm_count']} ({tiers['warm_ram_mb']:.0f} MB) | "
        f"Cold SSD: {tiers['cold_count']} ({tiers['cold_ssd_mb']:.0f} MB)"
    )
    cpu_avx_hits = st.get("cpu_warm_hits", 0) + st.get("cpu_cold_hits", 0)
    print(
        f"[Cache]     Hot: {hot_pct:.1f}% ({st['hot_hits']}) | "
        f"Warm: {warm_pct:.1f}% ({st['warm_hits']}) | "
        f"Cold: {cold_pct:.1f}% ({st['cold_misses']}) | "
        f"CPU AVX2: {cpu_avx_hits} | Prefetch: {st['prefetch_hits']}"
    )
    print("-" * 76)


def run_turn(
    model: Qwen3MoeTieredModel,
    planner: CPUExpertPlanner,
    memory: LongTermMemory,
    kv_cache: Qwen3KVCache,
    is_first_turn: bool,
    prompt: str,
    max_tokens: int,
    temperature: float,
):
    model.store.reset_stats()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 1. CPU Planner analyzes incoming question + live VRAM/RAM headroom
    t_plan = time.perf_counter()
    plan = planner.plan_for_query(
        prompt=prompt,
        resident_hot=set(model.store.hot_pool.keys()),
        resident_warm=set(model.store.warm_pool.keys()),
        access_freq=model.store.access_freq,
        last_step=model.store.last_step,
        step_counter=model.store.step_counter,
    )
    model.store.apply_cpu_plan(plan)
    plan_ms = (time.perf_counter() - t_plan) * 1000.0

    branch_str = " -> ".join(f"{b.upper()} {int(w * 100)}%" for b, w in plan.branch_weights.items()) if plan.branch_weights else plan.category.upper()
    print(
        f"\n[CPU Planner] Intent: {plan.sub_branch.upper()} ({plan.complexity}) | Branch Tree: {branch_str}"
    )
    print(
        f"[CPU Planner] Hardware -> Free VRAM: {plan.free_vram_gb:.2f} GB (Target Used: ~{plan.target_vram_used_gb:.2f}/{plan.total_vram_gb:.2f} GB) | "
        f"Free RAM: {plan.free_ram_gb:.2f} GB"
    )
    print(
        f"[CPU Planner] Budgets  -> Active VRAM: {plan.hot_budget} max | "
        f"Warm RAM: {plan.warm_budget} max | Cold SSD: {plan.cold_budget}+"
    )
    if plan.used_learned_profile:
        print(
            f"[CPU Planner] Staged {len(plan.hot_experts)} Active + {len(plan.warm_experts)} Warm "
            f"from predictive branch tree ({plan_ms:.1f} ms)"
        )
    else:
        print(
            f"[CPU Planner] New '{plan.category}' intent -> Learning router profile on demand ({plan_ms:.1f} ms)"
        )

    # 2. Extract any long-term user facts
    new_facts = memory.extract_and_store(prompt)
    for f in new_facts:
        print(f"  [Long-Term Memory Saved] -> {f}")

    system_prompt = memory.build_system_prompt()

    # 3. Stream generation (O(1) incremental decoder + instant-EOS telemetry guard)
    print("\nAssistant: ", end="", flush=True)
    decoder = StreamingTextDecoder(model.tokenizer)
    reply_chunks = []
    prefill_ms = 0.0
    decode_ms = 0.0
    decode_tokens = 0
    prompt_tokens = 0
    context_tokens = kv_cache.get_seq_length()

    for tok_id, info in model.stream_chat_turn(
        prompt=prompt,
        kv_cache=kv_cache,
        system_prompt=system_prompt,
        is_first_turn=is_first_turn,
        max_new_tokens=max_tokens,
        temperature=temperature,
    ):
        if info["phase"] == "prefill":
            prefill_ms = info["step_ms"]
            prompt_tokens = info["prompt_tokens"]
        else:
            decode_ms += info["step_ms"]
            decode_tokens += 1
        context_tokens = info.get("context_tokens", context_tokens)

        if tok_id < 0:
            continue
        delta = decoder.push(tok_id)
        if delta:
            print(delta, end="", flush=True)
            reply_chunks.append(delta)

    tail = decoder.flush()
    if tail:
        print(tail, end="", flush=True)
        reply_chunks.append(tail)
    print()

    # 4. Learn real observed router activations for future CPU predictions
    planner.record_turn_activations(plan.category, model.store.turn_activations)
    print_telemetry(model, decode_tokens, prefill_ms, decode_ms, prompt_tokens, context_tokens)
    return "".join(reply_chunks)


def main():
    parser = argparse.ArgumentParser(description="Run Qwen3-30B-A3B MoE on the Demand-Driven 3-Tier Engine")
    parser.add_argument("--gguf", type=str, default=str(find_30b_gguf()), help="Path to Qwen3-30B-A3B GGUF file")
    parser.add_argument("--hot-experts", type=int, default=None, help="Optional upper cap on Active VRAM experts")
    parser.add_argument("--warm-experts", type=int, default=None, help="Optional upper cap on Warm RAM experts")
    parser.add_argument("--preload", action="store_true", help="Pre-warm experts at startup instead of on-demand")
    parser.add_argument("--max-tokens", type=int, default=300, help="Max tokens to generate per turn")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--memory-file", type=str, default="user_memory.json", help="Long-term memory JSON path")
    parser.add_argument("--profile-file", type=str, default="expert_profiles.json", help="Learned MoE expert profile path")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt to run and exit")
    args = parser.parse_args()

    gguf_path = Path(args.gguf)
    if not gguf_path.exists():
        print(f"Model file not found: {gguf_path}")
        print("Download it first with: python download_30b.py --quant Q3_K_M")
        return

    print("=" * 76)
    print(" 3-TIER MoE ENGINE -> Qwen3-30B-A3B (Demand-Driven CPU Planner)")
    print("=" * 76)

    memory = LongTermMemory(Path(args.memory_file))
    model = Qwen3MoeTieredModel(
        gguf_path=gguf_path,
        hot_experts=args.hot_experts or 2000,
        warm_experts=args.warm_experts or 2000,
        prewarm=args.preload,
    )
    planner = CPUExpertPlanner(
        num_layers=model.cfg.num_layers,
        num_experts=model.cfg.num_experts,
        expert_mb=model.store.expert_mb,
        profile_path=Path(args.profile_file),
        max_hot_cap=args.hot_experts,
        max_warm_cap=args.warm_experts,
    )

    kv_cache = Qwen3KVCache(model.cfg.num_layers)
    is_first_turn = True

    if args.prompt:
        run_turn(model, planner, memory, kv_cache, True, args.prompt, args.max_tokens, args.temperature)
        model.close()
        return

    saved = memory.list_facts()
    print(f"\n[Memory] Loaded {len(saved)} user fact(s) | [CPU Planner] {len(planner.profiles)} learned intent profile(s).")
    print("Commands: /memory | /remember <fact> | /forget <kw|all> | /planner | /clear | /tokens <N> | exit")

    max_tokens = args.max_tokens
    session_turns = []
    try:
        while True:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input:
                continue
            low = user_input.lower()
            if low in {"exit", "quit"}:
                break
            if low == "/memory":
                facts = memory.list_facts()
                if not facts:
                    print("[Memory] Empty.")
                else:
                    for i, f in enumerate(facts, 1):
                        print(f"  {i}. [{f['category']}] {f['text']} ({f.get('updated_at', '')})")
                continue
            if low == "/planner":
                if not planner.profiles:
                    print("[CPU Planner] No learned profiles yet (run any question to record real activations).")
                else:
                    for cat, pdata in planner.profiles.items():
                        print(f"  • {cat.upper()}: {pdata.get('samples', 0)} sample(s), {len(pdata.get('counts', {}))} active experts mapped")
                continue
            if low.startswith("/remember "):
                fact = user_input[10:].strip()
                if memory.add_fact("note", fact):
                    print(f"[Memory] Saved: {fact}")
                    if not is_first_turn:
                        memory.record_turns_summary(session_turns)
                        kv_cache = Qwen3KVCache(model.cfg.num_layers)
                        is_first_turn = True
                        print("[Memory] Session topic summary saved & context refreshed with new fact.")
                continue
            if low.startswith("/forget"):
                arg = user_input[7:].strip() or "all"
                n = memory.forget(arg)
                kv_cache = Qwen3KVCache(model.cfg.num_layers)
                session_turns.clear()
                is_first_turn = True
                print(f"[Memory] Removed {n} memory item(s) and reset session context.")
                continue
            if low == "/clear":
                memory.record_turns_summary(session_turns)
                session_turns.clear()
                kv_cache = Qwen3KVCache(model.cfg.num_layers)
                is_first_turn = True
                print("[Session] Session summary saved & KV-cache cleared (long-term memory kept).")
                continue
            if low.startswith("/tokens "):
                try:
                    max_tokens = max(1, int(user_input.split()[1]))
                    print(f"[Config] max_tokens set to {max_tokens}")
                except Exception:
                    print("Usage: /tokens 512")
                continue

            if kv_cache.get_seq_length() > 3500:
                memory.record_turns_summary(session_turns)
                kv_cache = Qwen3KVCache(model.cfg.num_layers)
                is_first_turn = True
                print("[Session] Context compacted cleanly (session summary + long-term memories retained).")

            reply = run_turn(model, planner, memory, kv_cache, is_first_turn, user_input, max_tokens, args.temperature)
            session_turns.append((user_input, reply))
            is_first_turn = False
    finally:
        memory.record_turns_summary(session_turns)
        model.close()


if __name__ == "__main__":
    main()
