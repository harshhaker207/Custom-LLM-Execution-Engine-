"""
Real LLM CLI Runner for the 3-Tier Predictive MoE Engine.
Runs allenai/OLMoE-1B-7B-0125-Instruct (6.9B params / 12.9 GB / 1,024 experts)
on consumer GPUs (e.g., 8 GB RTX 4060) via Hot VRAM <-> Warm RAM <-> Cold SSD tiering.
"""

import argparse
import sys
import time
import torch

from engine.hf_loader import DEFAULT_MODEL_ID, load_tiered_olmoe
from engine.shared_utils import StreamingTextDecoder


def format_olmoe_chat(prompt: str, system_prompt: str = "You are a helpful AI assistant.") -> str:
    return (
        f"<|system|>\n{system_prompt}\n"
        f"<|user|>\n{prompt}\n"
        f"<|assistant|>\n"
    )


def print_telemetry(store, decode_tokens: int, prefill_ms: float, decode_ms: float):
    mem = store.get_memory_summary()
    stats = store.stats
    total_accesses = stats["hot_hits"] + stats["warm_hits"] + stats["cold_misses"]
    hot_pct = (stats["hot_hits"] / total_accesses * 100.0) if total_accesses else 0.0
    warm_pct = (stats["warm_hits"] / total_accesses * 100.0) if total_accesses else 0.0
    cold_pct = (stats["cold_misses"] / total_accesses * 100.0) if total_accesses else 0.0
    tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0

    vram_alloc_gb = (torch.cuda.memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    vram_peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    print("\n" + "-" * 72)
    print(f"[Telemetry] Prefill: {prefill_ms:.1f} ms | Decode: {tps:.2f} tok/s ({decode_tokens} tokens)")
    if torch.cuda.is_available():
        print(f"[GPU VRAM]  Allocated: {vram_alloc_gb:.2f} GB | Peak: {vram_peak_gb:.2f} GB (vs 12.89 GB full model!)")
    print(
        f"[3-Tier]    Hot VRAM: {mem['hot_count']}/{mem['total_experts']} ({mem['hot_vram_mb']:.0f} MB) | "
        f"Warm RAM: {mem['warm_count']} ({mem['warm_ram_mb']:.0f} MB) | "
        f"Cold SSD: {mem['cold_count']} ({mem['cold_ssd_mb']:.0f} MB)"
    )
    print(
        f"[Cache]     Hot Hit: {hot_pct:.1f}% ({stats['hot_hits']}) | "
        f"Warm Swap: {warm_pct:.1f}% ({stats['warm_hits']}) | "
        f"Cold Miss: {cold_pct:.1f}% ({stats['cold_misses']}) | "
        f"Lookahead Prefetch Hits: {stats['prefetch_hits']}"
    )
    print("-" * 72)


def run_prompt(model, store, tokenizer, model_cfg, prompt: str, max_tokens: int, temperature: float):
    store.reset_stats()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    formatted = format_olmoe_chat(prompt)
    encoding = tokenizer.encode(formatted)
    input_ids = encoding.ids

    # Resolve EOS token ids
    eos_ids = {model_cfg.eos_token_id}
    endoftext_id = tokenizer.token_to_id("<|endoftext|>")
    if endoftext_id is not None:
        eos_ids.add(endoftext_id)

    print("\nAssistant: ", end="", flush=True)
    decoder = StreamingTextDecoder(tokenizer)
    full_parts = []
    prefill_ms = 0.0
    decode_ms = 0.0
    decode_tokens = 0

    for tok_id, step_info in model.stream_generate(
        input_ids=input_ids,
        max_new_tokens=max_tokens,
        temperature=temperature,
        eos_token_ids=list(eos_ids),
    ):
        if step_info["phase"] == "prefill":
            prefill_ms = step_info["step_ms"]
        else:
            decode_ms += step_info["step_ms"]
            decode_tokens += 1

        delta = decoder.push(tok_id)
        if delta:
            print(delta, end="", flush=True)
            full_parts.append(delta)
            tail_check = "".join(full_parts[-8:])
            # Safety stop if chat turn marker appears
            if "<|user|>" in tail_check or "<|endoftext|>" in tail_check:
                break

    tail = decoder.flush()
    if tail:
        print(tail, end="", flush=True)

    print()
    print_telemetry(store, decode_tokens, prefill_ms, decode_ms)


def main():
    parser = argparse.ArgumentParser(description="Run Real MoE LLM on 3-Tier Memory Engine")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help="HuggingFace OLMoE model ID")
    parser.add_argument("--hot-experts", type=int, default=256, help="Max experts in GPU VRAM (~12 MB each)")
    parser.add_argument("--warm-experts", type=int, default=192, help="Max experts in Pinned Host RAM (~12 MB each)")
    parser.add_argument("--max-tokens", type=int, default=120, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--prompt", type=str, default=None, help="Run a single prompt and exit")
    args = parser.parse_args()

    print("=" * 72)
    print(" 3-TIER MoE LLM ENGINE (VRAM <-> Host RAM <-> NVMe SSD)")
    print("=" * 72)

    model, store, tokenizer, model_cfg = load_tiered_olmoe(
        model_id=args.model,
        hot_capacity=args.hot_experts,
        warm_capacity=args.warm_experts,
    )

    mem = store.get_memory_summary()
    print(f"\n[Ready] Model loaded! Total experts: {mem['total_experts']} ({mem['total_experts_mb']/1024:.2f} GB)")
    print(f"[Ready] Offloading {mem['vram_offload_pct']:.1f}% of expert weights out of VRAM!\n")

    if args.prompt:
        run_prompt(model, store, tokenizer, model_cfg, args.prompt, args.max_tokens, args.temperature)
        return

    print("Interactive Chat Mode (type 'exit' or 'quit' to stop)")
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        run_prompt(model, store, tokenizer, model_cfg, user_input, args.max_tokens, args.temperature)


if __name__ == "__main__":
    main()
