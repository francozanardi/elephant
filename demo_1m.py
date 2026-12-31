#!/usr/bin/env python3
"""
Elephant-1 (123.5M) — 1-Command Long-Context Demo (up to 1,048,576 tokens in ~513 MiB KV cache!).

Runs on any CUDA GPU with >= 4 GB VRAM (or Apple MPS / CPU for shorter contexts).
Examples:
  python demo_1m.py --seq-len 65536
  python demo_1m.py --seq-len 1048576 --chunk-size 16384
  python demo_1m.py --mode json
  python demo_1m.py --model ./hf_model --seq-len 65536
"""

from __future__ import annotations

import argparse
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


FILLER_SENTENCE = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


def build_niah_prompt(tok, target_tokens: int, needle_depth: float = 0.42, seed: int = 42) -> tuple[str, str, str]:
    rng = random.Random(seed)
    key = "silver-elephant"
    magic_num = str(rng.randint(1_000_000, 9_999_999))
    needle = f"One of the special magic numbers for {key} is: {magic_num}."
    header = "A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you about the magic number afterwards.\n"
    footer = (
        f"\nWhat is the special magic number for {key} mentioned in the provided text? "
        f"The special magic number for {key} mentioned in the provided text is"
    )
    unit_toks = len(tok.encode(FILLER_SENTENCE, add_special_tokens=False))
    overhead = len(tok.encode(header + needle + footer, add_special_tokens=False)) + 16
    n_units = max(10, (target_tokens - overhead) // unit_toks)
    cut = int(n_units * needle_depth)
    body = (FILLER_SENTENCE * cut) + needle + " " + (FILLER_SENTENCE * (n_units - cut))
    return header + body + footer, key, magic_num


def build_doc_json_prompt() -> str:
    doc = (
        "INCIDENT REPORT #INC-2026-4812\n"
        "Reported: 2026-11-18 | Severity: High | Owner: Elena Morales\n"
        "Service: Billing Webhook Worker (v3.14) | Region: eu-central-1\n"
        "Summary: Elevated 504 gateway timeouts following TLS certificate rotation. "
        "Mitigated in 19 minutes by rolling back proxy config.\n"
    )
    schema = (
        '{"type":"object","properties":{'
        '"incident_id":{"type":"string"},'
        '"reported_date":{"type":"string"},'
        '"severity":{"type":"string"},'
        '"owner":{"type":"string"},'
        '"service":{"type":"string"},'
        '"region":{"type":"string"},'
        '"mitigation_minutes":{"type":"integer"}'
        '},"required":["incident_id","reported_date","severity","owner","service","region","mitigation_minutes"]}'
    )
    return (
        "Extract structured information from the document below according to the JSON Schema. "
        "Return only a single valid JSON object matching the schema, using null or [] for missing fields.\n\n"
        f"<document>\n{doc.strip()}\n</document>\n\n"
        f"<schema>\n{schema}\n</schema>\n\n"
        "JSON:\n"
    )


def main():
    ap = argparse.ArgumentParser(description="Elephant-1 (123.5M) 1M-Token Context Demo")
    ap.add_argument("--model", type=str, default="francozanardi/elephant-1-123m", help="Local path or Hugging Face repo ID")
    ap.add_argument("--mode", choices=["niah", "json"], default="niah")
    ap.add_argument("--seq-len", type=int, default=65536, help="Target prompt tokens for NIAH (up to 1048576)")
    ap.add_argument("--depth", type=float, default=0.42, help="Relative needle depth in [0.05, 0.95]")
    ap.add_argument("--chunk-size", type=int, default=16384, help="Prefill chunk size (lower = less peak VRAM)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dtype = torch.bfloat16 if (args.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"🐘 Loading Elephant-1 from {args.model} on {args.device} ({dtype})...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, trust_remote_code=True).to(args.device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"   Loaded {n_params:.1f}M params in {time.perf_counter() - t0:.2f}s")

    if args.mode == "niah":
        prompt, key, expected = build_niah_prompt(tok, args.seq_len, args.depth)
        max_new = 16
        print(f"🔎 NIAH: target={args.seq_len:,} tokens | depth={args.depth:.0%} | key={key!r} | expected={expected!r}")
    else:
        prompt = build_doc_json_prompt()
        expected = None
        max_new = 160
        print("🔎 Doc -> JSON extraction demo:")

    ids = tok.encode(prompt, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=args.device)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)

    out_ids, stats = model.generate_long(inp, max_new_tokens=max_new, chunk_size=args.chunk_size)
    answer = tok.decode(out_ids[0, len(ids) :].tolist(), skip_special_tokens=True).strip()

    peak_vram = (
        f"{torch.cuda.max_memory_allocated(args.device) / (1024**3):.2f} GB"
        if args.device.startswith("cuda")
        else "N/A (CPU)"
    )
    print("\n================ RESULTS ================")
    print(f"Prompt tokens      : {stats['prompt_tokens']:,}")
    print(f"KV cache total     : {stats['kv_cache_mib']:.2f} MiB ({stats['kv_bytes_per_token']:.1f} bytes/token)")
    print(f"Peak VRAM          : {peak_vram}")
    print(f"Prefill time       : {stats['prefill_sec']:.2f} s ({stats['prompt_tokens'] / max(1e-6, stats['prefill_sec']):,.0f} tok/s)")
    print(f"Decode speed       : {stats['decode_tok_s']:.1f} tok/s ({stats['generated_tokens']} tokens)")
    print(f"Model output       : {answer!r}")
    if expected is not None:
        ok = expected in answer
        print(f"Exact needle match : {'✅ PASS' if ok else '❌ FAIL'} (expected {expected!r})")


if __name__ == "__main__":
    main()
