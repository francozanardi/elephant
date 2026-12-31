---
language:
- en
license: apache-2.0
library_name: transformers
tags:
- long-context
- 1m-context
- kv-cache-compression
- deep-kv-share
- structured-extraction
- onnx
- webgpu
- custom_code
pipeline_tag: text-generation
---

# Elephant-1 (123.5M)

A 123.5M-parameter hybrid language model where a single shared `1×128` global KV head (`512 bytes/token` in `bf16`) sustains retrieval up to 1,048,576 tokens on an 8B-token pre-training budget.

- **Parameters:** `123.5M` total (`~85M` non-embedding, GPT-2 BPE vocab `50,257`)
- **Pre-training budget:** `8.0B` tokens (+ `~150M` tokens synthetic KV/extraction SFT, `0%` RULER templates)
- **Growing KV cache:** `512 bytes/token` in `bf16` (`513.1 MiB` total measured at 1,048,576 tokens on CUDA; `1,024 B/tok` in `fp32` on CPU/browser)
- **Validated context window:** `1,048,576` tokens (`100.0%` `niah_single_1`, `95.0%` `niah_single_2`, `95.0%` `niah_multikey_1`, `62.5%` `niah_multivalue` → `88.12%` 4-NIAH avg at 1M, `N=20`)
- **Official NVIDIA RULER (13 tasks, `lm-eval 0.4.13`):** `63.75%` @ 4k / `61.84%` @ 16k (`25.65%` / `21.99%` pre-SFT Base)
- **Requirements:** `transformers>=5.0.0`, `torch>=2.5.0`, `safetensors`
- **Code, Technical Report & Raw Benchmarks:** [github.com/francozanardi/elephant](https://github.com/francozanardi/elephant)
- **Live Browser Demo (WebGPU + CPU fallback):** [francozanardi.github.io/elephant](https://francozanardi.github.io/elephant/)
- **License:** Apache 2.0

## Quickstart (PyTorch / Transformers)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "francozanardi/elephant-1-123m"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(
    repo, dtype=torch.bfloat16, trust_remote_code=True
).cuda().eval()

prompt = "The special magic number for silver-elephant is 7391824. What is the magic number for silver-elephant? It is"
ids = tok(prompt, return_tensors="pt").input_ids.cuda()

# Built-in chunked prefill + automatic HyPE scaling (>32k) + KV cache telemetry
out_ids, stats = model.generate_long(ids, max_new_tokens=32, chunk_size=16384)
print(tok.decode(out_ids[0, ids.size(1):], skip_special_tokens=True))
print(stats)  # {'prompt_tokens': ..., 'kv_cache_mib': ..., 'kv_bytes_per_token': ...}
```

## Browser / ONNX Weights Included

This repository ships parity-verified ONNX exports in `onnx/`:
- `onnx/elephant1_q8.onnx` (`168.5 MB`, INT8 dynamic quantized — fast browser download, WebGPU + WASM CPU)
- `onnx/elephant1_fp16.onnx` (`309.4 MB`, FP16 weights + FP32 norm/RoPE/HyPE — exact numerical parity)

The ONNX step graph exposes a **single growing global KV pair** (`past_k_gl`, `past_v_gl` of shape `[1, 1, P, 128]`) plus fixed `O(1)` buffers for `SW(256)` and `MC(4)`.

## Architecture Summary (Deep KV-Share Hybrid)

12 layers (`d=768`, `6` Q heads × `128`):
```
L00 SW(256) | L01 MC(4) | L02 SW(256) | L03 MLP | L04 SW(256) | L05 MC(4)
L06 GL_WRITE (1x128 NoPE -> Slot A) | L07 MLP | L08 GL_READ (<- Slot A)
L09 SW(256) | L10 SW(256) | L11 GL_READ (<- Slot A)
```
Only layer `L06` writes a single `1×128` NoPE KV head (`512 B/tok` in `bf16`); layers `L08` and `L11` read that exact same cache (**Deep KV-Share**). Above `32k` tokens, logarithmic query scaling (**HyPE**, `beta=0.30`, `base_len=16384`) prevents softmax entropy dilution without extra parameters.

## Benchmarks (All Measured on `lm-eval 0.4.13`)

### 1. Extrapolation Curve (`4k → 1,048,576` Tokens)

All runs up to `32k` use `β = 0`; all lengths from `64k` through `1M` use the same fixed `HyPE` setting (`β = 0.30, base_len = 16,384`, the model default).

| Length | `N`/task | `s1` | `s2` | `mk1` | `mv` | **4-NIAH Avg** | **KV Cache** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `4k` | 100 | 100.0% | 100.0% | 94.0% | 64.75% | **89.69%** | 2.0 MiB |
| `16k` | 100 | 100.0% | 100.0% | 97.0% | 61.50% | **89.63%** | 8.0 MiB |
| `32k` | 50 | 96.0% | 94.0% | 90.0% | 57.00% | **84.25%** | 16.0 MiB |
| `64k` | 50 | 94.0% | 94.0% | 94.0% | 59.50% | **85.38%** | 32.0 MiB |
| `128k` | 50 | 94.0% | 98.0% | 92.0% | 62.50% | **86.62%** | 64.0 MiB |
| `256k` | 30 | 96.7% | 96.7% | 100.0% | 63.33% | **89.17%** | 128.0 MiB |
| `512k` | 20 | 100.0% | 95.0% | 95.0% | 61.25% | **87.81%** | 256.0 MiB |
| **`1M` (`1,048,576`)** | **20** | **100.0%** | **95.0%** | **95.0%** | **62.50%** | **88.12%** | **513.1 MiB** |

### 2. Apples-to-Apples vs. 2025/2026 Small OSS Models

| Model | Params | Pretrain | `6-BM` Lang | RULER 13/13 `@4k` | RULER 13/13 `@16k` | RULER 4-NIAH `@128k` | Doc→JSON `@128k` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Elephant-1** | **123.5M** | **8B** | 42.42% | **63.75%** | **61.84%** | **86.62%** | **34.2% free / 59.7% XGR** |
| `SmolLM2-135M` *(+Same SFT)* | 134.5M | 2T *(250×)* | 50.32% | 56.85% *(mk3: 18%)* | 0.0% *(>8k)* | OOC | OOC *(47.3% @ 8k)* |
| `SmolLM2-135M` *(Base)* | 134.5M | 2T *(250×)* | 50.05% | 38.86% | OOC (>8k) | OOC | — |
| `LFM2.5-350M` | 354.5M | 28T *(3,500×)* | 47.84% | 56.52% | 51.24% | OOC (>32k) | OOC *(8.8% @ 8k)* |
| `Qwen3.5-0.8B` *(Base/Chat)* | 853.0M | >36T *(>4,500×)* | **58.11%** | **84.88%** | **75.48%** | 84.38% | 24.9% |

## Honest Limitations

- **Not a general chatbot:** Trained on only `8B` tokens (`123.5M` params), Elephant-1 is designed for **long-context memory, retrieval, and schema-guided structured extraction** — not open-ended world knowledge (`MMLU-Pro`/`GSM8K`).
- **Hard reasoning & multi-hop RULER tasks:** On `ruler_vt` (variable tracking, `3.0%`) and long-context multi-hop QA (`14–22%`), model scale and pre-training token count remain the primary bottleneck.
- **Short complex JSON schemas:** Without grammar constraints on deeply nested zero-shot schemas (`$defs/$ref`), much larger models (`Qwen3.5-0.8B`, `LFM2.5-350M`) win at short lengths; Elephant-1 pulls ahead at **`32k–128k`**, especially paired with `XGrammar`.
