# 🐘 Elephant-1

**A 123M-parameter language model with a 1M-token context window, 100% Single-NIAH (88.1% 4-NIAH), and 512 bytes of KV cache per token — trained from scratch on just 8B tokens.**

[![Live Browser Demo](https://img.shields.io/badge/Demo-Try_in_Browser_(WebGPU%2FCPU)-0f766e.svg)](https://francozanardi.github.io/elephant/)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97_Weights-francozanardi%2Felephant--1--123m-4f46e5.svg)](https://huggingface.co/francozanardi/elephant-1-123m)
[![Technical Report](https://img.shields.io/badge/Read-BLOG__POST.md-334155.svg)](BLOG_POST.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-teal.svg)](https://opensource.org/licenses/Apache-2.0)

> **TL;DR:** Elephant-1 (`123.5M` params) uses a Deep KV-Share hybrid architecture (building on Cross-Layer Attention / YOCO) that shares **one single `1×128` NoPE KV head** across its 3 global attention layers (`512 bytes/token` in `bf16` = **`513.1 MiB` total KV cache at `1,048,576` tokens**). Trained from scratch on **`8B` tokens** + clean SFT (Onset Reweighting + Hard-Distractor Unlikelihood, **0% RULER templates**), it achieves **`100%` Single-NIAH and `88.1%` 4-NIAH at 1M tokens**, **`63.8%` / `61.8%` on full 13/13 official NVIDIA RULER (`@4k/@16k`)**, and outperforms `LFM2.5-350M` (`@8k–32k`) and `Qwen3.5-0.8B` (`@64k–128k` on LiquidAI, even without grammar constraints) on long-context Doc→JSON extraction.

<p align="center">
  <img src="figures/fig2_extrapolation_1m.png" alt="Elephant-1 Flat Extrapolation from 4k to 1M Tokens" width="92%">
</p>

---

## Highlights

- **512 bytes/token growing KV cache:** `24×–64×` smaller than standard small GQA/hybrid Transformers (`513.1 MiB` measured at `1,048,576` tokens vs. `12 GiB` for `Qwen3.5-0.8B` / `LFM2.5-350M` and `32 GiB` for `Llama-3.2-1B`).
- **Flat zero-shot extrapolation (`4k → 1M`):** `89.69% @ 4k` → `88.12% @ 1,048,576` (`s1=100.0%`, `s2=95.0%`, `mk1=95.0%`, `mv=62.5%`, `N=20` official NVIDIA RULER) — `-1.57 pp` over a `256×` context expansion, trained up to `64k` max.
- **Tiny pre-training budget (`8B` tokens):** `250×` fewer tokens than `SmolLM2-135M` (`2T`), `3,500×` fewer than `LFM2.5-350M` (`28T`), and `>4,500×` fewer than `Qwen3.5-0.8B` (`>36T`).
- **Real long-context Doc→JSON extraction:** Outperforms `LFM2.5-350M` from `8k` onward and beats `Qwen3.5-0.8B` (`6.9×` larger) on `LiquidAI/structured-extraction` at `64k` (`49.6%` vs `26.6%`) and `128k` (`34.2%` vs `24.9%`) even **without** grammar constraints (`59.7%` with `XGrammar`), while matching unconstrained Qwen at `32k–64k` on a neutral OOD benchmark with `XGrammar`.
- **Runs anywhere — including 100% client-side in your browser:** Includes Hugging Face `safetensors` (`235.6 MB`), a 1-command `1M`-token script (`demo_1m.py`), and parity-verified ONNX exports (`q8` `168.5 MB` / `fp16` `309.4 MB`) with a **WebGPU + automatic CPU (WASM) fallback** browser demo (`demo_web/`).

---

## Try It in 60 Seconds

### Option 1: 1M-Token Local / Colab GPU Demo (`>= 4 GB` VRAM)
```bash
pip install torch transformers safetensors
python demo_1m.py --seq-len 1048576 --chunk-size 16384
# Or structured Doc -> JSON extraction:
python demo_1m.py --mode json
```
*(Automatically downloads `francozanardi/elephant-1-123m` from Hugging Face Hub; pass `--model ./hf_model` to load local weights.)*

### Option 2: 100% Client-Side Browser Demo (WebGPU + CPU/WASM Fallback)
👉 **Try it live right now:** **[https://francozanardi.github.io/elephant/](https://francozanardi.github.io/elephant/)** (streams ONNX weights directly from [`francozanardi/elephant-1-123m`](https://huggingface.co/francozanardi/elephant-1-123m) into your browser — zero server calls).

Or run locally:
```bash
cd demo_web
python3 -m http.server 8000
# Open http://localhost:8000 — choose WebGPU or CPU (WASM), or Auto fallback!
```

---

## Architecture (Deep KV-Share Hybrid)

<p align="center">
  <img src="figures/fig1_architecture_kv.png" alt="Elephant-1 Architecture and 1M KV Cache Footprint" width="95%">
</p>

1. **Local layers (`O(1)` or `0` KV cache):** `5× SW(256)` sliding-window GQA (`6Q / 2×128`, RoPE), `2× MC(4)` causal depth-4 mixing convs, and `2×` pure Big-SwiGLU MLP layers.
2. **Global Deep KV-Share (`512 B/tok`):** Layer `L06` computes a single `1×128` NoPE `(K, V)` pair (`Slot A`); layers `L08` and `L11` attend directly to `Slot A` with dedicated `Q-MLP` query projections and head gates (`0` extra KV bytes).
3. **Zero-parameter length extrapolation (`HyPE`):** Logarithmic query scaling `1 + 0.30 * ln(max(1, (t+1) / 16384))` on the 3 NoPE global layers eliminates attention entropy collapse up to `1,048,576` tokens.

---

## Apples-to-Apples Benchmarks (`lm-eval 0.4.13`)

All raw JSON outputs are committed in [`results/`](results/) for full transparency.

### 1. Official NVIDIA RULER (`13/13` @ `4k`/`16k` + Extrapolation `32k → 1M`)

<p align="center">
  <img src="figures/fig3_ruler_comparison.png" alt="Official RULER Comparison vs OSS Small Models" width="95%">
</p>

| Benchmark (`lm-eval 0.4.13`) | **Elephant-1** (`123.5M`, `8B`) | `SmolLM2-135M` (`134.5M`, `2T`) | `LFM2.5-350M` (`354.5M`, `28T`) | `Qwen3.5-0.8B-Base` (`853M`, `>36T`) |
|---|---:|---:|---:|---:|
| **`@4k` 8-NIAH / Non-NIAH / 13/13** | **86.8 / 26.8 / 63.75%** | 49.4 / 22.0 / 38.86% | 78.4 / 21.6 / 56.52% | **98.3 / 63.5 / 84.88%** |
| **`@16k` 8-NIAH / Non-NIAH / 13/13** | **85.1 / 24.6 / 61.84%** | *(OOC >8k)* | 70.0 / 21.2 / 51.24% | **91.8 / 49.5 / 75.48%** |
| ↳ `@16k` Hard Multi-Key (`mk1 / mk2 / mk3`) | **97 / 79 / 88%** | *(OOC)* | 100 / 20 / 16% | 96 / 76 / 72% |
| **`@32k` 4-NIAH (`s1,s2,mk1,mv`)** | **84.25%** | *(OOC)* | 62.92% | **92.50%** |
| **`@64k` 4-NIAH** | **85.38%** | *(OOC)* | *(OOC >32k)* | **92.64%** |
| **`@128k` 4-NIAH** | **86.62%** | *(OOC)* | *(OOC >32k)* | 84.38% |
| **`@256k / @512k / @1M` 4-NIAH** | **89.2 / 87.8 / 88.1%** | *(OOC)* | *(OOC)* | *(>262k OOC)* |

*Note: `SmolLM2-135M` and `Qwen3.5-0.8B-Base` are base checkpoints (evaluated at `N=25` per RULER task), whereas Elephant-1 (`N=100`) and `LFM2.5-350M` (`N=25`) are post-trained. Pre-SFT `Elephant-1 8B Base` (`N=25`) scored `25.65%` (`@4k`) / `21.99%` (`@16k`) on full `13/13` RULER (`96%` `s1 @4k`, `80–84%` `s1/s2 @16k`). All `64k–1M` runs use one fixed `HyPE` setting (`β=0.30, base=16k`).*

### 2. Real-World Long-Context Extraction (`Doc → JSON`, Short → `128k`)

<p align="center">
  <img src="figures/fig4_doc_json_crossover.png" alt="Doc to JSON Long-Context Crossover" width="95%">
</p>

*Note: `Qwen3.5-0.8B` and `LFM2.5-350M` were evaluated without grammar-constrained decoding; compare them directly against `Elephant-1 Free` (dashed line), with `Elephant-1 + XGrammar` (solid line) showing the additional schema-constrained gain.*

### 3. General Language (`0-shot`, Full Sets, `lm-eval 0.4.13`)

| Model | Params | Pretrain | ARC-E | ARC-C | PIQA | HellaSwag | WinoGrande | LAMBADA | WT2 PPL | **6-BM Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Elephant-1** | **123.5M** | **8B** *(1×)* | 54.0% | 25.5% | 62.2% | 31.8% | **52.7%** | 28.2% | 35.61 | **42.42%** |
| `SmolLM2-135M` | 134.5M | 2T *(250×)* | 64.3% | 29.4% | 68.4% | 43.1% | 52.3% | 42.8% | 25.54 | 50.05% |
| `LFM2.5-350M` | 354.5M | 28T *(3,500×)* | 60.4% | 34.8% | 65.6% | 43.9% | 54.9% | 27.5% | 1109.1* | 47.84% |
| `Qwen3.5-0.8B-Base` | 853.0M | >36T *(>4,500×)* | 70.2% | 40.7% | 71.5% | 54.8% | 60.5% | 51.0% | 21.32 | 58.11% |

*\*`LFM2.5-350M` is instruction-tuned, inflating raw continuation perplexity.*

---

## Repository Layout

- `hf_model/` — Standalone Hugging Face model (`modeling_elephant.py`, `configuration_elephant.py`, `model.safetensors`, tokenizer, `onnx/`).
- `demo_1m.py` — 1-command local/Colab script to test `1,048,576` tokens and inspect live KV cache bytes.
- `demo_web/` — Zero-backend browser demo (`@huggingface/transformers` + `onnxruntime-web` WebGPU/CPU).
- `results/` — Unmodified evaluation JSONs for every table and plot.
- `figures/` — High-resolution PNG + SVG figures generated directly from `results/` via `scripts/make_figures.py`.
- `BLOG_POST.md` — Full technical report detailing architecture ablations, transferability to LFM3/Qwen3.5, training recipe, and limitations.
