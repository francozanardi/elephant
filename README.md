# Elephant-1

A 123.5M-parameter hybrid language model where a single shared `1×128` global KV head (`512 bytes/token` in `bf16`) sustains needle retrieval up to 1,048,576 tokens on an 8B-token pre-training budget.

[![Live Browser Demo](https://img.shields.io/badge/Demo-Try_in_Browser_(WebGPU%2FCPU)-0f766e.svg)](https://francozanardi.github.io/elephant/)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97_Weights-francozanardi%2Felephant--1--123m-4f46e5.svg)](https://huggingface.co/francozanardi/elephant-1-123m)
[![Technical Report](https://img.shields.io/badge/Read-BLOG__POST.md-334155.svg)](BLOG_POST.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-teal.svg)](https://opensource.org/licenses/Apache-2.0)

> **Summary:** Elephant-1 (`123.5M` total params, `~85M` non-embedding) shares one `1×128` NoPE KV head across its 3 global attention layers (`512 bytes/token` in `bf16`, measured at `513.1 MiB` total KV cache and `1.65 GB` peak VRAM on CUDA at 1,048,576 tokens). Pre-trained from scratch on 8B tokens up to 64k max context and post-trained with ~150M tokens of synthetic key-value retrieval and structured extraction SFT (0% RULER templates), it sustains retrieval across 4k–1M tokens without detectable degradation (`100%` on `niah_single_1` and `88.1%` 4-NIAH average at 1M, `N=20`).

<p align="center">
  <img src="figures/fig2_extrapolation_1m.png" alt="4-Task RULER NIAH Average from 4k to 1M Tokens" width="92%">
</p>

---

## Key Numbers

- **512 bytes/token KV cache (`bf16`):** `513.1 MiB` measured at 1,048,576 tokens (`1.65 GB` peak VRAM on CUDA; `1,024 B/tok` in `fp32` on CPU/browser) — `24×–64×` smaller than standard small GQA/hybrid models (`12 GiB` for `Qwen3.5-0.8B` / `LFM2.5-350M`, `22.5 GiB` for `SmolLM2-135M`, `32 GiB` for `Llama-3.2-1B`).
- **Zero-shot length extrapolation (64k max train → 1M):** `89.7%` at 4k → `88.1%` at 1,048,576 tokens on 4-task official NVIDIA RULER NIAH (`s1=100%`, `s2=95%`, `mk1=95%`, `mv=62.5%`, `N=20`) — no detectable degradation across a 256× context expansion.
- **Pre-training budget:** 8.0B tokens from scratch (`250×` fewer than `SmolLM2-135M`, `3,500×` fewer than `LFM2.5-350M`, `>4,500×` fewer than `Qwen3.5-0.8B`).
- **Runs locally or in the browser:** Ships with Hugging Face `safetensors` (`235.6 MB`), a single-command PyTorch script (`demo_1m.py`), and ONNX exports (`q8` `168.5 MB` / `fp16` `309.4 MB`) powering a client-side browser demo.

---

## Quickstart

### Option 1: Local / Colab GPU (`>= 4 GB` VRAM for 1M tokens in `bf16`)
```bash
pip install -r requirements.txt
python demo_1m.py --seq-len 1048576 --chunk-size 16384
# Structured Doc -> JSON extraction:
python demo_1m.py --mode json
```
*(Loads `francozanardi/elephant-1-123m` from Hugging Face Hub by default; pass `--model ./hf_model` for local weights.)*

### Option 2: Client-Side Browser Demo (WebGPU + CPU/WASM Fallback)
Try it directly in your browser at **[https://francozanardi.github.io/elephant/](https://francozanardi.github.io/elephant/)** (streams ONNX weights directly from [`francozanardi/elephant-1-123m`](https://huggingface.co/francozanardi/elephant-1-123m) with resumable chunked downloads and local browser caching).

Or serve locally:
```bash
cd demo_web
python3 -m http.server 8000
# Open http://localhost:8000
```

---

## Architecture (Deep KV-Share Hybrid)

<p align="center">
  <img src="figures/fig1_architecture_kv.png" alt="Elephant-1 Architecture and 1M KV Cache Footprint" width="95%">
</p>

1. **Local layers (`O(1)` or `0` growing KV):** 5× `SW(256)` sliding-window GQA (`6Q / 2×128`, RoPE), 2× `MC(4)` causal depth-4 mixing convs, and 2× pure Big-SwiGLU MLP layers.
2. **Global Deep KV-Share (`512 B/tok` in `bf16`):** Layer `L06` writes a single `1×128` NoPE `(K, V)` pair (`Slot A`); layers `L08` and `L11` read `Slot A` directly with independent `Q-MLP` query projections and per-head output gates (0 extra KV bytes).
3. **Length extrapolation (`HyPE`):** Above 32k tokens, logarithmic query scaling `1 + 0.30 * ln(max(1, (t+1) / 16384))` on the 3 NoPE global layers prevents attention entropy dilution up to 1M tokens with zero extra parameters.

---

## Benchmarks (`lm-eval 0.4.13`)

All raw evaluation JSONs are committed in [`results/`](results/).

### 1. Official NVIDIA RULER (13 tasks @ 4k/16k + 4-NIAH @ 32k–1M)

<p align="center">
  <img src="figures/fig3_ruler_comparison.png" alt="Official RULER Comparison vs OSS Small Models" width="95%">
</p>

| Benchmark (`lm-eval 0.4.13`) | Elephant-1 (`123.5M`, SFT) | Elephant-1 Base *(pre-SFT)* | SmolLM2-135M (`134.5M`, **Same SFT**) | SmolLM2-135M (`134.5M`, Base) | LFM2.5-350M (`354.5M`, SFT) | Qwen3.5-0.8B-Base (`853M`, Base) |
|---|---:|---:|---:|---:|---:|---:|
| `@4k` 8-NIAH / Non-NIAH(5) / 13-task | 86.8 / 26.8 / **63.75%** | 35.4 / 10.1 / 25.65% | 76.3 / 25.8 / 56.85% | 49.4 / 22.0 / 38.86% | 78.4 / 21.6 / 56.52% | 98.3 / 63.5 / **84.88%** |
| ↳ `@4k` Multi-Key (`mk1 / mk2 / mk3`) | **94 / 90 / 96%** | 40 / 0 / 0% | 91 / 51 / 18% | 64 / 4 / 8% | 100 / 68 / 12% | 100 / 92 / 100% |
| `@16k` 8-NIAH / Non-NIAH(5) / 13-task | 85.1 / 24.6 / **61.84%** | 32.4 / 5.4 / 21.99% | *(OOC >8k)* | *(OOC >8k)* | 70.0 / 21.2 / 51.24% | 91.8 / 49.5 / **75.48%** |
| ↳ `@16k` Multi-Key (`mk1 / mk2 / mk3`) | 97 / 79 / **88%** | 52 / 0 / 0% | *(OOC >8k)* | *(OOC)* | 100 / 20 / 16% | 96 / 76 / 72% |
| `@32k` 4-NIAH (`s1,s2,mk1,mv`) | 84.25% | — | *(OOC >8k)* | *(OOC)* | 62.92% | **92.50%** |
| `@64k` 4-NIAH | 85.38% | — | *(OOC >8k)* | *(OOC)* | *(OOC >32k)* | **92.64%** |
| `@128k` 4-NIAH | **86.62%** | — | *(OOC >8k)* | *(OOC)* | *(OOC >32k)* | 84.38% |
| `@256k / @512k / @1M` 4-NIAH | **89.2 / 87.8 / 88.1%** | — | *(OOC >8k)* | *(OOC)* | *(OOC)* | *(>262k OOC)* |

**Controlled Architecture-vs-SFT Test (`SmolLM2-135M + Same SFT`):** Applying Elephant-1's exact SFT recipe (same data `≤ 8k`, `Onset 6×` + `UL`, same steps + 30% replay) to `SmolLM2-135M` (`2T` pretrain tokens = `250×`, `22.5 GiB` KV = `45×`) improved its general `6-BM` slightly (`50.05% → 50.32%`), confirming clean convergence — yet within SmolLM2's native window (`≤ 8k`), Elephant-1 still beats it on full 13-task RULER `@4k` (`63.75%` vs `56.85%`), `8-NIAH` (`86.84%` vs `76.25%`), `mk2` (`90%` vs `51%`), **`mk3` (`96%` vs `18%`)**, `Non-NIAH` (`26.81%` vs `25.82%`), `@8k` 4-NIAH (`86.5%` vs `85.6%`, `mk1: 88% vs 78%`), and unconstrained `LiquidAI Doc→JSON` (`63.8%` vs `60.1%` short; **`63.1%` vs `47.3%` at 8k**). Raw JSON: [`results/baseline_smollm2_135m_same_sft.json`](results/baseline_smollm2_135m_same_sft.json).

*Notes: Elephant-1 and `SmolLM2-135M + Same SFT` were evaluated at `N=100`/task (`@4k`); other baselines and Elephant-1 Base at `N=25`/task (`N=20` at 512k/1M). All 64k–1M RULER runs use the same fixed `HyPE` setting (`β=0.30, base=16k`).*

### 2. Long-Context `Doc → JSON` Extraction (Short → 128k)

<p align="center">
  <img src="figures/fig4_doc_json_crossover.png" alt="Doc to JSON Long-Context Crossover" width="95%">
</p>

*Notes: (1) `Qwen3.5-0.8B` and `LFM2.5-350M` were evaluated unconstrained (no grammar); compare them directly against `Elephant-1 Free` (dashed), while `Elephant-1 + XGrammar` (solid) shows the additional schema-constrained gain. (2) Elephant-1's SFT included `LiquidAI/structured-extraction` training examples (which contributes to its `63.8%` short-doc score on LiquidAI `test` vs. `23.6%` on our 0%-seen Neutral OOD benchmark). (3) The `@128k` Doc→JSON evaluation used `HyPE base_len=65536` (see [`results/elephant1_doc_json_128k_xgrammar.json`](results/elephant1_doc_json_128k_xgrammar.json)).*

### 3. General Language (`0-shot`, Full Sets, `lm-eval 0.4.13`)

| Model | Params | Pretrain | ARC-E | ARC-C | PIQA | HellaSwag | WinoGrande | LAMBADA | WT2 PPL | 6-BM Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Elephant-1** | 123.5M | 8B *(1×)* | 54.0% | 25.5% | 62.2% | 31.8% | 52.7% | 28.2% | 35.61 | **42.42%** |
| SmolLM2-135M | 134.5M | 2T *(250×)* | 64.3% | 29.4% | 68.4% | 43.1% | 52.3% | 42.8% | 25.54 | 50.05% |
| LFM2.5-350M | 354.5M | 28T *(3,500×)* | 60.4% | 34.8% | 65.6% | 43.9% | 54.9% | 27.5% | 1109.1* | 47.84% |
| Qwen3.5-0.8B-Base | 853.0M | >36T *(>4,500×)* | 70.2% | 40.7% | 71.5% | 54.8% | 60.5% | 51.0% | 21.32 | 58.11% |

*\*`LFM2.5-350M` is instruction-tuned, inflating raw continuation perplexity.*

---

## Repository Layout

- `hf_model/` — Standalone Hugging Face model (`modeling_elephant.py`, `configuration_elephant.py`, `config.json`, tokenizer, Model Card; binary weights hosted on Hugging Face Hub).
- `demo_1m.py` — Single-command PyTorch demo up to 1,048,576 tokens with KV cache telemetry.
- `demo_web/` — Client-side browser demo (`@huggingface/transformers` + `onnxruntime-web`).
- `results/` — Raw evaluation JSONs for every table and plot.
- `figures/` — PNG + SVG figures generated directly from `results/` via `scripts/make_figures.py`.
- `BLOG_POST.md` — Full technical report detailing architecture ablations, transferability to LFM3/Qwen3.5, training recipe, and limitations.
