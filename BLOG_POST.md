# Elephant-1: A 123M Language Model with a 1M-Token Context Window, 100% Single-NIAH (88.1% 4-NIAH), and 512 Bytes of KV Cache per Token

*Trained from scratch on **8 billion tokens** — **513.1 MiB** total KV cache at **1,048,576 tokens**.*  
**[GitHub](https://github.com/francozanardi/elephant)** · **[Hugging Face Weights (`safetensors` + `ONNX`)](https://huggingface.co/francozanardi/elephant-1-123m)** · **[Live Browser Demo (WebGPU / CPU)](https://francozanardi.github.io/elephant/)**

---

## Why We Built Elephant-1

Long-context inference often hits a memory wall before a compute wall. At 1,048,576 (1M) tokens in `bf16`, standard small GQA/hybrid Transformers project to gigabytes of KV cache:

- **Llama-3.2-1B** (`16L`, `8×64` GQA): `32 GiB` KV cache at 1M tokens *(native limit 128k)*
- **SmolLM2-135M** (`30L`, `3×64` GQA): `22.5 GiB` KV cache at 1M tokens *(native limit 8k)*
- **LFM2.5-350M** (`6` GQA layers, `8×64`) & **Qwen3.5-0.8B** (`6` full-attn layers, `2×256`): `12 GiB` KV cache at 1M tokens *(native limits 32k / 262k)*
- **Elephant-1 (`123.5M`)**: `512 bytes/token` in `bf16` → `513.1 MiB` total KV cache at 1,048,576 tokens (`24×–64×` smaller)

We wanted to test a concrete extreme under an independent compute budget: **if you share a single `1×128` global KV head (`512 bytes/token` in `bf16`) across all global layers from day one, can a 123M model pre-trained on 8B tokens sustain retrieval up to 1M tokens?**

This report documents the architecture, training recipe, evaluation results alongside larger reference models, and where a 123M / 8B-token model falls short.

---

## 1. Architecture: Deep KV-Share Hybrid (`512 Bytes/Token` KV Cache)

![Elephant-1 Architecture and 1M KV Cache Footprint](figures/fig1_architecture_kv.png)

Elephant-1 (`123.5M` total params, `~85M` non-embedding, `d=768`, `12` layers, GPT-2 BPE vocab `50,257`) separates **local token mixing** from **long-range memory**:

```text
L00  SW(256)   6Q / 2x128 RoPE          [O(1) fixed state]
L01  MC(4)     Causal Conv + SwiGLU     [O(1) fixed state]
L02  SW(256)   6Q / 2x128 RoPE          [O(1) fixed state]
L03  MLP       Pure Big-SwiGLU (2784)   [0 KV]
L04  SW(256)   6Q / 2x128 RoPE          [O(1) fixed state]
L05  MC(4)     Causal Conv + SwiGLU     [O(1) fixed state]
L06  GL_WRITE  6Q / 1x128 NoPE -> A     [512 B/tok shared KV]
L07  MLP       Pure Big-SwiGLU (2784)   [0 KV]
L08  GL_READ   6Q / 1x128 NoPE <- A     [0 extra KV]
L09  SW(256)   6Q / 2x128 RoPE          [O(1) fixed state]
L10  SW(256)   6Q / 2x128 RoPE          [O(1) fixed state]
L11  GL_READ   6Q / 1x128 NoPE <- A     [0 extra KV]
```

- **Local layers (`O(1)` or `0` growing KV cache):**
  - `5 × SW(256)`: Sliding-Window GQA (`6Q / 2×128`, RoPE, `Q-MLP`, per-head sigmoid gate). Fixed `256`-token window → `< 1 MiB` total state regardless of context length.
  - `2 × MC(4)`: Causal depth-4 local mixing convolution + SwiGLU (`3`-token rolling state).
  - `2 × MLP`: Pure Big-SwiGLU blocks (`0` attention, `0` KV).
- **Global Deep KV-Share (`512 bytes/token`):**
  - Only **one layer (`L06`)** projects keys and values into a single **`1×128` NoPE** KV head (`Slot A`): `1 head × 128 dims × 2 (K,V) × 2 bytes (bf16) = 512 bytes/token`.
  - Downstream global layers **`L08` and `L11`** read directly from `Slot A` using independent `Q-MLP` query projections (`q = W_q x + W_2 SiLU(W_1 x)`) and per-head output gates — **zero additional KV bytes**.
- **Length extrapolation (`NoPE + HyPE`):**
  - The 3 global layers omit rotary embeddings (**NoPE**), avoiding RoPE frequency aliasing beyond training length, while local `SW(256)` layers keep RoPE for local positional structure. To counter attention entropy dilution at extreme lengths, we apply logarithmic query scaling `1 + β * ln(max(1, (t+1) / base_len))` (**HyPE**) on the 3 global layers (`0` extra parameters).

### Related Work & Positioning

Cross-layer KV sharing builds directly on prior work — notably **Cross-Layer Attention (CLA)** (Brandon et al., 2024) and **YOCO** (*You Only Cache Once*, Sun et al., 2024), as well as hybrid RoPE/NoPE length extrapolation (Kazemnejad et al., 2023; HypeNet, 2026). Our focus here is pushing cross-layer sharing to an extreme budget — a **single `1×128` global KV head (`512 B/tok`)** paired with `Q-MLP` readers inside a `123.5M` hybrid — and testing whether retrieval holds up to `1,048,576` tokens under an `8B`-token budget.

### Controlled Pre-SFT Architecture Ablations (`500M` & `2.5B` Tokens, Iso-Parameter `~123.5M`)

Before scaling Elephant-1 to 8B tokens and SFT, we ran controlled **pre-SFT** ablations using **rescaled `12L / ~123.5M` architectural re-implementations** of competing hybrid/GQA backbones trained from scratch on identical FineWeb-Edu tokens (`T_train = 1024`, same optimizer and schedule):

**1. Transferring Deep KV-Share onto rescaled hybrid backbones (`500M` tokens):** Replacing the `GQA` global layers (`2,304 B/tok`) of rescaled `LFM3-12L` (`LIV` conv + `GQA`) and `Qwen3.5-12L` (`GatedDeltaNet` + `GQA`, 3:1) with the exact same `1×128` NoPE + `Q-MLP` shared bus (`512 B/tok`, `4.5×` smaller KV) improved every measured language and retrieval metric on both backbones:

| Rescaled `12L / ~123.5M` Architecture (`500M` tok, pre-SFT) | KV / tok | FW-Edu Val PPL ↓ | WT2 PPL ↓ | LAMBADA PPL ↓ | HellaSwag (500) ↑ | Internal NIAH `@1k` Direct / Clausal *(N=30)* ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `LFM3-12L` *(rescaled hybrid)* | 2,304 B | 31.05 | 49.98 | 147.00 | 33.0% | 46.7% / 23.3% |
| `LFM3-12L + Deep KV-Share` | **512 B** (`4.5×↓`) | **30.76** | **49.31** | **122.65** | **33.2%** | **96.7% / 90.0%** |
| `Qwen3.5-12L` *(rescaled GDN+GQA)* | 2,304 B | 30.85 | 51.24 | —* | 33.8% | 36.7% / 0.0% |
| `Qwen3.5-12L + Deep KV-Share` | **512 B** (`4.5×↓`) | **30.60** | **48.58** | **127.92** | **35.4%** | **93.3% / 40.0%** |
| `Elephant-1` *(ref @ 500M)* | **512 B** | 30.87 | **48.13** | **119.56** | 34.0% | **96.7%** / 86.7% |

*\*Full 5,153-sample LAMBADA was not evaluated on `Qwen3.5-12L` (`500`-sample subset: `129.7` PPL). `Internal NIAH @1k` is a `30`-trial in-context passcode probe, distinct from official NVIDIA RULER.*

**2. Iso-token scaling at `2.5B` tokens (`lm-eval 0.4.13` + official NVIDIA RULER 4-NIAH, `N=100`, `1k → 16k` zero-shot):**

| Rescaled `12L / ~123.5M` Architecture (`2.5B` tok, pre-SFT) | KV / tok | WT2 PPL ↓ | LAMBADA PPL ↓ | 6-BM Avg ↑ | RULER `@1k` | RULER `@4k` *(+HyPE)* | RULER `@16k` (`16×`) *(+HyPE)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Llama-GQA4` *(RoPE)* | 9,216 B (`18×`) | 50.88 | 187.7 | 40.42% | 34.44% | 0.00% | 0.00% |
| `LFM3-12L` *(RoPE)* | 2,304 B (`4.5×`) | 48.18 | 147.8 | **40.80%** | 45.00% | 3.50% | 0.00% |
| `MUSE-12L` *(NoPE)* | 1,536 B (`3×`) | 48.43 | 158.5 | 40.62% | 54.69% | 35.31% *(54.4%)* | 9.50% *(28.6%)* |
| **`Elephant-1` (`K=128`, NoPE)** | **512 B (`1×`)** | **47.63** | **135.2** | 40.58% | **55.12%** | **43.56%** *(51.1%)* | **12.50%** *(**42.4%**)* |

At `2.5B` pre-SFT tokens, Elephant-1 matches or outperforms `Llama-GQA4` (`18×` larger KV), `LFM3-12L` (`4.5×`), and `MUSE-12L` (`3×`) on WikiText-2 (`47.63`) and LAMBADA (`135.2` PPL), ties 6-BM (`40.58%`), and leads zero-shot `16×` RULER extrapolation (`42.4%` vs. `28.6%` for `MUSE-12L` with HyPE, and `0.0%` for RoPE baselines). Raw JSON: [`results/controlled_2_5b_lmeval_ruler.json`](results/controlled_2_5b_lmeval_ruler.json) (which also records the `K=64` `384 B/tok` variant: `40.93%` 6-BM, `7.1%` RULER `@16k`, confirming `K=128` is critical for retrieval capacity).

---

## 2. Training on `8B` Tokens

Everything was trained from scratch on cloud GPUs (`H100`/`H200`) on a small independent budget:

1. **Multi-domain Pre-training (`8.0B` tokens, WSD schedule):**
   - `2.5B` FineWeb-Edu (`T=1024`) → `0.4B` progressive long-context extension (`PG-19` + long Wikipedia, `T=16k → 64k`) → `2.5B` multi-domain (`FineWeb-Edu`, Wikipedia EN, `Cosmopedia-v2`, `FineMath-4plus`, `UltraChat`) → `2.6B` `DCLM` + code + structured JSON + `16k` cooldown.
   - For reference: `SmolLM2-135M` trains on `2T` tokens (`250×`) and `LFM2.5-350M` on `28T` (`3,500×`); `Qwen3.5-0.8B`'s exact pre-training token count is undisclosed.
2. **Unified Post-Training SFT (`~150M` tokens, `0%` RULER templates):**
   - Mix of general QA/extractive tasks, synthetic key-value/table/CSV/JSON retrieval, Doc→JSON with schemas, and `30%` pre-training replay to prevent catastrophic forgetting.
   - **Onset Reweighting (`6×`) + Hard-Distractor Unlikelihood (`UL`):** Standard cross-entropy dilutes the gradient on the first answer token across long formatting spans. Upweighting answer-onset tokens `6×` and adding a lightweight unlikelihood penalty on distractor values inside the context sharpened discriminative `Q·K` retrieval. The SFT mix explicitly trained on synthetic high-entropy key retrieval (`hex24`, `SHA`-style hashes, and `SKU` codes), never on the UUID format or RULER prompt templates (though incidental UUIDs can appear in general web/code pre-training data), reaching **`96% @ 4k` and `88% @ 16k`** on `niah_multikey_3` (UUID→UUID among ~250 distractors).
3. **Small-Scale RL Note (`GRPO` on MRCR v2):**
   - On a separate experimental branch (not merged into the released checkpoint), we ran a small-scale SFT + GRPO test using synthetic multi-turn dialogues (`0%` `openai/mrcr` data, built from `UltraChat`/`SQuAD`/`HotpotQA`) evaluated on `210` official `openai/mrcr` samples (`0.0% → 10.75%` after SFT → `11.36%` after GRPO — the `+0.61 pp` RL delta is within noise, and we paused that branch due to budget constraints).

---

## 3. Extrapolation from `4k` to `1,048,576` (`1M`) Tokens

![4-Task RULER NIAH Average from 4k to 1M Tokens](figures/fig2_extrapolation_1m.png)

To be explicit: the **`100.0%` @ `1M`** figure refers to **`niah_single_1`** (`20/20` exact needle recovery at `1,048,204` tokens). Below is the complete 4-task official NVIDIA RULER breakdown (`s1`, `s2`, `mk1`, `mv`) from `4k` to `1,048,576` tokens. All runs up to `32k` use `β = 0`; every length from `64k` through `1,048,576` tokens uses the exact same fixed `HyPE` configuration (`β = 0.30`, `base_len = 16,384`, the default in `modeling_elephant.py`):

| Context Length | `N`/task | `niah_single_1` | `niah_single_2` | `niah_multikey_1` | `niah_multivalue` | **4-NIAH Avg** | **Measured KV** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`4k`** | 100 | 100.0% | 100.0% | 94.0% | 64.75% | **89.69%** | 2.0 MiB |
| **`16k`** | 100 | 100.0% | 100.0% | 97.0% | 61.50% | **89.63%** | 8.0 MiB |
| **`32k`** | 50 | 96.0% | 94.0% | 90.0% | 57.00% | **84.25%** | 16.0 MiB |
| **`64k`** *(max train)* | 50 | 94.0% | 94.0% | 94.0% | 59.50% | **85.38%** | 32.0 MiB |
| **`128k`** | 50 | 94.0% | 98.0% | 92.0% | 62.50% | **86.62%** | 64.0 MiB |
| **`256k`** | 30 | 96.7% | 96.7% | 100.0% | 63.33% | **89.17%** | 128.0 MiB |
| **`512k`** | 20 | 100.0% | 95.0% | 95.0% | 61.25% | **87.81%** | 256.0 MiB |
| **`1,048,576 (1M)`** | **20** | **100.0%** | **95.0%** | **95.0%** | **62.50%** | **88.12%** | **513.1 MiB** |

From 4k to 1,048,576 tokens (256× context expansion, 16× beyond our 64k max training length), Elephant-1 shows **no detectable degradation** on this 4-task NIAH suite (`89.7%` at 4k vs. `88.1%` at 1M, within `N=20` sampling variance at 512k–1M). *(As in standard RULER beyond 256k, the essay pool for `s2`/`mk1`/`mv` is tiled to reach 512k and 1M tokens; see raw JSON metadata.)*

---

## 4. Official NVIDIA RULER (13/13) vs. 2025/2026 Small Models

Single-needle retrieval is only a partial test of long-context behavior, so we also evaluated the full 13-task official NVIDIA RULER suite alongside `SmolLM2-135M` (2T tok), `LiquidAI/LFM2.5-350M` (28T tok), and `Qwen/Qwen3.5-0.8B-Base` (853M) using the same `lm-eval 0.4.13` harness and identical English prompts.

**Evaluation notes:**
1. **`Base` vs. `SFT` checkpoints:** `SmolLM2-135M` and `Qwen3.5-0.8B-Base` are base checkpoints (we chose `Qwen3.5-0.8B-Base` rather than chat so raw RULER completion prompts would not trigger `<think>` tags), whereas Elephant-1 and `LFM2.5-350M` underwent post-training SFT. For full transparency, the table also shows our pre-SFT Elephant-1 8B Base: even before SFT, the single shared KV head already retrieves single needles (`96%` `s1 @ 4k`, `80–84%` `s1/s2 @ 16k`), while our 150M-token SFT + Onset/UL lifts full 13-task RULER from `25.65% → 63.75%` (`@4k`) and `21.99% → 61.84%` (`@16k`).
2. **Task composition & sample sizes:** 8 of the 13 RULER tasks are NIAH variants (`26.81%` Non-NIAH average at 4k). Elephant-1 was evaluated at `N=100` per task (`@4k/@16k`), while Elephant-1 8B Base and the three OSS baselines were run at `N=25` per task (`N=15` at 32k, `N=10` at 64k/128k for Qwen); small gaps (`1–3 pp`) are within sampling noise.

![Official RULER Comparison vs OSS Small Models](figures/fig3_ruler_comparison.png)

| RULER Task (`lm-eval 0.4.13`) | **Elephant-1** (`123.5M`, SFT) | `Elephant-1 8B Base` *(pre-SFT)* | `SmolLM2-135M` (`134.5M`, Base) | `LFM2.5-350M` (`354.5M`, SFT) | `Qwen3.5-0.8B-Base` (`853M`, Base) |
|---|---:|---:|---:|---:|---:|
| **`@4k` 8-NIAH Avg** | **86.84%** | 35.38% | 49.38% | 78.38% | **98.25%** |
| **`@4k` Non-NIAH (5) Avg** | **26.81%** | 10.08% | 22.04% | 21.56% | **63.48%** |
| **`@4k` Full 13/13 Total** | **63.75%** | 25.65% | 38.86% | 56.52% | **84.88%** |
| **`@16k` 8-NIAH Avg** | **85.12%** | 32.38% | *(OOC >8k)* | 70.00% | **91.75%** |
| ↳ `@16k` `mk1 / mk2 / mk3` | 97 / 79 / **88%** | 52 / 0 / 0% | *(OOC)* | 100 / 20 / 16% | 96 / 76 / 72% |
| **`@16k` Non-NIAH (5) Avg** | **24.59%** | 5.39% | *(OOC)* | 21.21% | **49.45%** |
| **`@16k` Full 13/13 Total** | **61.84%** | 21.99% | *(OOC)* | 51.24% | **75.48%** |
| **`@32k` 4-NIAH (`s1,s2,mk1,mv`)** | **84.25%** | — | *(OOC)* | 62.92% | **92.50%** |
| **`@64k` 4-NIAH** | **85.38%** | — | *(OOC)* | *(OOC >32k)* | **92.64%** |
| **`@128k` 4-NIAH** | **86.62%** | — | *(OOC)* | *(OOC >32k)* | 84.38% |
| **`@256k / @512k / @1M` 4-NIAH** | **89.2 / 87.8 / 88.1%** | — | *(OOC)* | *(OOC)* | *(>262k OOC)* |

**Key takeaways:**
1. **Same weight class (`123M–135M`):** Elephant-1 (`8B` tok, SFT) outperforms `SmolLM2-135M` Base (`2T` tok) by `+24.9 pp` on RULER `@4k` (`63.75%` vs `38.86%`), and extends `128×` farther (`1M` vs `8k`).
2. **Vs. `LFM2.5-350M` (`2.9×` larger, `28T` tok, also post-trained):** While `LFM2.5-350M` edges slightly ahead on the 4-NIAH subset at `4k` (`91.5%` vs `89.7%`) and `16k` (`90.8%` vs `89.6%`), Elephant-1 outperforms it cleanly on the full `13/13` RULER average (`@4k: 63.75% vs 56.52%`, `@16k: 61.84% vs 51.24%`), on `8-NIAH` (`@4k: +8.5 pp`, `@16k: +15.1 pp`), and on `32k` 4-NIAH (`84.25%` vs `62.92%`).
3. **Vs. `Qwen3.5-0.8B-Base` (`6.9×` larger):** Qwen leads strongly on short reasoning (`@4k: 84.9%`, `@16k: 75.5%`). At `16k`, Elephant-1 statistically ties Qwen on `mk1` (`97%` vs `96%`) and `mk2` (`79%` vs `76%`), beats it clearly on `mk3` (UUID→UUID: `88%` vs `72%`), and stays competitive through `128k` (`86.6%` vs `84.4%`) before extrapolating to `1M`.

### Controlled Test: Isolating Architecture vs. SFT (`SmolLM2-135M` + Exact Same SFT)

A natural critique of comparing an SFT model against base models is: *does Elephant-1's retrieval come from the `1×128` Deep KV-Share architecture, or simply from our synthetic SFT recipe?*

To answer this directly, we trained **`HuggingFaceTB/SmolLM2-135M`** (`134.5M` params, **`2T` pre-training tokens = `250×` Elephant-1**, **`22.5 GiB` KV cache at 1M = `45×` Elephant-1**) with our **exact same SFT recipe** (`3,800 + 600` steps on the identical re-tokenized examples `≤ 8k`, same `Onset 6×` + `Hard-Distractor UL`, same `30%` multi-domain replay, same LR schedule). Training converged cleanly without degrading general language (`6-BM` slightly improved from `50.05% → 50.32%`, WT2 `25.54 → 26.03`):

| Controlled Apples-to-Apples (`N=100` @4k, Exact Same SFT) | **Elephant-1** (`123.5M`, `8B` tok, **`512 B/tok` KV**) | `SmolLM2-135M + Same SFT` (`134.5M`, `2T` tok = `250×`, `22.5 KB/tok` = `45×` KV) | Delta |
|---|---:|---:|---:|
| **RULER `@4k` Full 13/13 Total** | **63.75%** | 56.85% | **`+6.90 pp`** |
| **RULER `@4k` 8-NIAH Avg** | **86.84%** | 76.25% | **`+10.59 pp`** |
| **RULER `@4k` Non-NIAH (5) Avg** | **26.81%** | 25.82% | **`+0.99 pp`** |
| ↳ `@4k` `niah_multikey_2` (needle-in-keys) | **90.0%** | 51.0% | **`+39.0 pp`** |
| ↳ `@4k` `niah_multikey_3` (UUID→UUID) | **96.0%** | 18.0% | **`+78.0 pp`** |
| ↳ `@4k` `ruler_cwe` (common words) | **49.9%** | 8.2% | **`+41.7 pp`** |
| ↳ `@4k` `niah_multivalue` / `multiquery` | 64.75% / 51.0% | **81.75% / 70.25%** | `-17.0 / -19.3 pp` |
| **RULER `@8k` 4-NIAH (`N=50`, `mk1: 88% vs 78%`)** | **86.50%** | 85.62% | **`+0.88 pp`** |
| **LiquidAI Doc→JSON Short (free, no grammar)** | **63.77% F1** *(12.0% exact)* | 60.13% F1 *(3.2% exact)* | **`+3.64 pp`** |
| **LiquidAI Doc→JSON `@8k` (free, no grammar)** | **63.06% F1** | 47.25% F1 | **`+15.81 pp`** |
| **General Language `6-BM` Avg** | 42.42% | **50.32%** | `-7.90 pp` *(250× pretrain)* |

Even with `250×` more pre-training tokens and `45×` more KV cache under identical SFT, `SmolLM2-135M` trails Elephant-1 within its own native window (`≤ 8k`) by `-6.9 pp` overall at `@4k`, `-39 pp` on `mk2`, **`-78 pp` on `mk3` (UUID→UUID)**, and `-15.8 pp` on `8k` Doc→JSON, while matching closely on `@8k` 4-NIAH (`86.5%` vs `85.6%`, with Elephant-1 ahead `88%` vs `78%` on `mk1`). *(Beyond `8k`, `SmolLM2-135M` reaches its native RoPE limit without YaRN/long-context extension, whereas Elephant-1's NoPE + HyPE global head extrapolates to `1M`.)* Interestingly, `SmolLM2` with 30 full GQA layers does hold an edge on `multivalue`/`multiquery` at 4k (`81.8%/70.3%` vs `64.8%/51.0%`), highlighting the genuine trade-off between 30 independent KV caches and a single shared `1×128` head, while Elephant-1's wider `128`-dim NoPE `Q-MLP` head excels at high-entropy discriminative key matching. Raw JSONs: [`results/baseline_smollm2_135m_same_sft.json`](results/baseline_smollm2_135m_same_sft.json) and [`results/elephant1_ruler_language_and_512k.json`](results/elephant1_ruler_language_and_512k.json).

---

## 5. Beyond Synthetic NIAH: Real-World Long-Context `Doc → JSON` Extraction

To test whether this retrieval behavior transfers to a practical task, we evaluated **structured JSON extraction under arbitrary JSON Schemas** (strict flattened leaf **Field F1**) across two independent testbeds — embedding target documents inside real multi-domain prose distractors up to `128k` tokens:

1. **`LiquidAI/structured-extraction` (`test` split, short → `128k`)**
2. **A Neutral Out-of-Distribution (`OOD`) Benchmark (`200` `grounding == 1.0` documents across 4 complex schema archetypes — `$defs/$ref`, arrays/tables, typed enums/nulls — `0%` seen by any tested model, including Elephant-1)**

![Doc to JSON Long-Context Crossover](figures/fig4_doc_json_crossover.png)
*Notes: (1) `Qwen3.5-0.8B` (`enable_thinking=False`) and `LFM2.5-350M` were evaluated **without** grammar-constrained decoding (chat markdown fences stripped before parsing); compare them against the dashed **Elephant-1 Free** curve for unconstrained parity. (2) Elephant-1's SFT mix included examples from the `LiquidAI/structured-extraction` training split — which explains why its short-doc score is `63.8%` on LiquidAI `test` vs. `23.6%` on our 0%-seen Neutral OOD benchmark. (3) The `@128k` Doc→JSON run used `HyPE base_len=65536` rather than the `16384` default used in RULER (recorded in `results/elephant1_doc_json_128k_xgrammar.json`).*

**Unconstrained comparison:**
- **Short documents (`~0.5k` tokens):** Larger trillion-token models lead (`Qwen3.5-0.8B`: `71.4%` LiquidAI / `72.1%` OOD; `LFM2.5-350M`: `59.6%` / `60.2%`; Elephant-1 Free: `63.8%` in-distribution LiquidAI / `23.6%` OOD).
- **`8k` tokens:** `LFM2.5-350M` drops sharply (`59.6% → 8.8%` on LiquidAI; `60.2% → 15.0%` on OOD). Unconstrained Elephant-1 Free holds `63.1%` on LiquidAI, matches LFM2.5 on OOD (`15.2%` vs `15.0%`), and stays ahead at `32k` (`26.1%` vs `3.7%`).
- **`64k – 128k` tokens:** On LiquidAI `test`, unconstrained Elephant-1 Free scores `49.6%` vs `26.6%` for `Qwen3.5-0.8B` at 64k, and `34.2%` vs `24.9%` at 128k.

**With zero-training `XGrammar` constrained decoding on Elephant-1:**
- On LiquidAI `test`, Elephant-1 + XGrammar holds `65.9% @ 32k`, `65.2% @ 64k`, and `59.7% @ 128k`.
- On Neutral OOD (0% seen by any model), Elephant-1 + XGrammar matches unconstrained `Qwen3.5-0.8B` at `32k` (`40.0%` vs `39.5%`, `N=16`) and `64k` (`33.7%` vs `32.1%`, `N=12`).

---

## 6. General Language Capabilities & Limitations

For a complete picture of general language modeling capability, here are the `0-shot` scores on standard benchmarks (`lm-eval 0.4.13`, full test sets):

| Model | Params | Pretrain | ARC-E | ARC-C | PIQA | HellaSwag | WinoGrande | LAMBADA | WT2 PPL | **6-BM Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GPT-2 124M` *(ref)* | 124M | ~10B–40B | ~43.8% | ~22.7% | ~62.5% | ~31.1% | ~51.6% | ~32.5% | — | ~40.7% |
| `Pythia-160M` *(ref)* | 160M | 300B *(37×)* | 43.2% | 23.1% | 62.1% | 30.2% | 52.6% | 32.7% | — | ~40.6% |
| **Elephant-1** | **123.5M** | **8B** *(1×)* | **54.0%** | **25.5%** | **62.2%** | **31.8%** | **52.7%** | **28.2%** | **35.61** | **42.42%** |
| `SmolLM2-135M` | 134.5M | 2T *(250×)* | 64.3% | 29.4% | 68.4% | 43.1% | 52.3% | 42.8% | 25.54 | 50.05% |
| `LFM2.5-350M` | 354.5M | 28T *(3,500×)* | 60.4% | 34.8% | 65.6% | 43.9% | 54.9% | 27.5% | 1109.1* | 47.84% |
| `Qwen3.5-0.8B-Base` | 853.0M | — | 70.2% | 40.7% | 71.5% | 54.8% | 60.5% | 51.0% | 21.32 | 58.11% |

*\*`LFM2.5-350M` is instruction-tuned, inflating raw continuation perplexity on WikiText-2 and LAMBADA.*

**Current limitations:**
- At `123.5M` params and `8B` pre-training tokens, Elephant-1 is **not** a general chatbot and is not competitive on world-knowledge or math benchmarks (`MMLU-Pro`, `GPQA`, `GSM8K`) against trillion-token models. (Within its compute bracket, it outperforms `GPT-2 124M` and `Pythia-160M` at `37×` fewer tokens, and edges out `SmolLM2-135M` on `WinoGrande`.)
- On RULER `Non-NIAH` tasks, multi-hop variable tracking (`ruler_vt = 3.0%`) and long-context extractive QA (`14%–22%`) remain weak; our current experiments do not isolate how much of this gap comes from model size, the `8B` pre-training budget, or the single-head global KV bottleneck.

---

## 7. Hardware Footprint & Try It Yourself

Measured on an NVIDIA H100/H200 at **`1,048,576` (`1M`) tokens** (`chunk_size = 16384`, `bf16`, CUDA):
- **Total KV cache (`bf16`):** **`513.1 MiB`** (`512 B/tok` global shared slot + `~1.1 MiB` fixed SWA/MC state; in `fp32` on CPU/browser, the growing KV cache is `1,024 B/tok`)
- **Peak total VRAM on CUDA (`bf16`)** (weights `235.6 MB` + `513.1 MiB` KV + chunk activations/workspace): **`1.65 GB`**
- **Prefill time for `1M` tokens:** **`16.1–16.5 seconds`** (`~64k tok/s`)
- **Autoregressive decode at `1M` context:** **`118–128 tok/s`** on H200

You can run Elephant-1 two ways:
1. **Local / Colab (`1M` tokens in `< 2 GB` VRAM on CUDA `bf16`):** `python demo_1m.py --seq-len 1048576` (loads [`francozanardi/elephant-1-123m`](https://huggingface.co/francozanardi/elephant-1-123m) from Hugging Face Hub)
2. **Client-Side in Your Browser ([Live Demo](https://francozanardi.github.io/elephant/)):** Uses `@huggingface/transformers` + `onnxruntime-web` with a **WebGPU / CPU (WASM) selector and automatic fallback** (in the browser, ONNX KV tensors run in `fp32`, i.e., `1,024 B/tok`).

---

*Weights (`safetensors` + `ONNX q8/fp16` on [Hugging Face](https://huggingface.co/francozanardi/elephant-1-123m)), code, browser demo, and every raw evaluation JSON ([GitHub](https://github.com/francozanardi/elephant)) are released under **Apache 2.0**.*
