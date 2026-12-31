---
title: Elephant-1 (123M) Browser Demo
emoji: 🐘
colorFrom: gray
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
---

# Elephant-1 — Client-Side Browser Demo

Minimal client-side demo running **Elephant-1** (`123.5M`, `512 B/tok` KV cache) directly in your browser using `@huggingface/transformers` (GPT-2 tokenizer) and `onnxruntime-web` (**WebGPU** with automatic **CPU/WASM** fallback).

- **Live Demo:** https://francozanardi.github.io/elephant/
- **Weights (`safetensors` + `ONNX`):** https://huggingface.co/francozanardi/elephant-1-123m
- **Source & Technical Report:** https://github.com/francozanardi/elephant

## Local Preview

```bash
cd demo_web
python3 -m http.server 8000
# Open http://localhost:8000
```
