---
title: Elephant-1 (123M) Browser Demo
emoji: 🐘
colorFrom: teal
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
---

# Elephant-1 (123.5M) — 100% Client-Side Browser Demo

Runs **Elephant-1** directly in your browser using `@huggingface/transformers` (GPT-2 tokenizer) and `onnxruntime-web` (**WebGPU** with automatic **CPU/WASM fallback**).

## Local Testing

Place `elephant1_q8.onnx` (and optionally `elephant1_fp16.onnx`) inside `demo_web/onnx/`, or point the **Model Base URL** input in the UI to your Hugging Face repo's `resolve/main/onnx` directory:

```bash
cd lab/elephant1/demo_web
python3 -m http.server 8000
# Open http://localhost:8000
```

## Live Demo & Deployment

- **Live Demo (GitHub Pages):** https://francozanardi.github.io/elephant/
- **Weights (`safetensors` + `ONNX`):** https://huggingface.co/francozanardi/elephant-1-123m
- **Source & Technical Report:** https://github.com/francozanardi/elephant

`index.html` points by default to `https://huggingface.co/francozanardi/elephant-1-123m/resolve/main/onnx`, so it runs directly from GitHub Pages or a Hugging Face Static Space with zero backend cost. For offline/local testing, set the **Model Base URL** field to `./onnx`.
