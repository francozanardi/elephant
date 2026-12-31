/**
 * Elephant-1 (123.5M, 512 B/tok KV) — 100% Client-Side Inference Web Worker
 * Uses @huggingface/transformers (GPT-2 tokenizer) + onnxruntime-web (WebGPU with automatic WASM CPU fallback).
 *
 * State tensors (zero 0-sized tensors, fully compatible with WebGPU & WASM):
 *   - past_k_gl, past_v_gl : float32 [1, 1, P_gl, 128]  (THE ONLY growing KV cache -> 512 B/tok in bf16/fp16!)
 *   - past_swa_k, past_swa_v: float32 [5, 2, 256, 128]  (fixed O(1) sliding window)
 *   - past_mc              : float32 [2, 768, 3]        (fixed O(1) causal conv state)
 */

import { AutoTokenizer } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs';

// Configure WASM runtime path from CDN (use multi-threading only when COOP/COEP crossOriginIsolated is enabled, so GitHub Pages works cleanly out of the box)
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, self.navigator?.hardwareConcurrency || 2) : 1;

let tokenizer = null;
let session = null;
let activeBackend = null;
let activeModelUrl = null;
let abortRequested = false;

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

async function fetchWithProgress(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  const total = Number(resp.headers.get('content-length') || 0);
  if (!resp.body) {
    return new Uint8Array(await resp.arrayBuffer());
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastEmit = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit > 120 || loaded === total) {
      lastEmit = now;
      post('download_progress', { loaded, total });
    }
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const ch of chunks) {
    out.set(ch, offset);
    offset += ch.byteLength;
  }
  return out;
}

async function loadModel({ modelUrl, tokenizerRepo, backendPref }) {
  post('status', { stage: 'tokenizer', message: `Loading GPT-2 tokenizer (${tokenizerRepo})...` });
  if (!tokenizer) {
    tokenizer = await AutoTokenizer.from_pretrained(tokenizerRepo);
  }

  if (session && activeModelUrl === modelUrl && (backendPref === 'auto' || activeBackend === backendPref)) {
    post('ready', { backend: activeBackend, modelUrl });
    return;
  }

  if (session) {
    try { await session.release(); } catch (_) {}
    session = null;
  }

  post('status', { stage: 'download', message: `Downloading ONNX weights (${modelUrl})...` });
  const modelBytes = await fetchWithProgress(modelUrl);

  const hasWebGPU = typeof navigator !== 'undefined' && 'gpu' in navigator;
  let fallbackReason = null;
  let chosen = null;

  const tryCreate = async (ep) => {
    post('status', { stage: 'compile', message: `Initializing ONNX Runtime (${ep.toUpperCase()})...` });
    const opts = ep === 'webgpu'
      ? { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' }
      : { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    return await ort.InferenceSession.create(modelBytes, opts);
  };

  if (backendPref === 'wasm') {
    session = await tryCreate('wasm');
    chosen = 'wasm';
  } else if (backendPref === 'webgpu') {
    if (!hasWebGPU) {
      fallbackReason = 'WebGPU API not available in this browser — falling back to CPU (WASM).';
      session = await tryCreate('wasm');
      chosen = 'wasm';
    } else {
      try {
        session = await tryCreate('webgpu');
        chosen = 'webgpu';
      } catch (err) {
        fallbackReason = `WebGPU init failed (${err.message}) — falling back to CPU (WASM).`;
        session = await tryCreate('wasm');
        chosen = 'wasm';
      }
    }
  } else {
    // Auto: prefer WebGPU, automatically fall back to CPU (WASM)
    if (hasWebGPU) {
      try {
        session = await tryCreate('webgpu');
        chosen = 'webgpu';
      } catch (err) {
        fallbackReason = `WebGPU unavailable (${err.message}) — automatically fell back to CPU (WASM).`;
        session = await tryCreate('wasm');
        chosen = 'wasm';
      }
    } else {
      fallbackReason = 'WebGPU not supported by this browser — using CPU (WASM).';
      session = await tryCreate('wasm');
      chosen = 'wasm';
    }
  }

  activeBackend = chosen;
  activeModelUrl = modelUrl;
  post('ready', { backend: chosen, fallbackReason, modelUrl, modelBytes: modelBytes.byteLength });
}

function argmax(arr) {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

function disposeTensor(t) {
  if (t && typeof t.dispose === 'function') {
    try { t.dispose(); } catch (_) {}
  }
}

async function runGeneration({ prompt, maxNewTokens, chunkSize }) {
  if (!session || !tokenizer) {
    throw new Error('Model is not loaded yet.');
  }
  abortRequested = false;

  const encoded = tokenizer.encode(prompt, { add_special_tokens: false });
  const ids = Array.isArray(encoded) ? encoded : Array.from(encoded);
  const totalPrompt = ids.length;
  const eosId = 50256;

  post('gen_start', { promptTokens: totalPrompt, backend: activeBackend });

  let kGl = new ort.Tensor('float32', new Float32Array(1 * 1 * 1 * 128), [1, 1, 1, 128]);
  let vGl = new ort.Tensor('float32', new Float32Array(1 * 1 * 1 * 128), [1, 1, 1, 128]);
  let swaK = new ort.Tensor('float32', new Float32Array(5 * 2 * 256 * 128), [5, 2, 256, 128]);
  let swaV = new ort.Tensor('float32', new Float32Array(5 * 2 * 256 * 128), [5, 2, 256, 128]);
  let mc = new ort.Tensor('float32', new Float32Array(2 * 768 * 3), [2, 768, 3]);

  let pastLen = 0;
  let lastLogitsData = null;
  const tPrefillStart = performance.now();

  try {
    // 1. Chunked Prefill
    for (let s = 0; s < totalPrompt; s += chunkSize) {
      if (abortRequested) throw new Error('Stopped by user.');
      const slice = ids.slice(s, Math.min(totalPrompt, s + chunkSize));
      const inpTensor = new ort.Tensor('int64', BigInt64Array.from(slice, (v) => BigInt(v)), [1, slice.length]);
      const plTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(pastLen)]), [1]);

      const outs = await session.run({
        input_ids: inpTensor,
        past_len: plTensor,
        past_k_gl: kGl,
        past_v_gl: vGl,
        past_swa_k: swaK,
        past_swa_v: swaV,
        past_mc: mc,
      });

      disposeTensor(inpTensor);
      disposeTensor(plTensor);
      disposeTensor(kGl);
      disposeTensor(vGl);
      disposeTensor(swaK);
      disposeTensor(swaV);
      disposeTensor(mc);

      kGl = outs.present_k_gl;
      vGl = outs.present_v_gl;
      swaK = outs.present_swa_k;
      swaV = outs.present_swa_v;
      mc = outs.present_mc;

      pastLen += slice.length;
      if (s + chunkSize >= totalPrompt) {
        lastLogitsData = await outs.logits.getData();
      }
      disposeTensor(outs.logits);

      const elapsed = Math.max(0.001, (performance.now() - tPrefillStart) / 1000);
      post('prefill_progress', {
        done: pastLen,
        total: totalPrompt,
        prefillTokPerSec: Math.round(pastLen / elapsed),
        kvBytesBf16: pastLen * 512,
      });
    }

    const prefillSec = (performance.now() - tPrefillStart) / 1000;
    const genIds = [];
    const tDecodeStart = performance.now();

    // 2. Streaming Autoregressive Decode
    for (let step = 0; step < maxNewTokens; step++) {
      if (abortRequested) break;
      const nextId = argmax(lastLogitsData);
      if (nextId === eosId) break;
      genIds.push(nextId);

      const decodedSoFar = tokenizer.decode(genIds, { skip_special_tokens: true });
      const decSec = Math.max(0.001, (performance.now() - tDecodeStart) / 1000);
      post('token', {
        text: decodedSoFar,
        generatedTokens: genIds.length,
        decodeTokPerSec: +(genIds.length / decSec).toFixed(1),
        totalTokens: pastLen + 1,
        kvBytesBf16: (pastLen + 1) * 512,
      });

      const inpTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(nextId)]), [1, 1]);
      const plTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(pastLen)]), [1]);

      const outs = await session.run({
        input_ids: inpTensor,
        past_len: plTensor,
        past_k_gl: kGl,
        past_v_gl: vGl,
        past_swa_k: swaK,
        past_swa_v: swaV,
        past_mc: mc,
      });

      disposeTensor(inpTensor);
      disposeTensor(plTensor);
      disposeTensor(kGl);
      disposeTensor(vGl);
      disposeTensor(swaK);
      disposeTensor(swaV);
      disposeTensor(mc);

      kGl = outs.present_k_gl;
      vGl = outs.present_v_gl;
      swaK = outs.present_swa_k;
      swaV = outs.present_swa_v;
      mc = outs.present_mc;
      lastLogitsData = await outs.logits.getData();
      disposeTensor(outs.logits);
      pastLen += 1;
    }

    const totalDecodeSec = Math.max(0.001, (performance.now() - tDecodeStart) / 1000);
    const finalText = tokenizer.decode(genIds, { skip_special_tokens: true });
    post('gen_done', {
      text: finalText,
      promptTokens: totalPrompt,
      generatedTokens: genIds.length,
      prefillSec: +prefillSec.toFixed(2),
      prefillTokPerSec: Math.round(totalPrompt / Math.max(0.001, prefillSec)),
      decodeTokPerSec: genIds.length > 0 ? +(genIds.length / totalDecodeSec).toFixed(1) : 0,
      kvBytesBf16: pastLen * 512,
      backend: activeBackend,
    });
  } finally {
    disposeTensor(kGl);
    disposeTensor(vGl);
    disposeTensor(swaK);
    disposeTensor(swaV);
    disposeTensor(mc);
  }
}

self.onmessage = async (ev) => {
  const { type, ...data } = ev.data;
  try {
    if (type === 'load') {
      await loadModel(data);
    } else if (type === 'generate') {
      await runGeneration(data);
    } else if (type === 'abort') {
      abortRequested = true;
    }
  } catch (err) {
    post('error', { message: err?.message || String(err) });
  }
};
