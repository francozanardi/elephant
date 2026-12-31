/**
 * Elephant-1 (123.5M, 512 B/tok KV) — 100% Client-Side Inference Web Worker
 * Uses @huggingface/transformers (GPT-2 tokenizer) + onnxruntime-web (WebGPU with automatic WASM CPU fallback).
 *
 * Features:
 *   - Resumable chunked HTTP Range downloader (8 MB chunks, automatic per-chunk retry with backoff)
 *     so flaky / slow connections don't restart from 0 MB.
 *   - Persistent browser Cache API storage (reloads instantly from local browser cache after 1st download).
 *   - Zero 0-sized tensors; single growing global KV pair [1, 1, P_gl, 128] (512 B/tok in bf16/fp16).
 */

import { AutoTokenizer } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, self.navigator?.hardwareConcurrency || 2) : 1;

const CACHE_NAME = 'elephant1-onnx-v2';
const CHUNK_BYTES = 8 * 1024 * 1024; // 8 MiB per HTTP Range request
const MAX_CHUNK_RETRIES = 6;

let tokenizer = null;
let session = null;
let activeBackend = null;
let activeModelUrl = null;
let abortRequested = false;

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function fetchSingleStream(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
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

/**
 * Resumable chunked download using HTTP Range requests + Cache API persistence.
 * If a chunk drops on a flaky connection, only that 8 MiB chunk is retried (up to 6x).
 */
async function fetchModelBytes(url) {
  const isRemote = /^https?:\/\//.test(url) && !/^https?:\/\/(localhost|127\.0\.0\.1)\b/.test(url);

  // 1. Check browser Cache API first (instant reload after first download)
  if (isRemote && typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        post('status', { stage: 'cache', message: 'Loading weights from browser cache…' });
        const buf = await cached.arrayBuffer();
        if (buf.byteLength > 10_000_000) {
          return new Uint8Array(buf);
        }
      }
    } catch (_) {
      // Cache API may be unavailable in private browsing; continue with network fetch.
    }
  }

  // 2. For local dev (./onnx), stream directly (instant, no Range overhead)
  if (!isRemote) {
    return await fetchSingleStream(url);
  }

  // 3. Probe size & Range support via a tiny 1-byte Range request (follows HF CDN redirects!)
  let total = 0;
  let resolvedUrl = url;
  let supportsRange = false;
  try {
    const probe = await fetch(url, { headers: { Range: 'bytes=0-0' } });
    if (probe.status === 206) {
      const cr = probe.headers.get('content-range') || '';
      const m = /\/(\d+)$/.exec(cr);
      if (m) {
        total = Number(m[1]);
        resolvedUrl = probe.url || url;
        supportsRange = total > CHUNK_BYTES;
      }
      await probe.arrayBuffer();
    } else if (probe.ok) {
      await probe.body?.cancel?.();
    }
  } catch (_) {
    supportsRange = false;
  }

  let bytes;
  if (!supportsRange) {
    // Fallback to whole-stream download with retries
    let lastErr = null;
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        bytes = await fetchSingleStream(url);
        lastErr = null;
        break;
      } catch (err) {
        lastErr = err;
        if (attempt < 3) {
          post('status', { stage: 'download', message: `Connection dropped, retrying (${attempt}/3)…` });
          await sleep(1000 * attempt);
        }
      }
    }
    if (lastErr) throw lastErr;
  } else {
    // Resumable 8 MiB chunked download
    bytes = new Uint8Array(total);
    let offset = 0;
    while (offset < total) {
      const end = Math.min(total - 1, offset + CHUNK_BYTES - 1);
      const expectedLen = end - offset + 1;
      let chunkBuf = null;
      let lastErr = null;

      for (let attempt = 1; attempt <= MAX_CHUNK_RETRIES; attempt++) {
        try {
          const target = attempt <= 2 ? resolvedUrl : url; // re-resolve signed redirect URL if expired
          const resp = await fetch(target, { headers: { Range: `bytes=${offset}-${end}` } });
          if (resp.status !== 206 && resp.status !== 200) {
            throw new Error(`HTTP ${resp.status}`);
          }
          const ab = await resp.arrayBuffer();
          if (resp.status === 206 && ab.byteLength !== expectedLen) {
            throw new Error(`Short chunk (${ab.byteLength} vs ${expectedLen})`);
          }
          chunkBuf = new Uint8Array(ab);
          if (resp.status === 200 && ab.byteLength === total) {
            bytes.set(chunkBuf, 0);
            offset = total;
            post('download_progress', { loaded: total, total });
            chunkBuf = null;
          }
          lastErr = null;
          break;
        } catch (err) {
          lastErr = err;
          if (attempt < MAX_CHUNK_RETRIES) {
            const pct = Math.round((100 * offset) / total);
            post('status', {
              stage: 'download',
              message: `Retrying chunk at ${pct}% (${attempt}/${MAX_CHUNK_RETRIES})…`,
            });
            await sleep(Math.min(5000, 700 * attempt));
          }
        }
      }
      if (lastErr) {
        throw new Error(`Download failed at ${Math.round((100 * offset) / total)}%: ${lastErr.message}`);
      }
      if (chunkBuf) {
        bytes.set(chunkBuf, offset);
        offset += chunkBuf.byteLength;
        post('download_progress', { loaded: offset, total });
      }
    }
  }

  // 4. Save in browser Cache API so subsequent loads are instant
  if (isRemote && typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        url,
        new Response(bytes, {
          headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(bytes.byteLength) },
        })
      );
    } catch (_) {
      // Quota exceeded or private mode — ignore cleanly
    }
  }

  return bytes;
}

async function loadModel({ modelUrl, tokenizerRepo, backendPref }) {
  post('status', { stage: 'tokenizer', message: 'Loading tokenizer…' });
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

  post('status', { stage: 'download', message: 'Downloading weights…' });
  const modelBytes = await fetchModelBytes(modelUrl);

  const isQ8 = /_q8\.onnx(\?|$)/i.test(modelUrl);
  const hasWebGPU = typeof navigator !== 'undefined' && 'gpu' in navigator;
  let fallbackReason = null;
  let chosen = null;

  const tryCreate = async (ep) => {
    post('status', { stage: 'compile', message: `Initializing ${ep.toUpperCase()}…` });
    const opts = ep === 'webgpu'
      ? { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' }
      : { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    return await ort.InferenceSession.create(modelBytes, opts);
  };

  if (backendPref === 'wasm') {
    session = await tryCreate('wasm');
    chosen = 'wasm';
  } else if (isQ8 && backendPref === 'auto') {
    // Dynamic INT8 (DynamicQuantizeLinear / MatMulInteger) has known precision bugs in ORT WebGPU WGSL shaders;
    // WASM CPU executes INT8 accurately at ~35 tok/s.
    fallbackReason = 'INT8 runs on CPU for accuracy';
    session = await tryCreate('wasm');
    chosen = 'wasm';
  } else if (backendPref === 'webgpu') {
    if (!hasWebGPU) {
      fallbackReason = 'WebGPU unavailable';
      session = await tryCreate('wasm');
      chosen = 'wasm';
    } else {
      try {
        session = await tryCreate('webgpu');
        chosen = 'webgpu';
      } catch (_) {
        fallbackReason = 'WebGPU unavailable';
        session = await tryCreate('wasm');
        chosen = 'wasm';
      }
    }
  } else {
    if (hasWebGPU) {
      try {
        session = await tryCreate('webgpu');
        chosen = 'webgpu';
      } catch (_) {
        fallbackReason = 'WebGPU unavailable';
        session = await tryCreate('wasm');
        chosen = 'wasm';
      }
    } else {
      fallbackReason = 'WebGPU unavailable';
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
    const v = arr[i];
    if (v > bestVal) {
      bestVal = v;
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
  let nextId = eosId;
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
        // Compute argmax BEFORE disposing outs.logits (avoids WASM view use-after-free!)
        const logitsData = await outs.logits.getData();
        nextId = argmax(logitsData);
      }
      disposeTensor(outs.logits);

      const elapsed = Math.max(0.001, (performance.now() - tPrefillStart) / 1000);
      post('prefill_progress', {
        done: pastLen,
        total: totalPrompt,
        prefillTokPerSec: Math.round(pastLen / elapsed),
        kvBytesFp32: pastLen * 1024,
      });
    }

    const prefillSec = (performance.now() - tPrefillStart) / 1000;
    const genIds = [];
    const tDecodeStart = performance.now();

    // 2. Streaming Autoregressive Decode
    for (let step = 0; step < maxNewTokens; step++) {
      if (abortRequested) break;
      if (nextId === eosId) break;
      genIds.push(nextId);

      const decodedSoFar = tokenizer.decode(genIds, { skip_special_tokens: true });
      const decSec = Math.max(0.001, (performance.now() - tDecodeStart) / 1000);
      post('token', {
        text: decodedSoFar,
        generatedTokens: genIds.length,
        decodeTokPerSec: +(genIds.length / decSec).toFixed(1),
        totalTokens: pastLen + 1,
        kvBytesFp32: (pastLen + 1) * 1024,
      });

      if (step + 1 >= maxNewTokens) break;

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

      const logitsData = await outs.logits.getData();
      nextId = argmax(logitsData);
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
      kvBytesFp32: pastLen * 1024,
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
