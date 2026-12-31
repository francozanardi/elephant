"""
Elephant-1: 123.5M Language Model with 1M-Token Context in 512 Bytes/Token KV Cache.

Architecture (12 layers, hidden_size=768, GPT-2 BPE vocab=50,257):
  - 5 x SW(256):   Sliding-Window GQA (6Q / 2x128 KV, RoPE, Q-MLP, head gate) -> O(1) fixed state
  - 2 x MC(4):     Causal depth-4 local mixing conv + SwiGLU                   -> O(1) fixed state
  - 2 x MLP:       Pure Big-SwiGLU (zero attention, zero KV)                   -> 0 state
  - 3 x GL(NoPE):  Global attention (L06 writes 1x128 KV slot A; L08 & L11 read slot A!)
                   -> 1 x 128 x 2 (K,V) x 2 bytes (bf16) = 512 bytes/token total growing KV cache!
                   -> Logarithmic HyPE Q-scaling (beta=0.30, base=16384) enables flat 4k -> 1M extrapolation.

Apache 2.0 License.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_elephant import ElephantConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig)


def compute_rope_cos_sin(pos_ids: torch.Tensor, head_dim: int, theta: float = 10000.0):
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=pos_ids.device, dtype=torch.float32) / head_dim)
    )
    freqs = torch.einsum("...t,d->...td", pos_ids.float(), inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope_pos(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig = x.dtype
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    if cos.ndim == 2:
        c = cos.unsqueeze(0).unsqueeze(0)
        s = sin.unsqueeze(0).unsqueeze(0)
    else:
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return out.to(orig)


def _attn_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool):
    B, H, T_q, D = q.shape
    T_k = k.size(2)
    k_exp = k.expand(B, H, T_k, D) if k.size(1) != H else k
    v_exp = v.expand(B, H, T_k, D) if v.size(1) != H else v
    q_c = q.contiguous()
    use_flash = (
        q_c.is_cuda
        and q_c.dtype in (torch.float16, torch.bfloat16)
        and torch.cuda.get_device_capability(q_c.device)[0] >= 8
    )
    if use_flash:
        try:
            out, lse = torch.ops.aten._scaled_dot_product_flash_attention(
                q_c, k_exp, v_exp, 0.0, is_causal, False
            )[:2]
            return out, lse[:, :, :T_q].float()
        except RuntimeError:
            pass
    if q_c.is_cuda:
        try:
            out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
                q_c, k_exp, v_exp, None, True, 0.0, is_causal
            )[:2]
            return out, lse[:, :, :T_q].float()
        except RuntimeError:
            pass
    # Pure PyTorch online-softmax fallback (CPU / MPS): tiles Q and K so memory stays O(q_blk * k_blk) (~12 MiB)
    scale = 1.0 / math.sqrt(D)
    q_blk = 256
    k_blk = 2048
    out_full = torch.empty((B, H, T_q, D), dtype=torch.float32, device=q.device)
    lse_full = torch.empty((B, H, T_q), dtype=torch.float32, device=q.device)
    qf = q_c.float()
    kf = k_exp.float()
    vf = v_exp.float()
    for qs in range(0, T_q, q_blk):
        qe = min(T_q, qs + q_blk)
        q_chunk = qf[:, :, qs:qe, :]
        m_i = torch.full((B, H, qe - qs), float("-inf"), dtype=torch.float32, device=q.device)
        l_i = torch.zeros((B, H, qe - qs), dtype=torch.float32, device=q.device)
        acc = torch.zeros((B, H, qe - qs, D), dtype=torch.float32, device=q.device)
        k_limit = min(T_k, qe) if is_causal else T_k
        for ks in range(0, k_limit, k_blk):
            ke = min(k_limit, ks + k_blk)
            scores = torch.matmul(q_chunk, kf[:, :, ks:ke, :].transpose(-2, -1)) * scale
            if is_causal and ke > qs:
                q_pos = torch.arange(qs, qe, device=q.device)[:, None]
                k_pos = torch.arange(ks, ke, device=q.device)[None, :]
                scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            block_max = scores.max(dim=-1).values
            m_new = torch.maximum(m_i, block_max)
            alpha = torch.exp(m_i - m_new)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, vf[:, :, ks:ke, :])
            m_i = m_new
        out_full[:, :, qs:qe, :] = acc / l_i.unsqueeze(-1)
        lse_full[:, :, qs:qe] = m_i + torch.log(l_i)
    return out_full.to(q.dtype), lse_full


def _global_causal_chunked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pad_2d: torch.Tensor | None,
    n_kv: int,
    n_q: int,
) -> torch.Tensor:
    B, H, T_q, D = q.shape
    T_k = k.size(2)
    if pad_2d is None:
        if T_q == 1:
            return F.scaled_dot_product_attention(
                q.contiguous(), k, v, attn_mask=None, is_causal=False, enable_gqa=(n_kv != n_q)
            )
        if T_q == T_k:
            return F.scaled_dot_product_attention(
                q.contiguous(), k, v, attn_mask=None, is_causal=True, enable_gqa=(n_kv != n_q)
            )
        past_len = T_k - T_q
        o1, lse1 = _attn_with_lse(q, k[:, :, :past_len, :], v[:, :, :past_len, :], is_causal=False)
        o2, lse2 = _attn_with_lse(q, k[:, :, past_len:, :], v[:, :, past_len:, :], is_causal=True)
        m = torch.maximum(lse1, lse2)
        w1 = torch.exp(lse1 - m)
        w2 = torch.exp(lse2 - m)
        return ((o1.float() * w1.unsqueeze(-1) + o2.float() * w2.unsqueeze(-1)) / (w1 + w2).unsqueeze(-1)).to(q.dtype)

    valid_k = pad_2d[:, -T_k:].bool().view(B, 1, 1, T_k)
    if T_q == 1:
        mask = valid_k
    else:
        qp = torch.arange(T_k - T_q, T_k, device=q.device)[:, None]
        kp = torch.arange(T_k, device=q.device)[None, :]
        mask = (qp >= kp).view(1, 1, T_q, T_k) & valid_k
        empty_rows = ~mask.any(dim=-1, keepdim=True)
        if empty_rows.any():
            diag = (qp == kp).view(1, 1, T_q, T_k)
            mask = mask | (empty_rows & diag)
    return F.scaled_dot_product_attention(
        q.contiguous(), k.contiguous(), v.contiguous(),
        attn_mask=mask, is_causal=False, enable_gqa=(n_kv != n_q),
    )


def _swa_exact_chunked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window: int,
    pad_2d: torch.Tensor | None,
    n_kv: int,
    n_q: int,
    chunk_size: int = 1024,
) -> torch.Tensor:
    B, H, T_q, D = q.shape
    T_k = k.size(2)
    past_len = T_k - T_q
    if T_q == 1:
        k_loc = k[:, :, -window:, :] if T_k > window else k
        v_loc = v[:, :, -window:, :] if T_k > window else v
        mask = pad_2d[:, -k_loc.size(2):].bool().view(B, 1, 1, k_loc.size(2)) if pad_2d is not None else None
        return F.scaled_dot_product_attention(
            q.contiguous(), k_loc.contiguous(), v_loc.contiguous(),
            attn_mask=mask, is_causal=False, enable_gqa=(n_kv != n_q),
        )

    outs = []
    valid_full = pad_2d[:, -T_k:].bool() if pad_2d is not None else None
    for qs in range(0, T_q, chunk_size):
        qe = min(T_q, qs + chunk_size)
        q_abs_s = past_len + qs
        q_abs_e = past_len + qe
        ks = max(0, q_abs_s - (window - 1))
        ke = q_abs_e
        q_blk = q[:, :, qs:qe, :].contiguous()
        k_blk = k[:, :, ks:ke, :].contiguous()
        v_blk = v[:, :, ks:ke, :].contiguous()
        qp = torch.arange(q_abs_s, q_abs_e, device=q.device)[:, None]
        kp = torch.arange(ks, ke, device=q.device)[None, :]
        diff = qp - kp
        geom = ((diff >= 0) & (diff < window)).view(1, 1, qe - qs, ke - ks)
        if valid_full is not None:
            vk = valid_full[:, ks:ke].view(B, 1, 1, ke - ks)
            mask = geom & vk
            empty_rows = ~mask.any(dim=-1, keepdim=True)
            if empty_rows.any():
                diag = (qp == kp).view(1, 1, qe - qs, ke - ks)
                mask = mask | (empty_rows & diag)
        else:
            mask = geom
        y_blk = F.scaled_dot_product_attention(
            q_blk, k_blk, v_blk, attn_mask=mask, is_causal=False, enable_gqa=(n_kv != n_q),
        )
        outs.append(y_blk)
    return torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.c_proj(F.silu(g) * u)


class RawWindowMLPAttention(nn.Module):
    def __init__(self, n_embd: int, window: int = 4):
        super().__init__()
        self.window = window
        self.super_fc1 = nn.Conv1d(n_embd, n_embd, kernel_size=window, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos=None,
        sin=None,
        pad_2d=None,
        tok_valid=None,
        nope_q_scale=None,
        shared_slots=None,
        past_state=None,
        use_cache: bool = False,
    ):
        if tok_valid is not None:
            x = x * tok_valid
        z = x.transpose(1, 2)
        k_prev = self.window - 1
        if use_cache:
            if past_state is not None:
                h = self.super_fc1(torch.cat([past_state, z], dim=2))
            else:
                h = self.super_fc1(F.pad(z, (k_prev, 0)))
            if z.size(2) >= k_prev:
                present = z[:, :, -k_prev:].contiguous()
            elif past_state is not None:
                present = torch.cat([past_state, z], dim=2)[:, :, -k_prev:].contiguous()
            else:
                present = F.pad(z, (k_prev - z.size(2), 0)).contiguous()
            return self.c_proj(F.silu(h.transpose(1, 2))), present
        h = self.super_fc1(F.pad(z, (k_prev, 0)))
        return self.c_proj(F.silu(h.transpose(1, 2))), None


class NoAttention(nn.Module):
    def forward(self, x: torch.Tensor, **kwargs):
        return None, None


class GQAQMLPHGateSWAAttention(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int = 6,
        n_kv_head: int = 1,
        k_dim: int = 128,
        v_dim: int = 128,
        q_hidden: int | None = 384,
        sliding_window: int | None = None,
        head_gate: bool = True,
        use_rope: bool = True,
        kv_write_slot: str | None = None,
        kv_read_slot: str | None = None,
    ):
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.k_dim = k_dim
        self.v_dim = v_dim
        self.q_dim = n_head * k_dim
        self.v_total_dim = n_head * v_dim
        self.sliding_window = sliding_window
        self.head_gate = head_gate
        self.use_rope = use_rope
        self.kv_write_slot = kv_write_slot
        self.kv_read_slot = kv_read_slot

        self.q_proj = nn.Linear(n_embd, self.q_dim, bias=False)
        self.q_fc1 = nn.Linear(n_embd, q_hidden, bias=False) if q_hidden is not None else None
        self.q_fc2 = nn.Linear(q_hidden, self.q_dim, bias=False) if q_hidden is not None else None
        if kv_read_slot is None:
            self.k_proj = nn.Linear(n_embd, n_kv_head * k_dim, bias=False)
            self.v_proj = nn.Linear(n_embd, n_kv_head * v_dim, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None
        self.gate_proj = nn.Linear(n_embd, n_head, bias=False) if head_gate else None
        self.c_proj = nn.Linear(self.v_total_dim, n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pad_2d=None,
        tok_valid=None,
        nope_q_scale=None,
        shared_slots=None,
        past_state=None,
        use_cache: bool = False,
    ):
        B, T, _ = x.shape
        q_raw = self.q_proj(x)
        if self.q_fc1 is not None:
            q_raw = q_raw + self.q_fc2(F.silu(self.q_fc1(x)))
        q = q_raw.view(B, T, self.n_head, self.k_dim).transpose(1, 2)

        present = None
        if self.kv_read_slot is not None:
            k, v = shared_slots[self.kv_read_slot]
            if (not self.use_rope) and nope_q_scale is not None and self.sliding_window is None:
                q = (q.float() * nope_q_scale).to(v.dtype)
            q = q.to(v.dtype)
        else:
            k = self.k_proj(x).view(B, T, self.n_kv_head, self.k_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.n_kv_head, self.v_dim).transpose(1, 2)
            if self.use_rope:
                q = apply_rope_pos(q, cos, sin)
                k = apply_rope_pos(k, cos, sin)
            elif nope_q_scale is not None and self.sliding_window is None:
                q = (q.float() * nope_q_scale).to(v.dtype)
            q, k = q.to(v.dtype), k.to(v.dtype)

            if use_cache:
                if past_state is not None:
                    k = torch.cat([past_state[0], k], dim=2)
                    v = torch.cat([past_state[1], v], dim=2)
                if self.sliding_window is not None and k.size(2) > self.sliding_window:
                    present = (
                        k[:, :, -self.sliding_window :, :].contiguous(),
                        v[:, :, -self.sliding_window :, :].contiguous(),
                    )
                else:
                    present = (k, v)

            if self.kv_write_slot is not None and shared_slots is not None:
                shared_slots[self.kv_write_slot] = (k, v)

        if self.sliding_window is not None:
            y = _swa_exact_chunked_sdpa(q, k, v, self.sliding_window, pad_2d, self.n_kv_head, self.n_head)
        else:
            y = _global_causal_chunked_sdpa(q, k, v, pad_2d, self.n_kv_head, self.n_head)

        if self.head_gate:
            y = y * torch.sigmoid(self.gate_proj(x).transpose(1, 2).unsqueeze(-1))
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, self.v_total_dim)), present


class ElephantBlock(nn.Module):
    def __init__(self, n_embd: int, attn_module: nn.Module, mlp_module: nn.Module, tag: str, eps: float = 1e-6):
        super().__init__()
        self.tag = tag
        self.has_attn = not isinstance(attn_module, NoAttention)
        self.ln_1 = RMSNorm(n_embd, eps=eps) if self.has_attn else None
        self.attn = attn_module
        self.ln_2 = RMSNorm(n_embd, eps=eps)
        self.mlp = mlp_module

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pad_2d=None,
        tok_valid=None,
        nope_q_scale=None,
        shared_slots=None,
        past_state=None,
        use_cache: bool = False,
    ):
        present = None
        if self.has_attn:
            a_out, present = self.attn(
                self.ln_1(x),
                cos,
                sin,
                pad_2d=pad_2d,
                tok_valid=tok_valid,
                nope_q_scale=nope_q_scale,
                shared_slots=shared_slots,
                past_state=past_state,
                use_cache=use_cache,
            )
            x = x + a_out
        return x + self.mlp(self.ln_2(x)), present


class ElephantForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = ElephantConfig
    _tied_weights_keys = {"lm_head.weight": "wte.weight"}

    def __init__(self, config: ElephantConfig):
        super().__init__(config)
        self.config = config
        d = config.hidden_size
        self.wte = nn.Embedding(config.vocab_size, d)
        blocks: list[ElephantBlock] = []
        for tag in config.layer_layout:
            if tag == "SW":
                attn = GQAQMLPHGateSWAAttention(
                    d,
                    n_head=config.num_attention_heads,
                    n_kv_head=config.swa_num_kv_heads,
                    k_dim=config.head_dim,
                    v_dim=config.head_dim,
                    q_hidden=config.q_mlp_hidden_size,
                    sliding_window=config.swa_window,
                    head_gate=True,
                    use_rope=True,
                )
                blocks.append(ElephantBlock(d, attn, SwiGLU(d, config.sw_intermediate_size), "SW(2x128)", config.rms_norm_eps))
            elif tag == "MC":
                attn = RawWindowMLPAttention(d, window=config.mc_window)
                blocks.append(ElephantBlock(d, attn, SwiGLU(d, config.mc_intermediate_size), "MC(4)", config.rms_norm_eps))
            elif tag == "MLP":
                blocks.append(ElephantBlock(d, NoAttention(), SwiGLU(d, config.mlp_intermediate_size), "MLP", config.rms_norm_eps))
            elif tag == "GL_WA":
                attn = GQAQMLPHGateSWAAttention(
                    d,
                    n_head=config.num_attention_heads,
                    n_kv_head=config.global_num_kv_heads,
                    k_dim=config.head_dim,
                    v_dim=config.head_dim,
                    q_hidden=config.q_mlp_hidden_size,
                    sliding_window=None,
                    head_gate=True,
                    use_rope=False,
                    kv_write_slot="A",
                )
                blocks.append(ElephantBlock(d, attn, SwiGLU(d, config.gl_write_intermediate_size), "GL_W(K128)", config.rms_norm_eps))
            elif tag == "GL_RA":
                attn = GQAQMLPHGateSWAAttention(
                    d,
                    n_head=config.num_attention_heads,
                    n_kv_head=config.global_num_kv_heads,
                    k_dim=config.head_dim,
                    v_dim=config.head_dim,
                    q_hidden=config.q_mlp_hidden_size,
                    sliding_window=None,
                    head_gate=True,
                    use_rope=False,
                    kv_read_slot="A",
                )
                blocks.append(ElephantBlock(d, attn, SwiGLU(d, config.gl_read_intermediate_size), "GL_R(K128)", config.rms_norm_eps))
            else:
                raise ValueError(f"Unknown layer tag: {tag}")
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = RMSNorm(d, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, value):
        self.wte = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def _resolve_hype(self, total_len: int, hype_beta: float | None, hype_base_len: int | None) -> tuple[float, int]:
        if hype_beta is not None:
            return hype_beta, (hype_base_len if hype_base_len is not None else self.config.hype_base_len)
        if total_len > self.config.hype_enable_above:
            return self.config.hype_beta, (hype_base_len if hype_base_len is not None else self.config.hype_base_len)
        return 0.0, self.config.hype_base_len

    def _forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: tuple[Any, ...] | None = None,
        use_cache: bool = False,
        hype_beta: float | None = None,
        hype_base_len: int | None = None,
    ):
        B, T = input_ids.shape
        prev_len = int(past_key_values[-1]) if past_key_values is not None else 0
        beta, base_len = self._resolve_hype(prev_len + T, hype_beta, hype_base_len)

        if position_ids is not None:
            pos = position_ids.clamp(min=0)
            cos, sin = compute_rope_cos_sin(pos, self.config.head_dim, self.config.rope_theta)
            if beta != 0.0:
                ratio = torch.log(torch.clamp((pos.float() + 1.0) / float(base_len), min=1.0))
                nope_q_scale = (1.0 + beta * ratio).unsqueeze(1).unsqueeze(-1)
            else:
                nope_q_scale = None
        else:
            pos_1d = torch.arange(prev_len, prev_len + T, device=input_ids.device)
            cos, sin = compute_rope_cos_sin(pos_1d, self.config.head_dim, self.config.rope_theta)
            if beta != 0.0:
                ratio = torch.log(torch.clamp((pos_1d.float() + 1.0) / float(base_len), min=1.0))
                nope_q_scale = (1.0 + beta * ratio).view(1, 1, T, 1)
            else:
                nope_q_scale = None

        pad_2d = attention_mask if (attention_mask is not None and not bool(attention_mask.all())) else None
        tok_valid = pad_2d[:, -T:].to(dtype=self.wte.weight.dtype).unsqueeze(-1) if pad_2d is not None else None

        x = self.wte(input_ids)
        shared_slots: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        new_past = [] if use_cache else None

        for i, blk in enumerate(self.blocks):
            ps = past_key_values[i] if past_key_values is not None else None
            x, pr = blk(
                x,
                cos,
                sin,
                pad_2d=pad_2d,
                tok_valid=tok_valid,
                nope_q_scale=nope_q_scale,
                shared_slots=shared_slots,
                past_state=ps,
                use_cache=use_cache,
            )
            if use_cache:
                new_past.append(pr)
        if use_cache:
            new_past.append(prev_len + T)
        return self.ln_f(x), tuple(new_past) if use_cache else None

    @torch.no_grad()
    def chunked_prefill(
        self,
        input_ids: torch.Tensor,
        chunk_size: int = 16384,
        hype_beta: float | None = None,
        hype_base_len: int | None = None,
    ) -> tuple[torch.Tensor, tuple[Any, ...]]:
        """Low-VRAM exact chunked prefill (B=1) for 64k -> 1M+ contexts in ~512 B/tok KV."""
        T = input_ids.size(1)
        beta, base_len = self._resolve_hype(T, hype_beta, hype_base_len)
        pkv = None
        last_logits = None
        for s in range(0, T, chunk_size):
            e = min(T, s + chunk_size)
            h, pkv = self._forward_hidden(
                input_ids[:, s:e],
                past_key_values=pkv,
                use_cache=True,
                hype_beta=beta,
                hype_base_len=base_len,
            )
            if e == T:
                last_logits = self.lm_head(h[:, -1:, :])
        return last_logits, pkv

    @torch.no_grad()
    def generate_long(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        chunk_size: int = 16384,
        hype_beta: float | None = None,
        hype_base_len: int | None = None,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Greedy generation with chunked prefill + exact KV cache telemetry."""
        import time

        eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        T = input_ids.size(1)
        beta, base_len = self._resolve_hype(T, hype_beta, hype_base_len)

        t0 = time.perf_counter()
        logits, pkv = self.chunked_prefill(input_ids, chunk_size=chunk_size, hype_beta=beta, hype_base_len=base_len)
        if input_ids.is_cuda:
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0

        kv_bytes = _count_cache_bytes(pkv)
        gen_ids: list[int] = []
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        t_dec = time.perf_counter()
        for _ in range(max_new_tokens):
            tid = int(next_tok.item())
            if eos_id is not None and tid == eos_id:
                break
            gen_ids.append(tid)
            h, pkv = self._forward_hidden(
                next_tok,
                past_key_values=pkv,
                use_cache=True,
                hype_beta=beta,
                hype_base_len=base_len,
            )
            next_tok = self.lm_head(h[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
        if input_ids.is_cuda:
            torch.cuda.synchronize()
        decode_s = max(1e-6, time.perf_counter() - t_dec)

        out_ids = torch.cat(
            [input_ids, torch.tensor([gen_ids], dtype=torch.long, device=input_ids.device)], dim=1
        ) if gen_ids else input_ids
        stats = {
            "prompt_tokens": T,
            "generated_tokens": len(gen_ids),
            "kv_cache_mib": round(kv_bytes / (1024.0 * 1024.0), 2),
            "kv_bytes_per_token": round(kv_bytes / max(1, T), 1),
            "prefill_sec": round(prefill_s, 3),
            "decode_tok_s": round(len(gen_ids) / decode_s, 1) if gen_ids else 0.0,
        }
        return out_ids, stats

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: tuple[Any, ...] | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        return_dict: bool | None = True,
        hype_beta: float | None = None,
        hype_base_len: int | None = None,
        **kwargs,
    ):
        use_cache = self.config.use_cache if use_cache is None else use_cache
        h, present = self._forward_hidden(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=bool(use_cache),
            hype_beta=hype_beta,
            hype_base_len=hype_base_len,
        )
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        if not return_dict:
            return (loss, logits, present) if loss is not None else (logits, present)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=present)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": True,
        }


def _count_cache_bytes(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(_count_cache_bytes(v) for v in obj)
    return 0
