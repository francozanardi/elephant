"""Configuration for Elephant-1 (123.5M, 512 bytes/token KV cache)."""

from __future__ import annotations

from transformers import PretrainedConfig


class ElephantConfig(PretrainedConfig):
    model_type = "elephant"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 50257,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 6,
        head_dim: int = 128,
        swa_num_kv_heads: int = 2,
        global_num_kv_heads: int = 1,
        q_mlp_hidden_size: int = 384,
        swa_window: int = 256,
        mc_window: int = 4,
        layer_layout: list[str] | None = None,
        sw_intermediate_size: int = 2136,
        mc_intermediate_size: int = 2048,
        mlp_intermediate_size: int = 2784,
        gl_write_intermediate_size: int = 2224,
        gl_read_intermediate_size: int = 2312,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 1_048_576,
        hype_beta: float = 0.30,
        hype_base_len: int = 16384,
        hype_enable_above: int = 32768,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 50256,
        eos_token_id: int = 50256,
        pad_token_id: int = 50256,
        **kwargs,
    ):
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.swa_num_kv_heads = swa_num_kv_heads
        self.global_num_kv_heads = global_num_kv_heads
        self.q_mlp_hidden_size = q_mlp_hidden_size
        self.swa_window = swa_window
        self.mc_window = mc_window
        self.layer_layout = layer_layout or [
            "SW", "MC", "SW", "MLP", "SW", "MC",
            "GL_WA", "MLP", "GL_RA", "SW", "SW", "GL_RA",
        ]
        self.sw_intermediate_size = sw_intermediate_size
        self.mc_intermediate_size = mc_intermediate_size
        self.mlp_intermediate_size = mlp_intermediate_size
        self.gl_write_intermediate_size = gl_write_intermediate_size
        self.gl_read_intermediate_size = gl_read_intermediate_size
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.hype_beta = hype_beta
        self.hype_base_len = hype_base_len
        self.hype_enable_above = hype_enable_above
