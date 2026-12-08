"""Standalone pure-PyTorch CPU exact reference implementation for Qwen4-35B-A3B (BF16).

Implements the complete language model architecture:
- Qwen4RMSNorm (0-centered 1+w, optional group_size=2048) & Qwen4RMSNormGated (1-centered w, sigmoid gate)
- Qwen4GatedResidual (4-branch hyper-connections, low-rank 256)
- Qwen4PLE (Layer 1 2/3-gram hashed embeddings via direct safetensors slice indexing, gated projection,
  dilated causal depthwise conv1d k=4 d=3)
- Qwen4GatedDeltaNet (exact FP32 recurrent AND chunkwise-64 WY prefill)
- Qwen4SparseAttention (GQA 16Q/2KV head_dim=256, partial NeoX RoPE 64, weight-free QSA 4-token block indexer
  with top-512 budget + tail tokens, sigmoid output gate)
- Qwen4MoE (256 routed experts top-8 FP32 softmax-before-topk renormalized + sigmoid-gated shared expert)
- Qwen4MTP (1-layer full-attention + MoE multi-step self-drafting with ungrouped 8192 pre_fc_norm_hidden)
- Streaming layer-by-layer checkpoint loader keeping RAM low without loading the 41 GB PLE n-gram table.
"""

from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class Qwen4Config:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    hc_count: int = 4
    hc_lowrank: int = 256
    rms_norm_eps: float = 1e-6

    # Layer schedule
    layer_types: List[str] = field(default_factory=lambda: [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
    ])

    # PLE (0-indexed layer 1 corresponds to config ple_layer_ids=[2])
    ple_layer_indices: List[int] = field(default_factory=lambda: [1])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ple_conv_dilation: int = 3
    ple_eos_token_id: int = 248044
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    ple_split_ngram_parts: int = 128
    ple_shard_rows: int = 1250028
    ple_head_dim: int = 128

    # Gated DeltaNet (linear_attention)
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128

    # Full Attention + QSA Indexer
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048  # 512 blocks of 4 tokens

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512

    # MTP
    mtp_num_hidden_layers: int = 1

    @property
    def hc_dim(self) -> int:
        return self.hidden_size * self.hc_count  # 8192

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)  # 64

    @property
    def indexer_topk_blocks(self) -> int:
        return self.indexer_budget // self.indexer_compress_ratio  # 512

    @classmethod
    def from_checkpoint(cls, model_dir: str) -> "Qwen4Config":
        cfg_path = os.path.join(model_dir, "config.json")
        with open(cfg_path, "r") as f:
            raw = json.load(f)
        tc = raw["text_config"]
        ple_1idx = tc.get("ple_layer_ids", [2])
        return cls(
            vocab_size=tc["vocab_size"],
            hidden_size=tc["hidden_size"],
            num_hidden_layers=tc["num_hidden_layers"],
            hc_count=tc["hc_count"],
            hc_lowrank=tc["hc_lowrank"],
            rms_norm_eps=tc["rms_norm_eps"],
            layer_types=list(tc["layer_types"]),
            ple_layer_indices=[i - 1 for i in ple_1idx],
            ple_embed_dim=tc["ple_embed_dim"],
            ple_conv_kernel_size=tc["ple_conv_kernel_size"],
            ple_conv_dilation=3,
            ple_eos_token_id=tc["eos_token_id"],
            ple_ngram_size=tc["ngram_size"],
            ple_heads_per_ngram=tc["heads_per_ngram"],
            ple_split_ngram_parts=tc["split_ngram_parts"],
            linear_conv_kernel_dim=tc["linear_conv_kernel_dim"],
            linear_num_key_heads=tc["linear_num_key_heads"],
            linear_num_value_heads=tc["linear_num_value_heads"],
            linear_key_head_dim=tc["linear_key_head_dim"],
            linear_value_head_dim=tc["linear_value_head_dim"],
            num_attention_heads=tc["num_attention_heads"],
            num_key_value_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            partial_rotary_factor=tc["partial_rotary_factor"],
            rope_theta=float(tc["rope_parameters"]["rope_theta"]),
            indexer_n_heads=tc["indexer_n_heads"],
            indexer_kv_heads=tc["indexer_kv_heads"],
            indexer_head_dim=tc["indexer_head_dim"],
            indexer_compress_ratio=tc["indexer_compress_ratio"],
            indexer_budget=tc["indexer_budget"],
            num_experts=tc["num_experts"],
            num_experts_per_tok=tc["num_experts_per_tok"],
            moe_intermediate_size=tc["moe_intermediate_size"],
            shared_expert_intermediate_size=tc["shared_expert_intermediate_size"],
            mtp_num_hidden_layers=tc.get("mtp_num_hidden_layers", 1),
        )


# =============================================================================
# 1. RMSNorms
# =============================================================================

def qwen4_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: Optional[int] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """0-centered RMSNorm: (x_norm * (1.0 + w.float())).to(x.dtype), optionally grouped."""
    in_dtype = x.dtype
    xf = x.float()
    if group_size is not None:
        orig_shape = xf.shape
        hidden = orig_shape[-1]
        assert hidden % group_size == 0, f"hidden={hidden} not divisible by group_size={group_size}"
        num_groups = hidden // group_size
        xf = xf.view(*orig_shape[:-1], num_groups, group_size)
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        xf = xf.reshape(orig_shape)
    else:
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = xf * (1.0 + weight.float())
    return out.to(in_dtype)


def qwen4_rms_norm_gated_sigmoid(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """1-centered RMSNorm with sigmoid output gate (ONLY for linear_attn.norm)."""
    in_dtype = x.dtype
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(in_dtype)
    y = weight * y
    y = (y * torch.sigmoid(gate.float())).to(in_dtype)
    return y


# =============================================================================
# 2. Hyper-Connections (Qwen4GatedResidual)
# =============================================================================

def hc_prepare(
    X: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int = 4,
    hidden_size: int = 2048,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute xhat (GroupRMSNorm_2048) and mixed block input x_in [..., hidden_size]."""
    xhat = qwen4_rms_norm(X, hc_norm_w, group_size=hidden_size, eps=eps)
    U = F.silu(F.linear(xhat, w_down) / float(hc_count))
    G = torch.sigmoid(F.linear(U, w_up))
    lead = X.shape[:-1]
    x_in = (G.view(*lead, hc_count, hidden_size) * xhat.view(*lead, hc_count, hidden_size)).mean(dim=-2)
    return x_in, xhat


def hc_combine(
    X: torch.Tensor,
    xhat: torch.Tensor,
    block_out: torch.Tensor,
    w_inj: torch.Tensor,
    hc_count: int = 4,
) -> torch.Tensor:
    """Inject block_out [..., hidden_size] back into the 4-branch residual X [..., 8192]."""
    alpha = 2.0 * torch.sigmoid(F.linear(xhat, w_inj) / float(hc_count))  # [..., 4]
    injected = (alpha.unsqueeze(-1) * block_out.unsqueeze(-2)).reshape_as(X)
    return X + injected


# =============================================================================
# 3. PLE (Parametric / Per-Layer N-gram Embedding at 0-indexed Layer 1)
# =============================================================================

@dataclass
class PLEState:
    prev_tokens: torch.Tensor   # [B, 2] int64, (prev2, prev1), init eos_token_id
    conv_state: torch.Tensor    # [B, 8192, 9] bf16, last 9 Z_hat tokens, init zeros


def init_ple_state(batch_size: int, cfg: Qwen4Config, dtype: torch.dtype = torch.bfloat16) -> PLEState:
    return PLEState(
        prev_tokens=torch.full((batch_size, 2), cfg.ple_eos_token_id, dtype=torch.int64),
        conv_state=torch.zeros((batch_size, cfg.hc_dim, (cfg.ple_conv_kernel_size - 1) * cfg.ple_conv_dilation), dtype=dtype),
    )


def compute_ple_ngram_indices(
    input_ids: torch.Tensor,
    prev_tokens: torch.Tensor,
    layer_multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int = 248044,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute [B, T, 16] global n-gram table indices with EOS-respecting right-shift context.

    Returns (indices [B, T, 16] int64, new_prev_tokens [B, 2] int64).
    """
    B, T = input_ids.shape
    ids = input_ids.to(torch.int64)
    s0 = ids
    s1 = torch.empty_like(ids)
    s2 = torch.empty_like(ids)

    p2 = prev_tokens[:, 0].clone()
    p1 = prev_tokens[:, 1].clone()
    for t in range(T):
        tok = ids[:, t]
        s1[:, t] = p1
        s2[:, t] = torch.where(p1 == eos_token_id, torch.full_like(p2, eos_token_id), p2)
        is_eos = tok == eos_token_id
        next_p2 = torch.where(is_eos, torch.full_like(p1, eos_token_id), p1)
        next_p1 = torch.where(is_eos, torch.full_like(tok, eos_token_id), tok)
        p2, p1 = next_p2, next_p1

    new_prev = torch.stack([p2, p1], dim=-1)

    m0 = int(layer_multipliers[0].item())
    m1 = int(layer_multipliers[1].item())
    m2 = int(layer_multipliers[2].item())

    bigram_hash = (s0 * m0) ^ (s1 * m1)               # [B, T]
    trigram_hash = bigram_hash ^ (s2 * m2)            # [B, T]

    # Heads 0..7: bigram, Heads 8..15: trigram
    hashes = torch.cat(
        [bigram_hash.unsqueeze(-1).expand(B, T, 8), trigram_hash.unsqueeze(-1).expand(B, T, 8)],
        dim=-1,
    )  # [B, T, 16]

    vs = vocab_sizes.to(torch.int64).view(1, 1, 16)
    offs = offsets.to(torch.int64).view(1, 1, 16)
    indices = torch.remainder(hashes, vs) + offs
    return indices, new_prev


def ple_forward(
    X: torch.Tensor,
    input_ids: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    ngram_lookup_fn,
    state: PLEState,
    cfg: Qwen4Config,
) -> Tuple[torch.Tensor, torch.Tensor, PLEState]:
    """Run Layer 1 PLE block.

    Returns:
        ple_out: [B, T, 8192] BF16 (to be added to X before attn_hyper_connection)
        E_ple:   [B, T, 2048] BF16 (raw concatenated 16x128 n-gram embedding)
        new_state: updated PLEState
    """
    B, T, _ = X.shape
    indices, new_prev_tokens = compute_ple_ngram_indices(
        input_ids=input_ids,
        prev_tokens=state.prev_tokens,
        layer_multipliers=weights["ple.ple_embedding.layer_multipliers"],
        vocab_sizes=weights["ple.ple_embedding.ngram_heads_vocab_sizes"],
        offsets=weights["ple.ple_embedding.ngram_heads_offsets"],
        eos_token_id=cfg.ple_eos_token_id,
    )
    # Lookup [B, T, 16, 128] -> [B, T, 2048]
    E_ple = ngram_lookup_fn(indices).reshape(B, T, cfg.ple_embed_dim)

    K = qwen4_rms_norm(
        F.linear(E_ple, weights["ple.key_proj.weight"]),
        weights["ple.norm_key.weight"],
        group_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
    ).view(B, T, cfg.hc_count, cfg.hidden_size)

    V = F.linear(E_ple, weights["ple.value_proj.weight"])  # [B, T, 2048]

    Q = qwen4_rms_norm(
        X,
        weights["ple.norm_query.weight"],
        group_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
    ).view(B, T, cfg.hc_count, cfg.hidden_size)

    # Signed-sqrt gating in FP32
    g_c = (K.float() * Q.float()).sum(dim=-1, keepdim=True) / math.sqrt(float(cfg.hidden_size))
    g_tilde = torch.sign(g_c) * torch.sqrt(torch.clamp(g_c.abs(), min=1e-6))
    Z = (torch.sigmoid(g_tilde) * V.float().unsqueeze(-2)).to(X.dtype).reshape(B, T, cfg.hc_dim)

    Z_hat = qwen4_rms_norm(
        Z,
        weights["ple.norm_conv.weight"],
        group_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
    )

    # Dilated causal depthwise conv1d (k=4, dilation=3, groups=8192, state len = 9)
    pad_len = (cfg.ple_conv_kernel_size - 1) * cfg.ple_conv_dilation  # 9
    x_conv = torch.cat([state.conv_state, Z_hat.transpose(1, 2)], dim=-1)  # [B, 8192, 9 + T]
    new_conv_state = x_conv[:, :, -pad_len:].clone()
    conv_out = F.conv1d(
        x_conv,
        weights["ple.conv1d.weight"],
        bias=None,
        stride=1,
        padding=0,
        dilation=cfg.ple_conv_dilation,
        groups=cfg.hc_dim,
    ).transpose(1, 2)  # [B, T, 8192]

    ple_out = Z + F.silu(conv_out)
    new_state = PLEState(prev_tokens=new_prev_tokens, conv_state=new_conv_state)
    return ple_out, E_ple, new_state


# =============================================================================
# 4. Linear Attention / Gated DeltaNet
# =============================================================================

@dataclass
class GDNState:
    conv_state: torch.Tensor        # [B, 8192, 3] bf16 (raw pre-conv qkv history)
    recurrent_state: torch.Tensor   # [B, 32, 128, 128] fp32 (d_k, d_v)


def init_gdn_state(batch_size: int, cfg: Qwen4Config, dtype: torch.dtype = torch.bfloat16) -> GDNState:
    qkv_dim = (
        cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
        + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    )  # 8192
    return GDNState(
        conv_state=torch.zeros((batch_size, qkv_dim, cfg.linear_conv_kernel_dim - 1), dtype=dtype),
        recurrent_state=torch.zeros(
            (batch_size, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            dtype=torch.float32,
        ),
    )


def gdn_recurrent(
    q: torch.Tensor,      # [B, T, H, D] fp32 (already L2-normed and scaled by D^-0.5)
    k: torch.Tensor,      # [B, T, H, D] fp32 (already L2-normed)
    v: torch.Tensor,      # [B, T, H, D] fp32
    g: torch.Tensor,      # [B, T, H] fp32 (<= 0)
    beta: torch.Tensor,   # [B, T, H] fp32
    initial_state: Optional[torch.Tensor] = None,  # [B, H, D, D] fp32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step FP32 Gated DeltaNet recurrence."""
    B, T, H, D = q.shape
    S = (
        torch.zeros((B, H, D, D), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float().clone()
    )
    out = torch.empty((B, T, H, D), dtype=torch.float32, device=q.device)

    for t in range(T):
        q_t = q[:, t]                                     # [B, H, D]
        k_t = k[:, t]                                     # [B, H, D]
        v_t = v[:, t]                                     # [B, H, D]
        g_t = torch.exp(g[:, t]).unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        beta_t = beta[:, t].unsqueeze(-1)                 # [B, H, 1]

        S = S * g_t
        kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)      # [B, H, D]
        delta = (v_t - kv_mem) * beta_t                   # [B, H, D]
        S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)   # [B, H, D, D]
        out[:, t] = (S * q_t.unsqueeze(-1)).sum(dim=-2)   # [B, H, D]

    return out, S


def gdn_chunkwise(
    q: torch.Tensor,      # [B, T, H, D] fp32 (already L2-normed and scaled by D^-0.5)
    k: torch.Tensor,      # [B, T, H, D] fp32 (already L2-normed)
    v: torch.Tensor,      # [B, T, H, D] fp32
    g: torch.Tensor,      # [B, T, H] fp32 (<= 0)
    beta: torch.Tensor,   # [B, T, H] fp32
    initial_state: Optional[torch.Tensor] = None,  # [B, H, D, D] fp32
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise-64 WY FP32 Gated DeltaNet prefill update."""
    B, T, H, D = q.shape
    # Transpose to [B, H, T, ...]
    qf = q.transpose(1, 2).contiguous().float()
    kf = k.transpose(1, 2).contiguous().float()
    vf = v.transpose(1, 2).contiguous().float()
    gf = g.transpose(1, 2).contiguous().float()
    bf = beta.transpose(1, 2).contiguous().float()

    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        gf = F.pad(gf, (0, pad))
        bf = F.pad(bf, (0, pad))

    T_pad = T + pad
    N = T_pad // chunk_size
    C = chunk_size

    v_beta = vf * bf.unsqueeze(-1)
    k_beta = kf * bf.unsqueeze(-1)

    qf = qf.view(B, H, N, C, D)
    kf = kf.view(B, H, N, C, D)
    v_beta = v_beta.view(B, H, N, C, D)
    k_beta = k_beta.view(B, H, N, C, D)
    gf = gf.view(B, H, N, C)

    g_cum = gf.cumsum(dim=-1)  # [B, H, N, C]
    # Safe lower-triangular exp(g_cum[r] - g_cum[c]): tril() BEFORE exp() prevents upper-tri overflow
    diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, H, N, C, C]
    decay_mask = diff.tril(diagonal=0).exp().tril(diagonal=0)  # inclusive lower-tri (diag=1)

    upper_incl_diag = torch.triu(torch.ones((C, C), dtype=torch.bool, device=q.device), diagonal=0)
    # Solve (I + L) M = I where L is strictly lower triangular: L_{r,c} = (k_beta @ k^T) * decay_mask (r > c)
    L = ((k_beta @ kf.transpose(-1, -2)) * decay_mask).masked_fill(upper_incl_diag, 0.0)
    eye = torch.eye(C, dtype=torch.float32, device=q.device)
    # Solve (I + L) @ [v_beta, k_beta * exp(g_cum)] directly via triangular solve
    u_all = torch.linalg.solve_triangular(eye + L, v_beta, upper=False, unitriangular=True)
    w_all = torch.linalg.solve_triangular(
        eye + L, k_beta * g_cum.exp().unsqueeze(-1), upper=False, unitriangular=True
    )

    S = (
        torch.zeros((B, H, D, D), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float().clone()
    )
    out = torch.empty((B, H, N, C, D), dtype=torch.float32, device=q.device)

    for i in range(N):
        q_i = qf[:, :, i]                      # [B, H, C, D]
        k_i = kf[:, :, i]                      # [B, H, C, D]
        u_i = u_all[:, :, i]                   # [B, H, C, D]
        w_i = w_all[:, :, i]                   # [B, H, C, D]
        g_i = g_cum[:, :, i]                   # [B, H, C]
        dm_i = decay_mask[:, :, i]             # [B, H, C, C]

        v_new = u_i - w_i @ S                  # [B, H, C, D]
        attn_intra = (q_i @ k_i.transpose(-1, -2)) * dm_i
        attn_inter = (q_i * g_i.exp().unsqueeze(-1)) @ S
        out[:, :, i] = attn_inter + attn_intra @ v_new

        g_end = g_i[:, :, -1]                  # [B, H]
        k_decayed = k_i * (g_end.unsqueeze(-1) - g_i).exp().unsqueeze(-1)
        S = S * g_end.exp().unsqueeze(-1).unsqueeze(-1) + k_decayed.transpose(-1, -2) @ v_new

    out = out.reshape(B, H, T_pad, D)[:, :, :T, :].transpose(1, 2).contiguous()
    return out, S


def linear_attn_forward(
    x: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    state: GDNState,
    cfg: Qwen4Config,
    mode: str = "auto",
) -> Tuple[torch.Tensor, GDNState]:
    """Gated DeltaNet forward pass.

    mode: "recurrent", "chunkwise", or "auto" (chunkwise for T > 1, recurrent for T == 1).
    """
    B, T, _ = x.shape
    in_dtype = x.dtype

    qkv_raw = F.linear(x, weights["linear_attn.in_proj_qkv.weight"])   # [B, T, 8192]
    z = F.linear(x, weights["linear_attn.in_proj_z.weight"]).view(
        B, T, cfg.linear_num_value_heads, cfg.linear_value_head_dim
    )  # [B, T, 32, 128]
    b_raw = F.linear(x, weights["linear_attn.in_proj_b.weight"])       # [B, T, 32]
    a_raw = F.linear(x, weights["linear_attn.in_proj_a.weight"])       # [B, T, 32]

    # Causal depthwise conv1d k=4 on RAW pre-conv history (len 3) + SiLU
    conv_pad = cfg.linear_conv_kernel_dim - 1  # 3
    x_conv = torch.cat([state.conv_state, qkv_raw.transpose(1, 2)], dim=-1)  # [B, 8192, 3 + T]
    new_conv_state = x_conv[:, :, -conv_pad:].clone()
    mixed_qkv = F.conv1d(
        x_conv,
        weights["linear_attn.conv1d.weight"],
        bias=None,
        stride=1,
        padding=0,
        groups=qkv_raw.shape[-1],
    ).transpose(1, 2)
    mixed_qkv = F.silu(mixed_qkv)

    qk_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim       # 2048
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim    # 4096
    q, k, v = torch.split(mixed_qkv, [qk_dim, qk_dim, v_dim], dim=-1)
    q = q.view(B, T, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
    k = k.view(B, T, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
    v = v.view(B, T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)

    repeat_factor = cfg.linear_num_value_heads // cfg.linear_num_key_heads  # 2
    q = q.repeat_interleave(repeat_factor, dim=-2)
    k = k.repeat_interleave(repeat_factor, dim=-2)

    # Gates in FP32
    beta = torch.sigmoid(b_raw.float())  # [B, T, 32]
    A_log = weights["linear_attn.A_log"].float()
    dt_bias = weights["linear_attn.dt_bias"].float()
    g = -torch.exp(A_log) * F.softplus(a_raw.float() + dt_bias)  # [B, T, 32]

    # L2-norm Q, K in FP32, scale Q by 128^-0.5
    qf = q.float()
    kf = k.float()
    vf = v.float()
    qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
    kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf * (cfg.linear_key_head_dim ** -0.5)

    use_chunk = (mode == "chunkwise") or (mode == "auto" and T > 1)
    if use_chunk:
        o_fp32, new_S = gdn_chunkwise(qf, kf, vf, g, beta, initial_state=state.recurrent_state, chunk_size=64)
    else:
        o_fp32, new_S = gdn_recurrent(qf, kf, vf, g, beta, initial_state=state.recurrent_state)

    o = o_fp32.to(in_dtype)
    o = qwen4_rms_norm_gated_sigmoid(o, z, weights["linear_attn.norm.weight"], eps=cfg.rms_norm_eps)
    o = o.reshape(B, T, v_dim)
    out = F.linear(o, weights["linear_attn.out_proj.weight"])
    return out, GDNState(conv_state=new_conv_state, recurrent_state=new_S)


# =============================================================================
# 5. Full Attention + QSA Sparse Indexer
# =============================================================================

def compute_rope_cos_sin(
    positions: torch.Tensor,
    rotary_dim: int = 64,
    theta: float = 10000000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute NeoX RoPE cos/sin [T, rotary_dim] in FP32."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=positions.device) / float(rotary_dim)))
    freqs = torch.outer(positions.float(), inv_freq)  # [T, rotary_dim // 2]
    emb = torch.cat([freqs, freqs], dim=-1)           # [T, rotary_dim]
    return emb.cos(), emb.sin()


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 64,
) -> torch.Tensor:
    """Apply partial NeoX RoPE on x[..., :rotary_dim].

    x: [B, T, ..., D], cos/sin: [T, rotary_dim] FP32.
    """
    in_dtype = x.dtype
    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]

    half = rotary_dim // 2
    rot_half = torch.cat([-x_rot[..., half:], x_rot[..., :half]], dim=-1)

    # Broadcast cos/sin [T, rotary_dim] to x_rot [B, T, ..., rotary_dim]
    view_shape = [1, x.shape[1]] + [1] * (x.ndim - 3) + [rotary_dim]
    c = cos.view(*view_shape)
    s = sin.view(*view_shape)

    y_rot = (x_rot * c + rot_half * s).to(in_dtype)
    return torch.cat([y_rot, x_pass], dim=-1)


@dataclass
class FullAttnCache:
    k_cache: Optional[torch.Tensor] = None       # [B, L, 2, 256] bf16 (post-norm, post-RoPE)
    v_cache: Optional[torch.Tensor] = None       # [B, L, 2, 256] bf16
    k_raw_cache: Optional[torch.Tensor] = None   # [B, L, 128] bf16 (pre-compress indexer keys)
    k_hat_cache: Optional[torch.Tensor] = None   # [B, G, 128] bf16 (compressed, normed, RoPE'd at pos=4g)


def qsa_build_sparse_mask(
    q_idx: torch.Tensor,         # [B, T_q, 4, 128] bf16 (normed + RoPE'd at q_positions)
    k_hat: Optional[torch.Tensor],  # [B, G_total, 128] bf16 (normed + RoPE'd at pos=4g)
    q_positions: torch.Tensor,   # [T_q] int64 (0-indexed KV positions of queries)
    total_kv_len: int,
    compress_ratio: int = 4,
    topk_blocks: int = 512,
    head_dim: int = 128,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute exact QSA sparse attention boolean keep-mask [B, T_q, total_kv_len].

    For each query at absolute position t:
      - causal visible complete blocks: g < (t + 1) // 4
      - select top min(topk_blocks, vis) blocks by s_{t,g} = (1/sqrt(128)) * sum_h ReLU(q_{t,h} · k_hat_g)
      - expand each selected block g to 4 tokens [4g..4g+3]
      - append (t + 1) % 4 tail tokens [4 * ((t + 1) // 4) .. t]
    Returns (keep_mask [B, T_q, total_kv_len] bool, scores [B, T_q, G_total] fp32 or None).
    """
    B, T_q, _, _ = q_idx.shape
    device = q_idx.device
    keep_mask = torch.zeros((B, T_q, total_kv_len), dtype=torch.bool, device=device)

    vis = (q_positions + 1) // compress_ratio  # [T_q], number of causally visible complete blocks
    scores = None

    if k_hat is not None and k_hat.shape[1] > 0:
        G_total = k_hat.shape[1]
        # dots: [B, T_q, G_total, 4]
        dots = torch.einsum("bthd,bgd->btgh", q_idx.float(), k_hat.float())
        scores = torch.relu(dots).sum(dim=-1) * (head_dim ** -0.5)  # [B, T_q, G_total]

        g_range = torch.arange(G_total, device=device)
        non_causal = g_range.view(1, 1, G_total) >= vis.view(1, T_q, 1)
        masked_scores = scores.masked_fill(non_causal, float("-inf"))

        k_sel = min(topk_blocks, G_total)
        top_vals, top_blocks = torch.topk(masked_scores, k=k_sel, dim=-1)  # [B, T_q, k_sel]
        valid = torch.isfinite(top_vals)  # True iff block < vis[t]

        # Expand block g -> [4g, 4g+1, 4g+2, 4g+3]
        offs = torch.arange(compress_ratio, device=device)
        tok_idx = (top_blocks.unsqueeze(-1) * compress_ratio + offs).reshape(B, T_q, k_sel * compress_ratio)
        tok_valid = valid.unsqueeze(-1).expand(B, T_q, k_sel, compress_ratio).reshape(B, T_q, k_sel * compress_ratio)

        # Scatter valid block tokens into keep_mask
        safe_idx = tok_idx.clamp(0, total_kv_len - 1)
        keep_mask.scatter_(dim=-1, index=safe_idx, src=tok_valid)

    # Append tail tokens [4 * vis[t] .. q_positions[t]]
    kv_range = torch.arange(total_kv_len, device=device).view(1, 1, total_kv_len)
    tail_start = (vis * compress_ratio).view(1, T_q, 1)
    tail_end = q_positions.view(1, T_q, 1)
    tail_mask = (kv_range >= tail_start) & (kv_range <= tail_end)
    keep_mask = keep_mask | tail_mask

    return keep_mask, scores


def full_attn_forward(
    x: torch.Tensor,
    positions: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    cache: FullAttnCache,
    cfg: Qwen4Config,
    force_dense: bool = False,
    return_mask: bool = False,
):
    """Full GQA + QSA Sparse Indexer forward pass (used for layers 3,7,...,39 and mtp.layers.0)."""
    B, T, _ = x.shape
    in_dtype = x.dtype

    # 1. Q, gate, K, V projections
    qg = F.linear(x, weights["self_attn.q_proj.weight"]).view(
        B, T, cfg.num_attention_heads, cfg.head_dim * 2
    )
    q, gate = torch.chunk(qg, 2, dim=-1)  # each [B, T, 16, 256]
    k = F.linear(x, weights["self_attn.k_proj.weight"]).view(
        B, T, cfg.num_key_value_heads, cfg.head_dim
    )  # [B, T, 2, 256]
    v = F.linear(x, weights["self_attn.v_proj.weight"]).view(
        B, T, cfg.num_key_value_heads, cfg.head_dim
    )  # [B, T, 2, 256]

    # 2. Per-head RMSNorm (1+w) + Partial NeoX RoPE on [0:64]
    q = qwen4_rms_norm(q, weights["self_attn.q_norm.weight"], group_size=None, eps=cfg.rms_norm_eps)
    k = qwen4_rms_norm(k, weights["self_attn.k_norm.weight"], group_size=None, eps=cfg.rms_norm_eps)

    cos, sin = compute_rope_cos_sin(positions, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta)
    q = apply_partial_rope(q, cos, sin, rotary_dim=cfg.rotary_dim)
    k = apply_partial_rope(k, cos, sin, rotary_dim=cfg.rotary_dim)

    # Update KV cache
    if cache.k_cache is None:
        k_all, v_all = k, v
    else:
        k_all = torch.cat([cache.k_cache, k], dim=1)
        v_all = torch.cat([cache.v_cache, v], dim=1)
    L_kv = k_all.shape[1]

    # 3. Weight-free QSA Indexer
    idx_qk = F.linear(x, weights["self_attn.indexer.index_qk_proj.weight"])  # [B, T, 640]
    q_idx_dim = cfg.indexer_n_heads * cfg.indexer_head_dim  # 512
    q_idx_raw, k_raw_new = torch.split(idx_qk, [q_idx_dim, cfg.indexer_head_dim], dim=-1)
    q_idx = q_idx_raw.view(B, T, cfg.indexer_n_heads, cfg.indexer_head_dim)
    q_idx = qwen4_rms_norm(
        q_idx, weights["self_attn.indexer.q_layernorm.weight"], group_size=None, eps=cfg.rms_norm_eps
    )
    q_idx = apply_partial_rope(q_idx, cos, sin, rotary_dim=cfg.rotary_dim)

    # Append k_raw and compress any newly completed 4-token blocks
    prev_L = 0 if cache.k_raw_cache is None else cache.k_raw_cache.shape[1]
    prev_G = prev_L // cfg.indexer_compress_ratio
    k_raw_all = k_raw_new if cache.k_raw_cache is None else torch.cat([cache.k_raw_cache, k_raw_new], dim=1)
    new_G = L_kv // cfg.indexer_compress_ratio

    k_hat_all = cache.k_hat_cache
    if new_G > prev_G:
        cr = cfg.indexer_compress_ratio
        new_blocks_raw = k_raw_all[:, prev_G * cr : new_G * cr, :].view(B, new_G - prev_G, cr, cfg.indexer_head_dim)
        # FP32 mean -> BF16 -> k_layernorm (1+w) -> 64-dim partial RoPE at pos=4g
        k_mean = new_blocks_raw.float().mean(dim=2).to(in_dtype)
        k_hat_new = qwen4_rms_norm(
            k_mean, weights["self_attn.indexer.k_layernorm.weight"], group_size=None, eps=cfg.rms_norm_eps
        )
        block_positions = torch.arange(prev_G, new_G, dtype=torch.int64, device=x.device) * cr
        b_cos, b_sin = compute_rope_cos_sin(block_positions, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta)
        k_hat_new = apply_partial_rope(k_hat_new, b_cos, b_sin, rotary_dim=cfg.rotary_dim)
        k_hat_all = k_hat_new if k_hat_all is None else torch.cat([k_hat_all, k_hat_new], dim=1)

    new_cache = FullAttnCache(
        k_cache=k_all,
        v_cache=v_all,
        k_raw_cache=k_raw_all,
        k_hat_cache=k_hat_all,
    )

    # Query KV-cache positions (0-indexed within cache: [prev_L .. L_kv-1])
    kv_q_positions = torch.arange(prev_L, L_kv, dtype=torch.int64, device=x.device)
    if force_dense:
        kv_idx = torch.arange(L_kv, dtype=torch.int64, device=x.device)
        keep_mask = (kv_idx.view(1, 1, L_kv) <= kv_q_positions.view(1, T, 1)).expand(B, T, L_kv)
    else:
        keep_mask, _ = qsa_build_sparse_mask(
            q_idx=q_idx,
            k_hat=k_hat_all,
            q_positions=kv_q_positions,
            total_kv_len=L_kv,
            compress_ratio=cfg.indexer_compress_ratio,
            topk_blocks=cfg.indexer_topk_blocks,
            head_dim=cfg.indexer_head_dim,
        )

    # 4. Sparse GQA (16Q / 2KV, scale 256^-0.5, FP32 softmax)
    gqa_rep = cfg.num_attention_heads // cfg.num_key_value_heads  # 8
    q_h = q.transpose(1, 2)                                       # [B, 16, T, 256]
    k_h = k_all.transpose(1, 2).repeat_interleave(gqa_rep, dim=1) # [B, 16, L_kv, 256]
    v_h = v_all.transpose(1, 2).repeat_interleave(gqa_rep, dim=1) # [B, 16, L_kv, 256]

    scale = cfg.head_dim ** -0.5
    attn_scores = torch.matmul(q_h.float(), k_h.float().transpose(-1, -2)) * scale  # [B, 16, T, L_kv]
    attn_scores = attn_scores.masked_fill(~keep_mask.unsqueeze(1), float("-inf"))
    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(in_dtype)
    attn_out = torch.matmul(attn_weights, v_h).transpose(1, 2).contiguous()  # [B, T, 16, 256]

    # 5. Output sigmoid gate & o_proj
    attn_out = (attn_out * torch.sigmoid(gate.float())).to(in_dtype)
    attn_out = attn_out.reshape(B, T, cfg.num_attention_heads * cfg.head_dim)
    out = F.linear(attn_out, weights["self_attn.o_proj.weight"])
    if return_mask:
        return out, new_cache, keep_mask
    return out, new_cache


# =============================================================================
# 6. MoE (256 Routed Top-8 + Sigmoid-Gated Shared Expert)
# =============================================================================

def moe_forward(
    x: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    cfg: Qwen4Config,
) -> torch.Tensor:
    """Sparse MoE block: FP32 softmax before top-8, renormalize, cast to BF16 + shared expert."""
    B, T, H = x.shape
    in_dtype = x.dtype
    x_flat = x.reshape(-1, H)  # [N, 2048]
    N = x_flat.shape[0]

    # Router: FP32 softmax BEFORE topk(k=8), renormalize, cast weights to BF16
    router_logits = F.linear(x_flat, weights["mlp.gate.weight"])  # [N, 256]
    router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    top_weights, top_indices = torch.topk(router_probs, k=cfg.num_experts_per_tok, dim=-1)
    top_weights = (top_weights / top_weights.sum(dim=-1, keepdim=True)).to(in_dtype)  # [N, 8] BF16

    # Routed experts
    gate_up_all = weights["mlp.experts.gate_up_proj"]  # [256, 1024, 2048]
    down_all = weights["mlp.experts.down_proj"]        # [256, 2048, 512]
    routed_out = torch.zeros_like(x_flat)

    expert_mask = F.one_hot(top_indices, num_classes=cfg.num_experts).permute(2, 1, 0)  # [E, K, N]
    active_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1)

    for e_t in active_experts:
        e = int(e_t.item())
        slot_idx, tok_idx = torch.where(expert_mask[e])
        xe = x_flat[tok_idx]
        gu = F.linear(xe, gate_up_all[e])
        g_e, u_e = gu[:, :cfg.moe_intermediate_size], gu[:, cfg.moe_intermediate_size:]
        he = F.silu(g_e) * u_e
        ye = F.linear(he, down_all[e])
        ye = ye * top_weights[tok_idx, slot_idx].unsqueeze(-1)
        routed_out.index_add_(0, tok_idx, ye.to(in_dtype))

    # Shared expert + scalar sigmoid gate
    sh_g = F.linear(x_flat, weights["mlp.shared_expert.gate_proj.weight"])
    sh_u = F.linear(x_flat, weights["mlp.shared_expert.up_proj.weight"])
    sh_out = F.linear(F.silu(sh_g) * sh_u, weights["mlp.shared_expert.down_proj.weight"])
    sh_gate = torch.sigmoid(F.linear(x_flat, weights["mlp.shared_expert_gate.weight"]))
    sh_out = sh_gate * sh_out

    return (routed_out + sh_out).view(B, T, H)


# =============================================================================
# Decoder Layer & MTP Layer
# =============================================================================

def decoder_layer_forward(
    X: torch.Tensor,
    layer_idx: int,
    layer_type: str,
    positions: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    layer_state,
    cfg: Qwen4Config,
    input_ids: Optional[torch.Tensor] = None,
    ple_state: Optional[PLEState] = None,
    ngram_lookup_fn=None,
    gdn_mode: str = "auto",
) -> Tuple[torch.Tensor, object, Optional[PLEState], Optional[Dict[str, torch.Tensor]]]:
    """Run one full Qwen4 decoder layer on 4-branch residual X [B, T, 8192]."""
    ple_extras = None
    new_ple_state = ple_state

    # 1. Optional PLE (before attn_hyper_connection in 0-indexed Layer 1)
    if layer_idx in cfg.ple_layer_indices:
        assert input_ids is not None and ple_state is not None and ngram_lookup_fn is not None
        ple_out, E_ple, new_ple_state = ple_forward(
            X=X,
            input_ids=input_ids,
            weights=weights,
            ngram_lookup_fn=ngram_lookup_fn,
            state=ple_state,
            cfg=cfg,
        )
        X = X + ple_out
        ple_extras = {"E_ple": E_ple, "ple_out": ple_out}

    # 2. Attention sub-block with hyper-connection
    x_in, xhat_attn = hc_prepare(
        X,
        weights["attn_hyper_connection.hc_norm.weight"],
        weights["attn_hyper_connection.input_mix_weight_down.weight"],
        weights["attn_hyper_connection.input_mix_weight_up.weight"],
        hc_count=cfg.hc_count,
        hidden_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
    )
    if layer_type == "linear_attention":
        attn_out, new_layer_state = linear_attn_forward(x_in, weights, layer_state, cfg, mode=gdn_mode)
    elif layer_type == "full_attention":
        attn_out, new_layer_state = full_attn_forward(x_in, positions, weights, layer_state, cfg)
    else:
        raise ValueError(f"Unknown layer_type: {layer_type}")

    X = hc_combine(
        X,
        xhat_attn,
        attn_out,
        weights["attn_hyper_connection.block_inject_weight.weight"],
        hc_count=cfg.hc_count,
    )

    # 3. MoE sub-block with hyper-connection
    x_in_mlp, xhat_mlp = hc_prepare(
        X,
        weights["mlp_hyper_connection.hc_norm.weight"],
        weights["mlp_hyper_connection.input_mix_weight_down.weight"],
        weights["mlp_hyper_connection.input_mix_weight_up.weight"],
        hc_count=cfg.hc_count,
        hidden_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
    )
    mlp_out = moe_forward(x_in_mlp, weights, cfg)
    X = hc_combine(
        X,
        xhat_mlp,
        mlp_out,
        weights["mlp_hyper_connection.block_inject_weight.weight"],
        hc_count=cfg.hc_count,
    )

    return X, new_layer_state, new_ple_state, ple_extras


def mtp_forward(
    embed: torch.Tensor,          # [B, T, 2048] bf16
    hc_hidden: torch.Tensor,      # [B, T, 8192] bf16
    positions: torch.Tensor,      # [T] int64
    mtp_weights: Dict[str, torch.Tensor],
    lm_head_weight: torch.Tensor, # [248320, 2048] bf16
    mtp_cache: FullAttnCache,
    cfg: Qwen4Config,
    pre_fc_hidden_group_size: Optional[int] = None,  # MUST be None (ungrouped 8192)!
) -> Tuple[torch.Tensor, torch.Tensor, FullAttnCache]:
    """Run Qwen4 MTP module for 1 step (or prefill sequence).

    Returns:
        logits:       [B, T, vocab_size] fp32
        multi_hidden: [B, T, 8192] bf16 (input hc_hidden for next self-draft step)
        new_cache:    updated FullAttnCache for mtp.layers.0
    """
    B, T, _ = embed.shape
    e_hat = qwen4_rms_norm(
        embed, mtp_weights["pre_fc_norm_embedding.weight"], group_size=None, eps=cfg.rms_norm_eps
    )
    h_hat = qwen4_rms_norm(
        hc_hidden, mtp_weights["pre_fc_norm_hidden.weight"], group_size=pre_fc_hidden_group_size, eps=cfg.rms_norm_eps
    )

    e_proj = F.linear(e_hat, mtp_weights["fc_embedding.weight"])  # [B, T, 2048]
    h_proj = F.linear(
        h_hat.view(B, T, cfg.hc_count, cfg.hidden_size), mtp_weights["fc_hidden.weight"]
    )  # [B, T, 4, 2048]
    H_in = (e_proj.unsqueeze(-2) + h_proj).reshape(B, T, cfg.hc_dim)

    # Extract layer-0 weights with prefix "layers.0." stripped
    l0_weights = {k[len("layers.0."):]: v for k, v in mtp_weights.items() if k.startswith("layers.0.")}
    multi_hidden, new_cache, _, _ = decoder_layer_forward(
        X=H_in,
        layer_idx=-1,  # no PLE in MTP
        layer_type="full_attention",
        positions=positions,
        weights=l0_weights,
        layer_state=mtp_cache,
        cfg=cfg,
    )

    # MTP hyper_connection_mixer (use_combine=False -> straight to lm_head)
    mtp_x, _ = hc_prepare(
        multi_hidden,
        mtp_weights["hyper_connection_mixer.hc_norm.weight"],
        mtp_weights["hyper_connection_mixer.input_mix_weight_down.weight"],
        mtp_weights["hyper_connection_mixer.input_mix_weight_up.weight"],
        hc_count=cfg.hc_count,
        hidden_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
    )
    logits = F.linear(mtp_x, lm_head_weight).float()
    return logits, multi_hidden, new_cache


# =============================================================================
# Streaming Checkpoint Loader & Model Runner
# =============================================================================

@dataclass
class Qwen4ModelState:
    ple_state: PLEState
    layer_states: List[object]   # GDNState or FullAttnCache per layer
    seq_len: int = 0


class SafetensorsStore:
    """Streaming mmap-backed safetensors reader with per-call handle scoping & PLE slice lookup.

    Opens only the shards required for the current layer/lookup so process RSS stays low (~2-4 GB)
    without holding all 33 shards mapped simultaneously or loading the 41 GB PLE n-gram table.
    """

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(index_path, "r") as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]

    def get_tensor(self, key: str) -> torch.Tensor:
        shard = self.weight_map[key]
        with safe_open(os.path.join(self.model_dir, shard), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def load_prefix(self, prefix: str, exclude_substr: Optional[str] = None) -> Dict[str, torch.Tensor]:
        by_shard: Dict[str, List[str]] = {}
        for k, shard in self.weight_map.items():
            if not k.startswith(prefix):
                continue
            if exclude_substr is not None and exclude_substr in k:
                continue
            by_shard.setdefault(shard, []).append(k)

        out: Dict[str, torch.Tensor] = {}
        for shard, keys in by_shard.items():
            with safe_open(os.path.join(self.model_dir, shard), framework="pt", device="cpu") as f:
                for k in keys:
                    out[k[len(prefix):]] = f.get_tensor(k)
        return out

    def lookup_ple_ngrams(
        self,
        indices: torch.Tensor,  # [B, T, 16] int64
        layer_idx: int = 1,
        shard_rows: int = 1250028,
        head_dim: int = 128,
    ) -> torch.Tensor:
        """Directly slice only the required rows from the 128 PLE n-gram shards (0 RAM bloat)."""
        flat_idx = indices.reshape(-1).tolist()
        n = len(flat_idx)
        out = torch.empty((n, head_dim), dtype=torch.bfloat16)

        base = f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_"
        by_file: Dict[str, Dict[str, List[Tuple[int, int]]]] = {}
        for pos, gidx in enumerate(flat_idx):
            sid = gidx // shard_rows
            row = gidx % shard_rows
            key = f"{base}{sid}.weight"
            shard_file = self.weight_map[key]
            by_file.setdefault(shard_file, {}).setdefault(key, []).append((pos, row))

        for shard_file, key_map in by_file.items():
            with safe_open(os.path.join(self.model_dir, shard_file), framework="pt", device="cpu") as f:
                for key, pairs in key_map.items():
                    sl = f.get_slice(key)
                    for pos, row in pairs:
                        out[pos] = sl[row]

        return out.view(*indices.shape, head_dim)


class Qwen4StreamingModel:
    """Streaming pure-PyTorch CPU Qwen4-35B-A3B model."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.cfg = Qwen4Config.from_checkpoint(model_dir)
        self.store = SafetensorsStore(model_dir)

    def init_state(self, batch_size: int = 1) -> Qwen4ModelState:
        layer_states = []
        for ltype in self.cfg.layer_types:
            if ltype == "linear_attention":
                layer_states.append(init_gdn_state(batch_size, self.cfg))
            else:
                layer_states.append(FullAttnCache())
        return Qwen4ModelState(
            ple_state=init_ple_state(batch_size, self.cfg),
            layer_states=layer_states,
            seq_len=0,
        )

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        embed_w = self.store.get_tensor("model.language_model.embed_tokens.weight")
        return F.embedding(input_ids, embed_w)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        state: Qwen4ModelState,
        capture_layers: Optional[set] = None,
        gdn_mode: str = "auto",
        return_all_logits: bool = False,
    ) -> Dict[str, object]:
        """Run full 40-layer backbone streaming 1 layer at a time."""
        B, T = input_ids.shape
        positions = torch.arange(state.seq_len, state.seq_len + T, dtype=torch.int64)

        embed_out = self.embed(input_ids)  # [B, T, 2048] bf16
        X = embed_out.repeat(1, 1, self.cfg.hc_count)  # [B, T, 8192] bf16

        captured: Dict[str, torch.Tensor] = {}
        if capture_layers is not None:
            captured["embed"] = embed_out.clone()

        def ngram_lookup(indices: torch.Tensor) -> torch.Tensor:
            return self.store.lookup_ple_ngrams(
                indices,
                layer_idx=1,
                shard_rows=self.cfg.ple_shard_rows,
                head_dim=self.cfg.ple_head_dim,
            )

        for i in range(self.cfg.num_hidden_layers):
            prefix = f"model.language_model.layers.{i}."
            lweights = self.store.load_prefix(prefix, exclude_substr="ngram_embedding.shard_")
            X, new_lstate, new_ple_state, ple_extras = decoder_layer_forward(
                X=X,
                layer_idx=i,
                layer_type=self.cfg.layer_types[i],
                positions=positions,
                weights=lweights,
                layer_state=state.layer_states[i],
                cfg=self.cfg,
                input_ids=input_ids,
                ple_state=state.ple_state,
                ngram_lookup_fn=ngram_lookup,
                gdn_mode=gdn_mode,
            )
            state.layer_states[i] = new_lstate
            if new_ple_state is not None:
                state.ple_state = new_ple_state

            if capture_layers is not None:
                if ple_extras is not None:
                    captured["ple_l1_e_ple"] = ple_extras["E_ple"].clone()
                    captured["ple_l1_out"] = ple_extras["ple_out"].clone()
                if i in capture_layers:
                    captured[f"after_l{i}"] = X.clone()

            del lweights
            gc.collect()

        # Final hyper-connection mixer (use_combine=False, NO extra RMSNorm!)
        final_w = self.store.load_prefix("model.language_model.hyper_connection_mixer.")
        final_x, _ = hc_prepare(
            X,
            final_w["hc_norm.weight"],
            final_w["input_mix_weight_down.weight"],
            final_w["input_mix_weight_up.weight"],
            hc_count=self.cfg.hc_count,
            hidden_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        )
        del final_w

        lm_head_w = self.store.get_tensor("lm_head.weight")
        if return_all_logits:
            logits = F.linear(final_x, lm_head_w).float()
        else:
            logits = F.linear(final_x[:, -1:, :], lm_head_w).float()  # [B, 1, vocab]
        del lm_head_w

        state.seq_len += T
        return {
            "logits": logits,
            "final_x": final_x,
            "hc_hidden": X,
            "captured": captured,
        }

    @torch.no_grad()
    def mtp_step(
        self,
        next_token_ids: torch.Tensor,   # [B, T] int64
        hc_hidden: torch.Tensor,        # [B, T, 8192] bf16
        positions: torch.Tensor,        # [T] int64
        mtp_cache: FullAttnCache,
        pre_fc_hidden_group_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, FullAttnCache]:
        """Run MTP forward pass streaming mtp.* weights."""
        embed = self.embed(next_token_ids)
        mtp_w = self.store.load_prefix("mtp.")
        lm_head_w = self.store.get_tensor("lm_head.weight")
        logits, multi_hidden, new_cache = mtp_forward(
            embed=embed,
            hc_hidden=hc_hidden,
            positions=positions,
            mtp_weights=mtp_w,
            lm_head_weight=lm_head_w,
            mtp_cache=mtp_cache,
            cfg=self.cfg,
            pre_fc_hidden_group_size=pre_fc_hidden_group_size,
        )
        del mtp_w, lm_head_w
        return logits, multi_hidden, new_cache
