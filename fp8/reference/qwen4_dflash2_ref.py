"""Exact CPU Reference Oracle for Qwen4-35B-A3B-Dflash2.

100% CPU-only PyTorch reference implementation matching:
  - `Qwen4-35B-A3B-Dflash2/config.json` (81 BF16 tensors)
  - Upstream vLLM `qwen3_dflash.py`, `qwen3_dflash2.py`, `dflash2/speculator.py`,
    and `flashinfer_gaudi/dflash2.py`.

Shares `embed_tokens` and `lm_head` with `Qwen4-35B-A3B-FP8`
(verified: `embed_tokens[248077]` is non-zero with L2 norm ~0.4019).

Run strictly on CPU with:
  HABANA_VISIBLE_MODULES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      python3 ...
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

# Allow importing sibling qwen4_ref whether run as module or script
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from qwen4_ref import (  # noqa: E402
    DEFAULT_CHECKPOINT_DIR as DEFAULT_TARGET_CHECKPOINT_DIR,
    HyperConnection,
    ModelState,
    Qwen4ReferenceRunner,
    apply_partial_neox_rope,
    build_rope_cos_sin,
    gemma_rmsnorm,
    quantize_gaudi2_fp8_per_channel,
)

DEFAULT_DFLASH2_CHECKPOINT_DIR = os.environ.get("QWEN4_DF2_DIR", "./models/Qwen4-35B-A3B-Dflash2")

# Empirically & weight-space proven canonical Qwen4 -> DFlash2 tap definition:
# For `target_layer_ids = (19, 23, 27, 31, 35)` (0-based QSA layers), each 2048-dim
# tap is `attn_in[l + 1] = L(l+1).attn_hyper_connection.mix(layer_out[l])`, i.e., the
# collapsed 2048-dim `block_input` entering layers `(20, 24, 28, 32, 36)`.
CANONICAL_TAP_MODE = "next_attn_in"
CANONICAL_TARGET_LAYER_IDS = (19, 23, 27, 31, 35)
CANONICAL_TAP_CAPTURE_LAYERS = (20, 24, 28, 32, 36)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class DFlash2Config:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    sliding_window: int = 2048
    is_causal: bool = True
    use_gemma_norm: bool = False
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 1.0
    layer_types: tuple[str, ...] = ("sliding_attention",) * 5

    # dflash_config fields
    block_size: int = 8
    target_layer_ids: tuple[int, ...] = (19, 23, 27, 31, 35)
    mask_token_id: int = 248077
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    input_embedding_scale: float = 1.0
    output_multiplier: float = 1.0
    final_logit_softcapping: float | None = None
    has_embed_tokens: bool = False

    @property
    def num_draft_steps(self) -> int:
        return self.block_size - 1

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str = DEFAULT_DFLASH2_CHECKPOINT_DIR) -> "DFlash2Config":
        cfg_path = os.path.join(checkpoint_dir, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        dc = raw.get("dflash_config", {})
        rp = raw.get("rope_parameters", {})
        return cls(
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw["head_dim"]),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            vocab_size=int(raw["vocab_size"]),
            sliding_window=int(raw.get("sliding_window", 2048)),
            is_causal=bool(raw.get("is_causal", True)),
            use_gemma_norm=bool(raw.get("use_gemma_norm", False)),
            rope_theta=float(rp.get("rope_theta", raw.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", 1.0)),
            layer_types=tuple(raw.get("layer_types", ["sliding_attention"] * int(raw["num_hidden_layers"]))),
            block_size=int(dc.get("block_size", 8)),
            target_layer_ids=tuple(int(x) for x in dc["target_layer_ids"]),
            mask_token_id=int(dc["mask_token_id"]),
            conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
            conv_group_size=int(dc.get("conv_group_size", 16)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", 16)),
            input_embedding_scale=float(dc.get("input_embedding_scale", 1.0)),
            output_multiplier=float(dc.get("output_multiplier", 1.0)),
            final_logit_softcapping=(
                None if dc.get("final_logit_softcapping") is None else float(dc["final_logit_softcapping"])
            ),
            has_embed_tokens=bool(dc.get("has_embed_tokens", False)),
        )


# ---------------------------------------------------------------------------
# Primitives: Unshifted RMSNorm, Grouped Dynamic Conv, Top-K, Selector
# ---------------------------------------------------------------------------
def unshifted_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    shifted: bool = False,
) -> torch.Tensor:
    """Exact RMSNorm in FP32, cast back to input dtype.

    DFlash2 uses `use_gemma_norm=False` (unshifted `x * rsqrt(mean(x^2)+eps) * w`).
    `shifted=True` is provided solely for empirical A/B ablation of `hidden_norm`.
    """
    if shifted:
        return gemma_rmsnorm(x, weight, eps=eps, group_size=None)
    orig_dtype = x.dtype
    x_f = x.float()
    variance = x_f.square().mean(dim=-1, keepdim=True)
    out = x_f * torch.rsqrt(variance + eps) * weight.float()
    return out.to(orig_dtype)


def grouped_conv_reference(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Exact DFlash2 grouped dynamic convolution (matches `flashinfer_gaudi/dflash2.py:238-280`).

    History resets at every `block_size` boundary.
    Args:
        hidden_states: `[T, hidden_size]`
        delta: `[T, taps, num_groups]`
        base: `[taps, hidden_size]`
    """
    tokens, hidden_size = hidden_states.shape
    assert hidden_size == num_groups * group_size
    assert delta.shape == (tokens, taps, num_groups)
    assert base.shape == (taps, hidden_size)

    blocks = hidden_states.unflatten(-1, (num_groups, group_size))  # [T, G, GS]
    coefficients = base.reshape(1, taps, num_groups, group_size) + delta.unsqueeze(-1)  # [T, taps, G, GS]
    output = coefficients[:, 0] * blocks
    position = torch.arange(tokens, device=hidden_states.device) % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        valid = (position >= tap).reshape(-1, 1, 1)
        output = output + coefficients[:, tap] * shifted * valid
    return output.flatten(-2)


def top_k_deterministic(
    scores: torch.Tensor,
    k: int,
    sorted: bool = True,
    deterministic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Top-K with canonical ascending-token-id tie-breaking (`flashinfer_gaudi/dflash2.py:463-495`).

    Returns:
        `(values, indices)` matching `torch.topk` order.
    """
    values, indices = torch.topk(scores, k, dim=-1, largest=True, sorted=sorted or deterministic)
    if deterministic:
        by_id = torch.argsort(indices, dim=-1, stable=True)
        indices = indices.gather(-1, by_id)
        values = values.gather(-1, by_id)
        by_score = torch.argsort(values, dim=-1, descending=True, stable=True)
        indices = indices.gather(-1, by_score)
        values = values.gather(-1, by_score)
    elif sorted:
        order = torch.argsort(values, dim=-1, descending=True)
        indices = indices.gather(-1, order)
        values = values.gather(-1, order)
    return values, indices


def select_path_greedy(candidate_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Upstream vLLM/Gaudi greedy walk (`flashinfer_gaudi/dflash2.py:414-437`).

    Args:
        candidate_ids: `[B, steps, top_k]` int64
        scores: `[B, steps, top_k, top_k]` fp32 (`scores[b, step, prev, curr]`)
    Returns:
        selected token IDs `[B, steps]` int64
    """
    batch, steps, _ = candidate_ids.shape
    previous = torch.zeros(batch, dtype=torch.long, device=candidate_ids.device)
    batch_indices = torch.arange(batch, dtype=torch.long, device=candidate_ids.device)
    selected: list[torch.Tensor] = []
    for step in range(steps):
        transition_scores = scores[batch_indices, step, previous]
        previous = transition_scores.argmax(dim=-1)
        selected.append(candidate_ids[batch_indices, step, previous])
    return torch.stack(selected, dim=1)


def select_path_viterbi(candidate_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Exact Viterbi DP path maximizing total sum of transition+unary scores.

    At step 0, all predecessor slots hold `anchor_token_id`, so starting score is
    `dp[b, 0, c] = scores[b, 0, 0, c]`. For `step >= 1`:
      `dp[b, step, c] = max_p (dp[b, step-1, p] + scores[b, step, p, c])`
    Backtracks from `argmax_c dp[b, steps-1, c]`.
    """
    batch, steps, top_k = candidate_ids.shape
    scores_f = scores.float()
    dp = scores_f[:, 0, 0, :].clone()  # [B, top_k]
    backptr = torch.zeros((batch, steps, top_k), dtype=torch.long, device=candidate_ids.device)

    for step in range(1, steps):
        # total[b, p, c] = dp[b, p] + scores[b, step, p, c]
        total = dp.unsqueeze(-1) + scores_f[:, step, :, :]  # [B, top_k, top_k]
        best_val, best_prev = total.max(dim=1)  # [B, top_k]
        dp = best_val
        backptr[:, step, :] = best_prev

    best_idx = dp.argmax(dim=-1)  # [B]
    path_idx = [best_idx]
    for step in range(steps - 1, 0, -1):
        best_idx = backptr[torch.arange(batch, device=candidate_ids.device), step, best_idx]
        path_idx.append(best_idx)
    path_idx.reverse()

    batch_indices = torch.arange(batch, dtype=torch.long, device=candidate_ids.device)
    selected = [candidate_ids[batch_indices, step, path_idx[step]] for step in range(steps)]
    return torch.stack(selected, dim=1)


# ---------------------------------------------------------------------------
# DFlash2 Modules
# ---------------------------------------------------------------------------
class DFlashGroupedConv(nn.Module):
    """DFlash2 pre/post grouped dynamic convolution (`taps=2, group_size=16, block_size=8`)."""

    def __init__(
        self,
        kernel_projection: torch.Tensor,
        base_kernel: torch.Tensor,
        hidden_size: int = 2048,
        taps: int = 2,
        group_size: int = 16,
        block_size: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.block_size = block_size
        self.kernel_projection = kernel_projection  # [2 * taps * num_groups, hidden_size] = [512, 2048]
        self.base_kernel = base_kernel  # [2, taps, hidden_size] = [2, 2, 2048]

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = F.linear(hidden_states, self.kernel_projection).unflatten(
            -1, (2, self.taps, self.num_groups)
        )  # [T, 2, taps, num_groups]
        out = grouped_conv_reference(
            hidden_states,
            coefficients[:, 0],
            self.base_kernel[0],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
        )
        return out, coefficients

    def finish(self, hidden_states: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        return grouped_conv_reference(
            hidden_states,
            coefficients[:, 1],
            self.base_kernel[1],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
        )


@dataclass
class DFlash2KVState:
    """Permanent context KV cache for all 5 DFlash2 layers (from accepted target taps)."""

    k_caches: list[torch.Tensor]  # 5 x [T_ctx, 2, 128] bf16
    v_caches: list[torch.Tensor]  # 5 x [T_ctx, 2, 128] bf16
    positions: torch.Tensor  # [T_ctx] int64

    @property
    def ctx_len(self) -> int:
        return int(self.positions.numel())

    def clone(self) -> "DFlash2KVState":
        return DFlash2KVState(
            k_caches=[k.clone() for k in self.k_caches],
            v_caches=[v.clone() for v in self.v_caches],
            positions=self.positions.clone(),
        )

    def append(
        self,
        k_new_list: list[torch.Tensor],
        v_new_list: list[torch.Tensor],
        pos_new: torch.Tensor,
    ) -> None:
        for i in range(len(self.k_caches)):
            self.k_caches[i] = torch.cat([self.k_caches[i], k_new_list[i]], dim=0)
            self.v_caches[i] = torch.cat([self.v_caches[i], v_new_list[i]], dim=0)
        self.positions = torch.cat([self.positions, pos_new.to(torch.int64)], dim=0)

    def truncate(self, new_len: int) -> None:
        for i in range(len(self.k_caches)):
            self.k_caches[i] = self.k_caches[i][:new_len].clone()
            self.v_caches[i] = self.v_caches[i][:new_len].clone()
        self.positions = self.positions[:new_len].clone()


class DFlash2Attention(nn.Module):
    """DFlash2 SWA-2048 causal GQA layer (`16Q/2KV, D=128`, QK-norm, full 128-dim NeoX RoPE)."""

    def __init__(
        self,
        config: DFlash2Config,
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        o_proj: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim**-0.5
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.sliding_window = config.sliding_window
        self.is_causal = config.is_causal
        self.eps = config.rms_norm_eps

        self.q_proj = q_proj  # [2048, 2048]
        self.k_proj = k_proj  # [256, 2048]
        self.v_proj = v_proj  # [256, 2048]
        self.o_proj = o_proj  # [2048, 2048]
        self.q_norm = q_norm  # [128]
        self.k_norm = k_norm  # [128]

    def project_context_kv(
        self,
        normed_context_states: torch.Tensor,
        context_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project normalized context states `[T_ctx, 2048]` to `(k_ctx, v_ctx)` `[T_ctx, 2, 128]`."""
        t_ctx = normed_context_states.shape[0]
        k = F.linear(normed_context_states, self.k_proj).view(t_ctx, self.num_kv_heads, self.head_dim)
        v = F.linear(normed_context_states, self.v_proj).view(t_ctx, self.num_kv_heads, self.head_dim)
        k = unshifted_rmsnorm(k, self.k_norm, eps=self.eps)
        cos, sin = build_rope_cos_sin(context_positions, rotary_dim=self.rotary_dim, theta=self.rope_theta, dtype=k.dtype)
        k = apply_partial_neox_rope(k, cos, sin, rotary_dim=self.rotary_dim)
        return k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        query_positions: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        ctx_positions: torch.Tensor,
        capture: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass for one query block (`T_q = 8`) attending to `[ctx, query]`."""
        t_q = hidden_states.shape[0]
        orig_dtype = hidden_states.dtype

        q = F.linear(hidden_states, self.q_proj).view(t_q, self.num_heads, self.head_dim)
        k_q = F.linear(hidden_states, self.k_proj).view(t_q, self.num_kv_heads, self.head_dim)
        v_q = F.linear(hidden_states, self.v_proj).view(t_q, self.num_kv_heads, self.head_dim)

        q = unshifted_rmsnorm(q, self.q_norm, eps=self.eps)
        k_q = unshifted_rmsnorm(k_q, self.k_norm, eps=self.eps)

        cos, sin = build_rope_cos_sin(query_positions, rotary_dim=self.rotary_dim, theta=self.rope_theta, dtype=q.dtype)
        q = apply_partial_neox_rope(q, cos, sin, rotary_dim=self.rotary_dim)
        k_q = apply_partial_neox_rope(k_q, cos, sin, rotary_dim=self.rotary_dim)

        k_all = torch.cat([k_ctx, k_q], dim=0)  # [T_ctx + T_q, 2, 128]
        v_all = torch.cat([v_ctx, v_q], dim=0)  # [T_ctx + T_q, 2, 128]

        # Exact SWA-2048 + causality mask matching `flashinfer_gaudi/dflash2.py:build_attention_bias`
        q_pos = query_positions.to(torch.int64)  # [T_q]
        q_start = q_pos[0]
        radius = self.sliding_window - 1  # 2047

        if ctx_positions.numel() > 0:
            c_pos = ctx_positions.to(torch.int64)  # [T_ctx]
            past_valid = (c_pos[None, :] < q_start) & (c_pos[None, :] >= (q_pos[:, None] - radius))
        else:
            past_valid = torch.empty((t_q, 0), dtype=torch.bool, device=q.device)

        query_valid = (q_pos[:, None] - q_pos[None, :]).abs() <= radius
        if self.is_causal:
            query_valid = query_valid & (q_pos[None, :] <= q_pos[:, None])
        valid = torch.cat([past_valid, query_valid], dim=-1)  # [T_q, T_total]

        # GQA expansion: [T_total, 2, 128] -> [16, T_total, 128]
        k_exp = k_all.repeat_interleave(self.num_kv_groups, dim=1).permute(1, 0, 2).float()
        v_exp = v_all.repeat_interleave(self.num_kv_groups, dim=1).permute(1, 0, 2).float()
        q_f = q.permute(1, 0, 2).float()  # [16, T_q, 128]

        scores = torch.matmul(q_f, k_exp.transpose(-1, -2)) * self.scale  # [16, T_q, T_total]
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        attn_ctx = torch.matmul(probs, v_exp)  # [16, T_q, 128]
        attn_ctx = attn_ctx.permute(1, 0, 2).contiguous().view(t_q, self.num_heads * self.head_dim).to(orig_dtype)

        out = F.linear(attn_ctx, self.o_proj)

        if capture is not None:
            capture["q"] = q.clone()
            capture["k_q"] = k_q.clone()
            capture["v_q"] = v_q.clone()
            capture["attn_ctx"] = attn_ctx.clone()
            capture["attn_out"] = out.clone()
        return out


class DFlash2DecoderLayer(nn.Module):
    """Exact DFlash2 decoder layer (`DFlash2Qwen3DecoderLayer`, `qwen3_dflash2.py:141-161`)."""

    def __init__(
        self,
        config: DFlash2Config,
        tensors: dict[str, torch.Tensor],
        layer_idx: int,
    ) -> None:
        super().__init__()
        p = f"layers.{layer_idx}"
        self.layer_idx = layer_idx
        self.eps = config.rms_norm_eps

        self.input_layernorm = tensors[f"{p}.input_layernorm.weight"]
        self.post_attention_layernorm = tensors[f"{p}.post_attention_layernorm.weight"]

        self.attention_conv = DFlashGroupedConv(
            kernel_projection=tensors[f"{p}.attention_conv.kernel_projection.weight"],
            base_kernel=tensors[f"{p}.attention_conv.base_kernel"],
            hidden_size=config.hidden_size,
            taps=config.conv_kernel_size,
            group_size=config.conv_group_size,
            block_size=config.block_size,
        )
        self.self_attn = DFlash2Attention(
            config=config,
            q_proj=tensors[f"{p}.self_attn.q_proj.weight"],
            k_proj=tensors[f"{p}.self_attn.k_proj.weight"],
            v_proj=tensors[f"{p}.self_attn.v_proj.weight"],
            o_proj=tensors[f"{p}.self_attn.o_proj.weight"],
            q_norm=tensors[f"{p}.self_attn.q_norm.weight"],
            k_norm=tensors[f"{p}.self_attn.k_norm.weight"],
        )
        self.mlp_conv = DFlashGroupedConv(
            kernel_projection=tensors[f"{p}.mlp_conv.kernel_projection.weight"],
            base_kernel=tensors[f"{p}.mlp_conv.base_kernel"],
            hidden_size=config.hidden_size,
            taps=config.conv_kernel_size,
            group_size=config.conv_group_size,
            block_size=config.block_size,
        )
        self.gate_proj = tensors[f"{p}.mlp.gate_proj.weight"]
        self.up_proj = tensors[f"{p}.mlp.up_proj.weight"]
        self.down_proj = tensors[f"{p}.mlp.down_proj.weight"]

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        query_positions: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        ctx_positions: torch.Tensor,
        capture: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            h = unshifted_rmsnorm(hidden_states, self.input_layernorm, eps=self.eps)
        else:
            residual = (residual.float() + hidden_states.float()).to(hidden_states.dtype)
            h = unshifted_rmsnorm(residual, self.input_layernorm, eps=self.eps)

        if capture is not None:
            capture["attn_in_norm"] = h.clone()

        h, attn_coeff = self.attention_conv.prepare(h)
        if capture is not None:
            capture["attn_conv_pre"] = h.clone()

        h = self.self_attn(h, query_positions, k_ctx, v_ctx, ctx_positions, capture=capture)
        h = self.attention_conv.finish(h, attn_coeff)
        if capture is not None:
            capture["attn_conv_post"] = h.clone()

        residual = (residual.float() + h.float()).to(h.dtype)
        h = unshifted_rmsnorm(residual, self.post_attention_layernorm, eps=self.eps)
        if capture is not None:
            capture["residual_after_attn"] = residual.clone()
            capture["mlp_in_norm"] = h.clone()

        h, mlp_coeff = self.mlp_conv.prepare(h)
        if capture is not None:
            capture["mlp_conv_pre"] = h.clone()

        gate = F.linear(h, self.gate_proj)
        up = F.linear(h, self.up_proj)
        mlp_act = (F.silu(gate.float()) * up.float()).to(h.dtype)
        h = F.linear(mlp_act, self.down_proj)
        if capture is not None:
            capture["mlp_out"] = h.clone()

        h = self.mlp_conv.finish(h, mlp_coeff)
        if capture is not None:
            capture["mlp_conv_post"] = h.clone()
            capture["layer_out"] = (residual.float() + h.float()).to(h.dtype)

        return h, residual


class CandidateSelector(nn.Module):
    """Exact DFlash2 CandidateSelector (`rank=256, top_k=16`)."""

    def __init__(
        self,
        hidden_projection: torch.Tensor,
        predecessor_codebook: torch.Tensor,
        successor_codebook: torch.Tensor,
        top_k: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_projection = hidden_projection  # [256, 2048]
        self.predecessor_codebook = predecessor_codebook  # [248320, 256]
        self.successor_codebook = successor_codebook  # [248320, 256]
        self.top_k = top_k

    def score_edges(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        draft_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score the K-by-K transition lattice for every draft step.

        Args:
            candidate_ids: `[B, steps, top_k]` int64
            unary_logits: `[B, steps, top_k]` fp32
            draft_hidden: `[B, steps, 2048]` bf16
            anchor_token_ids: `[B]` int64
        Returns:
            `(scores [B, steps, top_k, top_k] fp32, selector_hidden [B, steps, 256] bf16)`
        """
        hidden = F.linear(draft_hidden, self.hidden_projection)  # [B, steps, 256] bf16
        successors = self.successor_codebook[candidate_ids]  # [B, steps, K, 256] bf16
        predecessor_ids = torch.cat(
            (
                anchor_token_ids[:, None, None].expand(-1, 1, self.top_k),
                candidate_ids[:, :-1],
            ),
            dim=1,
        )  # [B, steps, K]
        predecessors = self.predecessor_codebook[predecessor_ids]  # [B, steps, K, 256] bf16
        # Match upstream `flashinfer_gaudi/dflash2.py:337` (BF16 product & contraction + FP32 unary)
        edges = torch.einsum("blpr,blcr->blpc", predecessors * hidden[:, :, None], successors)
        scores = unary_logits[:, :, None] + edges.float()
        return scores, hidden


# ---------------------------------------------------------------------------
# Full Qwen4-35B-A3B-Dflash2 Model
# ---------------------------------------------------------------------------
class Qwen4DFlash2Model(nn.Module):
    """Exact CPU reference for `Qwen4-35B-A3B-Dflash2`."""

    def __init__(
        self,
        checkpoint_dir: str = DEFAULT_DFLASH2_CHECKPOINT_DIR,
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        lm_head_weight: torch.Tensor | None = None,
        weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
        hidden_norm_shifted: bool = False,
    ) -> None:
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.config = DFlash2Config.from_checkpoint(checkpoint_dir)
        self.embed_tokens_fn = embed_tokens_fn
        self.lm_head_weight = lm_head_weight
        self.hidden_norm_shifted = hidden_norm_shifted

        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                w = f.get_tensor(k)
                if weight_transform is not None:
                    w = weight_transform(k, w)
                norm_k = k[6:] if k.startswith("model.") else k
                tensors[norm_k] = w

        self.fc_weight = tensors["fc.weight"]  # [2048, 10240]
        self.hidden_norm_weight = tensors["hidden_norm.weight"]  # [2048]
        self.final_norm_weight = tensors["norm.weight"]  # [2048]

        self.layers = nn.ModuleList(
            [DFlash2DecoderLayer(self.config, tensors, i) for i in range(self.config.num_hidden_layers)]
        )
        self.candidate_selector = CandidateSelector(
            hidden_projection=tensors["candidate_selector.hidden_projection.weight"],
            predecessor_codebook=tensors["candidate_selector.predecessor_codebook"],
            successor_codebook=tensors["candidate_selector.successor_codebook"],
            top_k=self.config.selector_top_k,
        )

    def init_kv_state(self, dtype: torch.dtype = torch.bfloat16) -> DFlash2KVState:
        cfg = self.config
        return DFlash2KVState(
            k_caches=[
                torch.empty((0, cfg.num_key_value_heads, cfg.head_dim), dtype=dtype)
                for _ in range(cfg.num_hidden_layers)
            ],
            v_caches=[
                torch.empty((0, cfg.num_key_value_heads, cfg.head_dim), dtype=dtype)
                for _ in range(cfg.num_hidden_layers)
            ],
            positions=torch.empty((0,), dtype=torch.int64),
        )

    @torch.no_grad()
    def append_context(
        self,
        concat_target_taps: torch.Tensor,
        context_positions: torch.Tensor,
        kv_state: DFlash2KVState,
        capture: dict[str, Any] | None = None,
    ) -> None:
        """Fuse `[T_new, 10240]` target taps -> `fc` -> `hidden_norm` -> per-layer K/V -> append to `kv_state`."""
        taps = concat_target_taps.to(self.fc_weight.dtype)
        context_states = F.linear(taps, self.fc_weight)  # [T_new, 2048]
        normed_ctx = unshifted_rmsnorm(
            context_states,
            self.hidden_norm_weight,
            eps=self.config.rms_norm_eps,
            shifted=self.hidden_norm_shifted,
        )  # [T_new, 2048]

        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        for layer in self.layers:
            assert isinstance(layer, DFlash2DecoderLayer)
            k_l, v_l = layer.self_attn.project_context_kv(normed_ctx, context_positions)
            k_list.append(k_l)
            v_list.append(v_l)

        kv_state.append(k_list, v_list, context_positions)

        if capture is not None:
            capture["concat_taps"] = taps.clone()
            capture["context_positions"] = context_positions.to(torch.int64).clone()
            capture["context_states"] = context_states.clone()
            capture["normed_context_states"] = normed_ctx.clone()
            for i in range(len(k_list)):
                capture[f"k_ctx_L{i}"] = k_list[i].clone()
                capture[f"v_ctx_L{i}"] = v_list[i].clone()

    @torch.no_grad()
    def draft_block(
        self,
        anchor_token_id: int,
        kv_state: DFlash2KVState,
        selector_mode: str = "greedy",
        lm_head_weight: torch.Tensor | None = None,
        capture: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one block-8 DFlash2 draft pass `[anchor, MASK x 7]` at `[ctx_len .. ctx_len+7]`.

        Args:
            anchor_token_id: Bonus/sampled token ID sitting at position `ctx_len`.
            kv_state: Permanent context KV cache covering positions `0 .. ctx_len-1` (NOT modified).
            selector_mode: `"greedy"` (upstream vLLM/Gaudi), `"viterbi"` (exact DP), or `"unary"` (argmax).
            lm_head_weight: Override LM head weight `[248320, 2048]` (defaults to `self.lm_head_weight`).
            capture: Optional dict populated with full layer-by-layer intermediates.
        """
        assert self.embed_tokens_fn is not None, "embed_tokens_fn must be set"
        lm_head = self.lm_head_weight if lm_head_weight is None else lm_head_weight
        assert lm_head is not None, "lm_head_weight must be set"

        cfg = self.config
        ctx_len = kv_state.ctx_len
        input_ids = torch.full((cfg.block_size,), cfg.mask_token_id, dtype=torch.int64)
        input_ids[0] = int(anchor_token_id)
        query_positions = torch.arange(ctx_len, ctx_len + cfg.block_size, dtype=torch.int64)

        hidden_states = self.embed_tokens_fn(input_ids)  # [8, 2048] bf16
        if cfg.input_embedding_scale != 1.0:
            hidden_states = (hidden_states.float() * cfg.input_embedding_scale).to(hidden_states.dtype)

        if capture is not None:
            capture["input_ids"] = input_ids.clone()
            capture["positions"] = query_positions.clone()
            capture["embed"] = hidden_states.clone()
            capture["layers"] = {}

        residual: torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, DFlash2DecoderLayer)
            layer_cap = {} if capture is not None else None
            hidden_states, residual = layer(
                hidden_states=hidden_states,
                residual=residual,
                query_positions=query_positions,
                k_ctx=kv_state.k_caches[i],
                v_ctx=kv_state.v_caches[i],
                ctx_positions=kv_state.positions,
                capture=layer_cap,
            )
            if capture is not None and layer_cap is not None:
                capture["layers"][i] = layer_cap

        assert residual is not None
        pre_norm = (residual.float() + hidden_states.float()).to(hidden_states.dtype)
        last_hidden = unshifted_rmsnorm(pre_norm, self.final_norm_weight, eps=cfg.rms_norm_eps)
        draft_hidden = last_hidden[1:]  # [7, 2048] (7 mask positions only!)

        # LM head + deterministic top-16
        logits = F.linear(draft_hidden, lm_head)  # [7, 248320] bf16
        top_vals, top_ids = top_k_deterministic(logits, k=cfg.selector_top_k, sorted=True, deterministic=True)
        unary_logits = top_vals.float()
        if cfg.output_multiplier != 1.0:
            unary_logits = unary_logits * cfg.output_multiplier
        if cfg.final_logit_softcapping is not None and cfg.final_logit_softcapping > 0:
            unary_logits = torch.tanh(unary_logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping

        # CandidateSelector
        cand_b = top_ids.unsqueeze(0)  # [1, 7, 16]
        unary_b = unary_logits.unsqueeze(0)  # [1, 7, 16] fp32
        hid_b = draft_hidden.unsqueeze(0)  # [1, 7, 2048] bf16
        anchor_b = torch.tensor([int(anchor_token_id)], dtype=torch.int64)

        edge_scores_b, selector_hidden_b = self.candidate_selector.score_edges(
            cand_b, unary_b, hid_b, anchor_b
        )  # [1, 7, 16, 16] fp32, [1, 7, 256] bf16

        if selector_mode == "greedy":
            selected_b = select_path_greedy(cand_b, edge_scores_b)
        elif selector_mode == "viterbi":
            selected_b = select_path_viterbi(cand_b, edge_scores_b)
        elif selector_mode == "unary":
            selected_b = cand_b[:, :, 0]
        else:
            raise ValueError(f"Unknown selector_mode: {selector_mode}")

        selected_tokens = selected_b[0]  # [7]
        selected_greedy = select_path_greedy(cand_b, edge_scores_b)[0]
        selected_viterbi = select_path_viterbi(cand_b, edge_scores_b)[0]
        selected_unary = cand_b[0, :, 0]

        if capture is not None:
            capture["final_norm_hidden"] = last_hidden.clone()
            capture["draft_hidden"] = draft_hidden.clone()
            capture["candidate_ids"] = top_ids.clone()
            capture["unary_logits"] = unary_logits.clone()
            capture["selector_hidden"] = selector_hidden_b[0].clone()
            capture["edge_scores"] = edge_scores_b[0].clone()
            capture["selected_draft_tokens"] = selected_tokens.clone()
            capture["selected_greedy"] = selected_greedy.clone()
            capture["selected_viterbi"] = selected_viterbi.clone()
            capture["selected_unary"] = selected_unary.clone()

        return {
            "input_ids": input_ids,
            "positions": query_positions,
            "last_hidden": last_hidden,
            "draft_hidden": draft_hidden,
            "logits": logits,
            "candidate_ids": top_ids,  # [7, 16]
            "unary_logits": unary_logits,  # [7, 16] fp32
            "selector_hidden": selector_hidden_b[0],  # [7, 256] bf16
            "edge_scores": edge_scores_b[0],  # [7, 16, 16] fp32
            "selected_tokens": selected_tokens,  # [7]
            "selected_greedy": selected_greedy,  # [7]
            "selected_viterbi": selected_viterbi,  # [7]
            "selected_unary": selected_unary,  # [7]
        }


# ---------------------------------------------------------------------------
# Target Tap Extraction (for Qwen4 4-stream HC -> 2048-dim DFlash2 taps)
# ---------------------------------------------------------------------------
def extract_qwen4_tap_single_layer(
    captures_by_layer: dict[int, dict[str, torch.Tensor]],
    layer_idx: int,
    tap_mode: str,
    final_mixer: HyperConnection | None = None,
) -> torch.Tensor:
    """Extract a `[T, 2048]` tap tensor for a single target layer index under `tap_mode`.

    Supported `tap_mode` values:
      - `x_res_mean`:        `layer_out[l].view(T, 4, 2048).mean(dim=1)` (Candidate A)
      - `x_res_sum`:         `layer_out[l].view(T, 4, 2048).sum(dim=1)`  (Candidate B)
      - `x_res_s0..s3`:      `layer_out[l].view(T, 4, 2048)[:, s, :]`    (Candidate C)
      - `next_attn_in`:      `attn_in[l + 1]` = `attn_hc[l+1].mix(layer_out[l])` (Candidate D)
      - `mlp_in`:            `mlp_in[l]`      = `mlp_hc[l].mix(x_after_attn[l])` (Candidate E1)
      - `mlp_out`:           `moe_out[l]`     = MLP block output of layer `l`    (Candidate E2)
      - `attn_in`:           `attn_in[l]`     = `attn_hc[l].mix(layer_in[l])`    (Candidate F)
      - `attn_out`:          `qsa_out[l]` or `gdn_out[l]` (Attention block output)
      - `x_after_attn_mean`: `x_after_attn[l].view(T, 4, 2048).mean(dim=1)`
      - `layer_in_mean`:     `layer_in[l].view(T, 4, 2048).mean(dim=1)`
      - `x_res_final_mixer`: `final_mixer.mix(layer_out[l])[0]`
    """
    if tap_mode == "next_attn_in":
        return captures_by_layer[layer_idx + 1]["attn_in"]
    cap = captures_by_layer[layer_idx]
    if tap_mode == "x_res_mean":
        x = cap["layer_out"]
        return x.float().view(x.shape[0], 4, 2048).mean(dim=1).to(x.dtype)
    if tap_mode == "x_res_sum":
        x = cap["layer_out"]
        return x.float().view(x.shape[0], 4, 2048).sum(dim=1).to(x.dtype)
    if tap_mode in ("x_res_s0", "x_res_s1", "x_res_s2", "x_res_s3"):
        s = int(tap_mode[-1])
        x = cap["layer_out"]
        return x.view(x.shape[0], 4, 2048)[:, s, :].contiguous()
    if tap_mode == "mlp_in":
        return cap["mlp_in"]
    if tap_mode == "mlp_out":
        return cap["moe_out"]
    if tap_mode == "attn_in":
        return cap["attn_in"]
    if tap_mode == "attn_out":
        return cap["qsa_out"] if "qsa_out" in cap else cap["gdn_out"]
    if tap_mode == "x_after_attn_mean":
        x = cap["x_after_attn"]
        return x.float().view(x.shape[0], 4, 2048).mean(dim=1).to(x.dtype)
    if tap_mode == "layer_in_mean":
        x = cap["layer_in"]
        return x.float().view(x.shape[0], 4, 2048).mean(dim=1).to(x.dtype)
    if tap_mode == "x_res_final_mixer":
        assert final_mixer is not None
        mixed, _, _ = final_mixer.mix(cap["layer_out"])
        return mixed
    raise ValueError(f"Unknown tap_mode: {tap_mode}")


def concat_qwen4_taps(
    captures_by_layer: dict[int, dict[str, torch.Tensor]],
    layer_ids: tuple[int, ...] | list[int],
    tap_mode: str,
    final_mixer: HyperConnection | None = None,
) -> torch.Tensor:
    """Concatenate 5 target taps along dim=-1 -> `[T, 5 * 2048]`."""
    parts = [
        extract_qwen4_tap_single_layer(captures_by_layer, lid, tap_mode, final_mixer=final_mixer)
        for lid in layer_ids
    ]
    return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------
# Offline Speculative Decoding Simulation on Precomputed Target Greedy Rollout
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_dflash2_on_rollout(
    dflash: Qwen4DFlash2Model,
    full_tokens: torch.Tensor,
    prompt_len: int,
    full_concat_taps: torch.Tensor,
    selector_mode: str = "greedy",
    lm_head_weight: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Exact greedy block-8 speculative decoding evaluation against a precomputed target rollout.

    Because greedy verification is deterministic and the target is strictly causal,
    verifying `[anchor, d_0..d_6]` against precomputed target greedy sequence `full_tokens`
    (where `full_tokens[t]` is target's greedy argmax from `full_tokens[:t]`, for all
    `t >= prompt_len`) and precomputed `full_concat_taps[0..L-1]` is mathematically
    identical to running live target verification at each step!

    Returns exact AL (`total_output_tokens / num_verify_steps`), per-position
    draft accuracy (`d0..d6`), and per-round trace.
    """
    total_len = int(full_tokens.numel())
    # We need at least 1 token after anchor to verify draft_0
    assert total_len >= prompt_len + 2, "Rollout too short"

    kv_state = dflash.init_kv_state()
    # Prefill DFlash2 context KV with prompt taps [0 .. prompt_len - 1]
    dflash.append_context(
        full_concat_taps[:prompt_len],
        torch.arange(0, prompt_len, dtype=torch.int64),
        kv_state,
    )

    # First bonus token produced by target prefill is full_tokens[prompt_len]
    cur_pos = prompt_len  # position of current anchor token
    num_steps = 0
    total_accepted_output = 0
    pos_hits = [0] * dflash.config.num_draft_steps
    pos_trials = [0] * dflash.config.num_draft_steps
    prefix_hits = [0] * dflash.config.num_draft_steps
    rounds: list[dict[str, Any]] = []

    # Only run full verification rounds where all 7 drafts have ground truth
    # so AL is unbiased (not truncated at sequence end!).
    max_start = total_len - (dflash.config.block_size)  # need full_tokens[cur_pos + 1 .. cur_pos + 7] + bonus if all 7 match
    # Actually, if all 7 match, we emit 8 tokens (cur_pos+1 .. cur_pos+8), which needs total_len >= cur_pos + 9 for next anchor,
    # or just cur_pos + 8 to verify all 7 drafts! Let's require cur_pos + 7 < total_len (all 7 drafts have ground truth!).
    while cur_pos + dflash.config.num_draft_steps < total_len:
        anchor_id = int(full_tokens[cur_pos].item())
        out = dflash.draft_block(
            anchor_token_id=anchor_id,
            kv_state=kv_state,
            selector_mode=selector_mode,
            lm_head_weight=lm_head_weight,
        )
        drafts = out["selected_tokens"]  # [7]
        gt = full_tokens[cur_pos + 1 : cur_pos + 1 + dflash.config.num_draft_steps]  # [7]

        # Count consecutive prefix matches (0..7)
        accepted_drafts = 0
        for j in range(dflash.config.num_draft_steps):
            pos_trials[j] += 1
            if int(drafts[j].item()) == int(gt[j].item()):
                pos_hits[j] += 1
        for j in range(dflash.config.num_draft_steps):
            if int(drafts[j].item()) == int(gt[j].item()):
                accepted_drafts += 1
                prefix_hits[j] += 1
            else:
                break

        # Target verification emits (1 + accepted_drafts) output tokens (positions cur_pos+1 .. cur_pos+1+accepted_drafts)
        # Valid target input tokens verified were positions [cur_pos .. cur_pos + accepted_drafts] (count = 1 + accepted_drafts)
        emitted = 1 + accepted_drafts
        num_steps += 1
        total_accepted_output += emitted
        rounds.append(
            {
                "cur_pos": cur_pos,
                "anchor": anchor_id,
                "drafts": drafts.tolist(),
                "gt": gt.tolist(),
                "accepted_drafts": accepted_drafts,
                "emitted": emitted,
            }
        )

        # Append the newly accepted target taps [cur_pos .. cur_pos + emitted - 1] to DFlash2 context KV
        new_end = cur_pos + emitted
        if new_end + dflash.config.num_draft_steps < total_len:
            dflash.append_context(
                full_concat_taps[cur_pos:new_end],
                torch.arange(cur_pos, new_end, dtype=torch.int64),
                kv_state,
            )
        cur_pos = new_end

    al = total_accepted_output / num_steps if num_steps > 0 else 0.0
    return {
        "al": al,
        "num_verify_steps": num_steps,
        "total_output_tokens": total_accepted_output,
        "pos_acc": [pos_hits[j] / pos_trials[j] if pos_trials[j] > 0 else 0.0 for j in range(dflash.config.num_draft_steps)],
        "prefix_acc": [prefix_hits[j] / num_steps if num_steps > 0 else 0.0 for j in range(dflash.config.num_draft_steps)],
        "rounds": rounds,
    }


def extract_canonical_dflash2_taps(
    captures_by_layer: dict[int, dict[str, torch.Tensor]],
    target_layer_ids: tuple[int, ...] = CANONICAL_TARGET_LAYER_IDS,
) -> torch.Tensor:
    """Extract canonical `[T, 5 * 2048]` DFlash2 context taps from target captures.

    Captures `attn_in` (`attn_hc.mix` output `u_attn`) entering layers
    `[l + 1 for l in target_layer_ids]`, i.e., layers `(20, 24, 28, 32, 36)`.
    """
    return concat_qwen4_taps(captures_by_layer, target_layer_ids, CANONICAL_TAP_MODE)


def make_gaudi2_fp8_dflash2_transform(
    quantize_projections: bool = True,
    quantize_codebooks: bool = False,
    max_val: float = 240.0,
) -> Callable[[str, torch.Tensor], torch.Tensor]:
    """Weight transform simulating Gaudi2 per-output-channel FP8 E4M3-143 on DFlash2 weights."""

    def _transform(name: str, w: torch.Tensor) -> torch.Tensor:
        if w.ndim != 2:
            return w
        if name.endswith("_codebook"):
            if not quantize_codebooks:
                return w
            w_deq, _, _ = quantize_gaudi2_fp8_per_channel(w, max_val=max_val, out_dtype=w.dtype)
            return w_deq
        if quantize_projections and name.endswith(".weight"):
            w_deq, _, _ = quantize_gaudi2_fp8_per_channel(w, max_val=max_val, out_dtype=w.dtype)
            return w_deq
        return w

    return _transform
