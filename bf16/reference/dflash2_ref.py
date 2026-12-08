#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone pure-PyTorch CPU exact reference implementation for Qwen4-35B-A3B DFlash2
(`DFlash2DraftModel`), empirical Qwen4 target-tap A/B verification on real BF16 weights,
and binary golden tensor dumper (`reference/dflash2_goldens/`).

Strict CPU-only execution (zero GPU/HPU touched). Reuses `qwen4_ref.py` read-only.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Strictly CPU-only: never touch any HPU/GPU device.
os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen4_ref import (  # noqa: E402
    FullAttnCache,
    Qwen4Config,
    Qwen4ModelState,
    Qwen4StreamingModel,
    SafetensorsStore,
    compute_rope_cos_sin,
    full_attn_forward,
    hc_combine,
    hc_prepare,
    linear_attn_forward,
    ple_forward,
)

TARGET_MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B"))
DFLASH2_MODEL_DIR = os.environ.get("QWEN4_DF2_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B-Dflash2"))
GOLDENS_DIR = SCRIPT_DIR / "dflash2_goldens"


# =============================================================================
# 1. Exact DFlash2DraftModel CPU Reference
# =============================================================================

@dataclass
class DFlash2Config:
    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 5
    intermediate_size: int = 6144
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    sliding_window: int = 2048
    is_causal: bool = True
    rope_theta: float = 10000000.0
    rotary_dim: int = 128
    block_size: int = 8
    target_layer_ids: Tuple[int, ...] = (19, 23, 27, 31, 35)
    mask_token_id: int = 248077
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16

    @classmethod
    def from_checkpoint(cls, model_dir: str) -> "DFlash2Config":
        with open(os.path.join(model_dir, "config.json"), "r") as f:
            raw = json.load(f)
        dc = raw["dflash_config"]
        return cls(
            hidden_size=int(raw["hidden_size"]),
            vocab_size=int(raw["vocab_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            intermediate_size=int(raw["intermediate_size"]),
            rms_norm_eps=float(raw["rms_norm_eps"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw["head_dim"]),
            sliding_window=int(raw["sliding_window"]),
            is_causal=bool(raw["is_causal"]),
            rope_theta=float(raw["rope_theta"]),
            rotary_dim=int(round(raw["head_dim"] * float(raw.get("partial_rotary_factor", 1.0)))),
            block_size=int(dc["block_size"]),
            target_layer_ids=tuple(int(x) for x in dc["target_layer_ids"]),
            mask_token_id=int(dc["mask_token_id"]),
            conv_kernel_size=int(dc["conv_kernel_size"]),
            conv_group_size=int(dc["conv_group_size"]),
            selector_rank=int(dc["selector_rank"]),
            selector_top_k=int(dc["selector_top_k"]),
        )


def rms_norm_1c(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1-centered RMSNorm (NOT 1+w!): FP32 rsqrt * weight -> input dtype."""
    in_dtype = x.dtype
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(in_dtype)


def apply_neox_rope_full(
    x: torch.Tensor,      # [T, H, D] bf16
    cos: torch.Tensor,    # [T, D] fp32
    sin: torch.Tensor,    # [T, D] fp32
) -> torch.Tensor:
    """Full-dim NeoX RoPE on [T, H, D] in FP32 -> input dtype."""
    in_dtype = x.dtype
    D = x.shape[-1]
    half = D // 2
    xf = x.float()
    rot_half = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
    c = cos.unsqueeze(1)  # [T, 1, D]
    s = sin.unsqueeze(1)
    return (xf * c + rot_half * s).to(in_dtype)


def dflash_grouped_conv_apply(
    z: torch.Tensor,            # [B=8, H=2048] bf16
    base_kernel_side: torch.Tensor,  # [2, 2048] bf16/fp32
    delta_side: torch.Tensor,   # [B=8, 2, 128] bf16/fp32
    group_size: int = 16,
) -> torch.Tensor:
    """Apply DFlashGroupedConv (k=2, g=16) for one side (0=prepare, 1=finish).

    c[j, tau, 16*g + m] = base_kernel[side, tau, 16*g + m] + delta[j, side, tau, g]
    out[j, ch] = c[j, 0, ch] * z[j, ch] + (j >= 1 ? c[j, 1, ch] * z[j-1, ch] : 0)
    Computed in FP32 -> BF16.
    """
    B, H = z.shape
    G = H // group_size
    zf = z.float()  # [B, H]
    bk = base_kernel_side.float()  # [2, H]
    ds = delta_side.float().unsqueeze(-1).expand(B, 2, G, group_size).reshape(B, 2, H)
    c = bk.unsqueeze(0) + ds  # [B, 2, H]

    z_prev = torch.zeros_like(zf)
    z_prev[1:] = zf[:-1]
    out = c[:, 0, :] * zf + c[:, 1, :] * z_prev
    return out.to(z.dtype)


def dflash_grouped_conv_prepare(
    x: torch.Tensor,               # [8, 2048] bf16
    base_kernel: torch.Tensor,     # [2, 2, 2048] bf16
    w_kp: torch.Tensor,            # [512, 2048] bf16
    group_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """DFlashGroupedConv.prepare(x): returns (out [8, 2048] bf16, delta_out [8, 2, 128] bf16)."""
    B, H = x.shape
    G = H // group_size
    delta = F.linear(x, w_kp).view(B, 2, 2, G)  # [8, side=2, tap=2, group=128]
    out = dflash_grouped_conv_apply(x, base_kernel[0], delta[:, 0], group_size=group_size)
    return out, delta[:, 1].contiguous()


def dflash_grouped_conv_finish(
    z: torch.Tensor,               # [8, 2048] bf16
    delta_out: torch.Tensor,       # [8, 2, 128] bf16
    base_kernel: torch.Tensor,     # [2, 2, 2048] bf16
    group_size: int = 16,
) -> torch.Tensor:
    """DFlashGroupedConv.finish(z, delta_out): returns [8, 2048] bf16."""
    return dflash_grouped_conv_apply(z, base_kernel[1], delta_out, group_size=group_size)


class DFlash2DraftModelRef:
    """Exact pure-PyTorch CPU implementation of DFlash2DraftModel."""

    def __init__(self, dflash_dir: str = DFLASH2_MODEL_DIR):
        self.model_dir = dflash_dir
        self.cfg = DFlash2Config.from_checkpoint(dflash_dir)
        self.weights: Dict[str, torch.Tensor] = {}
        st_path = os.path.join(dflash_dir, "model.safetensors")
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                self.weights[k] = f.get_tensor(k)

    @torch.no_grad()
    def project_context(self, h_cat: torch.Tensor) -> torch.Tensor:
        """H_cat [L, 10240] bf16 -> C [L, 2048] bf16 via fc + 1-centered hidden_norm."""
        proj = F.linear(h_cat, self.weights["fc.weight"])
        return rms_norm_1c(proj, self.weights["hidden_norm.weight"], eps=self.cfg.rms_norm_eps)

    @torch.no_grad()
    def build_context_kv(
        self,
        c_ctx: torch.Tensor,          # [L, 2048] bf16
        pos_ctx: torch.Tensor,        # [L] int64
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Project C_ctx -> per-layer (K_ctx [L, 2, 128], V_ctx [L, 2, 128]) bf16.

        Note: Context KV takes raw C_ctx directly (NO input_layernorm, NO attention_conv!).
        """
        cfg = self.cfg
        L = c_ctx.shape[0]
        cos_ctx, sin_ctx = compute_rope_cos_sin(pos_ctx, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta)
        kv_list: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for l in range(cfg.num_hidden_layers):
            p = f"layers.{l}.self_attn."
            k_ctx = F.linear(c_ctx, self.weights[p + "k_proj.weight"]).view(L, cfg.num_key_value_heads, cfg.head_dim)
            v_ctx = F.linear(c_ctx, self.weights[p + "v_proj.weight"]).view(L, cfg.num_key_value_heads, cfg.head_dim)
            k_ctx = rms_norm_1c(k_ctx, self.weights[p + "k_norm.weight"], eps=cfg.rms_norm_eps)
            k_ctx = apply_neox_rope_full(k_ctx, cos_ctx, sin_ctx)
            kv_list.append((k_ctx, v_ctx))
        return kv_list

    @torch.no_grad()
    def draft_block(
        self,
        anchor_tok: int,
        pos_L: int,
        ctx_kv: List[Tuple[torch.Tensor, torch.Tensor]],  # per-layer (K [L,2,128], V [L,2,128])
        embed_weight: torch.Tensor,                       # [248320, 2048] bf16
        lm_head_weight: torch.Tensor,                     # [248320, 2048] bf16
        is_causal: Optional[bool] = None,
        return_debug: bool = False,
    ) -> Dict[str, Any]:
        """Run 5-layer DFlash2 draft + lm_head top-16 + candidate_selector -> 7 draft tokens."""
        cfg = self.cfg
        causal = cfg.is_causal if is_causal is None else is_causal
        B = cfg.block_size  # 8
        L = ctx_kv[0][0].shape[0]
        assert L == pos_L, f"Context KV len {L} != pos_L {pos_L}"

        block_ids = torch.tensor(
            [anchor_tok] + [cfg.mask_token_id] * (B - 1), dtype=torch.int64
        )
        x = F.embedding(block_ids, embed_weight)  # [8, 2048] bf16
        embed_blk = x.clone()

        pos_blk = torch.arange(pos_L, pos_L + B, dtype=torch.int64)
        cos_blk, sin_blk = compute_rope_cos_sin(pos_blk, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta)

        # Build attention mask [B, L + B]:
        #   key positions k = 0 .. L + B - 1, query positions q = L + j (j = 0..7)
        #   sliding_window = 2048: k >= max(0, q - 2047)
        #   causal: k <= q (if bidirectional over block: k < L + B)
        k_pos = torch.arange(0, L + B, dtype=torch.int64).unsqueeze(0)  # [1, L+B]
        q_pos = pos_blk.unsqueeze(1)                                    # [B, 1]
        win_ok = k_pos >= (q_pos - (cfg.sliding_window - 1))
        if causal:
            mask = win_ok & (k_pos <= q_pos)
        else:
            mask = win_ok  # [B, L+B]

        gqa_rep = cfg.num_attention_heads // cfg.num_key_value_heads  # 8
        scale = cfg.head_dim ** -0.5

        debug_tensors: Dict[str, torch.Tensor] = {}

        for l in range(cfg.num_hidden_layers):
            lp = f"layers.{l}."
            # 1. Attention block
            r = x
            h = rms_norm_1c(x, self.weights[lp + "input_layernorm.weight"], eps=cfg.rms_norm_eps)
            h, delta_attn_out = dflash_grouped_conv_prepare(
                h,
                self.weights[lp + "attention_conv.base_kernel"],
                self.weights[lp + "attention_conv.kernel_projection.weight"],
                group_size=cfg.conv_group_size,
            )
            if return_debug and l == 0:
                debug_tensors["l0_after_attn_conv_prep"] = h.clone()

            q = F.linear(h, self.weights[lp + "self_attn.q_proj.weight"]).view(
                B, cfg.num_attention_heads, cfg.head_dim
            )
            k_blk = F.linear(h, self.weights[lp + "self_attn.k_proj.weight"]).view(
                B, cfg.num_key_value_heads, cfg.head_dim
            )
            v_blk = F.linear(h, self.weights[lp + "self_attn.v_proj.weight"]).view(
                B, cfg.num_key_value_heads, cfg.head_dim
            )
            q = rms_norm_1c(q, self.weights[lp + "self_attn.q_norm.weight"], eps=cfg.rms_norm_eps)
            k_blk = rms_norm_1c(k_blk, self.weights[lp + "self_attn.k_norm.weight"], eps=cfg.rms_norm_eps)
            q = apply_neox_rope_full(q, cos_blk, sin_blk)
            k_blk = apply_neox_rope_full(k_blk, cos_blk, sin_blk)

            k_ctx, v_ctx = ctx_kv[l]
            k_all = torch.cat([k_ctx, k_blk], dim=0)  # [L+8, 2, 128]
            v_all = torch.cat([v_ctx, v_blk], dim=0)  # [L+8, 2, 128]

            # GQA: [16, 8, 128] x [16, 128, L+8] -> [16, 8, L+8]
            q_h = q.transpose(0, 1).float()                                         # [16, 8, 128]
            k_h = k_all.transpose(0, 1).repeat_interleave(gqa_rep, dim=0).float()   # [16, L+8, 128]
            v_h = v_all.transpose(0, 1).repeat_interleave(gqa_rep, dim=0).float()   # [16, L+8, 128]

            scores = torch.matmul(q_h, k_h.transpose(-1, -2)) * scale               # [16, 8, L+8]
            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)
            attn_out = torch.matmul(probs, v_h).to(torch.bfloat16).transpose(0, 1).contiguous()  # [8, 16, 128]
            attn_out = attn_out.view(B, cfg.hidden_size)
            if return_debug and l == 0:
                debug_tensors["l0_attn_pv"] = attn_out.clone()

            h = F.linear(attn_out, self.weights[lp + "self_attn.o_proj.weight"])
            h = dflash_grouped_conv_finish(
                h,
                delta_attn_out,
                self.weights[lp + "attention_conv.base_kernel"],
                group_size=cfg.conv_group_size,
            )
            r = r + h
            if return_debug and l == 0:
                debug_tensors["l0_after_attn_res"] = r.clone()

            # 2. SwiGLU MLP block
            h = rms_norm_1c(r, self.weights[lp + "post_attention_layernorm.weight"], eps=cfg.rms_norm_eps)
            h, delta_mlp_out = dflash_grouped_conv_prepare(
                h,
                self.weights[lp + "mlp_conv.base_kernel"],
                self.weights[lp + "mlp_conv.kernel_projection.weight"],
                group_size=cfg.conv_group_size,
            )
            gate = F.linear(h, self.weights[lp + "mlp.gate_proj.weight"])
            up = F.linear(h, self.weights[lp + "mlp.up_proj.weight"])
            mlp_mid = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
            h = F.linear(mlp_mid, self.weights[lp + "mlp.down_proj.weight"])
            h = dflash_grouped_conv_finish(
                h,
                delta_mlp_out,
                self.weights[lp + "mlp_conv.base_kernel"],
                group_size=cfg.conv_group_size,
            )
            x = r + h
            if return_debug:
                debug_tensors[f"l{l}_out"] = x.clone()

        # Final 1-centered norm, discard slot 0 -> [7, 2048]
        x_norm = rms_norm_1c(x, self.weights["norm.weight"], eps=cfg.rms_norm_eps)
        h_final7 = x_norm[1:].contiguous()  # [7, 2048] bf16

        # Shared lm_head logits + top-16
        logits = F.linear(h_final7, lm_head_weight).float()  # [7, 248320] fp32
        top16_vals, top16_idx_i64 = torch.topk(logits, k=cfg.selector_top_k, dim=-1)
        top16_idx = top16_idx_i64.to(torch.int32)
        raw_argmax_toks = top16_idx[:, 0].tolist()

        # Candidate selector sequential walk
        w_hp = self.weights["candidate_selector.hidden_projection.weight"]   # [256, 2048] bf16
        pred_cb = self.weights["candidate_selector.predecessor_codebook"]    # [248320, 256] bf16
        succ_cb = self.weights["candidate_selector.successor_codebook"]      # [248320, 256] bf16

        z_proj = F.linear(h_final7, w_hp)  # [7, 256] bf16

        draft_toks: List[int] = []
        bigram_scores_list: List[List[float]] = []
        prev_tok = int(anchor_tok)
        for e in range(B - 1):
            # BF16 elementwise product A[prev_tok] * z[e] -> dot with B[C[e, c]] accumulated in FP32
            az_bf16 = (pred_cb[prev_tok] * z_proj[e]).to(torch.bfloat16)  # [256] bf16
            cands = top16_idx[e].to(torch.int64)                          # [16]
            b_cands = succ_cb[cands]                                      # [16, 256] bf16
            bigram = torch.matmul(b_cands.float(), az_bf16.float())       # [16] fp32
            scores_e = top16_vals[e] + bigram                             # [16] fp32
            best_c = int(torch.argmax(scores_e).item())
            chosen = int(top16_idx[e, best_c].item())
            draft_toks.append(chosen)
            bigram_scores_list.append([float(v) for v in bigram.tolist()])
            prev_tok = chosen

        out: Dict[str, Any] = {
            "anchor_and_mask": block_ids.to(torch.int32),
            "embed_blk": embed_blk,
            "h_final7": h_final7,
            "top16_vals": top16_vals.contiguous(),
            "top16_idx": top16_idx.contiguous(),
            "z_proj": z_proj.contiguous(),
            "draft_toks": torch.tensor(draft_toks, dtype=torch.int32),
            "raw_argmax_toks": raw_argmax_toks,
            "bigram_scores": bigram_scores_list,
        }
        if return_debug:
            out["debug"] = debug_tensors
        return out


# =============================================================================
# 2. Fast Active-Expert Streaming Qwen4 Runner Capturing ALL Target Tap Variants
# =============================================================================

def _moe_forward_fast_slice(
    x: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    store: SafetensorsStore,
    layer_idx: int,
    cfg: Qwen4Config,
) -> torch.Tensor:
    """Bit-exact equivalent of `qwen4_ref.moe_forward`, reading ONLY active experts via safetensors slice!"""
    B, T, H = x.shape
    in_dtype = x.dtype
    x_flat = x.reshape(-1, H)

    router_logits = F.linear(x_flat, weights["mlp.gate.weight"])
    router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    top_weights, top_indices = torch.topk(router_probs, k=cfg.num_experts_per_tok, dim=-1)
    top_weights = (top_weights / top_weights.sum(dim=-1, keepdim=True)).to(in_dtype)

    routed_out = torch.zeros_like(x_flat)
    expert_mask = F.one_hot(top_indices, num_classes=cfg.num_experts).permute(2, 1, 0)  # [E, K, N]
    active_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()

    gu_key = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
    dn_key = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
    gu_shard = store.weight_map[gu_key]
    dn_shard = store.weight_map[dn_key]

    if gu_shard == dn_shard:
        with safe_open(os.path.join(store.model_dir, gu_shard), framework="pt", device="cpu") as f:
            gu_sl = f.get_slice(gu_key)
            dn_sl = f.get_slice(dn_key)
            for e in active_experts:
                slot_idx, tok_idx = torch.where(expert_mask[e])
                xe = x_flat[tok_idx]
                gu_w = gu_sl[e]
                dn_w = dn_sl[e]
                gu = F.linear(xe, gu_w)
                g_e, u_e = gu[:, :cfg.moe_intermediate_size], gu[:, cfg.moe_intermediate_size:]
                he = F.silu(g_e) * u_e
                ye = F.linear(he, dn_w)
                ye = ye * top_weights[tok_idx, slot_idx].unsqueeze(-1)
                routed_out.index_add_(0, tok_idx, ye.to(in_dtype))
    else:
        with safe_open(os.path.join(store.model_dir, gu_shard), framework="pt", device="cpu") as f_gu, \
             safe_open(os.path.join(store.model_dir, dn_shard), framework="pt", device="cpu") as f_dn:
            gu_sl = f_gu.get_slice(gu_key)
            dn_sl = f_dn.get_slice(dn_key)
            for e in active_experts:
                slot_idx, tok_idx = torch.where(expert_mask[e])
                xe = x_flat[tok_idx]
                gu = F.linear(xe, gu_sl[e])
                g_e, u_e = gu[:, :cfg.moe_intermediate_size], gu[:, cfg.moe_intermediate_size:]
                he = F.silu(g_e) * u_e
                ye = F.linear(he, dn_sl[e])
                ye = ye * top_weights[tok_idx, slot_idx].unsqueeze(-1)
                routed_out.index_add_(0, tok_idx, ye.to(in_dtype))

    sh_g = F.linear(x_flat, weights["mlp.shared_expert.gate_proj.weight"])
    sh_u = F.linear(x_flat, weights["mlp.shared_expert.up_proj.weight"])
    sh_out = F.linear(F.silu(sh_g) * sh_u, weights["mlp.shared_expert.down_proj.weight"])
    sh_gate = torch.sigmoid(F.linear(x_flat, weights["mlp.shared_expert_gate.weight"]))
    sh_out = sh_gate * sh_out
    return (routed_out + sh_out).view(B, T, H)


@torch.no_grad()
def run_qwen4_with_taps(
    model: Qwen4StreamingModel,
    input_ids: torch.Tensor,          # [1, T] int64
    state: Qwen4ModelState,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    target_layer_ids: Tuple[int, ...] = (19, 23, 27, 31, 35),
    gdn_mode: str = "auto",
) -> Dict[str, Any]:
    """Run 40-layer Qwen4 backbone (bit-exact with `qwen4_ref.py`) capturing ALL tap variants."""
    cfg = model.cfg
    B, T = input_ids.shape
    positions = torch.arange(state.seq_len, state.seq_len + T, dtype=torch.int64)
    X = F.embedding(input_ids, embed_w).repeat(1, 1, cfg.hc_count)  # [1, T, 8192]

    tset = set(target_layer_ids)
    tset_plus1 = {k + 1 for k in target_layer_ids}

    taps: Dict[str, Dict[int, torch.Tensor]] = {
        "tap_A_next_attn_hc_mix": {},   # PR #55182: layers[k+1].attn_hc.mix(R^(k))
        "tap_B_rk_mean": {},            # PR #45142: R^(k).view(..., 4, 2048).mean(-2)
        "tap_C1_rk_stream0": {},        # R^(k) stream 0
        "tap_C2_rk_sum": {},            # R^(k) sum across 4 streams
        "tap_C3_lk_attn_hc_mix": {},    # layers[k].attn_hc.mix(R^(k-1))
        "tap_C4_lk_mlp_hc_mix": {},     # layers[k].mlp_hc.mix(R_mid^(k))
        "tap_C5_rk_minus1_mean": {},    # R^(k-1).mean(-2)
    }

    def ngram_lookup(indices: torch.Tensor) -> torch.Tensor:
        return model.store.lookup_ple_ngrams(
            indices, layer_idx=1, shard_rows=cfg.ple_shard_rows, head_dim=cfg.ple_head_dim
        )

    for i in range(cfg.num_hidden_layers):
        prefix = f"model.language_model.layers.{i}."
        # Load all non-expert, non-PLE-shard layer weights
        by_shard: Dict[str, List[str]] = {}
        for k, shard in model.store.weight_map.items():
            if not k.startswith(prefix):
                continue
            if "ngram_embedding.shard_" in k or "mlp.experts." in k:
                continue
            by_shard.setdefault(shard, []).append(k)
        lweights: Dict[str, torch.Tensor] = {}
        for shard, keys in by_shard.items():
            with safe_open(os.path.join(model.store.model_dir, shard), framework="pt", device="cpu") as f:
                for k in keys:
                    lweights[k[len(prefix):]] = f.get_tensor(k)

        if i in tset:
            taps["tap_C5_rk_minus1_mean"][i] = (
                X[0].view(T, cfg.hc_count, cfg.hidden_size).float().mean(dim=-2).to(torch.bfloat16)
            )

        # 1. Optional PLE at Layer 1
        if i in cfg.ple_layer_indices:
            ple_out, _, new_ple_state = ple_forward(
                X=X,
                input_ids=input_ids,
                weights=lweights,
                ngram_lookup_fn=ngram_lookup,
                state=state.ple_state,
                cfg=cfg,
            )
            X = X + ple_out
            state.ple_state = new_ple_state

        # 2. Attention sub-block with hyper-connection
        x_in, xhat_attn = hc_prepare(
            X,
            lweights["attn_hyper_connection.hc_norm.weight"],
            lweights["attn_hyper_connection.input_mix_weight_down.weight"],
            lweights["attn_hyper_connection.input_mix_weight_up.weight"],
            hc_count=cfg.hc_count,
            hidden_size=cfg.hidden_size,
            eps=cfg.rms_norm_eps,
        )
        if i in tset_plus1:
            taps["tap_A_next_attn_hc_mix"][i - 1] = x_in[0].clone()  # [T, 2048]
        if i in tset:
            taps["tap_C3_lk_attn_hc_mix"][i] = x_in[0].clone()

        ltype = cfg.layer_types[i]
        if ltype == "linear_attention":
            attn_out, new_lstate = linear_attn_forward(x_in, lweights, state.layer_states[i], cfg, mode=gdn_mode)
        else:
            attn_out, new_lstate = full_attn_forward(x_in, positions, lweights, state.layer_states[i], cfg)
        state.layer_states[i] = new_lstate

        X = hc_combine(
            X, xhat_attn, attn_out,
            lweights["attn_hyper_connection.block_inject_weight.weight"],
            hc_count=cfg.hc_count,
        )

        # 3. MoE sub-block with hyper-connection
        x_in_mlp, xhat_mlp = hc_prepare(
            X,
            lweights["mlp_hyper_connection.hc_norm.weight"],
            lweights["mlp_hyper_connection.input_mix_weight_down.weight"],
            lweights["mlp_hyper_connection.input_mix_weight_up.weight"],
            hc_count=cfg.hc_count,
            hidden_size=cfg.hidden_size,
            eps=cfg.rms_norm_eps,
        )
        if i in tset:
            taps["tap_C4_lk_mlp_hc_mix"][i] = x_in_mlp[0].clone()

        mlp_out = _moe_forward_fast_slice(x_in_mlp, lweights, model.store, i, cfg)
        X = hc_combine(
            X, xhat_mlp, mlp_out,
            lweights["mlp_hyper_connection.block_inject_weight.weight"],
            hc_count=cfg.hc_count,
        )

        if i in tset:
            xv = X[0].view(T, cfg.hc_count, cfg.hidden_size)
            taps["tap_B_rk_mean"][i] = xv.float().mean(dim=-2).to(torch.bfloat16)
            taps["tap_C1_rk_stream0"][i] = xv[:, 0, :].clone()
            taps["tap_C2_rk_sum"][i] = xv.float().sum(dim=-2).to(torch.bfloat16)

        del lweights

    # Final HC mixer -> lm_head
    final_w = model.store.load_prefix("model.language_model.hyper_connection_mixer.")
    final_x, _ = hc_prepare(
        X,
        final_w["hc_norm.weight"],
        final_w["input_mix_weight_down.weight"],
        final_w["input_mix_weight_up.weight"],
        hc_count=cfg.hc_count,
        hidden_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
    )
    del final_w
    logits = F.linear(final_x, lm_head_w).float()  # [1, T, 248320]
    state.seq_len += T

    # Concatenate each tap variant along hidden dim -> [T, 10240] bf16
    h_cats: Dict[str, torch.Tensor] = {}
    for tname, per_l in taps.items():
        h_cats[tname] = torch.cat([per_l[k] for k in target_layer_ids], dim=-1).contiguous()

    return {
        "logits": logits[0],  # [T, 248320]
        "h_cats": h_cats,
    }


def save_raw_tensor(tensor: torch.Tensor, path: Path) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        raw = t.view(torch.uint16).numpy().tobytes()
        dt_str = "bfloat16"
    elif t.dtype == torch.float32:
        raw = t.numpy().tobytes()
        dt_str = "float32"
    elif t.dtype == torch.int32:
        raw = t.numpy().tobytes()
        dt_str = "int32"
    else:
        raise ValueError(f"Unsupported dtype: {t.dtype}")
    path.write_bytes(raw)
    assert path.read_bytes() == raw
    tf = t.float()
    return {
        "file": path.name,
        "path": str(path),
        "shape": list(t.shape),
        "dtype": dt_str,
        "numel": int(t.numel()),
        "nbytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "min": float(tf.min().item()),
        "max": float(tf.max().item()),
        "mean": float(tf.mean().item()),
        "l2_norm": float(tf.norm().item()),
    }


def count_prefix_matches(draft_7: List[int], gt_7: List[int]) -> int:
    n = 0
    for d, g in zip(draft_7, gt_7):
        if d == g:
            n += 1
        else:
            break
    return n


@torch.no_grad()
def evaluate_prompt(
    prompt_text: str,
    reasoning_effort: str,
    qwen4: Qwen4StreamingModel,
    dflash2: DFlash2DraftModelRef,
    tok,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    known_gen_prefix: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run real Qwen4 prefill + 7 greedy continuation steps, then test EVERY DFlash2 tap variant."""
    messages = [{"role": "user", "content": prompt_text}]
    prompt_ids = tok.apply_chat_template(
        messages, add_generation_prompt=True, reasoning_effort=reasoning_effort, tokenize=True
    )
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids["input_ids"]
    prompt_ids = [int(x) for x in prompt_ids]
    L = len(prompt_ids)
    print(f"\n======================================================================", flush=True)
    print(f"Prompt ({L} toks, reasoning_effort={reasoning_effort!r}): {prompt_text!r}", flush=True)

    state = qwen4.init_state(batch_size=1)
    t0 = time.perf_counter()

    if known_gen_prefix is not None:
        # Single causal pass over prompt + known_gen_prefix (verifies every token AND gives d7!)
        full_in = prompt_ids + known_gen_prefix
        out = run_qwen4_with_taps(
            qwen4, torch.tensor([full_in], dtype=torch.int64), state,
            embed_w, lm_head_w, dflash2.cfg.target_layer_ids, gdn_mode="chunkwise",
        )
        preds = torch.argmax(out["logits"], dim=-1).tolist()
        # preds[L-1] predicts d0; preds[L+i] predicts d_{i+1}
        d0 = preds[L - 1]
        assert d0 == known_gen_prefix[0], f"Mismatch d0: {d0} vs {known_gen_prefix[0]}"
        for idx in range(len(known_gen_prefix) - 1):
            assert preds[L + idx] == known_gen_prefix[idx + 1], (
                f"Mismatch d{idx+1}: {preds[L+idx]} vs {known_gen_prefix[idx+1]}"
            )
        d_next = preds[L + len(known_gen_prefix) - 1]
        gen_8 = known_gen_prefix + [d_next]  # [d0, d1, d2, d3, d4, d5, d6, d7]
        h_cats_prefill = {k: v[:L].contiguous() for k, v in out["h_cats"].items()}
        print(f"  1-pass verified prefill + 8 greedy toks in {time.perf_counter()-t0:.2f}s", flush=True)
    else:
        out_pf = run_qwen4_with_taps(
            qwen4, torch.tensor([prompt_ids], dtype=torch.int64), state,
            embed_w, lm_head_w, dflash2.cfg.target_layer_ids, gdn_mode="chunkwise",
        )
        d0 = int(torch.argmax(out_pf["logits"][-1]).item())
        h_cats_prefill = out_pf["h_cats"]
        gen_8 = [d0]
        cur = d0
        for step in range(7):
            out_s = run_qwen4_with_taps(
                qwen4, torch.tensor([[cur]], dtype=torch.int64), state,
                embed_w, lm_head_w, dflash2.cfg.target_layer_ids, gdn_mode="recurrent",
            )
            cur = int(torch.argmax(out_s["logits"][-1]).item())
            gen_8.append(cur)
        print(f"  Prefill + 7 decode steps in {time.perf_counter()-t0:.2f}s", flush=True)

    anchor_tok = gen_8[0]
    gt_7 = gen_8[1:8]
    print(f"  Anchor d0 = {anchor_tok} ({tok.decode([anchor_tok])!r})", flush=True)
    print(f"  True backbone d1..d7 = {gt_7} -> {[tok.decode([x]) for x in gt_7]}", flush=True)

    pos_ctx = torch.arange(0, L, dtype=torch.int64)
    results: Dict[str, Any] = {}
    for tname, h_cat in h_cats_prefill.items():
        c_ctx = dflash2.project_context(h_cat)
        ctx_kv = dflash2.build_context_kv(c_ctx, pos_ctx)
        res = dflash2.draft_block(
            anchor_tok=anchor_tok,
            pos_L=L,
            ctx_kv=ctx_kv,
            embed_weight=embed_w,
            lm_head_weight=lm_head_w,
            is_causal=True,
        )
        draft_7 = res["draft_toks"].tolist()
        raw_7 = res["raw_argmax_toks"]
        acc_sel = count_prefix_matches(draft_7, gt_7)
        acc_raw = count_prefix_matches(raw_7, gt_7)
        exact_pos_sel = sum(1 for d, g in zip(draft_7, gt_7) if d == g)
        results[tname] = {
            "prefix_accept_selector": acc_sel,
            "total_accept_len_incl_anchor": 1 + acc_sel,
            "prefix_accept_raw_argmax": acc_raw,
            "exact_pos_matches": exact_pos_sel,
            "draft_toks": draft_7,
            "draft_strs": [tok.decode([x]) for x in draft_7],
            "raw_argmax_toks": raw_7,
            "c_ctx_norm": float(c_ctx.float().norm().item()),
        }
        print(
            f"  [{tname:24s}] accept={acc_sel}/7 (AL={1+acc_sel}/8, raw={acc_raw}/7, pos={exact_pos_sel}/7) "
            f"draft={draft_7} -> {[tok.decode([x]) for x in draft_7]}",
            flush=True,
        )

    return {
        "prompt_text": prompt_text,
        "reasoning_effort": reasoning_effort,
        "prompt_len": L,
        "prompt_ids": prompt_ids,
        "anchor_tok": anchor_tok,
        "gt_7": gt_7,
        "gt_7_strs": [tok.decode([x]) for x in gt_7],
        "tap_results": results,
        "h_cats_prefill": h_cats_prefill,
    }


@torch.no_grad()
def main() -> None:
    t_all = time.perf_counter()
    print(f"Loading tokenizer & shared embed/lm_head from {TARGET_MODEL_DIR} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(TARGET_MODEL_DIR, trust_remote_code=True)
    qwen4 = Qwen4StreamingModel(TARGET_MODEL_DIR)
    embed_w = qwen4.store.get_tensor("model.language_model.embed_tokens.weight")
    lm_head_w = qwen4.store.get_tensor("lm_head.weight")

    print(f"Loading DFlash2DraftModel from {DFLASH2_MODEL_DIR} ...", flush=True)
    dflash2 = DFlash2DraftModelRef(DFLASH2_MODEL_DIR)
    print(f"  Loaded {len(dflash2.weights)} DFlash2 tensors.", flush=True)

    # Prompt 1: matches reference/goldens/manifest.json (known d0..d6 = [17, 10, 17, 28, 19, 1521, 11])
    p1 = evaluate_prompt(
        prompt_text="Explain why 2+2=4 in one short sentence.",
        reasoning_effort="off",
        qwen4=qwen4,
        dflash2=dflash2,
        tok=tok,
        embed_w=embed_w,
        lm_head_w=lm_head_w,
        known_gen_prefix=[17, 10, 17, 28, 19, 1521, 11],
    )

    # Prompt 2: "What is the capital of France?"
    p2 = evaluate_prompt(
        prompt_text="What is the capital of France?",
        reasoning_effort="off",
        qwen4=qwen4,
        dflash2=dflash2,
        tok=tok,
        embed_w=embed_w,
        lm_head_w=lm_head_w,
        known_gen_prefix=None,
    )

    # Pick winning tap across both prompts (sum of prefix_accept_selector, tie-break exact_pos_matches)
    tap_names = list(p1["tap_results"].keys())
    scores = {}
    for tn in tap_names:
        s1 = p1["tap_results"][tn]["prefix_accept_selector"]
        s2 = p2["tap_results"][tn]["prefix_accept_selector"]
        e1 = p1["tap_results"][tn]["exact_pos_matches"]
        e2 = p2["tap_results"][tn]["exact_pos_matches"]
        scores[tn] = (s1 + s2, e1 + e2)

    winner = max(tap_names, key=lambda tn: scores[tn])
    print("\n======================================================================", flush=True)
    print("EMPIRICAL QWEN4 TARGET-TAP A/B SUMMARY:", flush=True)
    for tn in sorted(tap_names, key=lambda k: scores[k], reverse=True):
        r1, r2 = p1["tap_results"][tn], p2["tap_results"][tn]
        tag = "  <-- WINNER" if tn == winner else ""
        print(
            f"  {tn:24s} | P1: {r1['prefix_accept_selector']}/7 (AL={r1['total_accept_len_incl_anchor']}) "
            f"| P2: {r2['prefix_accept_selector']}/7 (AL={r2['total_accept_len_incl_anchor']}) "
            f"| Total: {r1['prefix_accept_selector']+r2['prefix_accept_selector']}/14{tag}",
            flush=True,
        )

    # Also double-check causal vs non-causal on the winning tap to confirm config is_causal=True!
    h_cat_win = p1["h_cats_prefill"][winner]
    L1 = p1["prompt_len"]
    pos_ctx = torch.arange(0, L1, dtype=torch.int64)
    c_ctx = dflash2.project_context(h_cat_win)
    ctx_kv = dflash2.build_context_kv(c_ctx, pos_ctx)

    out_causal = dflash2.draft_block(
        anchor_tok=p1["anchor_tok"], pos_L=L1, ctx_kv=ctx_kv,
        embed_weight=embed_w, lm_head_weight=lm_head_w, is_causal=True, return_debug=True,
    )
    out_bidir = dflash2.draft_block(
        anchor_tok=p1["anchor_tok"], pos_L=L1, ctx_kv=ctx_kv,
        embed_weight=embed_w, lm_head_weight=lm_head_w, is_causal=False, return_debug=False,
    )
    acc_causal = count_prefix_matches(out_causal["draft_toks"].tolist(), p1["gt_7"])
    acc_bidir = count_prefix_matches(out_bidir["draft_toks"].tolist(), p1["gt_7"])
    print(
        f"\n[SANITY] Winning tap ({winner}) mask check on P1: "
        f"is_causal=True -> {acc_causal}/7 {out_causal['draft_toks'].tolist()} | "
        f"is_causal=False -> {acc_bidir}/7 {out_bidir['draft_toks'].tolist()}",
        flush=True,
    )

    # Dump binary goldens for Prompt 1 using winning tap!
    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    files_meta: Dict[str, Any] = {}
    files_meta["H_cat"] = save_raw_tensor(h_cat_win, GOLDENS_DIR / "H_cat.bf16")
    files_meta["C_ctx"] = save_raw_tensor(c_ctx, GOLDENS_DIR / "C_ctx.bf16")
    files_meta["anchor_and_mask"] = save_raw_tensor(out_causal["anchor_and_mask"], GOLDENS_DIR / "anchor_and_mask.i32")
    files_meta["embed_blk"] = save_raw_tensor(out_causal["embed_blk"], GOLDENS_DIR / "embed_blk.bf16")
    files_meta["h_final7"] = save_raw_tensor(out_causal["h_final7"], GOLDENS_DIR / "h_final7.bf16")
    files_meta["top16_vals"] = save_raw_tensor(out_causal["top16_vals"], GOLDENS_DIR / "top16_vals.f32")
    files_meta["top16_idx"] = save_raw_tensor(out_causal["top16_idx"], GOLDENS_DIR / "top16_idx.i32")
    files_meta["z_proj"] = save_raw_tensor(out_causal["z_proj"], GOLDENS_DIR / "z_proj.bf16")
    files_meta["draft_toks"] = save_raw_tensor(out_causal["draft_toks"], GOLDENS_DIR / "draft_toks.i32")
    # Save layer-0 debug tensors for surgical hardware bring-up verification
    files_meta["l0_ctx_k"] = save_raw_tensor(ctx_kv[0][0], GOLDENS_DIR / "l0_ctx_k.bf16")
    files_meta["l0_ctx_v"] = save_raw_tensor(ctx_kv[0][1], GOLDENS_DIR / "l0_ctx_v.bf16")
    for dk, dt in out_causal["debug"].items():
        files_meta[dk] = save_raw_tensor(dt, GOLDENS_DIR / f"{dk}.bf16")

    summary = {
        "winning_tap": winner,
        "target_model_dir": TARGET_MODEL_DIR,
        "dflash2_model_dir": DFLASH2_MODEL_DIR,
        "target_layer_ids": list(dflash2.cfg.target_layer_ids),
        "golden_prompt": {
            "prompt_text": p1["prompt_text"],
            "reasoning_effort": p1["reasoning_effort"],
            "prompt_len": p1["prompt_len"],
            "prompt_ids": p1["prompt_ids"],
            "anchor_tok": p1["anchor_tok"],
            "gt_7": p1["gt_7"],
            "gt_7_strs": p1["gt_7_strs"],
            "draft_toks": out_causal["draft_toks"].tolist(),
            "draft_strs": [tok.decode([x]) for x in out_causal["draft_toks"].tolist()],
            "prefix_accept": acc_causal,
            "is_causal_check": {
                "causal_accept": acc_causal,
                "causal_toks": out_causal["draft_toks"].tolist(),
                "bidir_accept": acc_bidir,
                "bidir_toks": out_bidir["draft_toks"].tolist(),
            },
        },
        "ab_results": {
            "prompt1": {
                "prompt_text": p1["prompt_text"],
                "prompt_len": p1["prompt_len"],
                "anchor_tok": p1["anchor_tok"],
                "gt_7": p1["gt_7"],
                "gt_7_strs": p1["gt_7_strs"],
                "taps": p1["tap_results"],
            },
            "prompt2": {
                "prompt_text": p2["prompt_text"],
                "prompt_len": p2["prompt_len"],
                "anchor_tok": p2["anchor_tok"],
                "gt_7": p2["gt_7"],
                "gt_7_strs": p2["gt_7_strs"],
                "taps": p2["tap_results"],
            },
        },
        "files": files_meta,
        "elapsed_s": time.perf_counter() - t_all,
    }
    (GOLDENS_DIR / "winning_tap.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[DONE] Dumped {len(files_meta)} goldens + winning_tap.json to {GOLDENS_DIR} in {summary['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
