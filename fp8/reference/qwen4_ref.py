"""Exact CPU reference oracle for Qwen4-35B-A3B-FP8.

100% CPU-only PyTorch reference implementation verified against the upstream
Alibaba Qwen4Exp vLLM implementation (`qwen4_exp`).

Features:
  - Streaming safetensors loader via `os.pread` (parses shard headers once,
    supports exact byte-range row reads for the 20 GB FP8 PLE embedding table
    and 1 GB token embedding table; keeps host RSS well below 16 GiB).
  - Exact OCP E4M3 128x128 blockwise dequantization on CPU.
  - Exact modules for GemmaRMSNorm (grouped & ungrouped), unshifted RMSNormGated,
    HyperConnection, PLELayer (SplitMix64 EOS-clamped n-gram hashing + dilated-3
    causal depthwise conv1d), GatedDeltaNet (BOTH step-by-step recurrence and
    chunk-64 WY prefill), QSAFullAttention (compressed-4 ReLU-MQA indexer with
    top-512 blocks + causal tail <= 2051), Qwen4MoE (top-8 renormalized + gated
    shared expert), and Qwen4MTP (configurable `pre_fc_norm_hidden_grouped`).
  - Stateful prefill and incremental decode with exact state handoff.
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CHECKPOINT_DIR = os.environ.get("QWEN4_MODEL_DIR", "./models/Qwen4-35B-A3B-FP8")

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "F64": (torch.float64, 8),
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "I16": (torch.int16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "BOOL": (torch.bool, 1),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "F8_E5M2": (torch.float8_e5m2, 1),
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class Qwen4Config:
    hidden_size: int = 2048
    hc_count: int = 4
    hc_lowrank: int = 256
    num_hidden_layers: int = 40
    layer_types: list[str] = field(default_factory=list)
    vocab_size: int = 248320
    eos_token_id: int = 248044
    bos_token_id: int = 248044
    rms_norm_eps: float = 1e-6

    # PLE
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    ple_conv_kernel_size: int = 4
    split_ngram_parts: int = 128

    # GDN (linear_attention)
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"

    # QSA Full Attention
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    max_position_embeddings: int = 1_048_576
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True

    # MTP
    mtp_num_hidden_layers: int = 1

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def ple_layer_indices_0based(self) -> set[int]:
        return {int(lid) - 1 for lid in self.ple_layer_ids}

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR) -> "Qwen4Config":
        cfg_path = Path(checkpoint_dir) / "config.json"
        raw = json.loads(cfg_path.read_text())
        tc = raw["text_config"]
        rope_params = tc.get("rope_parameters", {})
        return cls(
            hidden_size=int(tc["hidden_size"]),
            hc_count=int(tc["hc_count"]),
            hc_lowrank=int(tc["hc_lowrank"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            layer_types=list(tc["layer_types"]),
            vocab_size=int(tc["vocab_size"]),
            eos_token_id=int(tc["eos_token_id"]),
            bos_token_id=int(tc["bos_token_id"]),
            rms_norm_eps=float(tc["rms_norm_eps"]),
            ple_layer_ids=list(tc.get("ple_layer_ids", [2])),
            ple_embed_dim=int(tc.get("ple_embed_dim", 2048)),
            ngram_size=int(tc.get("ngram_size", 3)),
            heads_per_ngram=int(tc.get("heads_per_ngram", 8)),
            ngram_vocab_size_base=int(tc.get("ngram_vocab_size_base", 10_000_000)),
            make_ngram_vocab_size_divisible_by=int(
                tc.get("make_ngram_vocab_size_divisible_by", 512)
            ),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            split_ngram_parts=int(tc.get("split_ngram_parts", 128)),
            linear_num_key_heads=int(tc["linear_num_key_heads"]),
            linear_num_value_heads=int(tc["linear_num_value_heads"]),
            linear_key_head_dim=int(tc["linear_key_head_dim"]),
            linear_value_head_dim=int(tc["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            partial_rotary_factor=float(
                tc.get("partial_rotary_factor", rope_params.get("partial_rotary_factor", 0.25))
            ),
            rope_theta=float(rope_params.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1_048_576)),
            indexer_n_heads=int(tc["indexer_n_heads"]),
            indexer_kv_heads=int(tc["indexer_kv_heads"]),
            indexer_head_dim=int(tc["indexer_head_dim"]),
            indexer_budget=int(tc["indexer_budget"]),
            indexer_compress_ratio=int(tc["indexer_compress_ratio"]),
            num_experts=int(tc["num_experts"]),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            moe_intermediate_size=int(tc["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            mtp_num_hidden_layers=int(tc.get("mtp_num_hidden_layers", 1)),
        )


# ---------------------------------------------------------------------------
# Streaming Safetensors Loader + OCP E4M3 Dequantization + Gaudi2 FP8 Sim
# ---------------------------------------------------------------------------
class StreamingSafetensorsLoader:
    """Low-memory streaming safetensors reader backed by `os.pread`.

    Never memory-maps whole shards or keeps large tensors resident unless
    explicitly cached by the caller. Supports O(1) row-slice reads via `os.pread`
    for giant tables such as the 20 GB FP8 PLE embedding shards and `embed_tokens`.
    """

    def __init__(self, checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        index_path = self.checkpoint_dir / "model.safetensors.index.json"
        with open(index_path, "r") as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._fds: dict[str, int] = {}
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _ensure_shard(self, shard_name: str) -> tuple[int, int, dict[str, Any]]:
        if shard_name not in self._fds:
            path = self.checkpoint_dir / shard_name
            fd = os.open(str(path), os.O_RDONLY)
            header_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            header_bytes = os.pread(fd, header_len, 8)
            header = json.loads(header_bytes)
            data_offset = 8 + header_len
            self._fds[shard_name] = fd
            self._headers[shard_name] = (data_offset, header)
        fd = self._fds[shard_name]
        data_offset, header = self._headers[shard_name]
        return fd, data_offset, header

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def get_meta(self, name: str) -> tuple[torch.dtype, tuple[int, ...], int, int, int]:
        shard_name = self.weight_map[name]
        fd, data_offset, header = self._ensure_shard(shard_name)
        meta = header[name]
        dtype, elem_size = _SAFETENSORS_DTYPE_MAP[meta["dtype"]]
        shape = tuple(int(d) for d in meta["shape"])
        start, end = meta["data_offsets"]
        return dtype, shape, fd, data_offset + start, end - start

    def get_tensor(self, name: str) -> torch.Tensor:
        dtype, shape, fd, file_offset, nbytes = self.get_meta(name)
        raw = os.pread(fd, nbytes, file_offset)
        if len(raw) != nbytes:
            raise IOError(f"Short read for {name}: got {len(raw)}, expected {nbytes}")
        t = torch.frombuffer(bytearray(raw), dtype=dtype)
        return t.view(shape) if shape else t.reshape(())

    def get_rows(self, name: str, row_indices: list[int] | torch.Tensor) -> torch.Tensor:
        """Read specific rows from a 2D tensor without reading the full tensor."""
        dtype, shape, fd, file_offset, _ = self.get_meta(name)
        if len(shape) != 2:
            raise ValueError(f"get_rows requires a 2D tensor, got {name} with shape {shape}")
        num_rows, cols = shape
        elem_size = torch.tensor([], dtype=dtype).element_size()
        row_bytes = cols * elem_size
        if isinstance(row_indices, torch.Tensor):
            indices = row_indices.reshape(-1).tolist()
        else:
            indices = list(row_indices)
        buf = bytearray(len(indices) * row_bytes)
        for i, r in enumerate(indices):
            if r < 0 or r >= num_rows:
                raise IndexError(f"Row index {r} out of range [0, {num_rows}) for {name}")
            chunk = os.pread(fd, row_bytes, file_offset + r * row_bytes)
            if len(chunk) != row_bytes:
                raise IOError(f"Short row read for {name}[{r}]")
            buf[i * row_bytes : (i + 1) * row_bytes] = chunk
        return torch.frombuffer(buf, dtype=dtype).view(len(indices), cols)

    def get_fp8_dequant(
        self,
        weight_name: str,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Load an OCP E4M3 128x128 blockwise weight and dequantize it."""
        scale_name = weight_name + "_scale_inv"
        w_fp8 = self.get_tensor(weight_name)
        scale_inv = self.get_tensor(scale_name)
        return dequant_fp8_block128(w_fp8, scale_inv, out_dtype=out_dtype)

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._headers.clear()

    def __enter__(self) -> "StreamingSafetensorsLoader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def dequant_fp8_block128(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: int = 128,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact OCP E4M3 128x128 blockwise dequantization on CPU.

    `w_dequant = weight.float() * expand_128x128(weight_scale_inv)`
    """
    m, k = weight.shape
    scale = (
        weight_scale_inv.float()
        .repeat_interleave(block_size, dim=0)
        .repeat_interleave(block_size, dim=1)[:m, :k]
    )
    out = weight.float() * scale
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def quantize_gaudi2_fp8_per_channel(
    weight: torch.Tensor,
    max_val: float = 240.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate Gaudi2-safe per-output-channel FP8 E4M3-143 quantization.

    Gaudi2 E4M3-143 (bias=7) has max representable magnitude 240.0 and reserves
    0x80 (-0.0) as NaN. Clamping to [-240, 240] in torch.float8_e4m3fn and
    clearing 0x80 -> 0x00 is bit-exact to Gaudi2 E4M3-143.

    Returns:
        (w_dequant, w_fp8, scale) where `w_dequant = (w_fp8.float() * scale).to(out_dtype)`.
    """
    w_f = weight.float()
    absmax = w_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = absmax / max_val
    q = (w_f / scale).clamp(-max_val, max_val).to(torch.float8_e4m3fn)
    # Clear -0.0 (0x80) -> +0.0 (0x00) for Gaudi2 safety
    q_u8 = q.view(torch.uint8)
    q_u8 = torch.where(q_u8 == 0x80, torch.zeros_like(q_u8), q_u8)
    q = q_u8.view(torch.float8_e4m3fn)
    w_deq = q.float() * scale
    return (w_deq if out_dtype == torch.float32 else w_deq.to(out_dtype)), q, scale


# ---------------------------------------------------------------------------
# Normalization Modules
# ---------------------------------------------------------------------------
def gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    group_size: int | None = None,
) -> torch.Tensor:
    """Shifted Gemma RMSNorm: `(x / rms(x)) * (1 + weight)`.

    Supports both ungrouped (`group_size=None`) and grouped (`group_size=2048`
    for 4x2048 multi-stream HC/PLE states).
    """
    input_dtype = x.dtype
    x_f = x.float()
    if group_size is None:
        variance = x_f.square().mean(dim=-1, keepdim=True)
        normalized = x_f * torch.rsqrt(variance + eps)
    else:
        dim = x_f.shape[-1]
        if dim % group_size != 0:
            raise ValueError(f"dim ({dim}) must be divisible by group_size ({group_size})")
        grouped = x_f.unflatten(-1, (dim // group_size, group_size))
        variance = grouped.square().mean(dim=-1, keepdim=True)
        normalized = (grouped * torch.rsqrt(variance + eps)).flatten(-2)
    return (normalized * (1.0 + weight.float())).to(input_dtype)


class GemmaRMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: int | None = None,
        weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.group_size = group_size
        if weight is None:
            self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=torch.bfloat16), requires_grad=False)
        else:
            self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gemma_rmsnorm(x, self.weight, eps=self.eps, group_size=self.group_size)


def rms_norm_gated(
    x: torch.Tensor,
    z: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "sigmoid",
    norm_before_gate: bool = True,
) -> torch.Tensor:
    """Unshifted RMSNorm with optional gating (used by `linear_attn.norm`).

    For Qwen4 GDN: `norm_before_gate=True`, `activation="sigmoid"`, `eps=1e-6`:
      `out = (x / rms(x) * weight) * sigmoid(z)`
    """
    orig_dtype = x.dtype
    x_f = x.float()
    w_f = weight.float()
    act_fn = torch.sigmoid if activation == "sigmoid" else F.silu
    if z is not None and not norm_before_gate:
        x_f = x_f * act_fn(z.float())
    variance = x_f.square().mean(dim=-1, keepdim=True)
    out = x_f * torch.rsqrt(variance + eps) * w_f
    if z is not None and norm_before_gate:
        out = out * act_fn(z.float())
    return out.to(orig_dtype)


class RMSNormGated(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        activation: str = "sigmoid",
        norm_before_gate: bool = True,
        weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.activation = activation
        self.norm_before_gate = norm_before_gate
        if weight is None:
            self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16), requires_grad=False)
        else:
            self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        return rms_norm_gated(
            x,
            z,
            self.weight,
            eps=self.eps,
            activation=self.activation,
            norm_before_gate=self.norm_before_gate,
        )


# ---------------------------------------------------------------------------
# HyperConnection (GatedResidual)
# ---------------------------------------------------------------------------
class HyperConnection(nn.Module):
    """Qwen4 GatedResidual HyperConnection (`hc_count=4, H=2048, R=256`).

    Matches `vllm/models/qwen4_exp/common/hyperconnection.py` and `nvidia/ops/hc.py`:
      - `x_hat = grouped_gemma_rmsnorm(X, hc_norm, group_size=2048)`
      - `lora = SiLU(F.linear(x_hat, W_down) / 4)`
      - `gate = sigmoid(F.linear(lora, W_up))`
      - `mixed = mean_over_4(gate * x_hat)`
      - `alpha = 2 * sigmoid(F.linear(x_hat, W_inj) / 4)`
      - `X_out = X + alpha * y`
    """

    def __init__(
        self,
        hc_norm_weight: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        w_inj: torch.Tensor | None = None,
        hc_count: int = 4,
        hidden_size: int = 2048,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.eps = eps
        self.hc_norm_weight = hc_norm_weight
        self.w_down = w_down
        self.w_up = w_up
        self.w_inj = w_inj

    def mix(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Returns `(block_input [T, H], inj_logits [T, HC] or None, x_hat [T, HC*H])`."""
        t = x.shape[0]
        x_hat = gemma_rmsnorm(
            x, self.hc_norm_weight, eps=self.eps, group_size=self.hidden_size
        )
        lora_pre = F.linear(x_hat, self.w_down)
        lora = F.silu(lora_pre.float() / float(self.hc_count)).to(x.dtype)
        gate_logits = F.linear(lora, self.w_up)
        gate = torch.sigmoid(gate_logits.float()).view(t, self.hc_count, self.hidden_size)
        mixed = (gate * x_hat.float().view(t, self.hc_count, self.hidden_size)).mean(dim=-2)
        inj_logits = F.linear(x_hat, self.w_inj) if self.w_inj is not None else None
        return mixed.to(x.dtype), inj_logits, x_hat

    def combine(
        self,
        x: torch.Tensor,
        block_output: torch.Tensor,
        inj_logits: torch.Tensor,
    ) -> torch.Tensor:
        t = x.shape[0]
        alpha = 2.0 * torch.sigmoid(inj_logits.float() / float(self.hc_count))
        out = x.float().view(t, self.hc_count, self.hidden_size) + (
            block_output.float().unsqueeze(-2) * alpha.unsqueeze(-1)
        )
        return out.reshape(t, self.hc_count * self.hidden_size).to(x.dtype)


# ---------------------------------------------------------------------------
# PLELayer (Position-Learning Enhancement, 0-based layer 1)
# ---------------------------------------------------------------------------
@dataclass
class PLEState:
    ngram_context: torch.Tensor  # [ngram_size - 1] int64, init to eos_token_id
    conv_state: torch.Tensor  # [hc_count * H, (kernel_size - 1) * dilation] bf16, init to 0

    def clone(self) -> "PLEState":
        return PLEState(
            ngram_context=self.ngram_context.clone(),
            conv_state=self.conv_state.clone(),
        )


class PLELayer(nn.Module):
    """Exact PLE layer (0-based layer 1 in Qwen4-35B-A3B-FP8)."""

    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PLE_LAYER_PRIME = 10007

    def __init__(
        self,
        config: Qwen4Config,
        loader: StreamingSafetensorsLoader,
        prefix: str = "model.language_model.layers.1.ple",
        weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.loader = loader
        self.prefix = prefix
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = config.hyper_hidden_size
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim = config.ple_embed_dim // self.ngram_heads
        self.eos_token_id = config.eos_token_id
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.dilation = config.ngram_size
        self.conv_state_len = (self.conv_kernel_size - 1) * self.dilation
        self.split_ngram_parts = config.split_ngram_parts

        emb_prefix = f"{prefix}.ple_embedding"
        self.layer_multipliers = loader.get_tensor(f"{emb_prefix}.layer_multipliers").to(torch.int64)
        self.ngram_heads_vocab_sizes = loader.get_tensor(
            f"{emb_prefix}.ngram_heads_vocab_sizes"
        ).to(torch.int64)
        self.ngram_heads_offsets = loader.get_tensor(
            f"{emb_prefix}.ngram_heads_offsets"
        ).to(torch.int64)
        self.weight_scale = loader.get_tensor(f"{emb_prefix}.ngram_embedding.weight_scale")

        total_vocab = int(
            (self.ngram_heads_offsets[-1] + self.ngram_heads_vocab_sizes[-1]).item()
        )
        divisor = config.make_ngram_vocab_size_divisible_by
        self.padded_vocab_size = ((total_vocab + divisor - 1) // divisor) * divisor
        self.shard_size = (
            self.padded_vocab_size + self.split_ngram_parts - 1
        ) // self.split_ngram_parts

        def _load(suffix: str) -> torch.Tensor:
            full = f"{prefix}.{suffix}"
            w = loader.get_tensor(full)
            if weight_transform is not None:
                w = weight_transform(full, w)
            return w

        self.key_proj_weight = _load("key_proj.weight")
        self.value_proj_weight = _load("value_proj.weight")
        self.norm_key_weight = _load("norm_key.weight")
        self.norm_query_weight = _load("norm_query.weight")
        self.norm_conv_weight = _load("norm_conv.weight")
        self.conv1d_weight = _load("conv1d.weight").squeeze(1)  # [8192, 4]

    def init_state(self, dtype: torch.dtype = torch.bfloat16) -> PLEState:
        return PLEState(
            ngram_context=torch.full(
                (self.ngram_size - 1,), self.eos_token_id, dtype=torch.int64
            ),
            conv_state=torch.zeros(
                (self.hc_hidden_size, self.conv_state_len), dtype=dtype
            ),
        )

    @classmethod
    def splitmix64(cls, value: int) -> int:
        value = (value + cls._SPLITMIX_GAMMA) & cls._MASK64
        value = ((value ^ (value >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        value = ((value ^ (value >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (value ^ (value >> 31)) & cls._MASK64

    @classmethod
    def make_layer_multipliers(
        cls,
        ngram_size: int = 3,
        unigram_vocab_size: int = 248320,
        seed: int = 1234,
        ple_dense_layer_id: int = 0,
    ) -> list[int]:
        max_multiplier = ((1 << 63) - 1) // unigram_vocab_size
        half_bound = max(1, max_multiplier // 2)
        base_seed = seed + cls._PLE_LAYER_PRIME * ple_dense_layer_id
        return [
            2 * (cls.splitmix64(base_seed + cls._SPLITMIX_GAMMA * (i + 1)) % half_bound) + 1
            for i in range(ngram_size)
        ]

    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute EOS-clamped bigram + trigram embedding indices `[T, 16]`.

        Matches `Qwen4ExpNGramEmbedding.compute_ngram_ids` in `nvidia/ple_layer.py`.
        Also returns the updated `ngram_context` (last `ngram_size - 1` tokens).
        """
        toks = input_ids.reshape(-1).to(torch.int64)
        ctx_in = ngram_context.reshape(-1).to(torch.int64)
        assert ctx_in.numel() == self.ngram_size - 1

        context = torch.cat([ctx_in, toks], dim=0).unsqueeze(0)  # [1, C + T]
        seq_len = context.shape[1]
        positions = torch.arange(seq_len, dtype=torch.int64)
        eos_positions = torch.where(context == self.eos_token_id, positions, -1)
        prev_eos_incl = torch.cummax(eos_positions, dim=1).values
        prev_eos = torch.cat(
            [torch.full((1, 1), -1, dtype=torch.int64), prev_eos_incl[:, :-1]], dim=1
        )
        pos_in_seg = positions.unsqueeze(0) - prev_eos - 1

        shifted = [context]
        for shift in range(1, self.ngram_size):
            src = positions - shift
            gather_idx = src.clamp_min(0).unsqueeze(0)
            s_toks = context.gather(1, gather_idx)
            valid = (src.unsqueeze(0) >= 0) & (pos_in_seg >= shift)
            shifted.append(torch.where(valid, s_toks, torch.full_like(s_toks, self.eos_token_id)))

        offset_col = self.ngram_size - 1
        id_blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for idx in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[idx] * self.layer_multipliers[idx])
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets  # [1, C+T, 8]
            id_blocks.append(ids[0, offset_col:])  # [T, 8]

        ngram_ids = torch.cat(id_blocks, dim=-1)  # [T, 16]
        new_context = context[0, -(self.ngram_size - 1) :].clone()
        return ngram_ids, new_context

    def lookup_embeddings(
        self,
        ngram_ids: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Stream-lookup FP8 rows across the 128 PLE shards via `os.pread`."""
        t, nh = ngram_ids.shape
        flat_ids = ngram_ids.reshape(-1).tolist()
        out = torch.empty((len(flat_ids), self.head_dim), dtype=torch.float8_e4m3fn)

        by_shard: dict[int, list[tuple[int, int]]] = {}
        for pos_idx, gid in enumerate(flat_ids):
            shard_idx = gid // self.shard_size
            local_row = gid % self.shard_size
            by_shard.setdefault(shard_idx, []).append((pos_idx, local_row))

        emb_prefix = f"{self.prefix}.ple_embedding.ngram_embedding"
        for shard_idx, pairs in by_shard.items():
            shard_key = f"{emb_prefix}.shard_{shard_idx}.weight"
            rows = self.loader.get_rows(shard_key, [r for _, r in pairs])
            for j, (pos_idx, _) in enumerate(pairs):
                out[pos_idx] = rows[j]

        e_fp8 = out.view(t, nh * self.head_dim)
        return e_fp8.to(output_dtype) * self.weight_scale.to(output_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        state: PLEState,
        capture: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Returns PLE delta `gv + c` of shape `[T, 8192]` and updates `state` in place."""
        t = hidden_states.shape[0]
        dtype = hidden_states.dtype

        ngram_ids, new_ctx = self.compute_ngram_ids(input_ids, state.ngram_context)
        e_ple = self.lookup_embeddings(ngram_ids, output_dtype=dtype)

        key = F.linear(e_ple, self.key_proj_weight)  # [T, 8192]
        value = F.linear(e_ple, self.value_proj_weight)  # [T, 2048]

        k_n = gemma_rmsnorm(
            key, self.norm_key_weight, eps=self.config.rms_norm_eps, group_size=self.hidden_size
        ).view(t, self.hc_count, self.hidden_size)
        q_n = gemma_rmsnorm(
            hidden_states,
            self.norm_query_weight,
            eps=self.config.rms_norm_eps,
            group_size=self.hidden_size,
        ).view(t, self.hc_count, self.hidden_size)

        # Match upstream eager/Triton signed-sqrt dot sigmoid gate (nvidia/ops/ple.py:221-229)
        prod = (k_n.float() * q_n.float()).to(dtype)
        dot = prod.float().sum(dim=-1, keepdim=True).to(dtype).float()
        d = (dot / math.sqrt(float(self.hidden_size))).to(dtype).float()
        mag = d.abs().clamp_min(1e-6).sqrt().to(dtype).float()
        gate = torch.sigmoid(d.sign() * mag).to(dtype)  # [T, 4, 1]

        gated_value = (gate.float() * value.float().unsqueeze(-2)).to(dtype).reshape(
            t, self.hc_hidden_size
        )
        conv_in = gemma_rmsnorm(
            gated_value,
            self.norm_conv_weight,
            eps=self.config.rms_norm_eps,
            group_size=self.hidden_size,
        )  # [T, 8192]

        # Dilated-3 causal depthwise conv1d (k=4, state_len=9)
        history = torch.cat([state.conv_state.to(dtype), conv_in.transpose(0, 1)], dim=-1)  # [8192, 9+T]
        w = self.conv1d_weight.float()  # [8192, 4]
        acc = torch.zeros((self.hc_hidden_size, t), dtype=torch.float32)
        for k in range(self.conv_kernel_size):
            start = k * self.dilation
            acc += w[:, k : k + 1] * history[:, start : start + t].float()
        conv_bf16 = acc.to(dtype)
        conv_out = F.silu(conv_bf16.float()).to(dtype).transpose(0, 1)  # [T, 8192]

        # Update persistent PLE state
        state.ngram_context.copy_(new_ctx)
        state.conv_state.copy_(history[:, -self.conv_state_len :].to(state.conv_state.dtype))

        ple_delta = (gated_value.float() + conv_out.float()).to(dtype)

        if capture is not None:
            capture["ple_ngram_ids"] = ngram_ids.clone()
            capture["e_ple"] = e_ple.clone()
            capture["ple_gate"] = gate.clone()
            capture["ple_gated_value"] = gated_value.clone()
            capture["ple_conv_out"] = conv_out.clone()
            capture["ple_delta"] = ple_delta.clone()
            capture["ple_conv_state"] = state.conv_state.clone()
            capture["ple_ngram_context"] = state.ngram_context.clone()

        return ple_delta


# ---------------------------------------------------------------------------
# GatedDeltaNet (Linear Attention)
# ---------------------------------------------------------------------------
@dataclass
class GDNState:
    conv_state: torch.Tensor  # [8192, 3] bf16
    ssm_state: torch.Tensor  # [32, 128, 128] fp32 ([HV, V, K])

    def clone(self) -> "GDNState":
        return GDNState(
            conv_state=self.conv_state.clone(),
            ssm_state=self.ssm_state.clone(),
        )


def gdn_recurrence_step_by_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 step-by-step Gated Delta Rule recurrence.

    Args:
        q: `[T, HV, K]` (already L2-normalized and repeat_interleaved to HV)
        k: `[T, HV, K]` (already L2-normalized and repeat_interleaved to HV)
        v: `[T, HV, V]`
        g: `[T, HV]` FP32 log-decay (negative)
        beta: `[T, HV]` FP32 in (0, 1)
        initial_state: `[HV, V, K]` FP32
    Returns:
        `(out [T, HV, V] FP32, final_state [HV, V, K] FP32)`
    """
    t_len, hv, k_dim = q.shape
    v_dim = v.shape[-1]
    if scale is None:
        scale = k_dim**-0.5

    q_f = q.float() * scale
    k_f = k.float()
    v_f = v.float()
    g_f = g.float()
    beta_f = beta.float()

    s = initial_state.float().clone()  # [HV, V, K]
    outs = torch.empty((t_len, hv, v_dim), dtype=torch.float32)

    for t in range(t_len):
        s *= torch.exp(g_f[t])[:, None, None]
        kt = k_f[t]  # [HV, K]
        vt = v_f[t]  # [HV, V]
        # Predicted value from state: S @ k_t -> [HV, V]
        pred = torch.einsum("hvk,hk->hv", s, kt)
        delta = (vt - pred) * beta_f[t][:, None]  # [HV, V]
        s += delta[:, :, None] * kt[:, None, :]
        outs[t] = torch.einsum("hvk,hk->hv", s, q_f[t])

    return outs, s


def gdn_chunk_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    chunk_size: int = 64,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-64 WY parallel prefill for Gated Delta Rule (matches FLA `chunk.py`).

    Args:
        q: `[T, HV, K]` (already L2-normalized and repeat_interleaved to HV)
        k: `[T, HV, K]` (already L2-normalized and repeat_interleaved to HV)
        v: `[T, HV, V]`
        g: `[T, HV]` FP32 log-decay
        beta: `[T, HV]` FP32
        initial_state: `[HV, V, K]` FP32
    Returns:
        `(out [T, HV, V] FP32, final_state [HV, V, K] FP32)`
    """
    t_len, hv, k_dim = q.shape
    v_dim = v.shape[-1]
    if scale is None:
        scale = k_dim**-0.5

    # Head-first layout for batched matmuls: [HV, T, D]
    q_h = q.float().transpose(0, 1).contiguous()
    k_h = k.float().transpose(0, 1).contiguous()
    v_h = v.float().transpose(0, 1).contiguous()
    g_h = g.float().transpose(0, 1).contiguous()  # [HV, T]
    b_h = beta.float().transpose(0, 1).contiguous()  # [HV, T]

    s = initial_state.float().clone()  # [HV, V, K]
    outs = torch.empty((hv, t_len, v_dim), dtype=torch.float32)

    for start in range(0, t_len, chunk_size):
        end = min(start + chunk_size, t_len)
        lc = end - start

        qc = q_h[:, start:end, :]  # [HV, L, K]
        kc = k_h[:, start:end, :]  # [HV, L, K]
        vc = v_h[:, start:end, :]  # [HV, L, V]
        gc = g_h[:, start:end]  # [HV, L]
        bc = b_h[:, start:end]  # [HV, L]

        # 1. Local cumsum of log-decay within chunk
        g_cum = torch.cumsum(gc, dim=-1)  # [HV, L]

        # 2. Strictly lower-triangular A_ij = beta_i * (k_i . k_j) * exp(g_cum_i - g_cum_j), i > j
        idx = torch.arange(lc)
        strict_lower = idx[:, None] > idx[None, :]  # [L, L]
        g_diff = g_cum[:, :, None] - g_cum[:, None, :]  # [HV, L, L]
        decay_strict = torch.where(
            strict_lower[None, :, :],
            torch.exp(torch.where(strict_lower[None, :, :], g_diff, torch.zeros_like(g_diff))),
            torch.zeros_like(g_diff),
        )
        kkt = torch.matmul(kc * bc[:, :, None], kc.transpose(-1, -2))  # [HV, L, L]
        a_mat = kkt * decay_strict  # strictly lower triangular

        # 3. Solve (I + A) @ A_inv = I
        eye = torch.eye(lc, dtype=torch.float32).unsqueeze(0).expand(hv, lc, lc)
        a_inv = torch.linalg.solve_triangular(eye + a_mat, eye, upper=False, unitriangular=True)

        # 4. WY factors u and w
        u = torch.matmul(a_inv, vc * bc[:, :, None])  # [HV, L, V]
        w = torch.matmul(a_inv, kc * (bc * torch.exp(g_cum))[:, :, None])  # [HV, L, K]

        # 5. Inter-chunk correction & state update
        v_new = u - torch.matmul(w, s.transpose(-1, -2))  # [HV, L, V]

        # 6. Output for this chunk (uses incoming state `s` before update)
        lower_incl = idx[:, None] >= idx[None, :]  # [L, L]
        decay_incl = torch.where(
            lower_incl[None, :, :],
            torch.exp(torch.where(lower_incl[None, :, :], g_diff, torch.zeros_like(g_diff))),
            torch.zeros_like(g_diff),
        )
        o_inter = torch.matmul(qc, s.transpose(-1, -2)) * torch.exp(g_cum)[:, :, None]
        attn = torch.matmul(qc, kc.transpose(-1, -2)) * decay_incl
        o_intra = torch.matmul(attn, v_new)
        outs[:, start:end, :] = (o_inter + o_intra) * scale

        # 7. Advance state to end of chunk
        g_last = g_cum[:, -1]  # [HV]
        v_decayed = v_new * torch.exp(g_last[:, None] - g_cum)[:, :, None]
        s = s * torch.exp(g_last)[:, None, None] + torch.matmul(v_decayed.transpose(-1, -2), kc)

    return outs.transpose(0, 1).contiguous(), s


class GatedDeltaNet(nn.Module):
    """Exact Qwen4 GatedDeltaNet linear attention layer (`16K/32V, D=128, k=4`)."""

    def __init__(
        self,
        config: Qwen4Config,
        loader: StreamingSafetensorsLoader,
        prefix: str,
        weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.prefix = prefix
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_state_len = self.conv_kernel_size - 1
        self.v_per_k = self.num_v_heads // self.num_k_heads
        self.output_gate_type = config.output_gate_type

        def _load(suffix: str) -> torch.Tensor:
            full = f"{prefix}.{suffix}"
            w = loader.get_tensor(full)
            if weight_transform is not None:
                w = weight_transform(full, w)
            return w

        self.in_proj_qkv = _load("in_proj_qkv.weight")  # [8192, 2048]
        self.in_proj_z = _load("in_proj_z.weight")  # [4096, 2048]
        self.in_proj_b = _load("in_proj_b.weight")  # [32, 2048]
        self.in_proj_a = _load("in_proj_a.weight")  # [32, 2048]
        self.conv1d_weight = _load("conv1d.weight").squeeze(1)  # [8192, 4]
        self.A_log = _load("A_log")  # [32]
        self.dt_bias = _load("dt_bias")  # [32]
        self.norm_weight = _load("norm.weight")  # [128]
        self.out_proj = _load("out_proj.weight")  # [2048, 4096]

    def init_state(self, dtype: torch.dtype = torch.bfloat16) -> GDNState:
        return GDNState(
            conv_state=torch.zeros((self.conv_dim, self.conv_state_len), dtype=dtype),
            ssm_state=torch.zeros(
                (self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=torch.float32
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        state: GDNState,
        mode: str = "recurrent",
        capture: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        t = hidden_states.shape[0]
        dtype = hidden_states.dtype

        mixed_qkv = F.linear(hidden_states, self.in_proj_qkv)  # [T, 8192]
        z = F.linear(hidden_states, self.in_proj_z).view(t, self.num_v_heads, self.head_v_dim)
        b = F.linear(hidden_states, self.in_proj_b)  # [T, 32]
        a = F.linear(hidden_states, self.in_proj_a)  # [T, 32]

        # Causal depthwise conv1d + SiLU
        history = torch.cat(
            [state.conv_state.to(dtype), mixed_qkv.transpose(0, 1)], dim=-1
        )  # [8192, 3 + T]
        w_conv = self.conv1d_weight.float()
        acc = torch.zeros((self.conv_dim, t), dtype=torch.float32)
        for k in range(self.conv_kernel_size):
            acc += w_conv[:, k : k + 1] * history[:, k : k + t].float()
        conv_out = F.silu(acc).to(dtype).transpose(0, 1)  # [T, 8192]
        state.conv_state.copy_(history[:, -self.conv_state_len :].to(state.conv_state.dtype))

        # Non-interleaved [q | k | v] split
        q_raw, k_raw, v_raw = torch.split(
            conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        q = q_raw.view(t, self.num_k_heads, self.head_k_dim).float()
        k = k_raw.view(t, self.num_k_heads, self.head_k_dim).float()
        v = v_raw.view(t, self.num_v_heads, self.head_v_dim)

        # L2 normalization with eps=1e-6
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

        # Repeat-interleave K/Q heads 16 -> 32
        q_rep = q.repeat_interleave(self.v_per_k, dim=1)
        k_rep = k.repeat_interleave(self.v_per_k, dim=1)

        # FP32 gating
        beta = torch.sigmoid(b.float())
        g = -torch.exp(self.A_log.float()) * F.softplus(
            a.float() + self.dt_bias.float(), beta=1.0, threshold=20.0
        )

        scale = self.head_k_dim**-0.5
        if mode == "recurrent":
            core_out_f32, new_ssm = gdn_recurrence_step_by_step(
                q_rep, k_rep, v, g, beta, state.ssm_state, scale=scale
            )
        elif mode == "chunk":
            core_out_f32, new_ssm = gdn_chunk_wy(
                q_rep, k_rep, v, g, beta, state.ssm_state, chunk_size=64, scale=scale
            )
        else:
            raise ValueError(f"Unknown GDN mode: {mode}")

        state.ssm_state.copy_(new_ssm)
        core_out = core_out_f32.to(dtype)

        # Unshifted gated RMSNorm (norm_before_gate=True, activation="sigmoid")
        normed = rms_norm_gated(
            core_out,
            z,
            self.norm_weight,
            eps=self.config.rms_norm_eps,
            activation=self.output_gate_type,
            norm_before_gate=True,
        )
        out = F.linear(normed.reshape(t, self.value_dim), self.out_proj)

        if capture is not None:
            capture["gdn_conv_out"] = conv_out.clone()
            capture["gdn_g"] = g.clone()
            capture["gdn_beta"] = beta.clone()
            capture["gdn_core_out"] = core_out.clone()
            capture["gdn_normed"] = normed.clone()
            capture["gdn_out"] = out.clone()
            capture["gdn_conv_state"] = state.conv_state.clone()
            capture["gdn_ssm_state"] = state.ssm_state.clone()

        return out


# ---------------------------------------------------------------------------
# Partial NeoX RoPE & QSA Full Attention
# ---------------------------------------------------------------------------
def build_rope_cos_sin(
    positions: torch.Tensor,
    rotary_dim: int = 64,
    theta: float = 10_000_000.0,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 1D partial NeoX RoPE cos/sin tables for `positions`."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    freqs = positions.reshape(-1).float()[:, None] * inv_freq[None, :]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_partial_neox_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 64,
) -> torch.Tensor:
    """Apply NeoX RoPE to the first `rotary_dim` channels of `x: [T, H, D]`."""
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    x1, x2 = torch.chunk(x_rot, 2, dim=-1)
    c = cos.unsqueeze(-2).to(x.dtype)
    s = sin.unsqueeze(-2).to(x.dtype)
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    return torch.cat([o1, o2, x_pass], dim=-1)


def qsa_select_indices(
    q_idx: torch.Tensor,
    k_comp_cache: torch.Tensor,
    query_positions: torch.Tensor,
    budget: int = 2048,
    compress_ratio: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact QSA compressed-4 ReLU-MQA top-512 block selector + causal tail.

    Matches `nvidia/ops/qsa_indexer.py`:
      - `score[t, b] = sum_{h=0..3} relu(dot(q_idx[t, h], k_comp[b])) / sqrt(D)`
      - Select top `block_topk = budget // compress_ratio` (512) blocks from
        `[0, visible_blocks)` where `visible_blocks = (pos + 1) // compress_ratio`.
      - Expand selected blocks `b -> [4b, 4b+1, 4b+2, 4b+3]`.
      - Append causal tail `[4 * visible_blocks .. pos]` (0..3 tokens).
      - Pad remaining slots up to `output_width = budget + compress_ratio - 1` (2051) with `-1`.

    Args:
        q_idx: `[T, 4, 128]`
        k_comp_cache: `[num_blocks, 128]`
        query_positions: `[T]` int64 logical positions
    Returns:
        `(token_indices [T, output_width] int32, block_indices [T, block_topk] int32)`
    """
    t_len, _, head_dim = q_idx.shape
    block_topk = budget // compress_ratio
    output_width = budget + compress_ratio - 1
    num_blocks = k_comp_cache.shape[0]
    scale = head_dim**-0.5

    token_indices = torch.full((t_len, output_width), -1, dtype=torch.int32)
    block_indices = torch.full((t_len, block_topk), -1, dtype=torch.int32)

    q_f = q_idx.float()
    k_f = k_comp_cache.float() if num_blocks > 0 else None

    for i in range(t_len):
        pos = int(query_positions[i].item())
        vis_blocks = (pos + 1) // compress_ratio
        tail_start = vis_blocks * compress_ratio
        tail_count = (pos + 1) - tail_start

        if vis_blocks > 0:
            assert k_f is not None and vis_blocks <= num_blocks
            if vis_blocks <= block_topk:
                sel_blocks = torch.arange(vis_blocks, dtype=torch.int32)
            else:
                # ReLU-MQA score: [vis_blocks, 4] -> sum over 4 heads / sqrt(128)
                dots = torch.matmul(k_f[:vis_blocks], q_f[i].transpose(0, 1))  # [vis_blocks, 4]
                scores = F.relu(dots).sum(dim=-1) * scale  # [vis_blocks]
                _, top_idx = torch.topk(scores, k=block_topk, dim=0, largest=True, sorted=True)
                sel_blocks = top_idx.to(torch.int32)

            k_actual = sel_blocks.numel()
            block_indices[i, :k_actual] = sel_blocks
            offsets = torch.arange(compress_ratio, dtype=torch.int32)
            expanded = (sel_blocks[:, None] * compress_ratio + offsets[None, :]).reshape(-1)
            exp_len = expanded.numel()
            token_indices[i, :exp_len] = expanded
        else:
            exp_len = 0

        if tail_count > 0:
            tail_toks = torch.arange(tail_start, pos + 1, dtype=torch.int32)
            token_indices[i, exp_len : exp_len + tail_count] = tail_toks

    return token_indices, block_indices


@dataclass
class QSAState:
    k_cache: torch.Tensor  # [seq_len, 2, 256] bf16
    v_cache: torch.Tensor  # [seq_len, 2, 256] bf16
    raw_key_ring: torch.Tensor  # [ring_len, 128] bf16 (uncommitted tail, len in 0..3)
    k_comp_cache: torch.Tensor  # [num_blocks, 128] bf16 (compressed+norm+RoPE keys)
    seq_len: int = 0

    def clone(self) -> "QSAState":
        return QSAState(
            k_cache=self.k_cache.clone(),
            v_cache=self.v_cache.clone(),
            raw_key_ring=self.raw_key_ring.clone(),
            k_comp_cache=self.k_comp_cache.clone(),
            seq_len=self.seq_len,
        )


class QSAFullAttention(nn.Module):
    """Exact Qwen4 QSA Full Attention (`16Q/2KV, D=256, rope_dim=64, theta=1e7`)."""

    def __init__(
        self,
        config: Qwen4Config,
        loader: StreamingSafetensorsLoader,
        prefix: str,
        weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.prefix = prefix
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.group_size = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5

        self.idx_n_heads = config.indexer_n_heads
        self.idx_kv_heads = config.indexer_kv_heads
        self.idx_head_dim = config.indexer_head_dim
        self.idx_budget = config.indexer_budget
        self.idx_compress = config.indexer_compress_ratio

        def _load(suffix: str) -> torch.Tensor:
            full = f"{prefix}.{suffix}"
            w = loader.get_tensor(full)
            if weight_transform is not None:
                w = weight_transform(full, w)
            return w

        self.q_proj = _load("q_proj.weight")  # [8192, 2048] interleaved [q, gate] per head
        self.k_proj = _load("k_proj.weight")  # [512, 2048]
        self.v_proj = _load("v_proj.weight")  # [512, 2048]
        self.o_proj = _load("o_proj.weight")  # [2048, 4096]
        self.q_norm_weight = _load("q_norm.weight")  # [256]
        self.k_norm_weight = _load("k_norm.weight")  # [256]

        self.index_qk_proj = _load("indexer.index_qk_proj.weight")  # [640, 2048]
        self.idx_q_norm_weight = _load("indexer.q_layernorm.weight")  # [128]
        self.idx_k_norm_weight = _load("indexer.k_layernorm.weight")  # [128]

    def init_state(self, dtype: torch.dtype = torch.bfloat16) -> QSAState:
        return QSAState(
            k_cache=torch.empty((0, self.num_kv_heads, self.head_dim), dtype=dtype),
            v_cache=torch.empty((0, self.num_kv_heads, self.head_dim), dtype=dtype),
            raw_key_ring=torch.empty((0, self.idx_head_dim), dtype=dtype),
            k_comp_cache=torch.empty((0, self.idx_head_dim), dtype=dtype),
            seq_len=0,
        )

    def _update_indexer_keys(
        self,
        raw_keys: torch.Tensor,
        positions: torch.Tensor,
        state: QSAState,
    ) -> torch.Tensor | None:
        """Append raw indexer keys, pool any completed 4-token blocks with
        GemmaRMSNorm + partial RoPE at first block position `4b`.

        Returns newly created compressed keys `[num_new_blocks, 128]` or None.
        """
        dtype = raw_keys.dtype
        c = self.idx_compress
        combined_raw = torch.cat([state.raw_key_ring, raw_keys], dim=0)  # [R + T, 128]
        total_raw = combined_raw.shape[0]
        num_complete = total_raw // c
        rem = total_raw % c

        new_comp = None
        if num_complete > 0:
            blocks = combined_raw[: num_complete * c].view(num_complete, c, self.idx_head_dim)
            # Match qsa_pre_indexer.py:268 (FP32 mean -> BF16 before GemmaRMSNorm)
            pooled = (blocks.float().mean(dim=1)).to(dtype)  # [num_complete, 128]
            normed = gemma_rmsnorm(
                pooled, self.idx_k_norm_weight, eps=self.config.rms_norm_eps
            ).unsqueeze(1)  # [num_complete, 1, 128]
            # First position of each newly completed block: 4 * (old_blocks + i)
            old_blocks = state.k_comp_cache.shape[0]
            first_positions = (
                torch.arange(old_blocks, old_blocks + num_complete, dtype=torch.int64) * c
            )
            cos_k, sin_k = build_rope_cos_sin(
                first_positions, self.rotary_dim, self.rope_theta, dtype=dtype
            )
            new_comp = apply_partial_neox_rope(
                normed, cos_k, sin_k, rotary_dim=self.rotary_dim
            ).squeeze(1)  # [num_complete, 128]
            state.k_comp_cache = torch.cat([state.k_comp_cache, new_comp], dim=0)

        state.raw_key_ring = (
            combined_raw[num_complete * c :].clone()
            if rem > 0
            else torch.empty((0, self.idx_head_dim), dtype=dtype)
        )
        return new_comp

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        state: QSAState,
        capture: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        t = hidden_states.shape[0]
        dtype = hidden_states.dtype
        pos_1d = positions.reshape(-1).to(torch.int64)

        # 1. Main QKV + interleaved [q, gate] per head
        q_gate = F.linear(hidden_states, self.q_proj).view(t, self.num_heads, 2 * self.head_dim)
        q, gate = torch.chunk(q_gate, 2, dim=-1)  # each [T, 16, 256]
        k = F.linear(hidden_states, self.k_proj).view(t, self.num_kv_heads, self.head_dim)
        v = F.linear(hidden_states, self.v_proj).view(t, self.num_kv_heads, self.head_dim)

        q = gemma_rmsnorm(q, self.q_norm_weight, eps=self.config.rms_norm_eps)
        k = gemma_rmsnorm(k, self.k_norm_weight, eps=self.config.rms_norm_eps)

        cos, sin = build_rope_cos_sin(pos_1d, self.rotary_dim, self.rope_theta, dtype=dtype)
        q = apply_partial_neox_rope(q, cos, sin, rotary_dim=self.rotary_dim)
        k = apply_partial_neox_rope(k, cos, sin, rotary_dim=self.rotary_dim)

        # Update main KV cache
        start_pos = state.seq_len
        state.k_cache = torch.cat([state.k_cache, k], dim=0)
        state.v_cache = torch.cat([state.v_cache, v], dim=0)
        state.seq_len += t

        # 2. QSA Indexer
        qk_idx = F.linear(hidden_states, self.index_qk_proj)  # [T, 640]
        q_idx_dim = self.idx_n_heads * self.idx_head_dim
        q_idx_raw, k_idx_raw = qk_idx[:, :q_idx_dim], qk_idx[:, q_idx_dim:]
        q_idx = gemma_rmsnorm(
            q_idx_raw.view(t, self.idx_n_heads, self.idx_head_dim),
            self.idx_q_norm_weight,
            eps=self.config.rms_norm_eps,
        )
        q_idx = apply_partial_neox_rope(q_idx, cos, sin, rotary_dim=self.rotary_dim)
        self._update_indexer_keys(k_idx_raw, pos_1d, state)

        logical_positions = torch.arange(start_pos, start_pos + t, dtype=torch.int64)
        token_indices, block_indices = qsa_select_indices(
            q_idx,
            state.k_comp_cache,
            logical_positions,
            budget=self.idx_budget,
            compress_ratio=self.idx_compress,
        )

        # 3. Sparse GQA Attention
        k_all = state.k_cache  # [L, 2, 256]
        v_all = state.v_cache  # [L, 2, 256]
        attn_out = torch.empty((t, self.num_heads, self.head_dim), dtype=dtype)

        for i in range(t):
            row_idx = token_indices[i]
            valid_idx = row_idx[row_idx >= 0].to(torch.int64)
            k_sel = k_all.index_select(0, valid_idx).repeat_interleave(
                self.group_size, dim=1
            )  # [S, 16, 256]
            v_sel = v_all.index_select(0, valid_idx).repeat_interleave(
                self.group_size, dim=1
            )  # [S, 16, 256]
            qi = q[i].float()  # [16, 256]
            scores = torch.einsum("hd,shd->hs", qi, k_sel.float()) * self.scaling  # [16, S]
            probs = F.softmax(scores, dim=-1).to(dtype)  # match qsa.py:130 BF16 probs @ V
            out_i = torch.einsum("hs,shd->hd", probs.float(), v_sel.float()).to(dtype)
            attn_out[i] = out_i

        # 4. Sigmoid output gate + o_proj
        flat_out = attn_out.reshape(t, self.num_heads * self.head_dim)
        gated_out = (flat_out.float() * torch.sigmoid(gate.reshape(t, -1).float())).to(dtype)
        out = F.linear(gated_out, self.o_proj)

        if capture is not None:
            capture["q"] = q.clone()
            capture["k"] = k.clone()
            capture["v"] = v.clone()
            capture["gate"] = gate.clone()
            capture["q_idx"] = q_idx.clone()
            capture["k_comp"] = state.k_comp_cache.clone()
            capture["qsa_token_indices"] = token_indices.clone()
            capture["qsa_block_indices"] = block_indices.clone()
            capture["attn_out"] = attn_out.clone()
            capture["qsa_out"] = out.clone()

        return out


# ---------------------------------------------------------------------------
# Qwen4MoE (256 FP8 128x128 routed experts + gated BF16 shared expert)
# ---------------------------------------------------------------------------
class Qwen4MoE(nn.Module):
    """Exact Qwen4 MoE block with lazy per-expert streaming from safetensors."""

    def __init__(
        self,
        config: Qwen4Config,
        loader: StreamingSafetensorsLoader,
        prefix: str,
        weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
        expert_weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.loader = loader
        self.prefix = prefix
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.expert_weight_transform = expert_weight_transform

        def _load(suffix: str) -> torch.Tensor:
            full = f"{prefix}.{suffix}"
            w = loader.get_tensor(full)
            if weight_transform is not None:
                w = weight_transform(full, w)
            return w

        self.gate_weight = _load("gate.weight")  # [256, 2048]
        self.sh_gate_proj = _load("shared_expert.gate_proj.weight")  # [512, 2048]
        self.sh_up_proj = _load("shared_expert.up_proj.weight")  # [512, 2048]
        self.sh_down_proj = _load("shared_expert.down_proj.weight")  # [2048, 512]
        self.sh_expert_gate = _load("shared_expert_gate.weight")  # [1, 2048]

    def _load_expert_weight(self, expert_id: int, proj: str) -> torch.Tensor:
        w_name = f"{self.prefix}.experts.{expert_id}.{proj}.weight"
        w_f32 = self.loader.get_fp8_dequant(w_name, out_dtype=torch.float32)
        if self.expert_weight_transform is not None:
            w_f32 = self.expert_weight_transform(w_name, w_f32)
        return w_f32

    def forward(
        self,
        hidden_states: torch.Tensor,
        capture: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        t, h = hidden_states.shape
        dtype = hidden_states.dtype

        # 1. Router (FP32 softmax -> top-8 -> renormalize)
        router_logits = F.linear(hidden_states.float(), self.gate_weight.float())  # [T, 256]
        router_probs = F.softmax(router_logits, dim=-1)
        topk_weights, topk_ids = torch.topk(router_probs, k=self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # 2. Routed experts (stream ONLY activated experts!)
        routed_out = torch.zeros((t, h), dtype=torch.float32)
        active_experts = torch.unique(topk_ids).tolist()
        for eid in active_experts:
            tok_idx, k_pos = torch.where(topk_ids == eid)
            x_e = hidden_states.index_select(0, tok_idx).float()  # [N_e, 2048]
            w_gate = self._load_expert_weight(eid, "gate_proj")
            w_up = self._load_expert_weight(eid, "up_proj")
            w_down = self._load_expert_weight(eid, "down_proj")

            gate_out = F.linear(x_e, w_gate)
            up_out = F.linear(x_e, w_up)
            act = (F.silu(gate_out) * up_out).to(dtype).float()
            y_e = F.linear(act, w_down).to(dtype).float()
            weights = topk_weights[tok_idx, k_pos].unsqueeze(-1)  # [N_e, 1]
            routed_out.index_add_(0, tok_idx, y_e * weights)

        # 3. Gated BF16 shared expert
        sh_gate = F.linear(hidden_states, self.sh_gate_proj)
        sh_up = F.linear(hidden_states, self.sh_up_proj)
        sh_act = (F.silu(sh_gate.float()) * sh_up.float()).to(dtype)
        sh_mlp = F.linear(sh_act, self.sh_down_proj)
        sh_scale = torch.sigmoid(F.linear(hidden_states, self.sh_expert_gate).float())
        sh_out = (sh_scale * sh_mlp.float()).to(dtype)

        out = (routed_out + sh_out.float()).to(dtype)

        if capture is not None:
            capture["router_logits"] = router_logits.clone()
            capture["topk_ids"] = topk_ids.clone()
            capture["topk_weights"] = topk_weights.clone()
            capture["routed_out"] = routed_out.to(dtype).clone()
            capture["shared_out"] = sh_out.clone()
            capture["moe_out"] = out.clone()

        return out


# ---------------------------------------------------------------------------
# Decoder Layer
# ---------------------------------------------------------------------------
class Qwen4DecoderLayer(nn.Module):
    """Single streaming Qwen4 decoder layer (GDN or QSA, optional PLE, HC, MoE)."""

    def __init__(
        self,
        config: Qwen4Config,
        loader: StreamingSafetensorsLoader,
        layer_idx: int,
        layer_type: str,
        prefix: str,
        has_ple: bool = False,
        weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
        expert_weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.prefix = prefix

        def _load_hc(hc_prefix: str, use_combine: bool = True) -> HyperConnection:
            def _t(name: str) -> torch.Tensor:
                full = f"{hc_prefix}.{name}"
                w = loader.get_tensor(full)
                if weight_transform is not None:
                    w = weight_transform(full, w)
                return w

            return HyperConnection(
                hc_norm_weight=_t("hc_norm.weight"),
                w_down=_t("input_mix_weight_down.weight"),
                w_up=_t("input_mix_weight_up.weight"),
                w_inj=_t("block_inject_weight.weight") if use_combine else None,
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
            )

        self.ple: PLELayer | None = (
            PLELayer(config, loader, prefix=f"{prefix}.ple", weight_transform=weight_transform)
            if has_ple
            else None
        )
        self.attn_hc = _load_hc(f"{prefix}.attn_hyper_connection", use_combine=True)
        self.mlp_hc = _load_hc(f"{prefix}.mlp_hyper_connection", use_combine=True)

        if layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(
                config, loader, prefix=f"{prefix}.linear_attn", weight_transform=weight_transform
            )
            self.self_attn = None
        elif layer_type == "full_attention":
            self.self_attn = QSAFullAttention(
                config, loader, prefix=f"{prefix}.self_attn", weight_transform=weight_transform
            )
            self.linear_attn = None
        else:
            raise ValueError(f"Invalid layer_type: {layer_type}")

        self.mlp = Qwen4MoE(
            config,
            loader,
            prefix=f"{prefix}.mlp",
            weight_transform=weight_transform,
            expert_weight_transform=expert_weight_transform,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        layer_state: GDNState | QSAState,
        input_ids: torch.Tensor | None = None,
        ple_state: PLEState | None = None,
        gdn_mode: str = "recurrent",
        capture: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if capture is not None:
            capture["layer_in"] = hidden_states.clone()

        if self.ple is not None:
            assert input_ids is not None and ple_state is not None
            ple_delta = self.ple(hidden_states, input_ids, ple_state, capture=capture)
            hidden_states = (hidden_states.float() + ple_delta.float()).to(hidden_states.dtype)
            if capture is not None:
                capture["x_after_ple"] = hidden_states.clone()

        attn_in, attn_inj, _ = self.attn_hc.mix(hidden_states)
        assert attn_inj is not None
        if capture is not None:
            capture["attn_in"] = attn_in.clone()

        if self.layer_type == "linear_attention":
            assert self.linear_attn is not None and isinstance(layer_state, GDNState)
            attn_out = self.linear_attn(attn_in, layer_state, mode=gdn_mode, capture=capture)
        else:
            assert self.self_attn is not None and isinstance(layer_state, QSAState)
            attn_out = self.self_attn(attn_in, positions, layer_state, capture=capture)

        hidden_states = self.attn_hc.combine(hidden_states, attn_out, attn_inj)
        if capture is not None:
            capture["x_after_attn"] = hidden_states.clone()

        mlp_in, mlp_inj, _ = self.mlp_hc.mix(hidden_states)
        assert mlp_inj is not None
        if capture is not None:
            capture["mlp_in"] = mlp_in.clone()

        mlp_out = self.mlp(mlp_in, capture=capture)
        hidden_states = self.mlp_hc.combine(hidden_states, mlp_out, mlp_inj)
        if capture is not None:
            capture["layer_out"] = hidden_states.clone()

        return hidden_states


# ---------------------------------------------------------------------------
# Qwen4MTP (Scheme A, configurable pre_fc_norm_hidden_grouped for A/B test)
# ---------------------------------------------------------------------------
class Qwen4MTP(nn.Module):
    """Exact Qwen4 Multi-Token Predictor (Scheme A multi-stream fusion).

    Supports `pre_fc_norm_hidden_grouped: bool` to A/B test:
      - `False` (ungrouped 8192): `GemmaRMSNorm(8192)` — matches upstream `nvidia/mtp.py:222`
      - `True`  (grouped 2048):   `GroupedGemmaRMSNorm(8192, group_size=2048)`
    """

    def __init__(
        self,
        config: Qwen4Config,
        loader: StreamingSafetensorsLoader,
        pre_fc_norm_hidden_grouped: bool = False,
        weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
        expert_weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.loader = loader
        self.pre_fc_norm_hidden_grouped = pre_fc_norm_hidden_grouped

        def _t(name: str) -> torch.Tensor:
            w = loader.get_tensor(name)
            if weight_transform is not None:
                w = weight_transform(name, w)
            return w

        self.pre_fc_norm_embedding_weight = _t("mtp.pre_fc_norm_embedding.weight")  # [2048]
        self.pre_fc_norm_hidden_weight = _t("mtp.pre_fc_norm_hidden.weight")  # [8192]
        self.fc_embedding = _t("mtp.fc_embedding.weight")  # [2048, 2048]
        self.fc_hidden = _t("mtp.fc_hidden.weight")  # [2048, 2048]

        self.layer = Qwen4DecoderLayer(
            config=config,
            loader=loader,
            layer_idx=config.num_hidden_layers,
            layer_type="full_attention",
            prefix="mtp.layers.0",
            has_ple=False,
            weight_transform=weight_transform,
            expert_weight_transform=expert_weight_transform,
        )
        self.hyper_connection_mixer = HyperConnection(
            hc_norm_weight=_t("mtp.hyper_connection_mixer.hc_norm.weight"),
            w_down=_t("mtp.hyper_connection_mixer.input_mix_weight_down.weight"),
            w_up=_t("mtp.hyper_connection_mixer.input_mix_weight_up.weight"),
            w_inj=None,
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def init_state(self, dtype: torch.dtype = torch.bfloat16) -> QSAState:
        assert self.layer.self_attn is not None
        return self.layer.self_attn.init_state(dtype=dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        state: QSAState,
        pre_fc_norm_hidden_grouped: bool | None = None,
        capture: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one MTP forward pass.

        Args:
            input_ids: `[T]` next-token IDs (shifted by +1 relative to `hidden_states`)
            positions: `[T]` logical positions
            hidden_states: `[T, 8192]` multi-stream hidden from main model or previous MTP step
            state: MTP QSA KV cache state (mutated in place)
        Returns:
            `(sample_hidden_states [T, 2048], multi_hidden [T, 8192])`
        """
        t = hidden_states.shape[0]
        hc = self.config.hc_count
        h = self.config.hidden_size
        grouped = (
            self.pre_fc_norm_hidden_grouped
            if pre_fc_norm_hidden_grouped is None
            else pre_fc_norm_hidden_grouped
        )

        # Shared token embedding lookup via pread
        emb = self.loader.get_rows("model.language_model.embed_tokens.weight", input_ids)
        emb_norm = gemma_rmsnorm(
            emb, self.pre_fc_norm_embedding_weight, eps=self.config.rms_norm_eps, group_size=None
        )
        emb_proj = F.linear(emb_norm, self.fc_embedding)  # [T, 2048]

        group_size = h if grouped else None
        hid_norm = gemma_rmsnorm(
            hidden_states,
            self.pre_fc_norm_hidden_weight,
            eps=self.config.rms_norm_eps,
            group_size=group_size,
        ).view(t, hc, h)
        hid_proj = F.linear(hid_norm, self.fc_hidden)  # [T, 4, 2048]

        fused = (emb_proj.unsqueeze(-2).float() + hid_proj.float()).to(hidden_states.dtype)
        fused = fused.reshape(t, hc * h)

        if capture is not None:
            capture["mtp_in_hidden"] = hidden_states.clone()
            capture["mtp_fused"] = fused.clone()

        multi_hidden = self.layer(
            hidden_states=fused,
            positions=positions,
            layer_state=state,
            capture=capture,
        )
        sample_hidden, _, _ = self.hyper_connection_mixer.mix(multi_hidden)

        if capture is not None:
            capture["mtp_multi_hidden"] = multi_hidden.clone()
            capture["mtp_sample_hidden"] = sample_hidden.clone()

        return sample_hidden, multi_hidden


# ---------------------------------------------------------------------------
# Model State & Full Streaming Runner
# ---------------------------------------------------------------------------
@dataclass
class ModelState:
    layer_states: dict[int, GDNState | QSAState]
    ple_state: PLEState
    mtp_state: QSAState | None = None
    seq_len: int = 0

    def clone(self) -> "ModelState":
        return ModelState(
            layer_states={k: v.clone() for k, v in self.layer_states.items()},
            ple_state=self.ple_state.clone(),
            mtp_state=self.mtp_state.clone() if self.mtp_state is not None else None,
            seq_len=self.seq_len,
        )


class Qwen4ReferenceRunner:
    """Streaming 40-layer + MTP CPU oracle (host RSS < 4 GiB).

    Streams one decoder layer at a time from safetensors, dropping layer weights
    immediately after executing the layer so peak host RSS stays tiny while still
    caching small reusable tensors (`lm_head` is only loaded on demand or kept
    cached optionally at ~1 GiB).
    """

    def __init__(
        self,
        checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
        weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
        expert_weight_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
        cache_lm_head: bool = True,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.config = Qwen4Config.from_checkpoint(checkpoint_dir)
        self.loader = StreamingSafetensorsLoader(checkpoint_dir)
        self.weight_transform = weight_transform
        self.expert_weight_transform = expert_weight_transform
        self._cache_lm_head = cache_lm_head
        self._lm_head_weight: torch.Tensor | None = None
        self._final_mixer: HyperConnection | None = None
        self._mtp: Qwen4MTP | None = None

    def close(self) -> None:
        self._lm_head_weight = None
        self._final_mixer = None
        self._mtp = None
        self.loader.close()

    def __enter__(self) -> "Qwen4ReferenceRunner":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def init_state(
        self,
        layer_ids: list[int] | None = None,
        with_mtp: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> ModelState:
        cfg = self.config
        if layer_ids is None:
            layer_ids = list(range(cfg.num_hidden_layers))
        layer_states: dict[int, GDNState | QSAState] = {}
        for lid in layer_ids:
            ltype = cfg.layer_types[lid]
            if ltype == "linear_attention":
                layer_states[lid] = GDNState(
                    conv_state=torch.zeros(
                        (
                            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
                            + cfg.linear_num_value_heads * cfg.linear_value_head_dim,
                            cfg.linear_conv_kernel_dim - 1,
                        ),
                        dtype=dtype,
                    ),
                    ssm_state=torch.zeros(
                        (
                            cfg.linear_num_value_heads,
                            cfg.linear_value_head_dim,
                            cfg.linear_key_head_dim,
                        ),
                        dtype=torch.float32,
                    ),
                )
            else:
                layer_states[lid] = QSAState(
                    k_cache=torch.empty((0, cfg.num_key_value_heads, cfg.head_dim), dtype=dtype),
                    v_cache=torch.empty((0, cfg.num_key_value_heads, cfg.head_dim), dtype=dtype),
                    raw_key_ring=torch.empty((0, cfg.indexer_head_dim), dtype=dtype),
                    k_comp_cache=torch.empty((0, cfg.indexer_head_dim), dtype=dtype),
                    seq_len=0,
                )

        ple_state = PLEState(
            ngram_context=torch.full(
                (cfg.ngram_size - 1,), cfg.eos_token_id, dtype=torch.int64
            ),
            conv_state=torch.zeros(
                (cfg.hyper_hidden_size, (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size),
                dtype=dtype,
            ),
        )
        mtp_state = (
            QSAState(
                k_cache=torch.empty((0, cfg.num_key_value_heads, cfg.head_dim), dtype=dtype),
                v_cache=torch.empty((0, cfg.num_key_value_heads, cfg.head_dim), dtype=dtype),
                raw_key_ring=torch.empty((0, cfg.indexer_head_dim), dtype=dtype),
                k_comp_cache=torch.empty((0, cfg.indexer_head_dim), dtype=dtype),
                seq_len=0,
            )
            if with_mtp
            else None
        )
        return ModelState(
            layer_states=layer_states,
            ple_state=ple_state,
            mtp_state=mtp_state,
            seq_len=0,
        )

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.loader.get_rows("model.language_model.embed_tokens.weight", input_ids)

    def get_final_mixer(self) -> HyperConnection:
        if self._final_mixer is None:
            p = "model.language_model.hyper_connection_mixer"

            def _t(name: str) -> torch.Tensor:
                full = f"{p}.{name}"
                w = self.loader.get_tensor(full)
                if self.weight_transform is not None:
                    w = self.weight_transform(full, w)
                return w

            self._final_mixer = HyperConnection(
                hc_norm_weight=_t("hc_norm.weight"),
                w_down=_t("input_mix_weight_down.weight"),
                w_up=_t("input_mix_weight_up.weight"),
                w_inj=None,
                hc_count=self.config.hc_count,
                hidden_size=self.config.hidden_size,
                eps=self.config.rms_norm_eps,
            )
        return self._final_mixer

    def compute_logits(self, sample_hidden: torch.Tensor) -> torch.Tensor:
        if self._lm_head_weight is None:
            w = self.loader.get_tensor("lm_head.weight")
            if self.weight_transform is not None:
                w = self.weight_transform("lm_head.weight", w)
            if self._cache_lm_head:
                self._lm_head_weight = w
            else:
                return F.linear(sample_hidden, w)
        return F.linear(sample_hidden, self._lm_head_weight)

    def get_mtp(self, pre_fc_norm_hidden_grouped: bool = False) -> Qwen4MTP:
        if self._mtp is None:
            self._mtp = Qwen4MTP(
                config=self.config,
                loader=self.loader,
                pre_fc_norm_hidden_grouped=pre_fc_norm_hidden_grouped,
                weight_transform=self.weight_transform,
                expert_weight_transform=self.expert_weight_transform,
            )
        else:
            self._mtp.pre_fc_norm_hidden_grouped = pre_fc_norm_hidden_grouped
        return self._mtp

    def load_layer(self, layer_idx: int) -> Qwen4DecoderLayer:
        return Qwen4DecoderLayer(
            config=self.config,
            loader=self.loader,
            layer_idx=layer_idx,
            layer_type=self.config.layer_types[layer_idx],
            prefix=f"model.language_model.layers.{layer_idx}",
            has_ple=(layer_idx in self.config.ple_layer_indices_0based),
            weight_transform=self.weight_transform,
            expert_weight_transform=self.expert_weight_transform,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        state: ModelState,
        layer_ids: list[int] | None = None,
        compute_logits: bool = True,
        logits_last_only: bool = False,
        gdn_mode: str = "recurrent",
        capture_layers: set[int] | None = None,
    ) -> dict[str, Any]:
        """Run streaming forward pass (prefill or incremental decode).

        Updates `state` in place (advancing `state.seq_len` by `len(input_ids)`).
        """
        toks = input_ids.reshape(-1).to(torch.int64)
        t = toks.numel()
        positions = torch.arange(state.seq_len, state.seq_len + t, dtype=torch.int64)

        emb = self.embed_tokens(toks)  # [T, 2048]
        hidden_states = emb.repeat(1, self.config.hc_count)  # [T, 8192]

        if layer_ids is None:
            layer_ids = list(range(self.config.num_hidden_layers))

        captures: dict[int, dict[str, torch.Tensor]] = {}
        for lid in layer_ids:
            layer = self.load_layer(lid)
            cap = {} if (capture_layers is not None and lid in capture_layers) else None
            hidden_states = layer(
                hidden_states=hidden_states,
                positions=positions,
                layer_state=state.layer_states[lid],
                input_ids=toks if lid in self.config.ple_layer_indices_0based else None,
                ple_state=state.ple_state if lid in self.config.ple_layer_indices_0based else None,
                gdn_mode=gdn_mode,
                capture=cap,
            )
            if cap is not None:
                captures[lid] = cap
            del layer  # Free layer weights immediately to keep RSS low

        state.seq_len += t

        result: dict[str, Any] = {
            "embed": emb,
            "positions": positions,
            "multi_hidden": hidden_states,
            "captures": captures,
        }

        if compute_logits:
            mixer = self.get_final_mixer()
            sample_hidden, _, _ = mixer.mix(hidden_states)
            result["sample_hidden"] = sample_hidden
            if logits_last_only:
                result["logits"] = self.compute_logits(sample_hidden[-1:])
            else:
                result["logits"] = self.compute_logits(sample_hidden)

        return result
