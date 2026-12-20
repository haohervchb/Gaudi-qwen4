#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU streaming 1-GPU weight packer (EP4W0001) & Host-RAM PLE table builder
for Qwen4-35B-A3B-FP8 on Habana Gaudi 2.

100% CPU-only (`HABANA_VISIBLE_MODULES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0`).
Streams tensors via lock-free `os.preadv` across the 33 safetensors shards so host RSS
stays low (< 4 GiB) while packing all 40 layers + MTP in under a minute.

Key verified checkpoint transformations:
  1. Gaudi2-Safe FP8 E4M3-143 (FNUZ, bias=7, range [-240, 240], codes < 0x78, NO 0x80):
     - Routed MoE experts: OCP 128x128 block-scaled F8_E4M3 -> dequantize on CPU in FP32
       -> per-output-channel symmetric quantization at max=240.0 -> clear `-0.0` (0x80)
       -> hard-assert `(u8 & 0x7F).max() < 0x78` and no `0x80`.
     - Stored in **N-contiguous `[E, K, N]` layout** (`moe_weight_layout = "EKN"`):
         * `{p}moe.w13.w`: `F8 [256, 2048, 1024]` (`N=1024 = [gate(512), up(512)]` fastest)
         * `{p}moe.w13.s` & `{p}moe.w13.s_int`: `F32 [256, 1024]`
         * `{p}moe.w2.w`:  `F8 [256, 512, 2048]` (`N=2048` fastest)
         * `{p}moe.w2.s` & `{p}moe.w2.s_int`: `F32 [256, 2048]`
       Enables BOTH 24-TPC FP8 GEMV decode AND MME 1-plan FP8 prefill (`trans_b=false`)
       on the exact same HBM weight tensor with zero duplication.
     - Dense projections (`--dense-mode {bf16,fp8,both}`, default `both`):
       BF16 [N, K] and/or per-row Gaudi2-safe FP8 [N, K] + F32 linear `s` + interleaved `s_int`.
  2. Shifted RMSNorms pre-folded (`1.0 + w.float()`):
     - `final_hc.norm`, `{p}attn_hc.norm`, `{p}mlp_hc.norm`, `L1.ple.norm_{key,query,conv}`,
       `{p}qsa.{q_norm,k_norm,idx_q_norm,idx_k_norm}`, `mtp.pre_fc_norm_{emb,hid}`,
       `mtp.final_hc.norm`.
     - EXCEPTION: `{p}gdn.norm` (`linear_attn.norm.weight`, `Qwen3_5RMSNormGated`) is UNSHIFTED
       (`w.float()`, do NOT add 1.0!).
  3. QSA `q_proj` de-interleaving at pack time (`qsa_qkvg_layout = "Q4096_K512_V512_G4096"`):
     - Checkpoint `q_proj [8192, 2048]` interleaves `[q_h(256), gate_h(256)]` per head across 16 heads.
     - De-interleaved into contiguous `[Q(4096), K(512), V(512), Gate(4096)]` -> `[9216, 2048]`.
  4. GDN linear attention fusions (`gdn_qkvz_layout = "Q2048_K2048_V4096_Z4096"`):
     - `{p}gdn.qkvz`: `concat([in_proj_qkv(8192), in_proj_z(4096)], dim=0)` -> `[12288, 2048]`.
     - `{p}gdn.ab.bf16`: `concat([in_proj_a(32), in_proj_b(32)], dim=0)` -> `BF16 [64, 2048]`.
     - `{p}gdn.conv1d.bf16` & `L1.ple.conv1d.bf16`: transposed `[8192, 1, 4]` -> `BF16 [4, 8192]`.
     - `{p}gdn.neg_exp_A`: precomputed `-exp(A_log.float())` (`F32 [32]`).
  5. Flat Host-RAM PLE Table (`--pack-ple`):
     - Concatenates `shard_{0..127}.weight` (`128 * 1,250,028 * 128 = 20,480,458,752` raw OCP uint8 bytes)
       sequentially into `ple_ngram_fp8.bin` + JSON sidecar `ple_ngram_meta.json` with 256-entry
       pre-scaled FP32 and BF16 LUTs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ep4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ep4.direct_pack_loader import (  # noqa: E402
    DEFAULT_DATA_OFFSET,
    EP4PackWriter,
    interleave_f32_scales,
)

GAUDI_FP8_MAX = 240.0
PLE_LAYER_IDX = 1
PLE_NUM_SHARDS = 128
PLE_ROWS_PER_SHARD = 1_250_028
PLE_HEAD_DIM = 128
PLE_TOTAL_ROWS = PLE_NUM_SHARDS * PLE_ROWS_PER_SHARD  # 160,003,584
PLE_TOTAL_BYTES = PLE_TOTAL_ROWS * PLE_HEAD_DIM       # 20,480,458,752


# ---------------------------------------------------------------------------
# Thread-safe, lock-free sharded Safetensors reader via os.preadv
# ---------------------------------------------------------------------------
class StreamingSafetensorsReader:
    """Eagerly opens shard fds & parses headers once; all reads use lock-free `os.preadv`."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing {idx_path}")
        self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._fds: dict[str, int] = {}

        for fn in sorted(set(self.weight_map.values())):
            path = self.model_dir / fn
            with open(path, "rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hlen))
            hdr.pop("__metadata__", None)
            self._headers[fn] = (8 + hlen, hdr)
            self._fds[fn] = os.open(str(path), os.O_RDONLY)

    def __enter__(self) -> "StreamingSafetensorsReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def meta(self, name: str) -> tuple[str, list[int], int]:
        fn = self.weight_map[name]
        _, hdr = self._headers[fn]
        m = hdr[name]
        a, b = m["data_offsets"]
        return m["dtype"], list(m["shape"]), int(b - a)

    def file_span(self, name: str) -> tuple[int, int, int]:
        """Return `(fd, abs_file_offset, nbytes)` for streaming raw bytes."""
        fn = self.weight_map[name]
        base, hdr = self._headers[fn]
        a, b = hdr[name]["data_offsets"]
        return self._fds[fn], int(base + a), int(b - a)

    def read_into(self, name: str, dst_mv: memoryview, byte_offset: int = 0) -> None:
        fd, base_off, total = self.file_span(name)
        nbytes = len(dst_mv)
        if byte_offset < 0 or byte_offset + nbytes > total:
            raise ValueError(f"Out of bounds read on {name}: [{byte_offset}, {byte_offset + nbytes}) > {total}")
        got = 0
        off = base_off + byte_offset
        while got < nbytes:
            r = os.preadv(fd, [dst_mv[got:]], off + got)
            if r <= 0:
                raise IOError(f"Short preadv on {name} at offset {off + got}")
            got += r

    def read_bytearray(self, name: str) -> tuple[bytearray, str, list[int]]:
        fn = self.weight_map[name]
        base, hdr = self._headers[fn]
        m = hdr[name]
        a, b = m["data_offsets"]
        nbytes = int(b - a)
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        fd = self._fds[fn]
        got = 0
        off = int(base + a)
        while got < nbytes:
            r = os.preadv(fd, [mv[got:]], off + got)
            if r <= 0:
                raise IOError(f"Short preadv on {name} ({fn}) at offset {off + got}")
            got += r
        return buf, m["dtype"], list(m["shape"])

    def read_tensor(self, name: str) -> torch.Tensor:
        buf, dt, shape = self.read_bytearray(name)
        u8 = np.frombuffer(buf, dtype=np.uint8)
        if dt == "F32":
            return torch.from_numpy(u8.view(np.float32)).reshape(shape)
        if dt == "BF16":
            return torch.from_numpy(u8.view(np.uint16)).view(torch.bfloat16).reshape(shape)
        if dt == "F16":
            return torch.from_numpy(u8.view(np.float16)).reshape(shape)
        if dt == "F8_E4M3":
            return torch.from_numpy(u8).view(torch.float8_e4m3fn).reshape(shape)
        if dt == "U8":
            return torch.from_numpy(u8).reshape(shape)
        if dt == "I8":
            return torch.from_numpy(u8.view(np.int8)).reshape(shape)
        if dt == "I32":
            return torch.from_numpy(u8.view(np.int32)).reshape(shape)
        if dt == "I64":
            return torch.from_numpy(u8.view(np.int64)).reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype {dt!r} for {name}")


# ---------------------------------------------------------------------------
# Gaudi2-Safe FP8 E4M3-143 Quantization & Conversion Helpers
# ---------------------------------------------------------------------------
def _assert_gaudi_fp8_safe(u8: torch.Tensor, tag: str = "") -> None:
    """Hard safety invariant for Gaudi2 FNUZ E4M3-143:
      - No codes with magnitude >= 0x78 (Inf/NaN on Gaudi2).
      - No `-0.0` (0x80, which is NaN on Gaudi2 FNUZ).
    """
    if u8.numel() == 0:
        return
    max_mag = int((u8 & 0x7F).max().item())
    if max_mag >= 0x78:
        raise RuntimeError(f"Gaudi2 FP8 safety violation ({tag}): max magnitude code 0x{max_mag:02x} >= 0x78")
    if bool((u8 == 0x80).any().item()):
        raise RuntimeError(f"Gaudi2 FP8 safety violation ({tag}): found forbidden 0x80 (-0.0 / FNUZ NaN)")


def quantize_f32_to_gaudi_fp8(
    wf: torch.Tensor,
    tag: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric quantization of FP32 [N, K] -> Gaudi2-safe E4M3-143.

    Returns:
      q     : torch.float8_e4m3fn [N, K] (contiguous, codes < 0x78, no 0x80)
      s     : torch.float32       [N]    (linear per-row scales)
      s_int : torch.float32       [N]    (interleaved [even 64, odd 64] per 128 cols)
    """
    assert wf.ndim == 2 and wf.dtype == torch.float32
    amax = wf.abs().amax(dim=-1)
    s = torch.clamp(amax / GAUDI_FP8_MAX, min=1e-12)
    q = torch.clamp(wf / s.unsqueeze(-1), -GAUDI_FP8_MAX, GAUDI_FP8_MAX).to(torch.float8_e4m3fn)
    u8 = q.view(torch.uint8)
    u8[u8 == 0x80] = 0
    _assert_gaudi_fp8_safe(u8, tag=tag)
    s_np = np.ascontiguousarray(s.numpy(), dtype=np.float32)
    s_int = torch.from_numpy(interleave_f32_scales(s_np))
    return q.contiguous(), s.contiguous(), s_int.contiguous()


def quantize_bf16_to_gaudi_fp8(
    w_bf16: torch.Tensor,
    tag: str = "",
    workers: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric quantization of BF16 [N, K] -> Gaudi2-safe FP8.

    For large matrices (e.g. lm_head [248320, 2048]), chunks along rows in multiples of 128
    to bound peak RAM and parallelize cleanly.
    """
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    if N <= 16384 or workers <= 1:
        return quantize_f32_to_gaudi_fp8(w_bf16.float(), tag=tag)

    chunk_rows = 16384  # exact multiple of 128 -> exact match for interleave_f32_scales
    q_out = torch.empty((N, K), dtype=torch.float8_e4m3fn)
    s_out = torch.empty((N,), dtype=torch.float32)
    s_int_out = torch.empty((N,), dtype=torch.float32)

    ranges = [(r0, min(r0 + chunk_rows, N)) for r0 in range(0, N, chunk_rows)]

    def _chunk(bounds: tuple[int, int]) -> None:
        r0, r1 = bounds
        q_c, s_c, si_c = quantize_f32_to_gaudi_fp8(w_bf16[r0:r1].float(), tag=f"{tag}[{r0}:{r1}]")
        q_out[r0:r1] = q_c
        s_out[r0:r1] = s_c
        s_int_out[r0:r1] = si_c

    with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as pool:
        list(pool.map(_chunk, ranges))

    return q_out, s_out, s_int_out


def convert_ocp_block_fp8_to_gaudi_fp8_kn(
    w_ocp: torch.Tensor,
    scale_inv: torch.Tensor,
    tag: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert OCP 128x128 block-scaled F8_E4M3 [N, K] -> Gaudi2-safe FNUZ FP8 transposed [K, N].

    Steps:
      1. Decode OCP `torch.float8_e4m3fn` -> FP32 and multiply in-place by expanded `scale_inv [N//128, K//128]`.
      2. Compute per-output-channel (row N) `amax`, `s = clamp(amax / 240.0, min=1e-12)`.
      3. Quantize to E4M3, clear `-0.0` (0x80), hard-assert `(u8 & 0x7F).max() < 0x78` and no `0x80`.
      4. Transpose `[N, K]` -> contiguous `[K, N]` `uint8` numpy array + `float32` `s [N]`.
    """
    N, K = int(w_ocp.shape[0]), int(w_ocp.shape[1])
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"{tag}: OCP block FP8 shape {(N, K)} must be divisible by 128")
    if tuple(scale_inv.shape) != (N // 128, K // 128):
        raise ValueError(f"{tag}: scale_inv shape {tuple(scale_inv.shape)} != {(N // 128, K // 128)}")

    # Verify source OCP tensor contains no NaN codes (0x7F / 0xFF)
    src_u8 = w_ocp.view(torch.uint8)
    if bool(((src_u8 & 0x7F) == 0x7F).any().item()):
        raise RuntimeError(f"{tag}: source OCP FP8 tensor contains NaN code 0x7F/0xFF")

    wf = w_ocp.float()
    wf.view(N // 128, 128, K // 128, 128).mul_(scale_inv.float()[:, None, :, None])

    amax = wf.abs().amax(dim=-1)
    s = torch.clamp(amax / GAUDI_FP8_MAX, min=1e-12)
    q = torch.clamp(wf / s.unsqueeze(-1), -GAUDI_FP8_MAX, GAUDI_FP8_MAX).to(torch.float8_e4m3fn)
    u8 = q.view(torch.uint8)
    u8[u8 == 0x80] = 0
    _assert_gaudi_fp8_safe(u8, tag=tag)

    q_kn = u8.transpose(0, 1).contiguous().numpy()
    s_np = np.ascontiguousarray(s.numpy(), dtype=np.float32)
    return q_kn, s_np


# ---------------------------------------------------------------------------
# Weight Writing Helpers
# ---------------------------------------------------------------------------
def write_dense_proj(
    writer: EP4PackWriter,
    prefix: str,
    w_bf16: torch.Tensor,
    dense_mode: str,
    workers: int = 1,
    always_bf16: bool = False,
) -> None:
    """Write BF16 and/or per-row Gaudi2-safe FP8 + scales for a dense projection [N, K]."""
    w_bf16 = w_bf16.to(torch.bfloat16).contiguous()
    if always_bf16 or dense_mode in ("bf16", "both"):
        writer.write_tensor(f"{prefix}.bf16", w_bf16)
    if dense_mode in ("fp8", "both"):
        w8, s, s_int = quantize_bf16_to_gaudi_fp8(w_bf16, tag=prefix, workers=workers)
        writer.write_tensor(f"{prefix}.w", w8)
        writer.write_tensor(f"{prefix}.s", s)
        writer.write_tensor(f"{prefix}.s_int", s_int)


def read_shifted_norm(reader: StreamingSafetensorsReader, ck_key: str) -> torch.Tensor:
    """Read RMSNorm weight and pre-fold `1.0 + w.float()` -> F32."""
    return (1.0 + reader.read_tensor(ck_key).float()).contiguous()


def write_hc_block(
    reader: StreamingSafetensorsReader,
    writer: EP4PackWriter,
    ck_prefix: str,
    out_prefix: str,
    dense_mode: str,
    has_inject: bool = True,
) -> None:
    """Write Hyper-Connection block (`norm`, `down`, `up`, optional `inj.bf16`)."""
    writer.write_tensor(f"{out_prefix}.norm", read_shifted_norm(reader, f"{ck_prefix}.hc_norm.weight"))
    write_dense_proj(
        writer,
        f"{out_prefix}.down",
        reader.read_tensor(f"{ck_prefix}.input_mix_weight_down.weight"),
        dense_mode,
    )
    write_dense_proj(
        writer,
        f"{out_prefix}.up",
        reader.read_tensor(f"{ck_prefix}.input_mix_weight_up.weight"),
        dense_mode,
    )
    if has_inject:
        inj = reader.read_tensor(f"{ck_prefix}.block_inject_weight.weight").to(torch.bfloat16).contiguous()
        assert tuple(inj.shape) == (4, 8192), (ck_prefix, tuple(inj.shape))
        writer.write_tensor(f"{out_prefix}.inj.bf16", inj)


def pack_moe_layer(
    reader: StreamingSafetensorsReader,
    writer: EP4PackWriter,
    ck_mlp_prefix: str,
    out_moe_prefix: str,
    dense_mode: str,
    num_experts: int = 256,
    hidden_size: int = 2048,
    inter_size: int = 512,
    workers: int = 16,
) -> None:
    """Pack router, shared expert, and all 256 routed experts in `[E, K, N]` Gaudi2-safe FP8."""
    # Router + shared expert
    router = reader.read_tensor(f"{ck_mlp_prefix}.gate.weight").to(torch.bfloat16).contiguous()
    assert tuple(router.shape) == (num_experts, hidden_size)
    writer.write_tensor(f"{out_moe_prefix}.router.bf16", router)

    sh_gate_w = reader.read_tensor(f"{ck_mlp_prefix}.shared_expert.gate_proj.weight")
    sh_up_w = reader.read_tensor(f"{ck_mlp_prefix}.shared_expert.up_proj.weight")
    sh_w13 = torch.cat([sh_gate_w, sh_up_w], dim=0).to(torch.bfloat16).contiguous()
    assert tuple(sh_w13.shape) == (2 * inter_size, hidden_size)
    write_dense_proj(writer, f"{out_moe_prefix}.sh_w13", sh_w13, dense_mode)

    sh_w2 = reader.read_tensor(f"{ck_mlp_prefix}.shared_expert.down_proj.weight").to(torch.bfloat16).contiguous()
    assert tuple(sh_w2.shape) == (hidden_size, inter_size)
    write_dense_proj(writer, f"{out_moe_prefix}.sh_w2", sh_w2, dense_mode)

    sh_gate = reader.read_tensor(f"{ck_mlp_prefix}.shared_expert_gate.weight").reshape(hidden_size).float().contiguous()
    writer.write_tensor(f"{out_moe_prefix}.sh_gate", sh_gate)

    # Routed experts -> N-contiguous [E, K, N]
    #   w13.w: [E, H=2048, 2*I=1024]  (N = [gate(512), up(512)] along dim 2 fastest)
    #   w2.w : [E, I=512,  H=2048]    (N = 2048 along dim 2 fastest)
    w13_u8 = np.empty((num_experts, hidden_size, 2 * inter_size), dtype=np.uint8)
    s13_f32 = np.empty((num_experts, 2 * inter_size), dtype=np.float32)
    s13_int_f32 = np.empty((num_experts, 2 * inter_size), dtype=np.float32)

    w2_u8 = np.empty((num_experts, inter_size, hidden_size), dtype=np.uint8)
    s2_f32 = np.empty((num_experts, hidden_size), dtype=np.float32)
    s2_int_f32 = np.empty((num_experts, hidden_size), dtype=np.float32)

    def _pack_expert(e: int) -> None:
        ep = f"{ck_mlp_prefix}.experts.{e}."
        gq, gs = convert_ocp_block_fp8_to_gaudi_fp8_kn(
            reader.read_tensor(ep + "gate_proj.weight"),
            reader.read_tensor(ep + "gate_proj.weight_scale_inv"),
            tag=f"{out_moe_prefix}.e{e}.gate",
        )
        uq, us = convert_ocp_block_fp8_to_gaudi_fp8_kn(
            reader.read_tensor(ep + "up_proj.weight"),
            reader.read_tensor(ep + "up_proj.weight_scale_inv"),
            tag=f"{out_moe_prefix}.e{e}.up",
        )
        dq, ds = convert_ocp_block_fp8_to_gaudi_fp8_kn(
            reader.read_tensor(ep + "down_proj.weight"),
            reader.read_tensor(ep + "down_proj.weight_scale_inv"),
            tag=f"{out_moe_prefix}.e{e}.down",
        )
        w13_u8[e, :, :inter_size] = gq
        w13_u8[e, :, inter_size:] = uq
        s13_e = np.concatenate([gs, us], axis=0)
        s13_f32[e] = s13_e
        s13_int_f32[e] = interleave_f32_scales(s13_e)

        w2_u8[e] = dq
        s2_f32[e] = ds
        s2_int_f32[e] = interleave_f32_scales(ds)

    nw = max(1, min(workers, num_experts))
    if nw > 1:
        with ThreadPoolExecutor(max_workers=nw) as pool:
            list(pool.map(_pack_expert, range(num_experts)))
    else:
        for e in range(num_experts):
            _pack_expert(e)

    writer.write_tensor(f"{out_moe_prefix}.w13.w", w13_u8, dtype="f8_e4m3")
    writer.write_tensor(f"{out_moe_prefix}.w13.s", s13_f32, dtype="f32")
    writer.write_tensor(f"{out_moe_prefix}.w13.s_int", s13_int_f32, dtype="f32")
    writer.write_tensor(f"{out_moe_prefix}.w2.w", w2_u8, dtype="f8_e4m3")
    writer.write_tensor(f"{out_moe_prefix}.w2.s", s2_f32, dtype="f32")
    writer.write_tensor(f"{out_moe_prefix}.w2.s_int", s2_int_f32, dtype="f32")
    del w13_u8, s13_f32, s13_int_f32, w2_u8, s2_f32, s2_int_f32


def pack_transformer_layer(
    reader: StreamingSafetensorsReader,
    writer: EP4PackWriter,
    ck_prefix: str,
    out_prefix: str,
    layer_type: str,
    has_ple: bool,
    tcfg: dict[str, Any],
    dense_mode: str,
    workers: int = 16,
) -> None:
    """Pack one complete backbone layer (`L{i}.`) or MTP layer (`mtp.L0.`)."""
    hidden_size = int(tcfg["hidden_size"])
    num_heads = int(tcfg["num_attention_heads"])
    head_dim = int(tcfg["head_dim"])
    num_kv_heads = int(tcfg["num_key_value_heads"])
    num_experts = int(tcfg["num_experts"])
    inter_size = int(tcfg["moe_intermediate_size"])

    # 1. Hyper-Connections (attn_hc & mlp_hc)
    write_hc_block(reader, writer, f"{ck_prefix}attn_hyper_connection", f"{out_prefix}attn_hc", dense_mode, has_inject=True)
    write_hc_block(reader, writer, f"{ck_prefix}mlp_hyper_connection", f"{out_prefix}mlp_hc", dense_mode, has_inject=True)

    # 2. PLE (only on L1)
    if has_ple:
        ck_ple = f"{ck_prefix}ple."
        op_ple = f"{out_prefix}ple."
        write_dense_proj(writer, f"{op_ple}key_proj", reader.read_tensor(f"{ck_ple}key_proj.weight"), dense_mode)
        write_dense_proj(writer, f"{op_ple}value_proj", reader.read_tensor(f"{ck_ple}value_proj.weight"), dense_mode)
        writer.write_tensor(f"{op_ple}norm_key", read_shifted_norm(reader, f"{ck_ple}norm_key.weight"))
        writer.write_tensor(f"{op_ple}norm_query", read_shifted_norm(reader, f"{ck_ple}norm_query.weight"))
        writer.write_tensor(f"{op_ple}norm_conv", read_shifted_norm(reader, f"{ck_ple}norm_conv.weight"))

        ple_conv = reader.read_tensor(f"{ck_ple}conv1d.weight")  # BF16 [8192, 1, 4]
        assert tuple(ple_conv.shape) == (8192, 1, 4), tuple(ple_conv.shape)
        ple_conv_t = ple_conv.squeeze(1).transpose(0, 1).to(torch.bfloat16).contiguous()  # BF16 [4, 8192]
        writer.write_tensor(f"{op_ple}conv1d.bf16", ple_conv_t)

        writer.write_tensor(
            f"{op_ple}layer_multipliers",
            reader.read_tensor(f"{ck_ple}ple_embedding.layer_multipliers").to(torch.int64).contiguous(),
        )
        writer.write_tensor(
            f"{op_ple}ngram_vocab_sizes",
            reader.read_tensor(f"{ck_ple}ple_embedding.ngram_heads_vocab_sizes").to(torch.int64).contiguous(),
        )
        writer.write_tensor(
            f"{op_ple}ngram_offsets",
            reader.read_tensor(f"{ck_ple}ple_embedding.ngram_heads_offsets").to(torch.int64).contiguous(),
        )
        ngram_scale = reader.read_tensor(f"{ck_ple}ple_embedding.ngram_embedding.weight_scale").reshape(1).float().contiguous()
        writer.write_tensor(f"{op_ple}ngram_scale", ngram_scale)

    # 3. Sequence Mixer: GDN Linear Attention vs QSA Full Attention
    if layer_type == "linear_attention":
        ck_la = f"{ck_prefix}linear_attn."
        op_gdn = f"{out_prefix}gdn."
        w_qkv = reader.read_tensor(f"{ck_la}in_proj_qkv.weight")  # [8192, 2048]
        w_z = reader.read_tensor(f"{ck_la}in_proj_z.weight")      # [4096, 2048]
        w_qkvz = torch.cat([w_qkv, w_z], dim=0).to(torch.bfloat16).contiguous()
        assert tuple(w_qkvz.shape) == (12288, hidden_size)
        write_dense_proj(writer, f"{op_gdn}qkvz", w_qkvz, dense_mode)

        w_a = reader.read_tensor(f"{ck_la}in_proj_a.weight")  # [32, 2048]
        w_b = reader.read_tensor(f"{ck_la}in_proj_b.weight")  # [32, 2048]
        w_ab = torch.cat([w_a, w_b], dim=0).to(torch.bfloat16).contiguous()
        assert tuple(w_ab.shape) == (64, hidden_size)
        writer.write_tensor(f"{op_gdn}ab.bf16", w_ab)

        conv = reader.read_tensor(f"{ck_la}conv1d.weight")  # [8192, 1, 4]
        assert tuple(conv.shape) == (8192, 1, 4)
        conv_t = conv.squeeze(1).transpose(0, 1).to(torch.bfloat16).contiguous()  # [4, 8192]
        writer.write_tensor(f"{op_gdn}conv1d.bf16", conv_t)

        a_log = reader.read_tensor(f"{ck_la}A_log").float()
        neg_exp_a = (-torch.exp(a_log)).contiguous()  # F32 [32]
        writer.write_tensor(f"{op_gdn}neg_exp_A", neg_exp_a)

        dt_bias = reader.read_tensor(f"{ck_la}dt_bias").float().contiguous()  # F32 [32]
        writer.write_tensor(f"{op_gdn}dt_bias", dt_bias)

        # IMPORTANT: GDN RMSNormGated is UNSHIFTED (`w.float()`, do NOT add 1.0!)
        gdn_norm = reader.read_tensor(f"{ck_la}norm.weight").float().contiguous()  # F32 [128]
        assert tuple(gdn_norm.shape) == (128,)
        writer.write_tensor(f"{op_gdn}norm", gdn_norm)

        w_out = reader.read_tensor(f"{ck_la}out_proj.weight")  # [2048, 4096]
        write_dense_proj(writer, f"{op_gdn}out", w_out, dense_mode)

    elif layer_type == "full_attention":
        ck_sa = f"{ck_prefix}self_attn."
        op_qsa = f"{out_prefix}qsa."

        # De-interleave q_proj [8192, 2048] -> [16 heads, 2 (q, gate), 256, 2048]
        # Pack as contiguous [Q(4096), K(512), V(512), Gate(4096)] -> [9216, 2048]
        w_q_raw = reader.read_tensor(f"{ck_sa}q_proj.weight")
        assert tuple(w_q_raw.shape) == (num_heads * 2 * head_dim, hidden_size)
        qg = w_q_raw.view(num_heads, 2, head_dim, hidden_size)
        w_q = qg[:, 0, :, :].reshape(num_heads * head_dim, hidden_size)
        w_g = qg[:, 1, :, :].reshape(num_heads * head_dim, hidden_size)

        w_k = reader.read_tensor(f"{ck_sa}k_proj.weight")
        w_v = reader.read_tensor(f"{ck_sa}v_proj.weight")
        assert tuple(w_k.shape) == (num_kv_heads * head_dim, hidden_size)
        assert tuple(w_v.shape) == (num_kv_heads * head_dim, hidden_size)

        w_qkvg = torch.cat([w_q, w_k, w_v, w_g], dim=0).to(torch.bfloat16).contiguous()
        assert tuple(w_qkvg.shape) == (9216, hidden_size)
        write_dense_proj(writer, f"{op_qsa}qkv", w_qkvg, dense_mode)

        w_o = reader.read_tensor(f"{ck_sa}o_proj.weight")  # [2048, 4096]
        write_dense_proj(writer, f"{op_qsa}o", w_o, dense_mode)

        writer.write_tensor(f"{op_qsa}q_norm", read_shifted_norm(reader, f"{ck_sa}q_norm.weight"))
        writer.write_tensor(f"{op_qsa}k_norm", read_shifted_norm(reader, f"{ck_sa}k_norm.weight"))

        idx_qk = reader.read_tensor(f"{ck_sa}indexer.index_qk_proj.weight").to(torch.bfloat16).contiguous()
        assert tuple(idx_qk.shape) == (640, hidden_size)
        writer.write_tensor(f"{op_qsa}idx_qk.bf16", idx_qk)
        writer.write_tensor(f"{op_qsa}idx_q_norm", read_shifted_norm(reader, f"{ck_sa}indexer.q_layernorm.weight"))
        writer.write_tensor(f"{op_qsa}idx_k_norm", read_shifted_norm(reader, f"{ck_sa}indexer.k_layernorm.weight"))

    else:
        raise ValueError(f"Unknown layer_type: {layer_type!r}")

    # 4. MoE (router + shared expert + 256 routed FP8 experts in [E, K, N])
    pack_moe_layer(
        reader,
        writer,
        ck_mlp_prefix=f"{ck_prefix}mlp",
        out_moe_prefix=f"{out_prefix}moe",
        dense_mode=dense_mode,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        workers=workers,
    )


# ---------------------------------------------------------------------------
# Flat Host-RAM PLE Table Builder (`--pack-ple`)
# ---------------------------------------------------------------------------
def build_flat_ple_table(
    reader: StreamingSafetensorsReader,
    out_dir: Path,
    tcfg: dict[str, Any],
) -> dict[str, Any]:
    """Concatenate L1 PLE ngram shards 0..127 sequentially into `ple_ngram_fp8.bin`
    plus JSON sidecar `ple_ngram_meta.json` with pre-scaled 256-entry OCP FP32 & BF16 LUTs.
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "ple_ngram_fp8.bin"
    meta_path = out_dir / "ple_ngram_meta.json"

    ple_emb_prefix = f"model.language_model.layers.{PLE_LAYER_IDX}.ple.ple_embedding."
    layer_multipliers = reader.read_tensor(ple_emb_prefix + "layer_multipliers").to(torch.int64).tolist()
    vocab_sizes = reader.read_tensor(ple_emb_prefix + "ngram_heads_vocab_sizes").to(torch.int64).tolist()
    offsets = reader.read_tensor(ple_emb_prefix + "ngram_heads_offsets").to(torch.int64).tolist()
    weight_scale = float(reader.read_tensor(ple_emb_prefix + "ngram_embedding.weight_scale").float().item())

    # Build 256-entry pre-scaled OCP E4M3 LUT (strict JSON: map 0x7F/0xFF NaN -> 0.0)
    all_u8 = torch.arange(256, dtype=torch.uint8)
    ocp_f32 = all_u8.view(torch.float8_e4m3fn).float()
    scaled_f32 = ocp_f32 * weight_scale
    scaled_f32[0x7F] = 0.0
    scaled_f32[0xFF] = 0.0
    lut_f32 = [float(x) for x in scaled_f32.tolist()]
    lut_bf16_u16 = [int(x) for x in scaled_f32.to(torch.bfloat16).view(torch.uint16).tolist()]

    # Stream all 128 shards sequentially in 16 MiB chunks (low RAM, full NVMe throughput)
    chunk_bytes = 16 << 20
    buf = bytearray(chunk_bytes)
    mv_full = memoryview(buf)
    total_written = 0
    nan_count = 0
    max_mag_overall = 0

    with open(bin_path, "wb", buffering=0) as out_fh:
        for s_idx in range(PLE_NUM_SHARDS):
            key = f"{ple_emb_prefix}ngram_embedding.shard_{s_idx}.weight"
            dt, shape, nbytes = reader.meta(key)
            if dt != "F8_E4M3" or shape != [PLE_ROWS_PER_SHARD, PLE_HEAD_DIM]:
                raise ValueError(f"Unexpected PLE shard {s_idx}: dtype={dt}, shape={shape}")
            expected_nb = PLE_ROWS_PER_SHARD * PLE_HEAD_DIM
            assert nbytes == expected_nb, (nbytes, expected_nb)

            pos = 0
            while pos < nbytes:
                step = min(chunk_bytes, nbytes - pos)
                mv = mv_full[:step]
                reader.read_into(key, mv, byte_offset=pos)
                # Fast numpy scan for NaN codes / max mag
                arr = np.frombuffer(mv, dtype=np.uint8)
                mags = arr & 0x7F
                mm = int(mags.max())
                if mm > max_mag_overall:
                    max_mag_overall = mm
                if mm == 0x7F:
                    nan_count += int(np.count_nonzero(mags == 0x7F))
                out_fh.write(mv)
                pos += step
                total_written += step

            if (s_idx + 1) % 32 == 0 or s_idx == PLE_NUM_SHARDS - 1:
                elapsed = time.perf_counter() - t0
                gbps = total_written / (1e9 * max(elapsed, 1e-6))
                print(
                    f"[PLE] Shard {s_idx + 1:3d}/{PLE_NUM_SHARDS} written "
                    f"({total_written / (1024**3):.2f} GiB, {gbps:.2f} GB/s)"
                )

    assert total_written == PLE_TOTAL_BYTES, (total_written, PLE_TOTAL_BYTES)
    elapsed = time.perf_counter() - t0

    meta = {
        "binary_file": bin_path.name,
        "binary_path": str(bin_path),
        "layer_index": PLE_LAYER_IDX,
        "num_shards": PLE_NUM_SHARDS,
        "rows_per_shard": PLE_ROWS_PER_SHARD,
        "total_rows": PLE_TOTAL_ROWS,
        "head_dim": PLE_HEAD_DIM,
        "total_bytes": PLE_TOTAL_BYTES,
        "dtype": "ocp_f8_e4m3fn",
        "ngram_size": int(tcfg.get("ngram_size", 3)),
        "heads_per_ngram": int(tcfg.get("heads_per_ngram", 8)),
        "ple_embed_dim": int(tcfg.get("ple_embed_dim", 2048)),
        "layer_multipliers": layer_multipliers,
        "ngram_heads_vocab_sizes": vocab_sizes,
        "ngram_heads_offsets": offsets,
        "weight_scale": weight_scale,
        "source_max_mag_code": max_mag_overall,
        "source_nan_byte_count": nan_count,
        "lut_nan_codes": [0x7F, 0xFF],
        "lut_f32": lut_f32,
        "lut_bf16_u16": lut_bf16_u16,
    }
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(
        f"[PLE DONE] {bin_path} ({total_written:,} B = {total_written / (1024**3):.2f} GiB) + "
        f"{meta_path.name} in {elapsed:.2f}s (max_mag=0x{max_mag_overall:02x}, nan_bytes={nan_count})"
    )
    return {
        "bin_path": str(bin_path),
        "meta_path": str(meta_path),
        "total_bytes": total_written,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def parse_layers_arg(layers_arg: str | None, pack_all: bool, num_layers: int) -> list[int]:
    if pack_all or layers_arg is None or layers_arg.strip().lower() == "all":
        return list(range(num_layers))
    layers = [int(x.strip()) for x in layers_arg.split(",") if x.strip()]
    for li in layers:
        if not (0 <= li < num_layers):
            raise ValueError(f"Layer index {li} out of range [0, {num_layers})")
    if len(set(layers)) != len(layers):
        raise ValueError(f"Duplicate layer indices in --layers: {layers}")
    return layers


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Streaming 1-GPU EP4W0001 packer & flat Host-RAM PLE table builder for Qwen4-35B-A3B-FP8."
    )
    ap.add_argument("--model-dir", default=os.environ.get("QWEN4_MODEL_DIR", "./models/Qwen4-35B-A3B-FP8"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "packs" / "qwen4_full.ep4w"))
    ap.add_argument("--layers", default=None, help="Comma-separated layer IDs (e.g. '0,1,2,3') or 'all'")
    ap.add_argument("--all", action="store_true", help="Pack all 40 layers")
    ap.add_argument("--include-mtp", action="store_true", help="Include MTP header and mtp.L0.*")
    ap.add_argument("--dense-mode", choices=["bf16", "fp8", "both"], default="both")
    ap.add_argument("--pack-ple", action="store_true", help="Also build flat Host-RAM PLE table + metadata sidecar")
    ap.add_argument("--ple-only", action="store_true", help="Only build flat Host-RAM PLE table (skip .ep4w)")
    ap.add_argument("--ple-out-dir", default="", help="Directory for PLE binary & meta (default: parent of --out)")
    ap.add_argument("--no-embed-lm", action="store_true", help="Skip embed_tokens & lm_head (dev only)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t_total = time.perf_counter()
    torch.set_num_threads(1)

    model_dir = Path(args.model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    tcfg = cfg["text_config"]
    num_layers = int(tcfg["num_hidden_layers"])
    layer_types: list[str] = list(tcfg["layer_types"])
    assert len(layer_types) == num_layers

    out_path = Path(args.out)
    ple_dir = Path(args.ple_out_dir) if args.ple_out_dir else out_path.parent

    with StreamingSafetensorsReader(model_dir) as reader:
        if args.pack_ple or args.ple_only:
            build_flat_ple_table(reader, ple_dir, tcfg)
            if args.ple_only:
                return

        layers = parse_layers_arg(args.layers, args.all, num_layers)
        meta: dict[str, Any] = {
            "model": "Qwen4-35B-A3B-FP8",
            "model_type": "qwen4_moe",
            "layers_packed": layers,
            "num_hidden_layers": num_layers,
            "layer_types": layer_types,
            "include_mtp": bool(args.include_mtp),
            "mtp_num_hidden_layers": int(tcfg.get("mtp_num_hidden_layers", 1)) if args.include_mtp else 0,
            "dense_mode": args.dense_mode,
            "qsa_qkvg_layout": "Q4096_K512_V512_G4096",
            "gdn_qkvz_layout": "Q2048_K2048_V4096_Z4096",
            "moe_weight_layout": "EKN",
            "norm_shift_prefolded": True,
            "unshifted_norms": ["gdn.norm"],
            "gaudi_fp8_max": GAUDI_FP8_MAX,
            "vocab_size": int(tcfg["vocab_size"]),
            "hidden_size": int(tcfg["hidden_size"]),
            "hc_count": int(tcfg["hc_count"]),
            "hc_lowrank": int(tcfg["hc_lowrank"]),
            "num_attention_heads": int(tcfg["num_attention_heads"]),
            "num_key_value_heads": int(tcfg["num_key_value_heads"]),
            "head_dim": int(tcfg["head_dim"]),
            "partial_rotary_factor": float(tcfg["partial_rotary_factor"]),
            "rope_theta": float(tcfg["rope_parameters"]["rope_theta"]),
            "rms_norm_eps": float(tcfg["rms_norm_eps"]),
            "linear_num_key_heads": int(tcfg["linear_num_key_heads"]),
            "linear_key_head_dim": int(tcfg["linear_key_head_dim"]),
            "linear_num_value_heads": int(tcfg["linear_num_value_heads"]),
            "linear_value_head_dim": int(tcfg["linear_value_head_dim"]),
            "linear_conv_kernel_dim": int(tcfg["linear_conv_kernel_dim"]),
            "indexer_n_heads": int(tcfg["indexer_n_heads"]),
            "indexer_kv_heads": int(tcfg["indexer_kv_heads"]),
            "indexer_head_dim": int(tcfg["indexer_head_dim"]),
            "indexer_budget": int(tcfg["indexer_budget"]),
            "indexer_compress_ratio": int(tcfg["indexer_compress_ratio"]),
            "num_experts": int(tcfg["num_experts"]),
            "num_experts_per_tok": int(tcfg["num_experts_per_tok"]),
            "moe_intermediate_size": int(tcfg["moe_intermediate_size"]),
            "shared_expert_intermediate_size": int(tcfg["shared_expert_intermediate_size"]),
            "ple_layer_index": PLE_LAYER_IDX,
            "ple_embed_dim": int(tcfg["ple_embed_dim"]),
            "ple_conv_kernel_size": int(tcfg["ple_conv_kernel_size"]),
            "ngram_size": int(tcfg["ngram_size"]),
            "heads_per_ngram": int(tcfg["heads_per_ngram"]),
        }

        print(
            f"[PACK] Qwen4-35B-A3B-FP8 -> {out_path} | layers={len(layers)} "
            f"include_mtp={args.include_mtp} dense_mode={args.dense_mode} workers={args.workers}"
        )

        with EP4PackWriter(
            out_path,
            rank=0,
            world_size=1,
            metadata=meta,
            data_offset=DEFAULT_DATA_OFFSET,
        ) as writer:
            # 1. Top-level weights
            t_top = time.perf_counter()
            if not args.no_embed_lm:
                emb = reader.read_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
                assert tuple(emb.shape) == (int(tcfg["vocab_size"]), int(tcfg["hidden_size"]))
                writer.write_tensor("embed_tokens.bf16", emb)
                del emb

                lm = reader.read_tensor("lm_head.weight").to(torch.bfloat16).contiguous()
                assert tuple(lm.shape) == (int(tcfg["vocab_size"]), int(tcfg["hidden_size"]))
                write_dense_proj(writer, "lm_head", lm, args.dense_mode, workers=args.workers, always_bf16=True)
                del lm

            write_hc_block(
                reader,
                writer,
                ck_prefix="model.language_model.hyper_connection_mixer",
                out_prefix="final_hc",
                dense_mode=args.dense_mode,
                has_inject=False,
            )
            gc.collect()
            print(f"[PACK] Top-level weights packed in {time.perf_counter() - t_top:.2f}s")

            # 2. Backbone layers
            for li in layers:
                tl = time.perf_counter()
                ltype = layer_types[li]
                has_ple = li == PLE_LAYER_IDX
                pack_transformer_layer(
                    reader=reader,
                    writer=writer,
                    ck_prefix=f"model.language_model.layers.{li}.",
                    out_prefix=f"L{li}.",
                    layer_type=ltype,
                    has_ple=has_ple,
                    tcfg=tcfg,
                    dense_mode=args.dense_mode,
                    workers=args.workers,
                )
                gc.collect()
                tag = "GDN+PLE" if has_ple else ("GDN    " if ltype == "linear_attention" else "QSA    ")
                print(
                    f"[PACK] Layer {li:2d} ({tag}) packed in {time.perf_counter() - tl:.2f}s "
                    f"(written={writer.data_bytes_written / (1024**3):.2f} GiB)"
                )

            # 3. Optional MTP header + mtp.L0
            if args.include_mtp:
                tm = time.perf_counter()
                writer.write_tensor("mtp.pre_fc_norm_emb", read_shifted_norm(reader, "mtp.pre_fc_norm_embedding.weight"))
                writer.write_tensor("mtp.pre_fc_norm_hid", read_shifted_norm(reader, "mtp.pre_fc_norm_hidden.weight"))
                writer.write_tensor(
                    "mtp.fc_emb.bf16",
                    reader.read_tensor("mtp.fc_embedding.weight").to(torch.bfloat16).contiguous(),
                )
                writer.write_tensor(
                    "mtp.fc_hid.bf16",
                    reader.read_tensor("mtp.fc_hidden.weight").to(torch.bfloat16).contiguous(),
                )
                write_hc_block(
                    reader,
                    writer,
                    ck_prefix="mtp.hyper_connection_mixer",
                    out_prefix="mtp.final_hc",
                    dense_mode=args.dense_mode,
                    has_inject=False,
                )
                mtp_ltype = str(tcfg["mtp"]["layer_types"][0])
                pack_transformer_layer(
                    reader=reader,
                    writer=writer,
                    ck_prefix="mtp.layers.0.",
                    out_prefix="mtp.L0.",
                    layer_type=mtp_ltype,
                    has_ple=False,
                    tcfg=tcfg,
                    dense_mode=args.dense_mode,
                    workers=args.workers,
                )
                gc.collect()
                print(f"[PACK] MTP header + mtp.L0 ({mtp_ltype}) packed in {time.perf_counter() - tm:.2f}s")

            info = writer.finalize()

    dt_all = time.perf_counter() - t_total
    print(
        f"[DONE] {info['path']} | {info['total_file_bytes']:,} B "
        f"({info['total_file_bytes'] / (1024**3):.2f} GiB) | "
        f"{info['num_tensors']} tensors | manifest={info['manifest_len']:,} B | "
        f"total wall={dt_all:.2f}s"
    )


if __name__ == "__main__":
    main()
