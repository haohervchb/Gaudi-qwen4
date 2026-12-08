#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU streaming BF16 weight packer (`EP4W0001` format) for Qwen4-35B-A3B.

Outputs:
  1. `<out-dir>/qwen4_bf16.ep4w` (single 1-GPU rank=0/world_size=1 EP4W0001 container):
     - All GPU-resident weights (40 backbone layers + L1 PLE GPU weights + final HC mixer
       + lm_head + MTP) packed contiguously at `[0 .. gpu_data_nbytes)`.
     - `embed_tokens` `[248320, 2048]` BF16 placed last so C++ can read it directly via
       `Ep4wLoader::host_ptr("embed_tokens")` without uploading to HBM (or load the whole
       pack / GPU prefix subset cleanly).
     - Excludes the 128 PLE n-gram embedding shards (40.96 GB) and excludes `model.visual.*`
       by default (pass `--include-vision` to include vision weights).
  2. `<out-dir>/ple_mmap_manifest.json`:
     - Zero-copy mmap manifest pointing directly to the 128 `shard_0..127` byte ranges
       inside `<model-dir>/model-*.safetensors`, plus exact `layer_multipliers`,
       `ngram_heads_vocab_sizes`, `ngram_heads_offsets`, `eos_token_id`, `shard_rows`,
       and `head_dim`.

Pack-time pre-transforms:
  - 0-centered RMSNorms -> pre-folded `(1.0f + w.float())` FP32:
      * `l{i}.attn_hc.norm`, `l{i}.mlp_hc.norm`, `final_hc.norm` [8192]
      * `l1.ple.norm_key`, `l1.ple.norm_query`, `l1.ple.norm_conv` [8192]
      * Full-attn layers `[3,7,11,15,19,23,27,31,35,39]` & `mtp.l0`:
          `q_norm` [256], `k_norm` [256], `idx_q_norm` [128], `idx_k_norm` [128]
      * `mtp.pre_fc_norm_embedding` [2048], `mtp.pre_fc_norm_hidden` [8192], `mtp.final_hc.norm` [8192]
  - 1-centered GDN Gated RMSNorm -> RAW FP32 (NO +1.0!):
      * Linear-attn layers (30 layers): `l{i}.gdn.norm` [128]
  - GDN FP32 decay & conv constants:
      * `l{i}.gdn.neg_exp_A` [32] f32 = `-exp(A_log.float())`
      * `l{i}.gdn.dt_bias`   [32] f32 = `dt_bias.float()`
      * `l{i}.gdn.conv_w`    [4, 8192] f32 = transpose of `(8192, 1, 4)`
      * `l1.ple.conv_w`      [4, 8192] f32 = transpose of `(8192, 1, 4)`
  - Clean MME BF16 projections (`[N, K]` row-major for `trans_b=true`):
      * GDN: separate `in_proj_qkv [8192, 2048]`, `in_proj_z [4096, 2048]`, fused
        `in_proj_ab [64, 2048]` (`[0:32]`=a, `[32:64]`=b), `out_proj [2048, 4096]`
      * Full Attn + QSA: `q_proj [8192, 2048]`, fused `kv_proj [1024, 2048]` (`[0:512]`=K,
        `[512:1024]`=V), `o_proj [2048, 4096]`, `idx_qk_proj [640, 2048]`
      * MoE: `router [256, 2048]`, fused `shared_gate_up [1024, 2048]` (`[0:512]`=gate,
        `[512:1024]`=up), `shared_down [2048, 512]`, `shared_gate [1, 2048]` bf16 +
        `shared_gate_f32 [2048]` f32, `experts_gate_up [256, 1024, 2048]`,
        `experts_down [256, 2048, 512]`
"""
from __future__ import annotations

import argparse
import gc
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

# CPU-only packing: never initialize any HPU/GPU backend.
os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

_PACK_DIR = str(Path(__file__).resolve().parent)
if _PACK_DIR not in sys.path:
    sys.path.insert(0, _PACK_DIR)

from ep4w_format import (  # noqa: E402
    ALIGN,
    DEFAULT_DATA_OFFSET,
    EP4PackWriter,
    align_up,
)

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[str, Any, int]] = {
    "BF16": ("bf16", np.uint16, 2),
    "F16": ("f16", np.float16, 2),
    "F32": ("f32", np.float32, 4),
    "I32": ("i32", np.int32, 4),
    "I64": ("i64", np.int64, 8),
    "U8": ("u8", np.uint8, 1),
}


class ZeroCopySafetensorsReader:
    """Zero-copy mmap reader over a sharded HuggingFace safetensors checkpoint."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing safetensors index: {idx_path}")
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = dict(idx["weight_map"])

        # Parse headers of all referenced safetensors files once.
        self._headers: dict[str, tuple[int, dict[str, Any], int]] = {}
        self._fds: dict[str, int] = {}
        self._mmaps: dict[str, mmap.mmap] = {}
        self.consumed_keys: set[str] = set()

        for sf in sorted(set(self.weight_map.values())):
            fpath = self.model_dir / sf
            fsize = fpath.stat().st_size
            with open(fpath, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self._headers[sf] = (8 + hlen, hdr, fsize)

    def _get_mmap(self, sf: str) -> mmap.mmap:
        mm = self._mmaps.get(sf)
        if mm is not None:
            return mm
        fpath = self.model_dir / sf
        fd = os.open(str(fpath), os.O_RDONLY)
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        if hasattr(mm, "madvise"):
            try:
                mm.madvise(mmap.MADV_SEQUENTIAL)
            except OSError:
                pass
        self._fds[sf] = fd
        self._mmaps[sf] = mm
        return mm

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
        for fd in self._fds.values():
            try:
                os.close(fd)
            except Exception:
                pass
        self._mmaps.clear()
        self._fds.clear()

    def __enter__(self) -> "ZeroCopySafetensorsReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def tensor_location(self, key: str) -> dict[str, Any]:
        sf = self.weight_map[key]
        data_base, hdr, fsize = self._headers[sf]
        info = hdr[key]
        off0, off1 = info["data_offsets"]
        abs_off = data_base + int(off0)
        nbytes = int(off1) - int(off0)
        if abs_off + nbytes > fsize:
            raise ValueError(f"Tensor {key!r} out of bounds in {sf}: {abs_off}+{nbytes} > {fsize}")
        return {
            "file": str((self.model_dir / sf).resolve()),
            "shard_file": sf,
            "dtype": info["dtype"],
            "shape": [int(d) for d in info["shape"]],
            "byte_offset": abs_off,
            "nbytes": nbytes,
            "file_size": fsize,
        }

    def raw_numpy_view(self, key: str, mark_consumed: bool = True) -> tuple[np.ndarray, str, list[int]]:
        """Zero-copy read-only NumPy view directly into the safetensors mmap."""
        loc = self.tensor_location(key)
        st_dt = loc["dtype"]
        if st_dt not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {st_dt!r} for {key!r}")
        ep4w_dt, np_dt, itemsize = _SAFETENSORS_DTYPE_MAP[st_dt]
        shape = loc["shape"]
        numel = 1
        for d in shape:
            numel *= d
        if numel * itemsize != loc["nbytes"]:
            raise ValueError(f"Byte size mismatch for {key!r}: {loc['nbytes']} != {numel}*{itemsize}")
        mm = self._get_mmap(loc["shard_file"])
        arr = np.frombuffer(mm, dtype=np_dt, count=numel, offset=loc["byte_offset"]).reshape(shape)
        if mark_consumed:
            self.consumed_keys.add(key)
        return arr, ep4w_dt, shape

    def read_torch(self, key: str, expected_shape: tuple[int, ...] | None = None) -> torch.Tensor:
        """Read tensor as an owned contiguous CPU torch.Tensor (copies only this tensor)."""
        arr, ep4w_dt, shape = self.raw_numpy_view(key, mark_consumed=True)
        if expected_shape is not None and tuple(shape) != expected_shape:
            raise ValueError(f"Shape mismatch for {key!r}: got {tuple(shape)}, expected {expected_shape}")
        if ep4w_dt == "bf16":
            return torch.from_numpy(np.array(arr, copy=True)).view(torch.bfloat16)
        return torch.from_numpy(np.array(arr, copy=True))

    def read_bf16_u16_view(self, key: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
        """Zero-copy uint16 NumPy view of a BF16 safetensors tensor (for direct streaming write)."""
        arr, ep4w_dt, shape = self.raw_numpy_view(key, mark_consumed=True)
        if ep4w_dt != "bf16":
            raise TypeError(f"Expected BF16 tensor for {key!r}, got {ep4w_dt!r}")
        if expected_shape is not None and tuple(shape) != expected_shape:
            raise ValueError(f"Shape mismatch for {key!r}: got {tuple(shape)}, expected {expected_shape}")
        return arr


def _norm_1plus_f32(w: torch.Tensor) -> torch.Tensor:
    """Pre-fold Qwen4 0-centered RMSNorm `(1.0 + w.float())` in exact FP32."""
    return (1.0 + w.to(torch.float32)).contiguous()


def _conv_w_t_f32(w: torch.Tensor) -> torch.Tensor:
    """Transpose depthwise conv1d weight `(C, 1, K)` -> contiguous FP32 `(K, C)`."""
    if w.ndim != 3 or w.shape[1] != 1:
        raise ValueError(f"Expected conv1d weight shape (C, 1, K), got {tuple(w.shape)}")
    return w.squeeze(1).transpose(0, 1).to(torch.float32).contiguous()


def _write_bf16_raw(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_name: str,
    src_key: str,
    expected_shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    arr_u16 = reader.read_bf16_u16_view(src_key, expected_shape=expected_shape)
    return writer.write_tensor(dst_name, arr_u16, dtype="bf16")


def _write_hc_block(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_prefix: str,
    src_prefix: str,
    with_inject: bool = True,
) -> None:
    norm = _norm_1plus_f32(reader.read_torch(f"{src_prefix}.hc_norm.weight", (8192,)))
    writer.write_tensor(f"{dst_prefix}.norm", norm)
    _write_bf16_raw(writer, reader, f"{dst_prefix}.w_down", f"{src_prefix}.input_mix_weight_down.weight", (256, 8192))
    _write_bf16_raw(writer, reader, f"{dst_prefix}.w_up", f"{src_prefix}.input_mix_weight_up.weight", (8192, 256))
    if with_inject:
        _write_bf16_raw(writer, reader, f"{dst_prefix}.w_inj", f"{src_prefix}.block_inject_weight.weight", (4, 8192))


def _write_full_attn_block(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_prefix: str,
    src_prefix: str,
) -> None:
    _write_bf16_raw(writer, reader, f"{dst_prefix}.q_proj", f"{src_prefix}.q_proj.weight", (8192, 2048))
    wk = reader.read_bf16_u16_view(f"{src_prefix}.k_proj.weight", (512, 2048))
    wv = reader.read_bf16_u16_view(f"{src_prefix}.v_proj.weight", (512, 2048))
    wkv = np.ascontiguousarray(np.concatenate([wk, wv], axis=0))
    writer.write_tensor(f"{dst_prefix}.kv_proj", wkv, dtype="bf16")
    _write_bf16_raw(writer, reader, f"{dst_prefix}.o_proj", f"{src_prefix}.o_proj.weight", (2048, 4096))

    writer.write_tensor(f"{dst_prefix}.q_norm", _norm_1plus_f32(reader.read_torch(f"{src_prefix}.q_norm.weight", (256,))))
    writer.write_tensor(f"{dst_prefix}.k_norm", _norm_1plus_f32(reader.read_torch(f"{src_prefix}.k_norm.weight", (256,))))

    _write_bf16_raw(
        writer, reader, f"{dst_prefix}.idx_qk_proj", f"{src_prefix}.indexer.index_qk_proj.weight", (640, 2048)
    )
    writer.write_tensor(
        f"{dst_prefix}.idx_q_norm",
        _norm_1plus_f32(reader.read_torch(f"{src_prefix}.indexer.q_layernorm.weight", (128,))),
    )
    writer.write_tensor(
        f"{dst_prefix}.idx_k_norm",
        _norm_1plus_f32(reader.read_torch(f"{src_prefix}.indexer.k_layernorm.weight", (128,))),
    )


def _write_gdn_block(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_prefix: str,
    src_prefix: str,
) -> None:
    _write_bf16_raw(writer, reader, f"{dst_prefix}.in_proj_qkv", f"{src_prefix}.in_proj_qkv.weight", (8192, 2048))
    _write_bf16_raw(writer, reader, f"{dst_prefix}.in_proj_z", f"{src_prefix}.in_proj_z.weight", (4096, 2048))
    wa = reader.read_bf16_u16_view(f"{src_prefix}.in_proj_a.weight", (32, 2048))
    wb = reader.read_bf16_u16_view(f"{src_prefix}.in_proj_b.weight", (32, 2048))
    wab = np.ascontiguousarray(np.concatenate([wa, wb], axis=0))
    writer.write_tensor(f"{dst_prefix}.in_proj_ab", wab, dtype="bf16")
    _write_bf16_raw(writer, reader, f"{dst_prefix}.out_proj", f"{src_prefix}.out_proj.weight", (2048, 4096))

    conv_w = _conv_w_t_f32(reader.read_torch(f"{src_prefix}.conv1d.weight", (8192, 1, 4)))
    writer.write_tensor(f"{dst_prefix}.conv_w", conv_w)

    a_log = reader.read_torch(f"{src_prefix}.A_log", (32,)).to(torch.float32)
    neg_exp_a = (-torch.exp(a_log)).contiguous()
    writer.write_tensor(f"{dst_prefix}.neg_exp_A", neg_exp_a)

    dt_bias = reader.read_torch(f"{src_prefix}.dt_bias", (32,)).to(torch.float32).contiguous()
    writer.write_tensor(f"{dst_prefix}.dt_bias", dt_bias)

    # IMPORTANT: GDN gated RMSNorm is 1-centered — keep RAW FP32 weight (DO NOT add 1.0!).
    gdn_norm = reader.read_torch(f"{src_prefix}.norm.weight", (128,)).to(torch.float32).contiguous()
    writer.write_tensor(f"{dst_prefix}.norm", gdn_norm)


def _write_moe_block(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_prefix: str,
    src_prefix: str,
) -> None:
    _write_bf16_raw(writer, reader, f"{dst_prefix}.router", f"{src_prefix}.gate.weight", (256, 2048))

    sg = reader.read_bf16_u16_view(f"{src_prefix}.shared_expert.gate_proj.weight", (512, 2048))
    su = reader.read_bf16_u16_view(f"{src_prefix}.shared_expert.up_proj.weight", (512, 2048))
    sgu = np.ascontiguousarray(np.concatenate([sg, su], axis=0))
    writer.write_tensor(f"{dst_prefix}.shared_gate_up", sgu, dtype="bf16")
    _write_bf16_raw(
        writer, reader, f"{dst_prefix}.shared_down", f"{src_prefix}.shared_expert.down_proj.weight", (2048, 512)
    )

    _write_bf16_raw(
        writer, reader, f"{dst_prefix}.shared_gate", f"{src_prefix}.shared_expert_gate.weight", (1, 2048)
    )
    sgate_f32 = (
        reader.read_torch(f"{src_prefix}.shared_expert_gate.weight", (1, 2048))
        .squeeze(0)
        .to(torch.float32)
        .contiguous()
    )
    writer.write_tensor(f"{dst_prefix}.shared_gate_f32", sgate_f32)

    _write_bf16_raw(
        writer, reader, f"{dst_prefix}.experts_gate_up", f"{src_prefix}.experts.gate_up_proj", (256, 1024, 2048)
    )
    _write_bf16_raw(
        writer, reader, f"{dst_prefix}.experts_down", f"{src_prefix}.experts.down_proj", (256, 2048, 512)
    )


def _write_ple_gpu_weights(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    layer_id: int,
) -> None:
    src = f"model.language_model.layers.{layer_id}.ple"
    dst = f"l{layer_id}.ple"
    _write_bf16_raw(writer, reader, f"{dst}.key_proj", f"{src}.key_proj.weight", (8192, 2048))
    _write_bf16_raw(writer, reader, f"{dst}.value_proj", f"{src}.value_proj.weight", (2048, 2048))
    writer.write_tensor(f"{dst}.conv_w", _conv_w_t_f32(reader.read_torch(f"{src}.conv1d.weight", (8192, 1, 4))))
    writer.write_tensor(f"{dst}.norm_key", _norm_1plus_f32(reader.read_torch(f"{src}.norm_key.weight", (8192,))))
    writer.write_tensor(f"{dst}.norm_query", _norm_1plus_f32(reader.read_torch(f"{src}.norm_query.weight", (8192,))))
    writer.write_tensor(f"{dst}.norm_conv", _norm_1plus_f32(reader.read_torch(f"{src}.norm_conv.weight", (8192,))))


def build_ple_mmap_manifest(
    reader: ZeroCopySafetensorsReader,
    text_cfg: dict[str, Any],
    out_path: Path,
    ple_layer_id: int = 1,
) -> tuple[dict[str, Any], set[str]]:
    """Build zero-copy `ple_mmap_manifest.json` pointing into safetensors files."""
    base_prefix = f"model.language_model.layers.{ple_layer_id}.ple.ple_embedding"
    num_shards = int(text_cfg["split_ngram_parts"])
    vocab_size = int(text_cfg["vocab_size"])
    eos_token_id = int(
        text_cfg["eos_token_id"][0] if isinstance(text_cfg["eos_token_id"], list) else text_cfg["eos_token_id"]
    )
    ngram_size = int(text_cfg["ngram_size"])
    heads_per_ngram = int(text_cfg["heads_per_ngram"])
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ple_embed_dim = int(text_cfg["ple_embed_dim"])
    head_dim = ple_embed_dim // ngram_heads

    mult_key = f"{base_prefix}.layer_multipliers"
    sizes_key = f"{base_prefix}.ngram_heads_vocab_sizes"
    offsets_key = f"{base_prefix}.ngram_heads_offsets"

    # Read buffers without marking them as .ep4w-consumed (tracked separately in ple_keys).
    mult_arr, mult_dt, mult_sh = reader.raw_numpy_view(mult_key, mark_consumed=False)
    sizes_arr, sizes_dt, sizes_sh = reader.raw_numpy_view(sizes_key, mark_consumed=False)
    offsets_arr, offsets_dt, offsets_sh = reader.raw_numpy_view(offsets_key, mark_consumed=False)
    assert mult_dt == "i64" and mult_sh == [ngram_size], (mult_dt, mult_sh)
    assert sizes_dt == "i64" and sizes_sh == [ngram_heads], (sizes_dt, sizes_sh)
    assert offsets_dt == "i64" and offsets_sh == [ngram_heads], (offsets_dt, offsets_sh)

    layer_multipliers = [int(x) for x in mult_arr.tolist()]
    ngram_heads_vocab_sizes = [int(x) for x in sizes_arr.tolist()]
    ngram_heads_offsets = [int(x) for x in offsets_arr.tolist()]

    # Explicitly verify signed int64 non-overflow invariant!
    max_tok = vocab_size - 1
    max_mul = max(layer_multipliers)
    max_prod = max_tok * max_mul
    int64_max = (1 << 63) - 1
    if max_prod >= int64_max or min(layer_multipliers) <= 0:
        raise RuntimeError(
            f"PLE hash signed int64 overflow check failed: max_tok={max_tok}, max_mul={max_mul}, "
            f"max_prod={max_prod} >= {int64_max}"
        )

    ple_keys: set[str] = {mult_key, sizes_key, offsets_key}
    files_list: list[str] = []
    file_to_idx: dict[str, int] = {}
    shards: list[dict[str, Any]] = []
    shard_rows_ref: int | None = None
    total_shard_bytes = 0

    for sid in range(num_shards):
        skey = f"{base_prefix}.ngram_embedding.shard_{sid}.weight"
        ple_keys.add(skey)
        loc = reader.tensor_location(skey)
        if loc["dtype"] != "BF16":
            raise TypeError(f"PLE shard {sid} expected BF16, got {loc['dtype']}")
        rows, dim = loc["shape"]
        if dim != head_dim:
            raise ValueError(f"PLE shard {sid} head_dim mismatch: {dim} != {head_dim}")
        if shard_rows_ref is None:
            shard_rows_ref = rows
        elif rows != shard_rows_ref:
            raise ValueError(f"PLE shard {sid} uneven rows: {rows} != {shard_rows_ref}")
        if (loc["byte_offset"] % 2) != 0:
            raise ValueError(f"PLE shard {sid} byte_offset {loc['byte_offset']} not 2-byte aligned")
        if loc["nbytes"] != rows * head_dim * 2:
            raise ValueError(f"PLE shard {sid} nbytes mismatch: {loc['nbytes']} != {rows * head_dim * 2}")

        fpath = loc["file"]
        fidx = file_to_idx.get(fpath)
        if fidx is None:
            fidx = len(files_list)
            file_to_idx[fpath] = fidx
            files_list.append(fpath)

        shards.append(
            {
                "shard_id": sid,
                "file_idx": fidx,
                "file": fpath,
                "byte_offset": loc["byte_offset"],
                "nbytes": loc["nbytes"],
                "rows": rows,
                "head_dim": head_dim,
            }
        )
        total_shard_bytes += loc["nbytes"]

    assert shard_rows_ref is not None
    total_rows = num_shards * shard_rows_ref
    active_rows = ngram_heads_offsets[-1] + ngram_heads_vocab_sizes[-1]
    assert active_rows <= total_rows, (active_rows, total_rows)
    assert active_rows == sum(ngram_heads_vocab_sizes), (active_rows, sum(ngram_heads_vocab_sizes))

    manifest: dict[str, Any] = {
        "format": "qwen4_ple_mmap_v1",
        "model_dir": str(reader.model_dir.resolve()),
        "layer_id": ple_layer_id,
        "eos_token_id": eos_token_id,
        "vocab_size": vocab_size,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_heads": ngram_heads,
        "head_dim": head_dim,
        "ple_embed_dim": ple_embed_dim,
        "dtype": "bf16",
        "elem_bytes": 2,
        "num_shards": num_shards,
        "shard_rows": shard_rows_ref,
        "total_rows": total_rows,
        "active_rows": active_rows,
        "total_shard_bytes": total_shard_bytes,
        "max_hash_product": max_prod,
        "layer_multipliers": layer_multipliers,
        "ngram_heads_vocab_sizes": ngram_heads_vocab_sizes,
        "ngram_heads_offsets": ngram_heads_offsets,
        "files": files_list,
        "shards": shards,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest, ple_keys


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming BF16 weight packer (EP4W0001) + zero-copy PLE manifest for Qwen4-35B-A3B.")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B")))
    ap.add_argument("--out-dir", default=os.environ.get("QWEN4_PACK_DIR", str(Path(__file__).resolve().parents[1] / "packs")))
    ap.add_argument("--out-name", default="qwen4_bf16.ep4w")
    ap.add_argument("--ple-manifest", default="ple_mmap_manifest.json")
    ap.add_argument("--layers", default="all", help="'all' or comma-separated backbone layer IDs (e.g. '0,1,3')")
    ap.add_argument("--no-mtp", action="store_true", help="Skip MTP weights")
    ap.add_argument("--no-embed", action="store_true", help="Skip host embed_tokens in .ep4w")
    ap.add_argument("--include-vision", action="store_true", help="Include model.visual.* weights (default: off)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep4w_path = out_dir / args.out_name
    ple_manifest_path = out_dir / args.ple_manifest

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    layer_types: list[str] = list(tc["layer_types"])
    assert len(layer_types) == n_layers
    # Note: config `ple_layer_ids` is 1-based (`[2]` -> 0-based decoder layer 1!).
    ple_zero_based_layers = [int(x) - 1 for x in tc.get("ple_layer_ids", [])]
    assert ple_zero_based_layers == [1], f"Unexpected ple_layer_ids: {tc.get('ple_layer_ids')}"

    if args.layers == "all":
        layers = list(range(n_layers))
    else:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]

    eos_token_id = int(tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"])
    vocab_size = int(tc["vocab_size"])

    with ZeroCopySafetensorsReader(model_dir) as reader:
        # 1. Emit zero-copy PLE mmap manifest (zero disk copy of the 40.96 GB n-gram table!)
        t_ple = time.perf_counter()
        ple_manifest, ple_excluded_keys = build_ple_mmap_manifest(
            reader, tc, ple_manifest_path, ple_layer_id=ple_zero_based_layers[0]
        )
        print(
            f"[PLE] Wrote zero-copy manifest {ple_manifest_path} "
            f"({ple_manifest['num_shards']} shards across {len(ple_manifest['files'])} safetensors files, "
            f"{ple_manifest['total_shard_bytes'] / (1024**3):.2f} GiB uncopied, "
            f"max_hash_prod={ple_manifest['max_hash_product']} < 2^63-1) in {time.perf_counter() - t_ple:.2f}s",
            flush=True,
        )

        meta: dict[str, Any] = {
            "model_type": "qwen4_moe",
            "model_dir": str(model_dir.resolve()),
            "dtype": "bf16",
            "tp_size": 1,
            "ep_size": 1,
            "n_layers": n_layers,
            "packed_layers": len(layers),
            "packed_layer_ids": layers,
            "n_mtp_layers": 0 if args.no_mtp else int(tc.get("mtp_num_hidden_layers", 1)),
            "hidden_size": int(tc["hidden_size"]),
            "hc_count": int(tc["hc_count"]),
            "hc_lowrank": int(tc["hc_lowrank"]),
            "num_attention_heads": int(tc["num_attention_heads"]),
            "num_key_value_heads": int(tc["num_key_value_heads"]),
            "head_dim": int(tc["head_dim"]),
            "full_attention_interval": int(tc["full_attention_interval"]),
            "layer_types": layer_types,
            "linear_conv_kernel_dim": int(tc["linear_conv_kernel_dim"]),
            "linear_key_head_dim": int(tc["linear_key_head_dim"]),
            "linear_num_key_heads": int(tc["linear_num_key_heads"]),
            "linear_num_value_heads": int(tc["linear_num_value_heads"]),
            "linear_value_head_dim": int(tc["linear_value_head_dim"]),
            "indexer_n_heads": int(tc["indexer_n_heads"]),
            "indexer_kv_heads": int(tc["indexer_kv_heads"]),
            "indexer_head_dim": int(tc["indexer_head_dim"]),
            "indexer_budget": int(tc["indexer_budget"]),
            "indexer_compress_ratio": int(tc["indexer_compress_ratio"]),
            "n_routed_experts": int(tc["num_experts"]),
            "n_local_experts": int(tc["num_experts"]),
            "experts_start_idx": 0,
            "num_experts_per_tok": int(tc["num_experts_per_tok"]),
            "mtp_n_routed_experts": int(tc["num_experts"]),
            "mtp_n_local_experts": int(tc["num_experts"]),
            "mtp_experts_start_idx": 0,
            "moe_intermediate_size": int(tc["moe_intermediate_size"]),
            "shared_expert_intermediate_size": int(tc["shared_expert_intermediate_size"]),
            "ple_layer_ids": list(tc["ple_layer_ids"]),
            "ple_zero_based_layers": ple_zero_based_layers,
            "ple_embed_dim": int(tc["ple_embed_dim"]),
            "ple_conv_kernel_size": int(tc["ple_conv_kernel_size"]),
            "ngram_size": int(tc["ngram_size"]),
            "heads_per_ngram": int(tc["heads_per_ngram"]),
            "ple_manifest_path": str(ple_manifest_path.resolve()),
            "vocab_size": vocab_size,
            "head_vocab_slice": [0, vocab_size],
            "eos_token_id": eos_token_id,
            "bos_token_id": int(tc.get("bos_token_id", eos_token_id)),
            "rms_norm_eps": float(tc["rms_norm_eps"]),
            "rope_theta": float(tc["rope_parameters"]["rope_theta"]),
            "partial_rotary_factor": float(tc["rope_parameters"]["partial_rotary_factor"]),
            "mrope_section": list(tc["rope_parameters"]["mrope_section"]),
            "embed_on_host": not args.no_embed,
            "include_vision": bool(args.include_vision),
        }

        with EP4PackWriter(
            ep4w_path, rank=0, world_size=1, metadata=meta, data_offset=DEFAULT_DATA_OFFSET
        ) as writer:
            # 2. Backbone layers 0..39 (all GPU-resident weights first)
            for li in layers:
                tl = time.perf_counter()
                ltype = layer_types[li]
                src_l = f"model.language_model.layers.{li}"
                dst_l = f"l{li}"

                if li in ple_zero_based_layers:
                    _write_ple_gpu_weights(writer, reader, li)

                _write_hc_block(writer, reader, f"{dst_l}.attn_hc", f"{src_l}.attn_hyper_connection", with_inject=True)
                if ltype == "linear_attention":
                    _write_gdn_block(writer, reader, f"{dst_l}.gdn", f"{src_l}.linear_attn")
                elif ltype == "full_attention":
                    _write_full_attn_block(writer, reader, f"{dst_l}.attn", f"{src_l}.self_attn")
                else:
                    raise ValueError(f"Unknown layer_type {ltype!r} at layer {li}")

                _write_hc_block(writer, reader, f"{dst_l}.mlp_hc", f"{src_l}.mlp_hyper_connection", with_inject=True)
                _write_moe_block(writer, reader, f"{dst_l}.moe", f"{src_l}.mlp")

                print(
                    f"[PACK] L{li:02d} ({'GDN ' if ltype == 'linear_attention' else 'FULL'}"
                    f"{'+PLE' if li in ple_zero_based_layers else '    '}) "
                    f"done in {time.perf_counter() - tl:.2f}s "
                    f"(written={writer.data_bytes_written / (1024**3):.2f} GiB, tensors={writer.num_tensors})",
                    flush=True,
                )
                gc.collect()

            # 3. Final HC mixer + lm_head (GPU-resident)
            t_top = time.perf_counter()
            _write_hc_block(
                writer,
                reader,
                "final_hc",
                "model.language_model.hyper_connection_mixer",
                with_inject=False,
            )
            _write_bf16_raw(writer, reader, "lm_head", "lm_head.weight", (vocab_size, 2048))
            print(
                f"[PACK] final_hc + lm_head done in {time.perf_counter() - t_top:.2f}s "
                f"(written={writer.data_bytes_written / (1024**3):.2f} GiB)",
                flush=True,
            )

            # 4. MTP weights (GPU-resident)
            if not args.no_mtp:
                t_mtp = time.perf_counter()
                writer.write_tensor(
                    "mtp.pre_fc_norm_embedding",
                    _norm_1plus_f32(reader.read_torch("mtp.pre_fc_norm_embedding.weight", (2048,))),
                )
                writer.write_tensor(
                    "mtp.pre_fc_norm_hidden",
                    _norm_1plus_f32(reader.read_torch("mtp.pre_fc_norm_hidden.weight", (8192,))),
                )
                _write_bf16_raw(writer, reader, "mtp.fc_embedding", "mtp.fc_embedding.weight", (2048, 2048))
                _write_bf16_raw(writer, reader, "mtp.fc_hidden", "mtp.fc_hidden.weight", (2048, 2048))
                _write_hc_block(writer, reader, "mtp.final_hc", "mtp.hyper_connection_mixer", with_inject=False)

                # mtp.l0.* matches full-attn layer naming identically
                _write_hc_block(
                    writer, reader, "mtp.l0.attn_hc", "mtp.layers.0.attn_hyper_connection", with_inject=True
                )
                _write_full_attn_block(writer, reader, "mtp.l0.attn", "mtp.layers.0.self_attn")
                _write_hc_block(
                    writer, reader, "mtp.l0.mlp_hc", "mtp.layers.0.mlp_hyper_connection", with_inject=True
                )
                _write_moe_block(writer, reader, "mtp.l0.moe", "mtp.layers.0.mlp")
                print(
                    f"[PACK] mtp.* done in {time.perf_counter() - t_mtp:.2f}s "
                    f"(written={writer.data_bytes_written / (1024**3):.2f} GiB)",
                    flush=True,
                )

            # 5. Optional vision encoder weights (off by default)
            visual_keys = {k for k in reader.weight_map if k.startswith("model.visual.")}
            if args.include_vision:
                t_vis = time.perf_counter()
                for vk in sorted(visual_keys):
                    arr, ep4w_dt, _ = reader.raw_numpy_view(vk, mark_consumed=True)
                    dst_name = "visual." + vk[len("model.visual.") :]
                    writer.write_tensor(dst_name, arr, dtype=ep4w_dt)
                print(
                    f"[PACK] visual.* ({len(visual_keys)} tensors) done in {time.perf_counter() - t_vis:.2f}s",
                    flush=True,
                )

            gpu_data_nbytes = align_up(writer.data_bytes_written, ALIGN)

            # 6. Host-resident `embed_tokens` placed LAST so `[0 .. gpu_data_nbytes)` is one contiguous GPU span
            embed_offset = -1
            embed_nbytes = 0
            if not args.no_embed:
                t_emb = time.perf_counter()
                emb_entry = _write_bf16_raw(
                    writer, reader, "embed_tokens", "model.language_model.embed_tokens.weight", (vocab_size, 2048)
                )
                embed_offset = int(emb_entry["offset"])
                embed_nbytes = int(emb_entry["nbytes"])
                assert embed_offset == gpu_data_nbytes, (embed_offset, gpu_data_nbytes)
                print(
                    f"[PACK] embed_tokens (host mmap tail @ offset={embed_offset}) done in "
                    f"{time.perf_counter() - t_emb:.2f}s",
                    flush=True,
                )

            # 7. Completeness check on full packs
            if args.layers == "all" and not args.no_mtp and not args.no_embed:
                all_keys = set(reader.weight_map.keys())
                expected_excluded = set(ple_excluded_keys)
                if not args.include_vision:
                    expected_excluded |= visual_keys
                overlap = reader.consumed_keys & expected_excluded
                if overlap:
                    raise RuntimeError(f"Checkpoint keys both consumed and excluded: {sorted(overlap)[:5]}")
                unaccounted = all_keys - (reader.consumed_keys | expected_excluded)
                if unaccounted:
                    raise RuntimeError(
                        f"{len(unaccounted)} unaccounted checkpoint keys: {sorted(unaccounted)[:10]}"
                    )
                print(
                    f"[CHECK] 100% key coverage verified: {len(reader.consumed_keys)} packed, "
                    f"{len(ple_excluded_keys)} PLE zero-copy mmap, "
                    f"{0 if args.include_vision else len(visual_keys)} vision skipped "
                    f"(total={len(all_keys)}).",
                    flush=True,
                )

            info = writer.finalize(
                extra_metadata={
                    "gpu_data_nbytes": gpu_data_nbytes,
                    "embed_tokens_offset": embed_offset,
                    "embed_tokens_nbytes": embed_nbytes,
                }
            )

    dt = time.perf_counter() - t0
    print(
        f"[DONE] {info['path']}\n"
        f"       total_file = {info['total_file_bytes']:,} B ({info['total_file_bytes'] / (1024**3):.3f} GiB)\n"
        f"       gpu_region = {gpu_data_nbytes:,} B ({gpu_data_nbytes / (1024**3):.3f} GiB)\n"
        f"       embed_tail = {embed_nbytes:,} B ({embed_nbytes / (1024**3):.3f} GiB)\n"
        f"       tensors    = {info['num_tensors']} | manifest_len = {info['manifest_len']:,} B\n"
        f"       elapsed    = {dt:.2f} s ({(info['total_file_bytes'] / 1e9) / max(dt, 1e-6):.2f} GB/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
