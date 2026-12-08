#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU BF16 weight packer (`EP4W0001` format) for Qwen4-35B-A3B DFlash2 (`DFlash2DraftModel`).

Packs `~/models/Qwen4-35B-A3B-Dflash2/model.safetensors` (81 BF16 tensors) into:
  `bf16/packs/qwen4_dflash2_bf16.ep4w`

Layout:
  - Contiguous GPU region `[0 .. gpu_data_nbytes)` (~536 MB, single HBM allocation!):
      `fc` [2048, 10240] bf16
      `hidden_norm` [2048] f32 (1-centered, raw w.float(), NO +1!)
      `norm` [2048] f32 (1-centered)
      `sel_hp` [256, 2048] bf16
      For l in 0..4:
        `l{l}.in_norm` [2048] f32 (1-centered)
        `l{l}.post_norm` [2048] f32 (1-centered)
        `l{l}.attn_conv_base` [2, 2, 2048] f32
        `l{l}.attn_conv_kp` [512, 2048] bf16
        `l{l}.mlp_conv_base` [2, 2, 2048] f32
        `l{l}.mlp_conv_kp` [512, 2048] bf16
        `l{l}.q_proj` [2048, 2048] bf16
        `l{l}.kv_proj` [512, 2048] bf16 (fused [K(256); V(256)])
        `l{l}.o_proj` [2048, 2048] bf16
        `l{l}.q_norm` [128] f32 (1-centered)
        `l{l}.k_norm` [128] f32 (1-centered)
        `l{l}.gate_up` [12288, 2048] bf16 (fused [gate(6144); up(6144)])
        `l{l}.down` [2048, 6144] bf16
  - Host-mmap tail after `gpu_data_nbytes` (~254 MB, 0 GiB HBM!):
      `sel_pred_cb` [248320, 256] bf16
      `sel_succ_cb` [248320, 256] bf16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Strictly CPU-only.
os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch
from safetensors import safe_open

_PACK_DIR = str(Path(__file__).resolve().parent)
if _PACK_DIR not in sys.path:
    sys.path.insert(0, _PACK_DIR)

from ep4w_format import (  # noqa: E402
    ALIGN,
    EP4PackReader,
    EP4PackWriter,
    align_up,
)

DEFAULT_MODEL_DIR = os.environ.get("QWEN4_DF2_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B-Dflash2"))
DEFAULT_OUT_PATH = os.path.join(os.environ.get("QWEN4_PACK_DIR", str(Path(__file__).resolve().parents[1] / "packs")), "qwen4_dflash2_bf16.ep4w")
DATA_OFFSET = 64 << 10  # 64 KiB (4096-aligned, plenty for 71-tensor JSON manifest)


def _as_u16_bf16(t: torch.Tensor, expected_shape: tuple[int, ...]) -> np.ndarray:
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {tuple(t.shape)}")
    if t.dtype != torch.bfloat16:
        raise TypeError(f"Expected bfloat16, got {t.dtype}")
    return np.ascontiguousarray(t.contiguous().view(torch.uint16).numpy())


def _as_f32(t: torch.Tensor, expected_shape: tuple[int, ...]) -> torch.Tensor:
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {tuple(t.shape)}")
    return t.to(torch.float32).contiguous()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Qwen4-35B-A3B DFlash2 into EP4W0001 format.")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT_PATH)
    args = ap.parse_args()

    t0 = time.perf_counter()
    model_dir = Path(args.model_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    dc = cfg["dflash_config"]
    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    vocab = int(cfg["vocab_size"])
    sel_rank = int(dc["selector_rank"])
    target_layers = [int(x) for x in dc["target_layer_ids"]]
    assert n_layers == 5 and hidden == 2048 and inter == 6144 and vocab == 248320 and sel_rank == 256

    st_path = model_dir / "model.safetensors"
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    consumed: set[str] = set()

    def take(key: str) -> torch.Tensor:
        if key not in tensors:
            raise KeyError(f"Missing tensor {key!r} in {st_path}")
        consumed.add(key)
        return tensors[key]

    meta: dict[str, Any] = {
        "model_family": "qwen4_dflash2_bf16",
        "architecture": "DFlash2DraftModel",
        "source_model_dir": str(model_dir.resolve()),
        "tp_size": 1,
        "ep_size": 1,
        "n_layers": n_layers,
        "packed_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "num_key_value_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]),
        "sliding_window": int(cfg["sliding_window"]),
        "is_causal": bool(cfg["is_causal"]),
        "rope_theta": float(cfg["rope_theta"]),
        "rotary_dim": int(cfg["head_dim"]),
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "vocab_size": vocab,
        "block_size": int(dc["block_size"]),
        "mask_token_id": int(dc["mask_token_id"]),
        "conv_kernel_size": int(dc["conv_kernel_size"]),
        "conv_group_size": int(dc["conv_group_size"]),
        "selector_rank": sel_rank,
        "selector_top_k": int(dc["selector_top_k"]),
        "target_layer_ids": target_layers,
        "target_tap_mode": "tap_A_next_attn_hc_mix",
    }

    with EP4PackWriter(out_path, rank=0, world_size=1, metadata=meta, data_offset=DATA_OFFSET) as w:
        # ---- Global GPU-resident weights ----
        w.write_tensor("fc", _as_u16_bf16(take("fc.weight"), (2048, 10240)), dtype="bf16")
        w.write_tensor("hidden_norm", _as_f32(take("hidden_norm.weight"), (2048,)))
        w.write_tensor("norm", _as_f32(take("norm.weight"), (2048,)))
        w.write_tensor(
            "sel_hp",
            _as_u16_bf16(take("candidate_selector.hidden_projection.weight"), (256, 2048)),
            dtype="bf16",
        )

        # ---- Per-layer GPU-resident weights (l = 0..4) ----
        for l in range(n_layers):
            sp = f"layers.{l}."
            dp = f"l{l}."
            w.write_tensor(dp + "in_norm", _as_f32(take(sp + "input_layernorm.weight"), (2048,)))
            w.write_tensor(dp + "post_norm", _as_f32(take(sp + "post_attention_layernorm.weight"), (2048,)))
            w.write_tensor(dp + "attn_conv_base", _as_f32(take(sp + "attention_conv.base_kernel"), (2, 2, 2048)))
            w.write_tensor(
                dp + "attn_conv_kp",
                _as_u16_bf16(take(sp + "attention_conv.kernel_projection.weight"), (512, 2048)),
                dtype="bf16",
            )
            w.write_tensor(dp + "mlp_conv_base", _as_f32(take(sp + "mlp_conv.base_kernel"), (2, 2, 2048)))
            w.write_tensor(
                dp + "mlp_conv_kp",
                _as_u16_bf16(take(sp + "mlp_conv.kernel_projection.weight"), (512, 2048)),
                dtype="bf16",
            )
            w.write_tensor(
                dp + "q_proj",
                _as_u16_bf16(take(sp + "self_attn.q_proj.weight"), (2048, 2048)),
                dtype="bf16",
            )
            wk = _as_u16_bf16(take(sp + "self_attn.k_proj.weight"), (256, 2048))
            wv = _as_u16_bf16(take(sp + "self_attn.v_proj.weight"), (256, 2048))
            wkv = np.ascontiguousarray(np.concatenate([wk, wv], axis=0))
            w.write_tensor(dp + "kv_proj", wkv, dtype="bf16")
            w.write_tensor(
                dp + "o_proj",
                _as_u16_bf16(take(sp + "self_attn.o_proj.weight"), (2048, 2048)),
                dtype="bf16",
            )
            w.write_tensor(dp + "q_norm", _as_f32(take(sp + "self_attn.q_norm.weight"), (128,)))
            w.write_tensor(dp + "k_norm", _as_f32(take(sp + "self_attn.k_norm.weight"), (128,)))
            wg = _as_u16_bf16(take(sp + "mlp.gate_proj.weight"), (6144, 2048))
            wu = _as_u16_bf16(take(sp + "mlp.up_proj.weight"), (6144, 2048))
            wgu = np.ascontiguousarray(np.concatenate([wg, wu], axis=0))
            w.write_tensor(dp + "gate_up", wgu, dtype="bf16")
            w.write_tensor(
                dp + "down",
                _as_u16_bf16(take(sp + "mlp.down_proj.weight"), (2048, 6144)),
                dtype="bf16",
            )

        gpu_data_nbytes = align_up(w.data_bytes_written, ALIGN)

        # ---- Host-mmap tail (0 GiB HBM!) ----
        pred_e = w.write_tensor(
            "sel_pred_cb",
            _as_u16_bf16(take("candidate_selector.predecessor_codebook"), (vocab, sel_rank)),
            dtype="bf16",
        )
        succ_e = w.write_tensor(
            "sel_succ_cb",
            _as_u16_bf16(take("candidate_selector.successor_codebook"), (vocab, sel_rank)),
            dtype="bf16",
        )
        assert int(pred_e["offset"]) == gpu_data_nbytes, (pred_e["offset"], gpu_data_nbytes)
        host_tail_nbytes = align_up(w.data_bytes_written, ALIGN) - gpu_data_nbytes

        # Assert 100% key coverage across all 81 safetensors keys
        unaccounted = set(tensors.keys()) - consumed
        if unaccounted:
            raise RuntimeError(f"Unaccounted safetensors keys: {sorted(unaccounted)}")

        info = w.finalize(
            extra_metadata={
                "gpu_data_nbytes": gpu_data_nbytes,
                "host_tail_offset": gpu_data_nbytes,
                "host_tail_nbytes": host_tail_nbytes,
                "sel_pred_cb_offset": int(pred_e["offset"]),
                "sel_succ_cb_offset": int(succ_e["offset"]),
            }
        )

    # Bit-exact round-trip verification via EP4PackReader
    with EP4PackReader(out_path) as r:
        assert r.meta["gpu_data_nbytes"] == gpu_data_nbytes
        assert torch.equal(r.tensor("fc"), tensors["fc.weight"])
        assert torch.equal(r.tensor("hidden_norm"), tensors["hidden_norm.weight"].float())
        assert torch.equal(r.tensor("norm"), tensors["norm.weight"].float())
        assert torch.equal(r.tensor("sel_hp"), tensors["candidate_selector.hidden_projection.weight"])
        assert torch.equal(r.tensor("sel_pred_cb"), tensors["candidate_selector.predecessor_codebook"])
        assert torch.equal(r.tensor("sel_succ_cb"), tensors["candidate_selector.successor_codebook"])
        for l in range(n_layers):
            assert torch.equal(
                r.tensor(f"l{l}.kv_proj"),
                torch.cat([tensors[f"layers.{l}.self_attn.k_proj.weight"],
                           tensors[f"layers.{l}.self_attn.v_proj.weight"]], dim=0),
            )
            assert torch.equal(
                r.tensor(f"l{l}.gate_up"),
                torch.cat([tensors[f"layers.{l}.mlp.gate_proj.weight"],
                           tensors[f"layers.{l}.mlp.up_proj.weight"]], dim=0),
            )
            assert torch.equal(r.tensor(f"l{l}.attn_conv_base"), tensors[f"layers.{l}.attention_conv.base_kernel"].float())
            assert torch.equal(r.tensor(f"l{l}.mlp_conv_base"), tensors[f"layers.{l}.mlp_conv.base_kernel"].float())

    dt = time.perf_counter() - t0
    print(
        f"[DONE] {info['path']}\n"
        f"       total_file = {info['total_file_bytes']:,} B ({info['total_file_bytes'] / 1e6:.2f} MB / {info['total_file_bytes'] / (1024**2):.2f} MiB)\n"
        f"       gpu_region = {gpu_data_nbytes:,} B ({gpu_data_nbytes / 1e6:.2f} MB / {gpu_data_nbytes / (1024**2):.2f} MiB)\n"
        f"       host_tail  = {host_tail_nbytes:,} B ({host_tail_nbytes / 1e6:.2f} MB / {host_tail_nbytes / (1024**2):.2f} MiB)\n"
        f"       tensors    = {info['num_tensors']} packed (from {len(consumed)}/81 safetensors) | manifest={info['manifest_len']:,} B\n"
        f"       verified bit-exact in {dt:.2f}s"
    )


if __name__ == "__main__":
    main()
