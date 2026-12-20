#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline 100% CPU-only EP4W0001 weight packer & verifier for Qwen4-35B-A3B-Dflash2.

Packs all 81 BF16 tensors from `<model-dir>/model.safetensors`
into `<out>` (e.g. `fp8/packs/qwen4_dflash2.ep4w`) with `dense_mode=both`
(BF16 + Gaudi2-safe per-output-channel FP8 E4M3-143: max=240.0, codes < 0x78, zero 0x80,
plus linear `.s` and interleaved `.s_int`).

All RMSNorms are kept **UNSHIFTED** F32 (`w.float()`, since `use_gemma_norm: false`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ep4"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ep4.direct_pack_loader import (  # noqa: E402
    DEFAULT_DATA_OFFSET,
    EP4PackReader,
    EP4PackWriter,
    deinterleave_f32_scales,
)
from pack_qwen4_weights import (  # noqa: E402
    GAUDI_FP8_MAX,
    write_dense_proj,
)


def rel_rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = float(bf.norm().item())
    return float((af - bf).norm().item() / (denom if denom > 0.0 else 1.0))


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.float().reshape(1, -1), b.float().reshape(1, -1)
        ).item()
    )


def pack_dflash2(
    model_dir: Path,
    out_path: Path,
    dense_mode: str = "both",
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = json.loads((model_dir / "config.json").read_text())
    assert cfg.get("use_gemma_norm", False) is False, "Expected use_gemma_norm=false for DFlash2!"
    num_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    inter_size = int(cfg["intermediate_size"])
    vocab_size = int(cfg["vocab_size"])
    num_q_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    dcfg = cfg["dflash_config"]
    sel_rank = int(dcfg["selector_rank"])

    st_path = model_dir / "model.safetensors"
    consumed: set[str] = set()
    norm_stats: list[tuple[str, float, float, float]] = []

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        all_keys = set(sf.keys())

        def get(k: str) -> torch.Tensor:
            consumed.add(k)
            return sf.get_tensor(k)

        def get_unshifted_norm(k: str, out_name: str) -> torch.Tensor:
            t = get(k).float().contiguous()
            norm_stats.append((out_name, float(t.mean().item()), float(t.min().item()), float(t.max().item())))
            return t

        meta: dict[str, Any] = {
            "model": "Qwen4-35B-A3B-Dflash2",
            "architecture": "DFlash2DraftModel",
            "model_type": str(cfg.get("model_type", "qwen3")),
            "dense_mode": dense_mode,
            "norm_shift_prefolded": False,
            "use_gemma_norm": False,
            "gaudi_fp8_max": GAUDI_FP8_MAX,
            "kv_proj_layout": f"K{num_kv_heads * head_dim}_V{num_kv_heads * head_dim}",
            "qkv_proj_layout": f"Q{num_q_heads * head_dim}_K{num_kv_heads * head_dim}_V{num_kv_heads * head_dim}",
            "mlp_w13_layout": f"GATE{inter_size}_UP{inter_size}",
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "draft_vocab_size": int(cfg.get("draft_vocab_size", vocab_size)),
            "num_hidden_layers": num_layers,
            "intermediate_size": inter_size,
            "num_attention_heads": num_q_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": float(cfg["rms_norm_eps"]),
            "rope_theta": float(cfg["rope_theta"]),
            "partial_rotary_factor": float(cfg.get("partial_rotary_factor", 1.0)),
            "sliding_window": int(cfg.get("sliding_window", 2048)),
            "block_size": int(dcfg["block_size"]),
            "target_layer_ids": [int(x) for x in dcfg["target_layer_ids"]],
            "mask_token_id": int(dcfg["mask_token_id"]),
            "conv_kernel_size": int(dcfg["conv_kernel_size"]),
            "conv_group_size": int(dcfg["conv_group_size"]),
            "selector_rank": sel_rank,
            "selector_top_k": int(dcfg["selector_top_k"]),
            "output_multiplier": float(dcfg.get("output_multiplier", 1.0)),
        }

        with EP4PackWriter(
            out_path,
            rank=0,
            world_size=1,
            metadata=meta,
            data_offset=DEFAULT_DATA_OFFSET,
        ) as writer:
            # 1. Top-level weights
            fc_w = get("fc.weight")
            assert tuple(fc_w.shape) == (hidden_size, len(dcfg["target_layer_ids"]) * hidden_size)
            write_dense_proj(writer, "df.fc", fc_w, dense_mode, workers=workers)

            writer.write_tensor("df.hidden_norm", get_unshifted_norm("hidden_norm.weight", "df.hidden_norm"))
            writer.write_tensor("df.norm", get_unshifted_norm("norm.weight", "df.norm"))

            hproj = get("candidate_selector.hidden_projection.weight").to(torch.bfloat16).contiguous()
            assert tuple(hproj.shape) == (sel_rank, hidden_size)
            writer.write_tensor("df.sel.hidden_proj.bf16", hproj)

            pred_cb = get("candidate_selector.predecessor_codebook").to(torch.bfloat16).contiguous()
            assert tuple(pred_cb.shape) == (vocab_size, sel_rank)
            writer.write_tensor("df.sel.pred_cb.bf16", pred_cb)

            succ_cb = get("candidate_selector.successor_codebook").to(torch.bfloat16).contiguous()
            assert tuple(succ_cb.shape) == (vocab_size, sel_rank)
            writer.write_tensor("df.sel.succ_cb.bf16", succ_cb)

            # 2. Per-layer weights (i = 0..4)
            for i in range(num_layers):
                ck = f"layers.{i}."
                op = f"df.L{i}."

                writer.write_tensor(f"{op}in_norm", get_unshifted_norm(f"{ck}input_layernorm.weight", f"{op}in_norm"))
                writer.write_tensor(f"{op}post_norm", get_unshifted_norm(f"{ck}post_attention_layernorm.weight", f"{op}post_norm"))

                ac_base = get(f"{ck}attention_conv.base_kernel").to(torch.bfloat16).contiguous()
                ac_proj = get(f"{ck}attention_conv.kernel_projection.weight").to(torch.bfloat16).contiguous()
                mc_base = get(f"{ck}mlp_conv.base_kernel").to(torch.bfloat16).contiguous()
                mc_proj = get(f"{ck}mlp_conv.kernel_projection.weight").to(torch.bfloat16).contiguous()
                assert tuple(ac_base.shape) == (2, 2, hidden_size)
                assert tuple(ac_proj.shape) == (512, hidden_size)
                assert tuple(mc_base.shape) == (2, 2, hidden_size)
                assert tuple(mc_proj.shape) == (512, hidden_size)
                writer.write_tensor(f"{op}attn_conv.base.bf16", ac_base)
                writer.write_tensor(f"{op}attn_conv.proj.bf16", ac_proj)
                writer.write_tensor(f"{op}mlp_conv.base.bf16", mc_base)
                writer.write_tensor(f"{op}mlp_conv.proj.bf16", mc_proj)

                wq = get(f"{ck}self_attn.q_proj.weight")  # [2048, 2048]
                wk = get(f"{ck}self_attn.k_proj.weight")  # [256, 2048]
                wv = get(f"{ck}self_attn.v_proj.weight")  # [256, 2048]
                assert tuple(wq.shape) == (num_q_heads * head_dim, hidden_size)
                assert tuple(wk.shape) == (num_kv_heads * head_dim, hidden_size)
                assert tuple(wv.shape) == (num_kv_heads * head_dim, hidden_size)

                wkv = torch.cat([wk, wv], dim=0).to(torch.bfloat16).contiguous()
                wqkv = torch.cat([wq, wk, wv], dim=0).to(torch.bfloat16).contiguous()
                write_dense_proj(writer, f"{op}q_proj", wq, dense_mode)
                write_dense_proj(writer, f"{op}kv_proj", wkv, dense_mode)
                write_dense_proj(writer, f"{op}qkv_proj", wqkv, dense_mode)

                writer.write_tensor(f"{op}q_norm", get_unshifted_norm(f"{ck}self_attn.q_norm.weight", f"{op}q_norm"))
                writer.write_tensor(f"{op}k_norm", get_unshifted_norm(f"{ck}self_attn.k_norm.weight", f"{op}k_norm"))

                wo = get(f"{ck}self_attn.o_proj.weight")  # [2048, 2048]
                assert tuple(wo.shape) == (hidden_size, num_q_heads * head_dim)
                write_dense_proj(writer, f"{op}o_proj", wo, dense_mode)

                wg = get(f"{ck}mlp.gate_proj.weight")  # [6144, 2048]
                wu = get(f"{ck}mlp.up_proj.weight")    # [6144, 2048]
                wd = get(f"{ck}mlp.down_proj.weight")  # [2048, 6144]
                assert tuple(wg.shape) == (inter_size, hidden_size)
                assert tuple(wu.shape) == (inter_size, hidden_size)
                assert tuple(wd.shape) == (hidden_size, inter_size)
                w13 = torch.cat([wg, wu], dim=0).to(torch.bfloat16).contiguous()
                write_dense_proj(writer, f"{op}mlp_w13", w13, dense_mode)
                write_dense_proj(writer, f"{op}mlp_w2", wd, dense_mode)

            assert consumed == all_keys, f"Unconsumed checkpoint keys: {sorted(all_keys - consumed)}"
            info = writer.finalize()

    elapsed = time.perf_counter() - t0
    print(f"[PACK] Consumed all {len(consumed)}/{len(all_keys)} checkpoint tensors -> {info['path']}")
    print(
        f"[DONE] {info['total_file_bytes']:,} B ({info['total_file_bytes'] / (1024**2):.2f} MiB = "
        f"{info['total_file_bytes'] / (1024**3):.3f} GiB) | {info['num_tensors']} tensors | "
        f"manifest={info['manifest_len']:,} B | wall={elapsed:.2f}s"
    )
    print("\n[NORM STATS] Unshifted RMSNorm weights (use_gemma_norm=false):")
    for nm, mn, lo, hi in norm_stats:
        print(f"  {nm:24s} mean={mn:+.4f}  min={lo:+.4f}  max={hi:+.4f}")
    return {"info": info, "elapsed_s": elapsed, "norm_stats": norm_stats}


def verify_dflash2(model_dir: Path, pack_path: Path) -> None:
    t0 = time.perf_counter()
    st_path = model_dir / "model.safetensors"

    with safe_open(str(st_path), framework="pt", device="cpu") as sf, EP4PackReader(pack_path) as pack:
        meta = pack.meta
        assert pack.header["magic"] == "EP4W0001"
        assert pack.header["version"] == 1
        assert pack.rank == 0 and pack.world_size == 1
        assert meta["model"] == "Qwen4-35B-A3B-Dflash2"
        assert meta["use_gemma_norm"] is False
        assert meta["norm_shift_prefolded"] is False
        assert meta["gaudi_fp8_max"] == GAUDI_FP8_MAX
        dense_mode = str(meta["dense_mode"])
        num_layers = int(meta["num_hidden_layers"])

        # 1. Byte-level audit of EVERY FP8 tensor & EVERY s/s_int scale pair
        fp8_count = 0
        fp8_bytes = 0
        max_mag = 0
        scale_pairs = 0
        for e in pack.tensor_list:
            name = e["name"]
            if e["dtype"] == "f8_e4m3":
                arr = pack.numpy(name).reshape(-1)
                mm = int((arr & 0x7F).max())
                max_mag = max(max_mag, mm)
                assert mm < 0x78, f"Gaudi2 FP8 violation in {name}: max_mag=0x{mm:02x}"
                assert not np.any(arr == 0x80), f"Gaudi2 FP8 violation in {name}: found 0x80"
                fp8_count += 1
                fp8_bytes += arr.size
            elif name.endswith(".s_int"):
                s_name = name[:-4]
                assert np.array_equal(deinterleave_f32_scales(pack.numpy(name)), pack.numpy(s_name)), f"s_int mismatch: {name}"
                scale_pairs += 1

        checked_tensors: set[str] = set()
        worst_cs = 1.0
        worst_rr = 0.0

        def check_bf16_exact(pk_name: str, ref: torch.Tensor) -> None:
            ref_b = ref.to(torch.bfloat16).contiguous()
            pk = pack.tensor(pk_name)
            assert tuple(pk.shape) == tuple(ref_b.shape), (pk_name, pk.shape, ref_b.shape)
            assert torch.equal(pk.view(torch.int16), ref_b.view(torch.int16)), f"BF16 mismatch: {pk_name}"
            checked_tensors.add(pk_name)

        def check_norm_exact(pk_name: str, ck_name: str) -> None:
            ref = sf.get_tensor(ck_name).float().contiguous()
            pk = pack.tensor(pk_name)
            assert tuple(pk.shape) == tuple(ref.shape), (pk_name, pk.shape, ref.shape)
            assert torch.equal(pk, ref), f"Unshifted norm mismatch: {pk_name}"
            assert not torch.allclose(pk, 1.0 + ref), f"Norm {pk_name} unexpectedly shifted!"
            checked_tensors.add(pk_name)

        def check_dense(prefix: str, ref: torch.Tensor) -> None:
            nonlocal worst_cs, worst_rr
            if dense_mode in ("bf16", "both"):
                check_bf16_exact(f"{prefix}.bf16", ref)
            if dense_mode in ("fp8", "both"):
                w = pack.tensor(f"{prefix}.w")
                s = pack.tensor(f"{prefix}.s")
                assert tuple(w.shape) == tuple(ref.shape)
                assert tuple(s.shape) == (ref.shape[0],)
                deq = w.float() * s.unsqueeze(-1)
                cs = cos_sim(deq, ref)
                rr = rel_rmse(deq, ref)
                worst_cs = min(worst_cs, cs)
                worst_rr = max(worst_rr, rr)
                assert cs > 0.998 and rr < 0.06, f"FP8 dequant error on {prefix}: cos={cs:.6f}, rr={rr:.5f}"
                checked_tensors.update([f"{prefix}.w", f"{prefix}.s", f"{prefix}.s_int"])

        # Top-level
        check_dense("df.fc", sf.get_tensor("fc.weight"))
        check_norm_exact("df.hidden_norm", "hidden_norm.weight")
        check_norm_exact("df.norm", "norm.weight")
        check_bf16_exact("df.sel.hidden_proj.bf16", sf.get_tensor("candidate_selector.hidden_projection.weight"))
        check_bf16_exact("df.sel.pred_cb.bf16", sf.get_tensor("candidate_selector.predecessor_codebook"))
        check_bf16_exact("df.sel.succ_cb.bf16", sf.get_tensor("candidate_selector.successor_codebook"))

        # All 5 layers
        for i in range(num_layers):
            ck = f"layers.{i}."
            op = f"df.L{i}."
            check_norm_exact(f"{op}in_norm", f"{ck}input_layernorm.weight")
            check_norm_exact(f"{op}post_norm", f"{ck}post_attention_layernorm.weight")
            check_bf16_exact(f"{op}attn_conv.base.bf16", sf.get_tensor(f"{ck}attention_conv.base_kernel"))
            check_bf16_exact(f"{op}attn_conv.proj.bf16", sf.get_tensor(f"{ck}attention_conv.kernel_projection.weight"))
            check_bf16_exact(f"{op}mlp_conv.base.bf16", sf.get_tensor(f"{ck}mlp_conv.base_kernel"))
            check_bf16_exact(f"{op}mlp_conv.proj.bf16", sf.get_tensor(f"{ck}mlp_conv.kernel_projection.weight"))

            wq = sf.get_tensor(f"{ck}self_attn.q_proj.weight")
            wk = sf.get_tensor(f"{ck}self_attn.k_proj.weight")
            wv = sf.get_tensor(f"{ck}self_attn.v_proj.weight")
            check_dense(f"{op}q_proj", wq)
            check_dense(f"{op}kv_proj", torch.cat([wk, wv], dim=0))
            check_dense(f"{op}qkv_proj", torch.cat([wq, wk, wv], dim=0))
            check_norm_exact(f"{op}q_norm", f"{ck}self_attn.q_norm.weight")
            check_norm_exact(f"{op}k_norm", f"{ck}self_attn.k_norm.weight")
            check_dense(f"{op}o_proj", sf.get_tensor(f"{ck}self_attn.o_proj.weight"))

            wg = sf.get_tensor(f"{ck}mlp.gate_proj.weight")
            wu = sf.get_tensor(f"{ck}mlp.up_proj.weight")
            wd = sf.get_tensor(f"{ck}mlp.down_proj.weight")
            check_dense(f"{op}mlp_w13", torch.cat([wg, wu], dim=0))
            check_dense(f"{op}mlp_w2", wd)

        # Confirm EVERY tensor in the .ep4w pack was individually verified!
        all_pack_names = set(pack.names())
        assert checked_tensors == all_pack_names, f"Unverified pack tensors: {sorted(all_pack_names - checked_tensors)}"

    print(
        f"\n[VERIFY PASS] Checked ALL {len(checked_tensors)}/{len(all_pack_names)} pack tensors in "
        f"{time.perf_counter() - t0:.2f}s | {fp8_count} FP8 tensors ({fp8_bytes / (1024**2):.2f} MiB): "
        f"global max_mag=0x{max_mag:02x} (< 0x78), zero 0x80 bytes, {scale_pairs} s/s_int exact | "
        f"FP8 worst_cos={worst_cs:.6f}, worst_rel_rmse={worst_rr:.5f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU packer & verifier for Qwen4-35B-A3B-Dflash2 -> EP4W0001.")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN4_DF2_DIR", "./models/Qwen4-35B-A3B-Dflash2"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "packs" / "qwen4_dflash2.ep4w"))
    ap.add_argument("--dense-mode", choices=["bf16", "fp8", "both"], default="both")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)
    model_dir = Path(args.model_dir)
    out_path = Path(args.out)

    pack_dflash2(model_dir, out_path, dense_mode=args.dense_mode, workers=args.workers)
    if not args.no_verify:
        verify_dflash2(model_dir, out_path)


if __name__ == "__main__":
    main()
