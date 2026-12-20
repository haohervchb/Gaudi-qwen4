#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""100% CPU-only verifier for Qwen4-35B-A3B-FP8 `.ep4w` packs & flat Host-RAM PLE table.

Validates:
  1. EP4W0001 header, alignment, metadata JSON, and complete tensor schema/shapes/dtypes.
  2. Full byte-level Gaudi2 FP8 safety audit across EVERY `f8_e4m3` tensor:
     HARD-ASSERTS `(u8 & 0x7F).max() < 0x78` and zero `0x80` (-0.0 / FNUZ NaN) bytes.
  3. Exact bit-for-bit `deinterleave_f32_scales(s_int) == s` for every FP8 scale pair.
  4. Spot-checks packed tensors vs raw safetensors checkpoint:
     - Top-level embed/lm_head/final_hc
     - Pre-folded `1.0 + w` shifted RMSNorms AND unshifted `gdn.norm`
     - Exact QSA `[Q(4096), K(512), V(512), Gate(4096)]` de-interleaving equivalence
     - Exact GDN `qkvz`, `ab`, `conv1d` transpose, `-exp(A_log)`, `dt_bias`
     - Exact L1 PLE projections, shifted norms, `conv1d` transpose, and ngram metadata
     - Exact MoE `[E, K, N]` routed expert dequantization & GEMV equivalence vs OCP 128x128 raw
     - Exact MTP header & `mtp.L0` checks
  5. Flat Host-RAM PLE binary (`ple_ngram_fp8.bin`) + sidecar (`ple_ngram_meta.json`):
     - Exact size (20,480,458,752 B), LUT accuracy, and raw byte equality across shard boundaries.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ep4"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ep4.direct_pack_loader import (  # noqa: E402
    EP4PackReader,
    deinterleave_f32_scales,
)
from pack_qwen4_weights import (  # noqa: E402
    GAUDI_FP8_MAX,
    PLE_HEAD_DIM,
    PLE_LAYER_IDX,
    PLE_NUM_SHARDS,
    PLE_ROWS_PER_SHARD,
    PLE_TOTAL_BYTES,
    PLE_TOTAL_ROWS,
    StreamingSafetensorsReader,
)


def rel_rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = float(bf.norm().item())
    if denom == 0.0:
        return float((af - bf).norm().item())
    return float((af - bf).norm().item() / denom)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def dequant_ocp_block(w_ocp: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    N, K = w_ocp.shape
    wf = w_ocp.float()
    wf.view(N // 128, 128, K // 128, 128).mul_(scale_inv.float()[:, None, :, None])
    return wf


def audit_all_fp8_and_scales(pack: EP4PackReader) -> dict[str, int]:
    """Scan EVERY f8_e4m3 tensor in the pack for Gaudi2 safety and EVERY .s/.s_int pair."""
    t0 = time.perf_counter()
    fp8_tensors = 0
    fp8_bytes = 0
    global_max_mag = 0
    scale_pairs = 0

    chunk = 64 << 20
    for e in pack.tensor_list:
        name = e["name"]
        dt = e["dtype"]
        if dt == "f8_e4m3":
            arr = pack.numpy(name).reshape(-1)
            n = arr.size
            for i in range(0, n, chunk):
                sl = arr[i : i + chunk]
                mm = int((sl & 0x7F).max())
                if mm > global_max_mag:
                    global_max_mag = mm
                if mm >= 0x78:
                    raise AssertionError(f"Gaudi2 FP8 violation in {name}: max_mag=0x{mm:02x} >= 0x78")
                if np.any(sl == 0x80):
                    raise AssertionError(f"Gaudi2 FP8 violation in {name}: found 0x80 (-0.0 / NaN)")
            fp8_tensors += 1
            fp8_bytes += n
        elif name.endswith(".s_int"):
            s_name = name[:-4]  # strip "_int"
            assert pack.has(s_name), f"Missing linear scale {s_name} for {name}"
            s_lin = pack.numpy(s_name)
            s_int = pack.numpy(name)
            assert s_lin.shape == s_int.shape, (s_name, s_lin.shape, s_int.shape)
            recovered = deinterleave_f32_scales(s_int)
            if not np.array_equal(recovered, s_lin):
                raise AssertionError(f"s_int deinterleave mismatch for {name}")
            scale_pairs += 1

    print(
        f"[AUDIT] Checked {fp8_tensors} FP8 tensors ({fp8_bytes / (1024**3):.2f} GiB) in "
        f"{time.perf_counter() - t0:.2f}s -> global max_mag=0x{global_max_mag:02x} (< 0x78), "
        f"zero 0x80 bytes, {scale_pairs} s/s_int pairs exact!"
    )
    return {"fp8_tensors": fp8_tensors, "fp8_bytes": fp8_bytes, "max_mag": global_max_mag, "scale_pairs": scale_pairs}


def check_dense_proj(
    pack: EP4PackReader,
    prefix: str,
    ref_bf16: torch.Tensor,
    dense_mode: str,
    always_bf16: bool = False,
) -> None:
    ref_bf16 = ref_bf16.to(torch.bfloat16).contiguous()
    if always_bf16 or dense_mode in ("bf16", "both"):
        p_bf16 = pack.tensor(f"{prefix}.bf16")
        assert tuple(p_bf16.shape) == tuple(ref_bf16.shape), (prefix, p_bf16.shape, ref_bf16.shape)
        assert torch.equal(p_bf16.view(torch.int16), ref_bf16.view(torch.int16)), f"BF16 mismatch: {prefix}"
    if dense_mode in ("fp8", "both"):
        w = pack.tensor(f"{prefix}.w")
        s = pack.tensor(f"{prefix}.s")
        assert tuple(w.shape) == tuple(ref_bf16.shape), (prefix, w.shape, ref_bf16.shape)
        assert tuple(s.shape) == (ref_bf16.shape[0],), (prefix, s.shape)
        # Spot-check up to 2048 rows to keep lm_head check fast
        nr = min(ref_bf16.shape[0], 2048)
        deq = w[:nr].float() * s[:nr].unsqueeze(-1)
        ref_f = ref_bf16[:nr].float()
        cs = cos_sim(deq, ref_f)
        rr = rel_rmse(deq, ref_f)
        assert cs > 0.998 and rr < 0.06, f"FP8 dequant error too high on {prefix}: cos={cs:.6f}, rel_rmse={rr:.5f}"


def check_hc(
    pack: EP4PackReader,
    raw: StreamingSafetensorsReader,
    ck_prefix: str,
    out_prefix: str,
    dense_mode: str,
    has_inject: bool = True,
) -> None:
    norm_ref = 1.0 + raw.read_tensor(f"{ck_prefix}.hc_norm.weight").float()
    norm_pk = pack.tensor(f"{out_prefix}.norm")
    assert torch.equal(norm_pk, norm_ref), f"Norm +1 folding mismatch on {out_prefix}.norm"

    check_dense_proj(pack, f"{out_prefix}.down", raw.read_tensor(f"{ck_prefix}.input_mix_weight_down.weight"), dense_mode)
    check_dense_proj(pack, f"{out_prefix}.up", raw.read_tensor(f"{ck_prefix}.input_mix_weight_up.weight"), dense_mode)
    if has_inject:
        inj_ref = raw.read_tensor(f"{ck_prefix}.block_inject_weight.weight").to(torch.bfloat16)
        inj_pk = pack.tensor(f"{out_prefix}.inj.bf16")
        assert torch.equal(inj_pk.view(torch.int16), inj_ref.view(torch.int16)), f"HC inj mismatch: {out_prefix}"


def check_layer(
    pack: EP4PackReader,
    raw: StreamingSafetensorsReader,
    ck_prefix: str,
    out_prefix: str,
    layer_type: str,
    has_ple: bool,
    dense_mode: str,
    expert_samples: tuple[int, ...] = (0, 1, 127, 255),
) -> None:
    check_hc(pack, raw, f"{ck_prefix}attn_hyper_connection", f"{out_prefix}attn_hc", dense_mode, has_inject=True)
    check_hc(pack, raw, f"{ck_prefix}mlp_hyper_connection", f"{out_prefix}mlp_hc", dense_mode, has_inject=True)

    if has_ple:
        ck_ple = f"{ck_prefix}ple."
        op_ple = f"{out_prefix}ple."
        check_dense_proj(pack, f"{op_ple}key_proj", raw.read_tensor(f"{ck_ple}key_proj.weight"), dense_mode)
        check_dense_proj(pack, f"{op_ple}value_proj", raw.read_tensor(f"{ck_ple}value_proj.weight"), dense_mode)
        for nm in ("norm_key", "norm_query", "norm_conv"):
            assert torch.equal(pack.tensor(f"{op_ple}{nm}"), 1.0 + raw.read_tensor(f"{ck_ple}{nm}.weight").float())
        conv_raw = raw.read_tensor(f"{ck_ple}conv1d.weight").to(torch.bfloat16)  # [8192, 1, 4]
        conv_pk = pack.tensor(f"{op_ple}conv1d.bf16")  # [4, 8192]
        assert tuple(conv_pk.shape) == (4, 8192)
        assert torch.equal(conv_pk.view(torch.int16), conv_raw.squeeze(1).transpose(0, 1).contiguous().view(torch.int16))
        assert torch.equal(pack.tensor(f"{op_ple}layer_multipliers"), raw.read_tensor(f"{ck_ple}ple_embedding.layer_multipliers"))
        assert torch.equal(pack.tensor(f"{op_ple}ngram_vocab_sizes"), raw.read_tensor(f"{ck_ple}ple_embedding.ngram_heads_vocab_sizes"))
        assert torch.equal(pack.tensor(f"{op_ple}ngram_offsets"), raw.read_tensor(f"{ck_ple}ple_embedding.ngram_heads_offsets"))
        assert torch.equal(
            pack.tensor(f"{op_ple}ngram_scale"),
            raw.read_tensor(f"{ck_ple}ple_embedding.ngram_embedding.weight_scale").reshape(1).float(),
        )

    if layer_type == "linear_attention":
        ck_la = f"{ck_prefix}linear_attn."
        op_gdn = f"{out_prefix}gdn."
        w_qkvz = torch.cat(
            [raw.read_tensor(f"{ck_la}in_proj_qkv.weight"), raw.read_tensor(f"{ck_la}in_proj_z.weight")], dim=0
        )
        check_dense_proj(pack, f"{op_gdn}qkvz", w_qkvz, dense_mode)
        w_ab = torch.cat(
            [raw.read_tensor(f"{ck_la}in_proj_a.weight"), raw.read_tensor(f"{ck_la}in_proj_b.weight")], dim=0
        ).to(torch.bfloat16)
        assert torch.equal(pack.tensor(f"{op_gdn}ab.bf16").view(torch.int16), w_ab.view(torch.int16))

        conv_raw = raw.read_tensor(f"{ck_la}conv1d.weight").to(torch.bfloat16)
        conv_pk = pack.tensor(f"{op_gdn}conv1d.bf16")
        assert tuple(conv_pk.shape) == (4, 8192)
        assert torch.equal(conv_pk.view(torch.int16), conv_raw.squeeze(1).transpose(0, 1).contiguous().view(torch.int16))

        a_log = raw.read_tensor(f"{ck_la}A_log").float()
        assert torch.equal(pack.tensor(f"{op_gdn}neg_exp_A"), -torch.exp(a_log))
        assert torch.equal(pack.tensor(f"{op_gdn}dt_bias"), raw.read_tensor(f"{ck_la}dt_bias").float())

        # CRITICAL: GDN norm MUST BE UNSHIFTED (NOT +1!)
        gdn_norm_raw = raw.read_tensor(f"{ck_la}norm.weight").float()
        gdn_norm_pk = pack.tensor(f"{op_gdn}norm")
        assert torch.equal(gdn_norm_pk, gdn_norm_raw), f"{op_gdn}norm must be UNSHIFTED!"
        assert not torch.allclose(gdn_norm_pk, 1.0 + gdn_norm_raw)
        check_dense_proj(pack, f"{op_gdn}out", raw.read_tensor(f"{ck_la}out_proj.weight"), dense_mode)

    elif layer_type == "full_attention":
        ck_sa = f"{ck_prefix}self_attn."
        op_qsa = f"{out_prefix}qsa."
        w_q_raw = raw.read_tensor(f"{ck_sa}q_proj.weight")  # [8192, 2048]
        w_k_raw = raw.read_tensor(f"{ck_sa}k_proj.weight")  # [512, 2048]
        w_v_raw = raw.read_tensor(f"{ck_sa}v_proj.weight")  # [512, 2048]

        qg = w_q_raw.view(16, 2, 256, 2048)
        ref_qkvg = torch.cat([qg[:, 0].reshape(4096, 2048), w_k_raw, w_v_raw, qg[:, 1].reshape(4096, 2048)], dim=0)
        check_dense_proj(pack, f"{op_qsa}qkv", ref_qkvg, dense_mode)

        # Functional end-to-end equivalence test of Q/K/V/Gate de-interleaving
        if dense_mode in ("bf16", "both"):
            torch.manual_seed(42)
            x = torch.randn(4, 2048, dtype=torch.float32)
            # Raw HF Qwen3.5/Qwen4 forward semantics
            q_raw_out = x @ w_q_raw.float().T  # [4, 8192]
            q_ref, g_ref = torch.chunk(q_raw_out.view(4, 16, 512), 2, dim=-1)
            q_ref = q_ref.reshape(4, 4096)
            g_ref = g_ref.reshape(4, 4096)
            k_ref = x @ w_k_raw.float().T
            v_ref = x @ w_v_raw.float().T

            # Packed Q4096_K512_V512_G4096 forward semantics
            y_pk = x @ pack.tensor(f"{op_qsa}qkv.bf16").float().T
            q_pk, k_pk, v_pk, g_pk = torch.split(y_pk, [4096, 512, 512, 4096], dim=-1)
            assert torch.allclose(q_pk, q_ref, atol=1e-5, rtol=0), f"Q de-interleave mismatch in {op_qsa}"
            assert torch.allclose(k_pk, k_ref, atol=1e-5, rtol=0), f"K slice mismatch in {op_qsa}"
            assert torch.allclose(v_pk, v_ref, atol=1e-5, rtol=0), f"V slice mismatch in {op_qsa}"
            assert torch.allclose(g_pk, g_ref, atol=1e-5, rtol=0), f"Gate de-interleave mismatch in {op_qsa}"

        check_dense_proj(pack, f"{op_qsa}o", raw.read_tensor(f"{ck_sa}o_proj.weight"), dense_mode)
        assert torch.equal(pack.tensor(f"{op_qsa}q_norm"), 1.0 + raw.read_tensor(f"{ck_sa}q_norm.weight").float())
        assert torch.equal(pack.tensor(f"{op_qsa}k_norm"), 1.0 + raw.read_tensor(f"{ck_sa}k_norm.weight").float())
        assert torch.equal(
            pack.tensor(f"{op_qsa}idx_qk.bf16").view(torch.int16),
            raw.read_tensor(f"{ck_sa}indexer.index_qk_proj.weight").to(torch.bfloat16).view(torch.int16),
        )
        assert torch.equal(pack.tensor(f"{op_qsa}idx_q_norm"), 1.0 + raw.read_tensor(f"{ck_sa}indexer.q_layernorm.weight").float())
        assert torch.equal(pack.tensor(f"{op_qsa}idx_k_norm"), 1.0 + raw.read_tensor(f"{ck_sa}indexer.k_layernorm.weight").float())

    # MoE checks
    ck_mlp = f"{ck_prefix}mlp."
    op_moe = f"{out_prefix}moe."
    assert torch.equal(
        pack.tensor(f"{op_moe}router.bf16").view(torch.int16),
        raw.read_tensor(f"{ck_mlp}gate.weight").to(torch.bfloat16).view(torch.int16),
    )
    sh_w13_ref = torch.cat(
        [raw.read_tensor(f"{ck_mlp}shared_expert.gate_proj.weight"), raw.read_tensor(f"{ck_mlp}shared_expert.up_proj.weight")],
        dim=0,
    )
    check_dense_proj(pack, f"{op_moe}sh_w13", sh_w13_ref, dense_mode)
    check_dense_proj(pack, f"{op_moe}sh_w2", raw.read_tensor(f"{ck_mlp}shared_expert.down_proj.weight"), dense_mode)
    assert torch.equal(pack.tensor(f"{op_moe}sh_gate"), raw.read_tensor(f"{ck_mlp}shared_expert_gate.weight").reshape(2048).float())

    # Routed experts in [E, K, N] layout
    w13_pk = pack.tensor(f"{op_moe}w13.w")
    s13_pk = pack.tensor(f"{op_moe}w13.s")
    w2_pk = pack.tensor(f"{op_moe}w2.w")
    s2_pk = pack.tensor(f"{op_moe}w2.s")
    assert tuple(w13_pk.shape) == (256, 2048, 1024), tuple(w13_pk.shape)
    assert tuple(s13_pk.shape) == (256, 1024), tuple(s13_pk.shape)
    assert tuple(w2_pk.shape) == (256, 512, 2048), tuple(w2_pk.shape)
    assert tuple(s2_pk.shape) == (256, 2048), tuple(s2_pk.shape)

    torch.manual_seed(123)
    x_h = torch.randn(3, 2048, dtype=torch.float32)
    x_i = torch.randn(3, 512, dtype=torch.float32)

    worst_rr = 0.0
    worst_cs = 1.0
    for e in expert_samples:
        ep = f"{ck_mlp}experts.{e}."
        g_ref = dequant_ocp_block(raw.read_tensor(ep + "gate_proj.weight"), raw.read_tensor(ep + "gate_proj.weight_scale_inv"))
        u_ref = dequant_ocp_block(raw.read_tensor(ep + "up_proj.weight"), raw.read_tensor(ep + "up_proj.weight_scale_inv"))
        d_ref = dequant_ocp_block(raw.read_tensor(ep + "down_proj.weight"), raw.read_tensor(ep + "down_proj.weight_scale_inv"))
        w13_ref = torch.cat([g_ref, u_ref], dim=0)  # [1024, 2048]

        # Packed EKN dequant: [K, N] * s[None, N]
        w13_kn_deq = w13_pk[e].float() * s13_pk[e].unsqueeze(0)  # [2048, 1024]
        w2_kn_deq = w2_pk[e].float() * s2_pk[e].unsqueeze(0)     # [512, 2048]

        # Weight matrix parity (transpose [K, N] -> [N, K])
        for name_t, a, b in (
            (f"{op_moe}e{e}.w13", w13_kn_deq.T, w13_ref),
            (f"{op_moe}e{e}.w2", w2_kn_deq.T, d_ref),
        ):
            rr = rel_rmse(a, b)
            cs = cos_sim(a, b)
            worst_rr = max(worst_rr, rr)
            worst_cs = min(worst_cs, cs)
            assert cs > 0.998 and rr < 0.06, f"MoE expert dequant error {name_t}: cos={cs:.6f}, rel_rmse={rr:.5f}"

        # GEMV / GEMM parity directly with trans_b=False on [K, N]
        y13_pk = x_h @ w13_kn_deq
        y13_ref = x_h @ w13_ref.T
        assert cos_sim(y13_pk, y13_ref) > 0.998, f"MoE w13 GEMM mismatch {op_moe}e{e}"

        y2_pk = x_i @ w2_kn_deq
        y2_ref = x_i @ d_ref.T
        assert cos_sim(y2_pk, y2_ref) > 0.998, f"MoE w2 GEMM mismatch {op_moe}e{e}"

    print(
        f"[OK] {out_prefix:8s} ({layer_type:16s}{'+PLE' if has_ple else '    '}) verified "
        f"(experts={list(expert_samples)}, worst_cos={worst_cs:.6f}, worst_rel_rmse={worst_rr:.5f})"
    )


def verify_ple_table(raw: StreamingSafetensorsReader, ple_dir: Path) -> None:
    bin_path = ple_dir / "ple_ngram_fp8.bin"
    meta_path = ple_dir / "ple_ngram_meta.json"
    assert bin_path.is_file(), f"Missing {bin_path}"
    assert meta_path.is_file(), f"Missing {meta_path}"

    fsize = bin_path.stat().st_size
    assert fsize == PLE_TOTAL_BYTES, f"PLE bin size {fsize} != expected {PLE_TOTAL_BYTES}"

    # Verify strict JSON (parse_constant rejects NaN/Infinity!)
    def _reject_const(c: str) -> None:
        raise ValueError(f"Non-standard JSON constant {c!r} in {meta_path}")

    meta = json.loads(meta_path.read_text(), parse_constant=_reject_const)
    assert meta["total_rows"] == PLE_TOTAL_ROWS
    assert meta["head_dim"] == PLE_HEAD_DIM
    assert meta["total_bytes"] == PLE_TOTAL_BYTES
    assert meta["num_shards"] == PLE_NUM_SHARDS
    assert meta["rows_per_shard"] == PLE_ROWS_PER_SHARD

    ple_emb = f"model.language_model.layers.{PLE_LAYER_IDX}.ple.ple_embedding."
    assert meta["layer_multipliers"] == raw.read_tensor(ple_emb + "layer_multipliers").tolist()
    assert meta["ngram_heads_vocab_sizes"] == raw.read_tensor(ple_emb + "ngram_heads_vocab_sizes").tolist()
    assert meta["ngram_heads_offsets"] == raw.read_tensor(ple_emb + "ngram_heads_offsets").tolist()
    scale_ref = float(raw.read_tensor(ple_emb + "ngram_embedding.weight_scale").float().item())
    assert meta["weight_scale"] == scale_ref, (meta["weight_scale"], scale_ref)

    # Verify 256-entry LUTs
    lut_f32 = meta["lut_f32"]
    lut_bf16 = meta["lut_bf16_u16"]
    assert len(lut_f32) == 256 and len(lut_bf16) == 256
    all_u8 = torch.arange(256, dtype=torch.uint8)
    expected_f32 = all_u8.view(torch.float8_e4m3fn).float() * scale_ref
    expected_f32[0x7F] = 0.0
    expected_f32[0xFF] = 0.0
    expected_bf16 = expected_f32.to(torch.bfloat16).view(torch.uint16).tolist()
    for b in range(256):
        assert abs(lut_f32[b] - float(expected_f32[b].item())) <= 1e-12, f"LUT f32 mismatch at byte {b}"
        assert lut_bf16[b] == expected_bf16[b], f"LUT bf16 mismatch at byte {b}"

    # Spot-check exact byte offsets across shard boundaries
    shard_samples = [0, 1, 15, 31, 63, 64, 95, 126, 127]
    row_offsets = [0, 1, PLE_ROWS_PER_SHARD // 2, PLE_ROWS_PER_SHARD - 1]
    fd = os.open(str(bin_path), os.O_RDONLY)
    try:
        for s_idx in shard_samples:
            key = f"{ple_emb}ngram_embedding.shard_{s_idx}.weight"
            for r in row_offsets:
                raw_row = bytearray(PLE_HEAD_DIM)
                raw.read_into(key, memoryview(raw_row), byte_offset=r * PLE_HEAD_DIM)
                global_row = s_idx * PLE_ROWS_PER_SHARD + r
                flat_row = os.pread(fd, PLE_HEAD_DIM, global_row * PLE_HEAD_DIM)
                if bytes(raw_row) != flat_row:
                    raise AssertionError(f"PLE byte mismatch at shard {s_idx} row {r} (global_row={global_row})")
    finally:
        os.close(fd)

    print(
        f"[OK] Flat PLE table verified: {bin_path.name} ({fsize:,} B = {fsize / (1024**3):.2f} GiB), "
        f"strict JSON + 256-entry f32/bf16 LUT exact, {len(shard_samples) * len(row_offsets)} boundary rows bit-exact!"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU verifier for Qwen4-35B-A3B-FP8 .ep4w packs & flat PLE table.")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN4_MODEL_DIR", "./models/Qwen4-35B-A3B-FP8"))
    ap.add_argument("--pack", required=True, help="Path to .ep4w pack to verify")
    ap.add_argument("--ple-dir", default="", help="Optional dir containing ple_ngram_fp8.bin & ple_ngram_meta.json")
    ap.add_argument("--all-layers", action="store_true", help="Spot-check EVERY packed layer against raw safetensors")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    with StreamingSafetensorsReader(args.model_dir) as raw, EP4PackReader(args.pack) as pack:
        meta = pack.meta
        print(
            f"[VERIFY] {args.pack} | tensors={len(pack)} | data={pack.data_nbytes / (1024**3):.2f} GiB | "
            f"layers={len(meta['layers_packed'])} | mtp={meta['include_mtp']} | "
            f"dense_mode={meta['dense_mode']} | moe_layout={meta.get('moe_weight_layout')}"
        )

        # Header & metadata contract assertions
        assert pack.header["magic"] == "EP4W0001"
        assert pack.header["version"] == 1
        assert pack.rank == 0 and pack.world_size == 1
        assert meta["model"] == "Qwen4-35B-A3B-FP8"
        assert meta["qsa_qkvg_layout"] == "Q4096_K512_V512_G4096"
        assert meta["gdn_qkvz_layout"] == "Q2048_K2048_V4096_Z4096"
        assert meta["moe_weight_layout"] == "EKN"
        assert meta["norm_shift_prefolded"] is True
        assert meta["gaudi_fp8_max"] == GAUDI_FP8_MAX

        dense_mode = str(meta["dense_mode"])
        layers_packed: list[int] = list(meta["layers_packed"])
        layer_types: list[str] = list(meta["layer_types"])

        # 1. Full FP8 safety + s_int audit across ALL tensors in the pack
        audit_all_fp8_and_scales(pack)

        # 2. Top-level checks
        if pack.has("embed_tokens.bf16"):
            emb_ref = raw.read_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16)
            assert torch.equal(pack.tensor("embed_tokens.bf16").view(torch.int16), emb_ref.view(torch.int16))
            lm_ref = raw.read_tensor("lm_head.weight").to(torch.bfloat16)
            check_dense_proj(pack, "lm_head", lm_ref, dense_mode, always_bf16=True)
            del emb_ref, lm_ref
        check_hc(pack, raw, "model.language_model.hyper_connection_mixer", "final_hc", dense_mode, has_inject=False)
        print("[OK] Top-level weights (embed_tokens, lm_head, final_hc) verified!")

        # 3. Layer spot-checks
        if args.all_layers or len(layers_packed) <= 6:
            check_lis = layers_packed
        else:
            cand = [layers_packed[0], 1, 3, layers_packed[len(layers_packed) // 2], layers_packed[-2], layers_packed[-1]]
            check_lis = sorted({li for li in cand if li in layers_packed})

        for li in check_lis:
            check_layer(
                pack=pack,
                raw=raw,
                ck_prefix=f"model.language_model.layers.{li}.",
                out_prefix=f"L{li}.",
                layer_type=layer_types[li],
                has_ple=(li == PLE_LAYER_IDX),
                dense_mode=dense_mode,
            )

        # 4. MTP checks
        if meta["include_mtp"]:
            assert torch.equal(pack.tensor("mtp.pre_fc_norm_emb"), 1.0 + raw.read_tensor("mtp.pre_fc_norm_embedding.weight").float())
            assert torch.equal(pack.tensor("mtp.pre_fc_norm_hid"), 1.0 + raw.read_tensor("mtp.pre_fc_norm_hidden.weight").float())
            assert torch.equal(
                pack.tensor("mtp.fc_emb.bf16").view(torch.int16),
                raw.read_tensor("mtp.fc_embedding.weight").to(torch.bfloat16).view(torch.int16),
            )
            assert torch.equal(
                pack.tensor("mtp.fc_hid.bf16").view(torch.int16),
                raw.read_tensor("mtp.fc_hidden.weight").to(torch.bfloat16).view(torch.int16),
            )
            check_hc(pack, raw, "mtp.hyper_connection_mixer", "mtp.final_hc", dense_mode, has_inject=False)
            check_layer(
                pack=pack,
                raw=raw,
                ck_prefix="mtp.layers.0.",
                out_prefix="mtp.L0.",
                layer_type="full_attention",
                has_ple=False,
                dense_mode=dense_mode,
            )

        # 5. Optional PLE table check
        if args.ple_dir:
            verify_ple_table(raw, Path(args.ple_dir))

    print(f"[ALL VERIFIED PASS] Total verification time: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
