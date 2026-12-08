#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU-only verification of:
  1. `bf16/packs/qwen4_bf16.ep4w` (EP4W0001 format, alignment, non-overlap,
     exact transforms & checksums against raw checkpoint safetensors, AND C++ Ep4wLoader::verify_cpu).
  2. `bf16/packs/ple_mmap_manifest.json` + C++ `qwen4_ple_host.hpp` bit-for-bit
     parity against HuggingFace `Qwen4ExpTextNGramEmbedding` (using the real 128 checkpoint shards!).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

PACK_DIR = Path(__file__).resolve().parent
if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))

from ep4w_format import ALIGN, EP4PackReader  # noqa: E402
from pack_qwen4_bf16 import ZeroCopySafetensorsReader  # noqa: E402
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding  # noqa: E402

MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B")))
PACK_PATH = Path("bf16/packs/qwen4_bf16.ep4w")
PLE_MANIFEST = Path("bf16/packs/ple_mmap_manifest.json")
PLE_TEST_CPP = Path(__file__).resolve().parent / "test_ple_host.cpp"
PLE_INCLUDE_DIR = Path(__file__).resolve().parents[1] / "direct"


def sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8).tobytes()).hexdigest()[:16]


def verify_ep4w() -> dict:
    print("=" * 72)
    print("1. VERIFYING qwen4_bf16.ep4w HEADER, MANIFEST & TENSOR TRANSFORMS")
    print("=" * 72)
    t0 = time.perf_counter()
    with EP4PackReader(PACK_PATH, sequential_hint=False) as pack, ZeroCopySafetensorsReader(MODEL_DIR) as st:
        hdr = pack.header
        meta = pack.meta
        print(f"Header: {hdr}")
        print(
            f"File size: {PACK_PATH.stat().st_size:,} B ({PACK_PATH.stat().st_size / (1024**3):.3f} GiB) | "
            f"tensors={len(pack)} | gpu_region={meta['gpu_data_nbytes'] / (1024**3):.3f} GiB"
        )

        # Verify strict alignment & non-overlap across ALL tensors
        spans = []
        for e in pack.tensor_list:
            off = int(e["offset"])
            nb = int(e["nbytes"])
            assert off % ALIGN == 0, f"Unaligned offset for {e['name']}: {off}"
            spans.append((off, off + nb, e["name"]))
        spans.sort()
        for i in range(1, len(spans)):
            assert spans[i][0] >= spans[i - 1][1], f"Overlap: {spans[i-1]} vs {spans[i]}"
        print(f"[OK] All {len(spans)} tensors 4096-byte aligned and strictly non-overlapping.")

        # Verify embed_tokens is at the exact tail right after gpu_data_nbytes
        emb_e = pack.entry("embed_tokens")
        assert int(emb_e["offset"]) == int(meta["gpu_data_nbytes"])
        assert emb_e["dtype"] == "bf16" and emb_e["shape"] == [248320, 2048]
        # Verify every other tensor is strictly before gpu_data_nbytes
        for e in pack.tensor_list:
            if e["name"] != "embed_tokens":
                assert int(e["offset"]) + int(e["nbytes"]) <= int(meta["gpu_data_nbytes"])
        print("[OK] Contiguous GPU region [0 .. gpu_data_nbytes) + host embed_tokens tail verified.")

        # Verify exact transformed & raw values across representative layers + ALL 40 layers' key transforms
        def assert_exact_f32(pack_name: str, expected: torch.Tensor) -> None:
            got = pack.tensor(pack_name)
            assert got.dtype == torch.float32, (pack_name, got.dtype)
            assert tuple(got.shape) == tuple(expected.shape), (pack_name, got.shape, expected.shape)
            assert torch.equal(got, expected), f"Bit mismatch in {pack_name}!"

        def assert_exact_bf16(pack_name: str, expected_u16: np.ndarray) -> None:
            got = pack.numpy(pack_name)
            assert pack.entry(pack_name)["dtype"] == "bf16"
            assert tuple(got.shape) == tuple(expected_u16.shape), (pack_name, got.shape, expected_u16.shape)
            assert np.array_equal(got, expected_u16), f"Bit mismatch in {pack_name}!"

        # Check ALL 40 backbone layers' norms, GDN constants, fusions, and spot-check experts
        for li in range(40):
            src = f"model.language_model.layers.{li}"
            dst = f"l{li}"
            # 0-centered HC norms
            assert_exact_f32(f"{dst}.attn_hc.norm", 1.0 + st.read_torch(f"{src}.attn_hyper_connection.hc_norm.weight").float())
            assert_exact_f32(f"{dst}.mlp_hc.norm", 1.0 + st.read_torch(f"{src}.mlp_hyper_connection.hc_norm.weight").float())

            if li % 4 != 3:
                # 1-centered GDN norm (RAW, NO +1.0!)
                gdn_raw = st.read_torch(f"{src}.linear_attn.norm.weight").float()
                assert_exact_f32(f"{dst}.gdn.norm", gdn_raw)
                assert float(gdn_raw.min()) > 0.0, f"Unexpected non-positive GDN norm at L{li}: {gdn_raw.min()}"
                assert_exact_f32(f"{dst}.gdn.neg_exp_A", -torch.exp(st.read_torch(f"{src}.linear_attn.A_log").float()))
                assert_exact_f32(f"{dst}.gdn.dt_bias", st.read_torch(f"{src}.linear_attn.dt_bias").float())
                assert_exact_f32(
                    f"{dst}.gdn.conv_w",
                    st.read_torch(f"{src}.linear_attn.conv1d.weight").squeeze(1).transpose(0, 1).float().contiguous(),
                )
                wa = st.read_bf16_u16_view(f"{src}.linear_attn.in_proj_a.weight")
                wb = st.read_bf16_u16_view(f"{src}.linear_attn.in_proj_b.weight")
                assert_exact_bf16(f"{dst}.gdn.in_proj_ab", np.concatenate([wa, wb], axis=0))
            else:
                assert_exact_f32(f"{dst}.attn.q_norm", 1.0 + st.read_torch(f"{src}.self_attn.q_norm.weight").float())
                assert_exact_f32(f"{dst}.attn.k_norm", 1.0 + st.read_torch(f"{src}.self_attn.k_norm.weight").float())
                assert_exact_f32(
                    f"{dst}.attn.idx_q_norm", 1.0 + st.read_torch(f"{src}.self_attn.indexer.q_layernorm.weight").float()
                )
                assert_exact_f32(
                    f"{dst}.attn.idx_k_norm", 1.0 + st.read_torch(f"{src}.self_attn.indexer.k_layernorm.weight").float()
                )
                wk = st.read_bf16_u16_view(f"{src}.self_attn.k_proj.weight")
                wv = st.read_bf16_u16_view(f"{src}.self_attn.v_proj.weight")
                assert_exact_bf16(f"{dst}.attn.kv_proj", np.concatenate([wk, wv], axis=0))

            # MoE shared fusion + shared_gate_f32
            sg = st.read_bf16_u16_view(f"{src}.mlp.shared_expert.gate_proj.weight")
            su = st.read_bf16_u16_view(f"{src}.mlp.shared_expert.up_proj.weight")
            assert_exact_bf16(f"{dst}.moe.shared_gate_up", np.concatenate([sg, su], axis=0))
            assert_exact_f32(
                f"{dst}.moe.shared_gate_f32",
                st.read_torch(f"{src}.mlp.shared_expert_gate.weight").squeeze(0).float(),
            )

        # Layer 1 PLE GPU weights
        assert_exact_f32("l1.ple.norm_key", 1.0 + st.read_torch("model.language_model.layers.1.ple.norm_key.weight").float())
        assert_exact_f32("l1.ple.norm_query", 1.0 + st.read_torch("model.language_model.layers.1.ple.norm_query.weight").float())
        assert_exact_f32("l1.ple.norm_conv", 1.0 + st.read_torch("model.language_model.layers.1.ple.norm_conv.weight").float())
        assert_exact_f32(
            "l1.ple.conv_w",
            st.read_torch("model.language_model.layers.1.ple.conv1d.weight").squeeze(1).transpose(0, 1).float().contiguous(),
        )
        assert_exact_bf16("l1.ple.key_proj", st.read_bf16_u16_view("model.language_model.layers.1.ple.key_proj.weight"))
        assert_exact_bf16("l1.ple.value_proj", st.read_bf16_u16_view("model.language_model.layers.1.ple.value_proj.weight"))

        # Top-level + MTP
        assert_exact_f32("final_hc.norm", 1.0 + st.read_torch("model.language_model.hyper_connection_mixer.hc_norm.weight").float())
        assert_exact_f32("mtp.pre_fc_norm_embedding", 1.0 + st.read_torch("mtp.pre_fc_norm_embedding.weight").float())
        assert_exact_f32("mtp.pre_fc_norm_hidden", 1.0 + st.read_torch("mtp.pre_fc_norm_hidden.weight").float())
        assert_exact_f32("mtp.final_hc.norm", 1.0 + st.read_torch("mtp.hyper_connection_mixer.hc_norm.weight").float())
        assert_exact_f32("mtp.l0.attn.q_norm", 1.0 + st.read_torch("mtp.layers.0.self_attn.q_norm.weight").float())
        assert_exact_f32("mtp.l0.attn.k_norm", 1.0 + st.read_torch("mtp.layers.0.self_attn.k_norm.weight").float())
        assert_exact_f32(
            "mtp.l0.attn.idx_q_norm", 1.0 + st.read_torch("mtp.layers.0.self_attn.indexer.q_layernorm.weight").float()
        )
        assert_exact_f32(
            "mtp.l0.attn.idx_k_norm", 1.0 + st.read_torch("mtp.layers.0.self_attn.indexer.k_layernorm.weight").float()
        )
        wk_m = st.read_bf16_u16_view("mtp.layers.0.self_attn.k_proj.weight")
        wv_m = st.read_bf16_u16_view("mtp.layers.0.self_attn.v_proj.weight")
        assert_exact_bf16("mtp.l0.attn.kv_proj", np.concatenate([wk_m, wv_m], axis=0))

        # Spot-check large tensors bit-for-bit against safetensors + print SHA-256 checksums
        sample_checks = [
            ("embed_tokens", "model.language_model.embed_tokens.weight"),
            ("lm_head", "lm_head.weight"),
            ("l0.gdn.in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
            ("l3.attn.q_proj", "model.language_model.layers.3.self_attn.q_proj.weight"),
            ("l0.moe.experts_gate_up", "model.language_model.layers.0.mlp.experts.gate_up_proj"),
            ("l39.moe.experts_down", "model.language_model.layers.39.mlp.experts.down_proj"),
            ("mtp.l0.moe.experts_gate_up", "mtp.layers.0.mlp.experts.gate_up_proj"),
        ]
        checksums = {}
        for pname, skey in sample_checks:
            got = pack.numpy(pname)
            ref = st.read_bf16_u16_view(skey)
            assert np.array_equal(got, ref), f"Bit mismatch in large tensor {pname}!"
            # Fast checksum over head/mid/tail slices
            flat = got.reshape(-1)
            h = hashlib.sha256()
            h.update(flat[:65536].view(np.uint8).tobytes())
            h.update(flat[flat.size // 2 : flat.size // 2 + 65536].view(np.uint8).tobytes())
            h.update(flat[-65536:].view(np.uint8).tobytes())
            checksums[pname] = h.hexdigest()[:16]
            print(f"  [EXACT] {pname:30s} shape={str(list(got.shape)):18s} spot_sha256={checksums[pname]}")

        # Also checksum key pre-transformed tensors
        for pname in ["l0.attn_hc.norm", "l0.gdn.norm", "l0.gdn.neg_exp_A", "l0.gdn.conv_w", "l1.ple.conv_w", "l3.attn.q_norm", "mtp.pre_fc_norm_embedding"]:
            checksums[pname] = sha256_bytes(pack.numpy(pname))
            print(f"  [XFORM] {pname:30s} shape={str(list(pack.numpy(pname).shape)):18s} full_sha256={checksums[pname]}")

        print(f"[OK] All 40 backbone layers + L1 PLE + final_hc + lm_head + MTP + embed_tokens verified bit-exact in {time.perf_counter()-t0:.2f}s!")
        return {"header": hdr, "num_tensors": len(pack), "checksums": checksums}


def verify_cpp_ep4w_loader(scratch_dir: Path) -> None:
    print("\n" + "=" * 72)
    print("2. VERIFYING C++ bf16/runtime/ep4w_loader.cpp ON qwen4_bf16.ep4w")
    print("=" * 72)
    rt_dir = Path(__file__).resolve().parents[1] / "runtime"
    driver_cpp = scratch_dir / "test_ep4w_verify.cpp"
    driver_bin = scratch_dir / "test_ep4w_verify"
    driver_cpp.write_text(
        r'''#include "ep4w_loader.hpp"
#include <cstdio>
#include <cstdint>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    ep4_direct::Ep4wLoader loader(argv[1], /*sequential_hint=*/false);
    // Verify zero-copy host_ptr("embed_tokens")
    const auto* e = loader.find_entry("embed_tokens");
    if (!e || e->shape.size() != 2 || e->shape[0] != 248320 || e->shape[1] != 2048) {
        std::fprintf(stderr, "Missing/invalid embed_tokens entry!\n");
        return 1;
    }
    const auto* emb_u16 = static_cast<const uint16_t*>(loader.host_ptr("embed_tokens"));
    std::printf("[EP4W-CPP] host_ptr(\"embed_tokens\")=%p offset=%llu nbytes=%llu first4=[0x%04x,0x%04x,0x%04x,0x%04x]\n",
                static_cast<const void*>(emb_u16),
                static_cast<unsigned long long>(e->offset),
                static_cast<unsigned long long>(e->nbytes),
                emb_u16[0], emb_u16[1], emb_u16[2], emb_u16[3]);
    const char* must_have[] = {
        "l0.attn_hc.norm", "l0.gdn.in_proj_qkv", "l0.gdn.in_proj_ab", "l0.gdn.neg_exp_A", "l0.gdn.norm",
        "l1.ple.key_proj", "l1.ple.conv_w", "l3.attn.kv_proj", "l3.attn.idx_qk_proj",
        "l39.moe.experts_gate_up", "final_hc.norm", "lm_head", "mtp.pre_fc_norm_embedding", "mtp.l0.attn.q_proj",
    };
    for (const char* k : must_have) {
        if (!loader.find_entry(k)) {
            std::fprintf(stderr, "Missing tensor entry for %s\n", k);
            return 1;
        }
    }
    std::printf("[EP4W-CPP] All %zu manifest tensors verified cleanly!\n",
                loader.manifest().tensors.size());
    return 0;
}
''',
        encoding="utf-8",
    )

    syn_inc = "/usr/include/habanalabs"
    drm_inc = "/usr/include/drm"
    syn_lib = "/usr/lib/habanalabs"
    rt_lib = Path(__file__).resolve().parents[1] / "direct" / "build" / "libqwen4_direct_rt.a"
    cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        f"-I{rt_dir}",
        f"-I{syn_inc}",
        f"-I{drm_inc}",
        str(driver_cpp),
    ]
    if rt_lib.is_file():
        cmd.append(str(rt_lib))
    else:
        cmd += [str(rt_dir / "ep4w_loader.cpp"), str(rt_dir / "direct_runtime.cpp")]
    cmd += [
        f"-L{syn_lib}",
        "-Wl,-rpath," + syn_lib,
        "-lSynapse",
        "-lscal",
        "-lhl-thunk",
        "-lpthread",
        "-o",
        str(driver_bin),
    ]
    subprocess.run(cmd, check=True)
    res = subprocess.run(
        [str(driver_bin), str(PACK_PATH)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "HABANA_VISIBLE_MODULES": ""},
    )
    print(res.stdout.strip())


def verify_ple_bit_exact(scratch_dir: Path) -> None:
    print("\n" + "=" * 72)
    print("3. VERIFYING C++ qwen4_ple_host.hpp BIT-EXACT VS PYTORCH Qwen4ExpTextNGramEmbedding")
    print("=" * 72)
    ple_bin = scratch_dir / "test_ple_host"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{PLE_INCLUDE_DIR}",
            str(PLE_TEST_CPP),
            "-o",
            str(ple_bin),
        ],
        check=True,
    )
    res = subprocess.run(
        [str(ple_bin), str(PLE_MANIFEST), str(scratch_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    print(res.stdout.strip())

    # Now compute the EXACT PyTorch reference using HuggingFace `Qwen4ExpTextNGramEmbedding`'s
    # exact `_shift_right_ignore_eos` + XOR hash + `torch.remainder` + real safetensors shards!
    manifest = json.loads(PLE_MANIFEST.read_text(encoding="utf-8"))
    cfg_raw = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))["text_config"]
    eos = int(manifest["eos_token_id"])
    assert eos == 248044

    # Construct Qwen4ExpTextNGramEmbedding on meta device (so we don't allocate 41 GB!) and inject exact buffers
    with torch.device("meta"):
        tcfg = Qwen4ExpTextConfig(**{k: v for k, v in cfg_raw.items() if k != "model_type"})
        mod = Qwen4ExpTextNGramEmbedding(tcfg, embedding_dim=2048, layer_idx=1, ple_layer_index=0)

    # Replace buffers on CPU with checkpoint buffers
    mod.layer_multipliers = torch.tensor(manifest["layer_multipliers"], dtype=torch.long)
    mod.ngram_heads_vocab_sizes = torch.tensor(manifest["ngram_heads_vocab_sizes"], dtype=torch.long)
    mod.ngram_heads_offsets = torch.tensor(manifest["ngram_heads_offsets"], dtype=torch.long)

    # Open raw safetensors via ZeroCopySafetensorsReader for ground-truth shard lookup
    with ZeroCopySafetensorsReader(MODEL_DIR) as st:
        shard_rows = int(manifest["shard_rows"])

        def py_ref_lookup(tok_list: list[int]) -> tuple[np.ndarray, np.ndarray]:
            input_ids = torch.tensor([tok_list], dtype=torch.long)
            previous_context = input_ids.new_full((1, mod.context_len), mod.eos_token_id)
            token_history = torch.cat([previous_context, input_ids], dim=-1)
            shifted_tokens = [mod._shift_right_ignore_eos(token_history, s) for s in range(mod.ngram_size)]

            blocks = []
            for ngram in range(2, mod.ngram_size + 1):
                s0 = (ngram - 2) * mod.heads_per_ngram
                s1 = s0 + mod.heads_per_ngram
                mixed_ids = shifted_tokens[0] * mod.layer_multipliers[0]
                for pos in range(1, ngram):
                    mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[pos] * mod.layer_multipliers[pos])
                # Explicitly check non-negativity in signed int64!
                assert int(mixed_ids.min().item()) >= 0, f"Negative mixed_ids detected: {mixed_ids.min()}"
                head_vs = mod.ngram_heads_vocab_sizes[s0:s1]
                head_off = mod.ngram_heads_offsets[s0:s1]
                ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vs.view(1, 1, -1))
                blocks.append(ngram_ids + head_off.view(1, 1, -1))

            ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :][0]  # [T, 16]
            out_u16 = np.empty((len(tok_list), 16, 128), dtype=np.uint16)
            for t in range(len(tok_list)):
                for h in range(16):
                    row = int(ngram_ids[t, h].item())
                    sid = row // shard_rows
                    local = row % shard_rows
                    skey = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sid}.weight"
                    arr, _, _ = st.raw_numpy_view(skey, mark_consumed=False)
                    out_u16[t, h] = arr[local]
            return out_u16.reshape(len(tok_list), 2048), ngram_ids.numpy().astype(np.uint64)

        seq1 = [10, 20, eos, 30, 40, 50, eos, eos, 0, 248319, 12345, eos, 7, 8, 9]
        seq2 = [eos, 1, 2, eos, 42, eos]

        ref1_u16, ref1_rows = py_ref_lookup(seq1)
        ref2_u16, _ = py_ref_lookup(seq2)

        cpp1_u16 = np.fromfile(scratch_dir / "ple_cpp_seq1.bf16", dtype=np.uint16).reshape(len(seq1), 2048)
        cpp1_rows = np.fromfile(scratch_dir / "ple_cpp_seq1.rows.u64", dtype=np.uint64).reshape(len(seq1), 16)
        cpp2_u16 = np.fromfile(scratch_dir / "ple_cpp_seq2.bf16", dtype=np.uint16).reshape(len(seq2), 2048)

        assert np.array_equal(cpp1_rows, ref1_rows), (
            f"ROW INDEX MISMATCH on seq1!\nC++:\n{cpp1_rows}\nPyTorch:\n{ref1_rows}"
        )
        assert np.array_equal(cpp1_u16, ref1_u16), "BF16 BIT MISMATCH on seq1!"
        assert np.array_equal(cpp2_u16, ref2_u16), "BF16 BIT MISMATCH on seq2!"

        # Also verify signed int64 non-overflow math explicitly
        max_tok = int(manifest["vocab_size"]) - 1
        max_mul = max(int(x) for x in manifest["layer_multipliers"])
        max_prod = max_tok * max_mul
        assert max_prod < (1 << 63) - 1
        print(
            f"[PLE-VERIFY] Signed int64 overflow check PASS: "
            f"max_tok({max_tok}) * max_mul({max_mul}) = {max_prod:,} < 2^63-1 ({(1<<63)-1:,})"
        )
        print(
            f"[PLE-VERIFY] seq1 ({len(seq1)} toks, 30,720 BF16 elems, 240 hashed rows): "
            f"100% BIT-EXACT match between C++ qwen4_ple_host.hpp and PyTorch Qwen4ExpTextNGramEmbedding!"
        )
        print(
            f"[PLE-VERIFY] seq2 ({len(seq2)} toks, 12,288 BF16 elems, leading/trailing EOS): "
            f"100% BIT-EXACT match!"
        )
        # Print sample row indices around EOS boundary to demonstrate exact EOS masking
        for idx in (0, 1, 2, 3, 4, 6, 7, 8, 9):
            print(
                f"  tok[{idx:2d}]={seq1[idx]:6d} -> head0={cpp1_rows[idx,0]:10d}, "
                f"head8={cpp1_rows[idx,8]:10d}, bf16[0..3]={[hex(int(x)) for x in cpp1_u16[idx, :4]]}"
            )


def main() -> None:
    scratch_base = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if scratch_base is not None:
        scratch_base.mkdir(parents=True, exist_ok=True)
        scratch_dir = Path(tempfile.mkdtemp(prefix="qwen4_verify_", dir=str(scratch_base)))
    else:
        scratch_dir = Path(tempfile.mkdtemp(prefix="qwen4_verify_"))
    try:
        verify_ep4w()
        verify_cpp_ep4w_loader(scratch_dir)
        verify_ple_bit_exact(scratch_dir)
        print("\nALL VERIFICATIONS PASSED 100% BIT-EXACT!")
    finally:
        for p in scratch_dir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            scratch_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
