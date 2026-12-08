#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and ELF-verify all standalone Gaudi2 TPC-C kernels for Qwen4-35B-A3B (BF16).

100% CPU-only compilation & ELF verification:
  - Compiler: /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Werror
  - Asserts `.text < 32768` bytes (strictly < 32 KiB L1I resident!) on EVERY `.o`
  - Asserts `small_vlm == 0` (`.tpc_metadata[4] == 0`, 100% LUT-free 80 KiB Large-VLM!) on EVERY `.o`
  - Asserts `march == 4` (Gaudi2), `main` at offset 0x0 in `.text`, and ZERO undefined symbols!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIRECT_KERNELS_INC = Path(__file__).resolve().parent.parent / "runtime"
BUILD_DIR = HERE / "build"
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"
MAX_TEXT_BYTES = 32768  # Strictly < 32 KiB per .o!

# Kernel build matrix: (output_name, source_file, extra_defines)
# Multi-mode kernels whose combined .text would exceed 28 KiB are split into focused L1I-resident ELFs.
KERNEL_SPECS: list[tuple[str, str, list[str]]] = [
    # 1. Hyper-Connection & MTP Pre-FC ops (7 modes -> 3 compact L1I-resident ELFs)
    ("qwen4_hc_norm_elem",    "qwen4_hc_ops.c",      ["-DQ4_HC_MODE_MASK=0x6b"]),  # Modes 0, 1, 3, 5, 6
    ("qwen4_hc_collapse",     "qwen4_hc_ops.c",      ["-DQ4_HC_MODE_MASK=0x04"]),  # Mode 2
    ("qwen4_hc_mtp_norms",    "qwen4_hc_ops.c",      ["-DQ4_HC_MODE_MASK=0x10"]),  # Mode 4
    # 2. Layer-1 PLE ops (Modes 0 & 1 combined)
    ("qwen4_ple_ops",         "qwen4_ple_ops.c",     []),
    # 3. GDN Depthwise Causal Conv1d + Decay Prep (Modes 0 & 1 combined)
    ("qwen4_gdn_conv",        "qwen4_gdn_conv.c",    []),
    # 4. GDN Decode & Multi-Token Speculative Verify (64 KiB Large-VLM)
    ("qwen4_gdn_decode",      "qwen4_gdn_decode.c",  []),
    # 5. GDN Chunkwise-64 Prefill Support Kernels (Modes 0..3 split for L1I residency)
    ("qwen4_gdn_pf_l2",       "qwen4_gdn_prefill.c", ["-DQ4_GPF_MODE_MASK=0x01"]), # Mode 0
    ("qwen4_gdn_pf_tril",     "qwen4_gdn_prefill.c", ["-DQ4_GPF_MODE_MASK=0x02"]), # Mode 1
    ("qwen4_gdn_pf_prep",     "qwen4_gdn_prefill.c", ["-DQ4_GPF_MODE_MASK=0x04"]), # Mode 2
    ("qwen4_gdn_pf_comb",     "qwen4_gdn_prefill.c", ["-DQ4_GPF_MODE_MASK=0x08"]), # Mode 3
    # 6. Full Attention QK-Norm/RoPE/KV-Scatter + QSA Weight-Free Indexer (Modes 0..2)
    ("qwen4_qsa_qknorm",      "qwen4_qsa_ops.c",     ["-DQ4_QSA_MODE_MASK=0x01"]), # Mode 0
    ("qwen4_qsa_idx",         "qwen4_qsa_ops.c",     ["-DQ4_QSA_MODE_MASK=0x02"]), # Mode 1
    ("qwen4_qsa_topk",        "qwen4_qsa_ops.c",     ["-DQ4_QSA_MODE_MASK=0x04"]), # Mode 2
    # 7. Full Attention D=256 FlashGQA Decode + Prefill Softmax + PV Finalize (Modes 0..4)
    ("qwen4_gqa_dec_direct",  "qwen4_flash_gqa.c",   ["-DQ4_FGQA_MODE_MASK=0x01"]),# Mode 0
    ("qwen4_gqa_dec_split",   "qwen4_flash_gqa.c",   ["-DQ4_FGQA_MODE_MASK=0x02"]),# Mode 1
    ("qwen4_gqa_dec_merge",   "qwen4_flash_gqa.c",   ["-DQ4_FGQA_MODE_MASK=0x04"]),# Mode 2
    ("qwen4_gqa_pf_softmax",  "qwen4_flash_gqa.c",   ["-DQ4_FGQA_MODE_MASK=0x08"]),# Mode 3
    ("qwen4_gqa_pf_pv_d256",  "qwen4_flash_gqa.c",   ["-DQ4_FGQA_MODE_MASK=0x10"]),# Mode 4
    # 8. Pure BF16 MoE Router/Planner (Mode 0) + Gather/SwiGLU/Scatter/SharedFinalize (Modes 1..4) + Batched (Modes 5..7)
    ("qwen4_moe_route",       "qwen4_moe_ops.c",     ["-DQ4_MOE_MODE_MASK=0x01"]), # Mode 0
    ("qwen4_moe_exec",        "qwen4_moe_ops.c",     ["-DQ4_MOE_MODE_MASK=0x1e"]), # Modes 1..4
    ("qwen4_moe_batched",     "qwen4_moe_ops.c",     ["-DQ4_MOE_MODE_MASK=0xe0"]), # Modes 5..7 (1-dispatch batched MoE!)
]


def run_cmd(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(f"[FAIL] {' '.join(cmd)}\n{r.stdout}{r.stderr}\n")
        raise SystemExit(r.returncode)
    return r.stdout + r.stderr


def inspect_elf(obj_path: Path) -> dict:
    sec_out = run_cmd(["readelf", "-S", "-W", str(obj_path)])
    text_size = None
    text_shndx = None
    for line in sec_out.splitlines():
        parts = line.replace("[ ", "[").split()
        if len(parts) >= 7 and parts[0].startswith("[") and parts[1] == ".text":
            text_shndx = parts[0].strip("[]")
            text_size = int(parts[5], 16)
            break
    if text_size is None or text_size <= 0:
        raise RuntimeError(f"{obj_path.name}: missing or empty .text section")
    if text_size >= MAX_TEXT_BYTES:
        raise RuntimeError(
            f"{obj_path.name}: .text size {text_size} B >= {MAX_TEXT_BYTES} B (32 KiB strict limit!)"
        )

    sym_out = run_cmd(["readelf", "-s", "-W", str(obj_path)])
    main_offset = None
    undef_syms: list[str] = []
    for line in sym_out.splitlines():
        parts = line.split()
        if len(parts) < 8 or not parts[0].endswith(":"):
            continue
        val_hex, _sz, stype, bind, _vis, ndx, name = parts[1:8]
        if ndx == "UND" and (stype != "NOTYPE" or name != ""):
            undef_syms.append(name)
        if name == "main" and bind == "GLOBAL" and stype == "FUNC":
            main_offset = int(val_hex, 16)
            if text_shndx is not None and ndx != text_shndx:
                raise RuntimeError(f"{obj_path.name}: main in section {ndx}, expected .text ({text_shndx})")
    if main_offset != 0:
        raise RuntimeError(f"{obj_path.name}: main offset={main_offset}, expected 0")
    if undef_syms:
        raise RuntimeError(f"{obj_path.name}: undefined symbols: {undef_syms}")

    meta_out = run_cmd(["readelf", "-x", ".tpc_metadata", str(obj_path)])
    meta_bytes = bytearray()
    for line in meta_out.splitlines():
        s = line.strip()
        if not s.startswith("0x"):
            continue
        for tok in s.split()[1:5]:
            if len(tok) in (2, 4, 6, 8) and all(c in "0123456789abcdefABCDEF" for c in tok):
                meta_bytes.extend(bytes.fromhex(tok))
    if len(meta_bytes) < 16:
        raise RuntimeError(f"{obj_path.name}: truncated .tpc_metadata ({len(meta_bytes)} bytes)")

    small_vlm = int(meta_bytes[4])
    march_code = int(meta_bytes[8])
    num_srfs = int(meta_bytes[12])

    if march_code != 4:
        raise RuntimeError(f"{obj_path.name}: march_code={march_code}, expected 4 (gaudi2)")
    if small_vlm != 0:
        raise RuntimeError(f"{obj_path.name}: small_vlm={small_vlm} != 0 (HW LUT used — violates LUT-free Large-VLM rule!)")

    return {
        "text_bytes": text_size,
        "main_offset": main_offset,
        "elf_bytes": obj_path.stat().st_size,
        "undef_symbols": 0,
        "march_code": march_code,
        "small_vlm": small_vlm,
        "num_srfs": num_srfs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile & ELF-verify Qwen4-35B-A3B Gaudi2 TPC-C kernels.")
    ap.add_argument("--arch", default="gaudi2")
    ap.add_argument("--opt", default="-O2")
    ap.add_argument("--no-asm", action="store_true")
    args = ap.parse_args()

    if args.arch != "gaudi2":
        raise SystemExit(f"ERROR: Refusing non-gaudi2 arch '{args.arch}' (strict Gaudi2 rule!)")

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()

    manifest: dict = {
        "compiler": TPC_CLANG,
        "arch": args.arch,
        "flags": [f"-march={args.arch}", args.opt, "-Wall", "-Werror"],
        "max_text_bytes": MAX_TEXT_BYTES,
        "kernels": {},
    }
    total_text = 0

    for name, src_name, extra in KERNEL_SPECS:
        src = HERE / src_name
        obj = BUILD_DIR / f"{name}.o"
        asm = BUILD_DIR / f"{name}.s"
        obj_tmp = BUILD_DIR / f".{name}.o.tmp.{pid}"
        asm_tmp = BUILD_DIR / f".{name}.s.tmp.{pid}"
        cmd = [
            TPC_CLANG, f"-march={args.arch}", args.opt, "-Wall", "-Werror",
            f"-I{DIRECT_KERNELS_INC}", f"-I{HERE}", *extra,
        ]
        try:
            run_cmd([*cmd, "-c", str(src), "-o", str(obj_tmp)])
            meta = inspect_elf(obj_tmp)
            if not args.no_asm:
                run_cmd([*cmd, "-S", str(src), "-o", str(asm_tmp)])
            os.replace(obj_tmp, obj)
            if not args.no_asm:
                os.replace(asm_tmp, asm)
        except BaseException:
            obj_tmp.unlink(missing_ok=True)
            asm_tmp.unlink(missing_ok=True)
            raise
        total_text += meta["text_bytes"]
        manifest["kernels"][name] = {
            "name": name,
            "src": src_name,
            "defines": extra,
            "obj": str(obj),
            **meta,
        }
        print(
            f"[OK] {name:24s} ({src_name:20s}) "
            f".text={meta['text_bytes']:5d} B ({meta['text_bytes']/1024:5.2f} KiB)  "
            f"main@0x{meta['main_offset']:x}  srfs={meta['num_srfs']:2d}  "
            f"small_vlm={meta['small_vlm']}  march={meta['march_code']}  UND={meta['undef_symbols']}"
        )

    manifest["count"] = len(manifest["kernels"])
    manifest["total_text_bytes"] = total_text
    out_m = BUILD_DIR / "manifest.json"
    out_m_tmp = BUILD_DIR / f".manifest.json.tmp.{pid}"
    try:
        out_m_tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(out_m_tmp, out_m)
    except BaseException:
        out_m_tmp.unlink(missing_ok=True)
        raise
    print(
        f"\n[DONE] Compiled & ELF-verified {manifest['count']} Qwen4-35B-A3B Gaudi2 TPC kernels "
        f"(all .text < 32 KiB, all small_vlm == 0, total .text={total_text} B) -> {out_m}"
    )


if __name__ == "__main__":
    main()
