#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and ELF-verify standalone Gaudi2 TPC-C kernels for Qwen4-35B-A3B DFlash2 (`df2_*.o`).

100% CPU-only compilation & ELF verification:
  - Compiler: /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Werror
  - Asserts `.text < 32768` bytes (strictly < 32 KiB L1I resident!) on EVERY `df2_*.o`
  - Asserts `small_vlm == 0` (`.tpc_metadata[4] == 0`, 100% LUT-free 80 KiB Large-VLM!) on EVERY `df2_*.o`
  - Asserts `march == 4` (Gaudi2), `main` at offset 0x0 in `.text`, and ZERO undefined symbols!
  - Never touches any existing `qwen4_*.o` or `manifest.json` in `kernels/build/`!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIRECT_KERNELS_INC = Path(__file__).resolve().parent.parent / "runtime"
BUILD_DIR = HERE / "build"
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"
MAX_TEXT_BYTES = 32768  # Strictly < 32 KiB per .o!

KERNEL_SPECS: list[tuple[str, str, list[str]]] = [
    ("df2_rmsnorm_1c",        "qwen4_dflash2_ops.c", ["-DDF2_OP=0"]),
    ("df2_grouped_conv",      "qwen4_dflash2_ops.c", ["-DDF2_OP=1"]),
    ("df2_qknorm_neox128_kv", "qwen4_dflash2_ops.c", ["-DDF2_OP=2"]),
    ("df2_flash_gqa_d128",    "qwen4_dflash2_ops.c", ["-DDF2_OP=3"]),
    ("df2_swiglu_6144",       "qwen4_dflash2_ops.c", ["-DDF2_OP=4"]),
    ("df2_vocab_top16",       "qwen4_dflash2_ops.c", ["-DDF2_OP=5"]),
    ("df2_conv_fin_res_norm", "qwen4_dflash2_ops.c", ["-DDF2_OP=6"]),
    ("df2_flash_gqa_split",   "qwen4_dflash2_ops.c", ["-DDF2_OP=7"]),
    ("df2_flash_gqa_merge",   "qwen4_dflash2_ops.c", ["-DDF2_OP=8"]),
    ("df2_mme_gather_d128",   "qwen4_dflash2_ops.c", ["-DDF2_OP=9"]),
    ("df2_mme_softmax_d128",  "qwen4_dflash2_ops.c", ["-DDF2_OP=10"]),
    ("df2_mme_finalize_d128", "qwen4_dflash2_ops.c", ["-DDF2_OP=11"]),
    ("df2_kp_conv_s0",        "qwen4_dflash2_ops.c", ["-DDF2_OP=12"]),
    ("df2_kp_s1",             "qwen4_dflash2_ops.c", ["-DDF2_OP=13"]),
    ("df2_qknorm_mme16",      "qwen4_dflash2_ops.c", ["-DDF2_OP=14"]),
    ("df2_ingest_knorm_5l",   "qwen4_dflash2_ops.c", ["-DDF2_OP=15"]),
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
        raise RuntimeError(f"{obj_path.name}: small_vlm={small_vlm} != 0 (violates LUT-free Large-VLM rule!)")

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
    ap = argparse.ArgumentParser(description="Compile & ELF-verify DFlash2 Gaudi2 TPC-C kernels.")
    ap.add_argument("--arch", default="gaudi2")
    ap.add_argument("--opt", default="-O2")
    ap.add_argument("--no-asm", action="store_true")
    args = ap.parse_args()

    if args.arch != "gaudi2":
        raise SystemExit(f"ERROR: Refusing non-gaudi2 arch '{args.arch}'")

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    # Only remove stale df2_*.o/.s — NEVER touch qwen4_*.o!
    for stale in BUILD_DIR.glob("df2_*.o"):
        stale.unlink()
    for stale in BUILD_DIR.glob("df2_*.s"):
        stale.unlink()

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
        cmd = [
            TPC_CLANG, f"-march={args.arch}", args.opt, "-Wall", "-Werror",
            f"-I{DIRECT_KERNELS_INC}", f"-I{HERE}", *extra,
        ]
        run_cmd([*cmd, "-c", str(src), "-o", str(obj)])
        if not args.no_asm:
            run_cmd([*cmd, "-S", str(src), "-o", str(asm)])
        meta = inspect_elf(obj)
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
    out_m = BUILD_DIR / "manifest_df2.json"
    out_m.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"\n[DONE] Compiled & ELF-verified {manifest['count']} DFlash2 Gaudi2 TPC kernels "
        f"(all .text < 32 KiB, all small_vlm == 0, total .text={total_text} B) -> {out_m}"
    )


if __name__ == "__main__":
    main()
