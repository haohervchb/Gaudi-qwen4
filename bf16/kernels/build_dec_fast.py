#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build & ELF-verify the 4 decode-roofline pure-TPC Gaudi2 kernels (Card 1 War Room Sprint).

Compiles cleanly into bf16/kernels/build/ via atomic `.o.tmp -> .o` rename
WITHOUT touching any existing `.o` files or `manifest.json`:
  - qwen4_hc_dec_s1.o     (qwen4_hc_fused_dec.c, -DQ4_HCD_STAGE=1)
  - qwen4_hc_dec_s2.o     (qwen4_hc_fused_dec.c, -DQ4_HCD_STAGE=2)
  - qwen4_vmoe_bf16_up.o  (qwen4_moe_tpc_gemv.c, -DQ4_VMOE_STAGE=1)
  - qwen4_vmoe_bf16_dn.o  (qwen4_moe_tpc_gemv.c, -DQ4_VMOE_STAGE=2)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIRECT_KERNELS_INC = Path(__file__).resolve().parent.parent / "runtime"
BUILD_DIR = HERE / "build"
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"
MAX_TEXT_BYTES = 32768

SPECS: list[tuple[str, str, list[str]]] = [
    ("qwen4_hc_dec_s1",    "qwen4_hc_fused_dec.c", ["-DQ4_HCD_STAGE=1"]),
    ("qwen4_hc_dec_s2",    "qwen4_hc_fused_dec.c", ["-DQ4_HCD_STAGE=2"]),
    ("qwen4_vmoe_bf16_up", "qwen4_moe_tpc_gemv.c", ["-DQ4_VMOE_STAGE=1"]),
    ("qwen4_vmoe_bf16_dn", "qwen4_moe_tpc_gemv.c", ["-DQ4_VMOE_STAGE=2"]),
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
        raise RuntimeError(f"{obj_path.name}: missing .text")
    if text_size >= MAX_TEXT_BYTES:
        raise RuntimeError(f"{obj_path.name}: .text={text_size} B >= 32 KiB L1I limit!")

    sym_out = run_cmd(["readelf", "-s", "-W", str(obj_path)])
    main_ok = False
    und_syms = []
    for line in sym_out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0].endswith(":"):
            val, ndx, name = parts[1], parts[6], parts[7]
            if ndx == "UND" and name != "":
                und_syms.append(name)
            if name == "main" and ndx == text_shndx and int(val, 16) == 0:
                main_ok = True
    if not main_ok:
        raise RuntimeError(f"{obj_path.name}: main not at 0x0 in .text")
    if und_syms:
        raise RuntimeError(f"{obj_path.name}: undefined symbols: {und_syms}")

    meta_out = run_cmd(["readelf", "-x", ".tpc_metadata", str(obj_path)])
    meta_bytes = bytearray()
    for line in meta_out.splitlines():
        s = line.strip()
        if s.startswith("0x"):
            toks = s.split()
            for tok in toks[1:5]:
                if len(tok) == 8 and all(c in "0123456789abcdefABCDEF" for c in tok):
                    meta_bytes.extend(bytes.fromhex(tok))
    if len(meta_bytes) < 16:
        raise RuntimeError(f"{obj_path.name}: short .tpc_metadata ({len(meta_bytes)} B)")
    small_vlm = meta_bytes[4]
    march = meta_bytes[8]
    srfs = meta_bytes[12]
    if small_vlm != 0:
        raise RuntimeError(f"{obj_path.name}: small_vlm={small_vlm} != 0 (must be LUT-free Large-VLM!)")
    if march != 4:
        raise RuntimeError(f"{obj_path.name}: march={march} != 4 (Gaudi2)")
    return {"text_bytes": text_size, "small_vlm": small_vlm, "march": march, "srfs": srfs}


def main() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for name, src, defs in SPECS:
        src_path = HERE / src
        out_path = BUILD_DIR / f"{name}.o"
        tmp_path = BUILD_DIR / f"{name}.o.tmp.{os.getpid()}"
        cmd = [
            TPC_CLANG, "-march=gaudi2", "-O2", "-Wall", "-Werror",
            f"-I{DIRECT_KERNELS_INC}", *defs, "-c", str(src_path), "-o", str(tmp_path),
        ]
        try:
            run_cmd(cmd)
            info = inspect_elf(tmp_path)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        print(
            f"[OK] {name:<20s} ({src:<21s}) .text={info['text_bytes']:5d} B "
            f"({info['text_bytes']/1024.0:5.2f} KiB)  main@0x0  srfs={info['srfs']:2d}  "
            f"small_vlm={info['small_vlm']}  march={info['march']}  UND=0"
        )


if __name__ == "__main__":
    main()
