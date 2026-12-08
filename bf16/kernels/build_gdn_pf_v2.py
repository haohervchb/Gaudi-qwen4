#!/usr/bin/env python3
"""Compile & ELF-verify Qwen4 GDN Prefill v2 (Chunkwise-128) Gaudi2 TPC-C kernels.

Outputs:
  - bf16/kernels/build/qwen4_gdn_pf_v2_conv_l2.o
  - bf16/kernels/build/qwen4_gdn_pf_v2_tril32.o
  - bf16/kernels/build/qwen4_gdn_pf_v2_pack_prep.o
  - bf16/kernels/build/qwen4_gdn_pf_v2_comb.o

Verifies: .text < 32 KiB, small_vlm == 0, march == 4 (gaudi2), main@0x0, UND == 0, -Wall -Werror.
"""
import os
import struct
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNELS_DIR = os.path.join(ROOT, "kernels")
OUT_DIR = os.path.join(KERNELS_DIR, "build")
INC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime")
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

TARGETS = [
    ("qwen4_gdn_pf_v2_ab_gcum.o",      "qwen4_gdn_pf_v2.c", ["-DQ4_GDNV2_MODE_MASK=0x10"]),
    ("qwen4_gdn_pf_v2_conv_l2_f32.o",  "qwen4_gdn_pf_v2.c", ["-DQ4_GDNV2_MODE_MASK=0x01", "-DQ4_GDNV2_USE_BF16=0"]),
    ("qwen4_gdn_pf_v2_conv_l2_bf16.o", "qwen4_gdn_pf_v2.c", ["-DQ4_GDNV2_MODE_MASK=0x01", "-DQ4_GDNV2_USE_BF16=1"]),
    ("qwen4_gdn_pf_v2_tril32.o",       "qwen4_gdn_pf_v2.c", ["-DQ4_GDNV2_MODE_MASK=0x02"]),
    ("qwen4_gdn_pf_v2_pack.o",         "qwen4_gdn_pf_v2.c", ["-DQ4_GDNV2_MODE_MASK=0x04"]),
    ("qwen4_gdn_pf_v2_prep_f32.o",     "qwen4_gdn_pf_v2.c", ["-DQ4_GDNV2_MODE_MASK=0x20", "-DQ4_GDNV2_USE_BF16=0"]),
    ("qwen4_gdn_pf_v2_prep_bf16.o",    "qwen4_gdn_pf_v2.c", ["-DQ4_GDNV2_MODE_MASK=0x20", "-DQ4_GDNV2_USE_BF16=1"]),
    ("qwen4_gdn_pf_v2_comb.o",         "qwen4_gdn_pf_v2.c", ["-DQ4_GDNV2_MODE_MASK=0x08"]),
]


def parse_elf_sections(path: str):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"\x7fELF", f"Not ELF: {path}"
    ei_class = data[4]
    if ei_class == 2:
        e_shoff, = struct.unpack_from("<Q", data, 40)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
        fmt = "<IIQQQQIIQQ"
    else:
        e_shoff, = struct.unpack_from("<I", data, 32)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 46)
        fmt = "<IIIIIIIIII"
    shdrs = [struct.unpack_from(fmt, data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    str_off, str_sz = shdrs[e_shstrndx][4], shdrs[e_shstrndx][5]
    strtab = data[str_off:str_off + str_sz]
    secs = {}
    for sh in shdrs:
        name_off = sh[0]
        end = strtab.find(b"\x00", name_off)
        name = strtab[name_off:end].decode("ascii", errors="replace")
        secs[name] = (sh[4], sh[5], sh[1])
    return data, secs, ei_class


def verify_elf(path: str):
    data, secs, _ = parse_elf_sections(path)
    assert ".text" in secs, f"Missing .text in {path}"
    text_sz = secs[".text"][1]
    assert 0 < text_sz < 32768, f".text size {text_sz} out of (0, 32768) in {path}"
    assert ".tpc_metadata" in secs, f"Missing .tpc_metadata in {path}"
    md_off, md_sz, _ = secs[".tpc_metadata"]
    md = data[md_off:md_off + md_sz]
    small_vlm = md[4] if len(md) > 4 else -1
    march = md[8] if len(md) > 8 else -1
    num_srfs = md[12] if len(md) > 12 else -1
    assert small_vlm == 0, f"Expected small_vlm == 0, got {small_vlm} in {path}"
    assert march == 4, f"Expected march == 4 (gaudi2), got {march} in {path}"
    out = subprocess.check_output(["readelf", "-Ws", path], text=True)
    found_main = False
    und_syms = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0].endswith(":"):
            val, shndx, sym_name = parts[1], parts[6], parts[7]
            if sym_name == "main":
                found_main = (int(val, 16) == 0)
            if shndx == "UND" and sym_name:
                und_syms.append(sym_name)
    assert found_main, f"main not found at 0x0 in {path}"
    assert len(und_syms) == 0, f"Undefined symbols in {path}: {und_syms}"
    return text_sz, small_vlm, march, num_srfs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for obj_name, src_name, extra in TARGETS:
        src = os.path.join(KERNELS_DIR, src_name)
        dst = os.path.join(OUT_DIR, obj_name)
        cmd = [
            TPC_CLANG, "-march=gaudi2", "-O2", "-Wall", "-Werror",
            f"-I{INC_DIR}", "-c", src, "-o", dst, *extra
        ]
        print("RUN:", " ".join(cmd))
        subprocess.check_call(cmd)
        text_sz, small_vlm, march, num_srfs = verify_elf(dst)
        print(f"  OK {obj_name}: .text={text_sz} B (< 32 KiB), small_vlm={small_vlm}, march={march}, srfs={num_srfs}, main@0x0, UND=0")


if __name__ == "__main__":
    main()
