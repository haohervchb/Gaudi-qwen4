#!/usr/bin/env python3
"""Compile & ELF-verify Qwen4 GQA Decode v2 (Block-64 Butterfly + 128-MAC/cycle BF16-Acc32 PV) Gaudi2 TPC-C kernels."""
import os
import struct
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNELS_DIR = os.path.join(ROOT, "kernels")
OUT_DIR = os.path.join(KERNELS_DIR, "build")
INC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime")
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

TARGETS = [
    ("qwen4_gqa_dec_v2_direct.o", "qwen4_gqa_dec_v2.c", ["-DQ4_GDEC2_MODE_MASK=0x01"]),
    ("qwen4_gqa_dec_v2_split.o",  "qwen4_gqa_dec_v2.c", ["-DQ4_GDEC2_MODE_MASK=0x02"]),
    ("qwen4_gqa_dec_v2_merge.o",  "qwen4_gqa_dec_v2.c", ["-DQ4_GDEC2_MODE_MASK=0x04"]),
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
    return data, secs


def verify_elf(path: str):
    data, secs = parse_elf_sections(path)
    text_sz = secs[".text"][1]
    assert 0 < text_sz < 32768, f".text size {text_sz} >= 32768 in {path}"
    md_off, md_sz, _ = secs[".tpc_metadata"]
    md = data[md_off:md_off + md_sz]
    small_vlm, march, num_srfs = md[4], md[8], md[12]
    assert small_vlm == 0, f"small_vlm={small_vlm} != 0 in {path}"
    assert march == 4, f"march={march} != 4 in {path}"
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
    assert found_main, f"main not at 0x0 in {path}"
    assert not und_syms, f"UND syms in {path}: {und_syms}"
    return text_sz, small_vlm, march, num_srfs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for out_name, src_name, extra in TARGETS:
        src = os.path.join(KERNELS_DIR, src_name)
        dst = os.path.join(OUT_DIR, out_name)
        cmd = [TPC_CLANG, "-march=gaudi2", "-O2", "-Wall", "-Werror",
               f"-I{INC_DIR}", "-c", src, "-o", dst] + extra
        print("RUN:", " ".join(cmd))
        subprocess.check_call(cmd)
        text_sz, small_vlm, march, num_srfs = verify_elf(dst)
        print(f"  OK {out_name}: .text={text_sz} B (< 32 KiB), small_vlm={small_vlm}, march={march}, srfs={num_srfs}, main@0x0, UND=0")


if __name__ == "__main__":
    main()
