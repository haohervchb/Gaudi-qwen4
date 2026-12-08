#!/usr/bin/env python3
"""Build & strictly verify Turbo HC + MoE Router Gaudi2 TPC ELFs into kernels/build_hc_route_turbo/.

Never modifies kernels/build/ or kernels/build_moe_turbo/!
Verifies: .text < 32,768 B, march == 4 (gaudi2), main@0x0, UND == 0, -Wall -Werror, atomic rename.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INC_EP4 = Path(__file__).resolve().parent.parent / "runtime"
OUT_DIR = ROOT / "build_hc_route_turbo"
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

TARGETS = [
    # (output_name, source_file, extra_flags, expected_small_vlm)
    ("qwen4_hc_collapse.o",  "qwen4_hc_ops_turbo.c",    ["-DQ4_HC_MODE_MASK=0x04"], 0),
    ("qwen4_hc_norm_elem.o", "qwen4_hc_ops_turbo.c",    ["-DQ4_HC_MODE_MASK=0x6b"], 0),
    ("qwen4_moe_route.o",    "qwen4_moe_route_turbo.c", [],                         0),
]

def verify_elf(path: Path, exp_small_vlm: int):
    # 1. Section headers -> .text size & .tpc_metadata
    sec_out = subprocess.check_output(["readelf", "-SW", str(path)], text=True)
    m_txt = re.search(r"\.text\s+PROGBITS\s+[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)", sec_out)
    assert m_txt, f"Missing .text in {path}"
    text_sz = int(m_txt.group(1), 16)
    assert 0 < text_sz < 32768, f".text={text_sz} >= 32768 in {path}"

    # 2. .tpc_metadata -> small_vlm (byte 4), march (byte 8), srfs (byte 12)
    hex_out = subprocess.check_output(["readelf", "-x", ".tpc_metadata", str(path)], text=True)
    md = bytearray()
    for line in hex_out.splitlines():
        m = re.match(r"\s*0x[0-9a-f]+\s+((?:[0-9a-f]{8}\s+){1,4})", line)
        if m:
            for w in m.group(1).split():
                md.extend(bytes.fromhex(w))
    assert len(md) >= 16, f"Short .tpc_metadata ({len(md)} B) in {path}"
    small_vlm, march, srfs = md[4], md[8], md[12]
    assert small_vlm == exp_small_vlm, f"small_vlm={small_vlm} != expected {exp_small_vlm} in {path}"
    assert march == 4, f"march={march} != 4 (gaudi2) in {path}"

    # 3. Symbols -> main@0x0 and UND == 0
    sym_out = subprocess.check_output(["readelf", "-sW", str(path)], text=True)
    main_ok = False
    und_cnt = 0
    for line in sym_out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0].endswith(":"):
            val, ndx, name = parts[1], parts[6], parts[7]
            if name == "main" and int(val, 16) == 0:
                main_ok = True
            if ndx == "UND" and parts[4] != "LOCAL":
                und_cnt += 1
    assert main_ok, f"main not at 0x0 in {path}"
    assert und_cnt == 0, f"Found {und_cnt} UND symbols in {path}"
    return text_sz, small_vlm, march, srfs

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    extra_user = sys.argv[1:]
    print(f"Building Turbo HC + MoE Router ELFs -> {OUT_DIR}/")
    for obj_name, src_name, flags, exp_svlm in TARGETS:
        src = ROOT / src_name
        dst = OUT_DIR / obj_name
        with tempfile.NamedTemporaryFile(dir=OUT_DIR, prefix=f".tmp_{obj_name}_", suffix=".o", delete=False) as tf:
            tmp = Path(tf.name)
        try:
            cmd = [
                TPC_CLANG, "-O2", "-march=gaudi2", "-Wall", "-Werror",
                f"-I{INC_EP4}", f"-I{ROOT}",
                *flags, *extra_user,
                "-c", str(src), "-o", str(tmp),
            ]
            subprocess.run(cmd, check=True)
            text_sz, svlm, march, srfs = verify_elf(tmp, exp_svlm)
            os.replace(tmp, dst)
            print(f"  [PASS] {obj_name:24s} .text={text_sz:5d} B ({text_sz/1024:5.2f} KiB)  "
                  f"small_vlm={svlm}  march={march}  srfs={srfs}  main@0x0  UND=0")
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise

if __name__ == "__main__":
    main()
