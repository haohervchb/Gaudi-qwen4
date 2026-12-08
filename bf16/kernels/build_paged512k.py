#!/usr/bin/env python3
"""Build & strictly verify all 8 Dynamic Paged KV 512K (PAGE_SIZE=256, MAX_PAGES_PER_SEQ=2048 = 524,288 toks,
max_slots=64, B=1..64) Gaudi2 TPC ELFs into kernels/build_paged512k/.

NEVER modifies kernels/build/, build_paged64/, build_batch8/, build_turbo_v2/, build_qsapf_256k/, or build_warroom_gdn/!
Verifies ALL 8 ELFs: small_vlm == 0, .text < 32,768 B, march == 4 (gaudi2), exact SRF count,
main@0x0, UND == 0, -Wall -Werror, atomic rename.
"""
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INC_EP4 = Path(__file__).resolve().parent.parent / "runtime"
OUT_DIR = ROOT / "build_paged512k"
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

TARGETS = [
    # (output_name, source_file, extra_flags, exp_small_vlm, exp_srfs, max_text_bytes)
    ("qwen4_ple_batch.o",              "qwen4_ple_batch64.c",            [],                    0, 3, 32768),
    ("qwen4_gdn_batch_conv.o",         "qwen4_gdn_batch64.c",            ["-DQ4_GDNB_MODE=0"],  0, 3, 32768),
    ("qwen4_gdn_batch_dec.o",          "qwen4_gdn_batch64.c",            ["-DQ4_GDNB_MODE=1"],  0, 5, 32768),
    ("qwen4_attn_batch_merge.o",       "qwen4_attn_paged.c",             ["-DQ4_ATTNP_MODE=2"], 0, 4, 32768),
    ("qwen4_attn_paged_qkv.o",         "qwen4_attn_paged.c",             ["-DQ4_ATTNP_MODE=0"], 0, 4, 32768),
    ("qwen4_attn_paged_split.o",       "qwen4_attn_paged.c",             ["-DQ4_ATTNP_MODE=1"], 0, 4, 32768),
    ("qwen4_kblk_paged_gather.o",      "qwen4_kblk_paged_gather.c",      [],                    0, 3, 32768),
    ("qwen4_qsa_pf_gather_paged_v2.o", "qwen4_qsa_pf_gather_paged_v2.c", [],                    0, 6, 32768),
]


def verify_elf(path: Path, exp_svlm: int, exp_srfs: int, max_text: int):
    sec_out = subprocess.check_output(["readelf", "-SW", str(path)], text=True)
    m_txt = re.search(r"\.text\s+PROGBITS\s+[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)", sec_out)
    assert m_txt, f"Missing .text in {path}"
    text_sz = int(m_txt.group(1), 16)
    assert 0 < text_sz < max_text, f".text={text_sz} >= {max_text} in {path}"

    hex_out = subprocess.check_output(["readelf", "-x", ".tpc_metadata", str(path)], text=True)
    md = bytearray()
    for line in hex_out.splitlines():
        m = re.match(r"\s*0x[0-9a-f]+\s+((?:[0-9a-f]{8}\s+){1,4})", line)
        if m:
            for w in m.group(1).split():
                md.extend(bytes.fromhex(w))
    assert len(md) >= 16, f"Short .tpc_metadata ({len(md)} B) in {path}"
    small_vlm, march, srfs = md[4], md[8], md[12]
    assert small_vlm == exp_svlm, f"small_vlm={small_vlm} != {exp_svlm} in {path}"
    assert march == 4, f"march={march} != 4 (gaudi2) in {path}"
    assert srfs == exp_srfs, f"srfs={srfs} != {exp_srfs} in {path}"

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
    print(f"Building Dynamic Paged 512K (MAX_PAGES_PER_SEQ=2048, max_slots=64) ELFs -> {OUT_DIR}/")
    for obj_name, src_name, flags, exp_svlm, exp_srfs, max_text in TARGETS:
        src = ROOT / src_name
        dst = OUT_DIR / obj_name
        with tempfile.NamedTemporaryFile(dir=OUT_DIR, prefix=f".tmp_{obj_name}_", suffix=".o", delete=False) as tf:
            tmp = Path(tf.name)
        try:
            cmd = [
                TPC_CLANG, "-O2", "-march=gaudi2", "-Wall", "-Werror",
                f"-I{INC_EP4}", f"-I{ROOT}",
                *flags,
                "-c", str(src), "-o", str(tmp),
            ]
            subprocess.run(cmd, check=True)
            text_sz, svlm, march, srfs = verify_elf(tmp, exp_svlm, exp_srfs, max_text)
            os.replace(tmp, dst)
            print(f"  [PASS] {obj_name:30s} .text={text_sz:5d} B ({text_sz/1024:5.2f} KiB)  "
                  f"small_vlm={svlm}  march={march}  srfs={srfs}  main@0x0  UND=0")
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise


if __name__ == "__main__":
    main()
