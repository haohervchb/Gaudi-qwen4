#!/usr/bin/env python3
"""Build & strictly verify Warroom Wave 2 Gaudi2 TPC ELFs
into bf16/kernels/build_warroom_w2/.

NEVER modifies build/, build_moe_turbo/, build_hc_route_turbo/, build_turbo_v2/,
build_warroom_p3/, build_warroom_p3_turbo/, build_paged64/, build_paged512k/!
Verifies ALL ELFs: small_vlm == 0, .text < 32,768 B, march == 4, exact SRF count,
main@0x0, UND == 0, -Wall -Werror, atomic rename.
"""
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INC_EP4 = Path(__file__).resolve().parent.parent / "runtime"
OUT_DIR = ROOT / "build_warroom_w2"
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

TARGETS = [
    # (output_name, source_file, extra_flags, exp_small_vlm, exp_srfs, max_text_bytes)
    ("qwen4_ple_ops.o",       "qwen4_ple_ops_w2.c",    [],                          0, 3, 32768),
    ("qwen4_hc_fuse_pf_v3.o", "qwen4_hc_fuse_pf_w2.c", [],                          0, 2, 32768),
    ("qwen4_hc_norm_elem.o",  "qwen4_hc_ops_w2.c",     ["-DQ4_HC_MODE_MASK=0x6b"],  0, 2, 32768),
    ("qwen4_hc_collapse.o",   "qwen4_hc_ops_w2.c",     ["-DQ4_HC_MODE_MASK=0x04"],  0, 2, 32768),
    ("qwen4_moe_route.o",     "qwen4_moe_route_w2.c",  [],                          0, 4, 32768),
    ("qwen4_moe_exec.o",      "qwen4_moe_w2.c",        ["-DQ4_MOE_MODE_MASK=0x1e"], 0, 4, 32768),
    ("qwen4_moe_batched.o",   "qwen4_moe_w2.c",        ["-DQ4_MOE_MODE_MASK=0xe0"], 0, 4, 32768),
    ("qwen4_gdn_pf_v3_conv_l2.o",   "qwen4_gdn_pf_v3_w2.c", ["-DQ4_GDNV3_MODE_MASK=0x01"], 0, 4, 32768),
    ("qwen4_gdn_pf_v3_tril32.o",    "qwen4_gdn_pf_v3_w2.c", ["-DQ4_GDNV3_MODE_MASK=0x02"], 0, 4, 32768),
    ("qwen4_gdn_pf_v3_pack_prep.o", "qwen4_gdn_pf_v3_w2.c", ["-DQ4_GDNV3_MODE_MASK=0x24"], 0, 4, 32768),
    ("qwen4_gdn_pf_v3_comb.o",      "qwen4_gdn_pf_v3_w2.c", ["-DQ4_GDNV3_MODE_MASK=0x08"], 0, 4, 32768),
    ("qwen4_gdn_pf_v3_ab_gcum.o",   "qwen4_gdn_pf_v3_w2.c", ["-DQ4_GDNV3_MODE_MASK=0x10"], 0, 4, 32768),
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
        m = re.match(r"\s*0x[0-9a-fA-F]+\s+([0-9a-fA-F ]{1,36})", line)
        if m:
            for tok in m.group(1).split():
                if len(tok) == 8 and all(c in "0123456789abcdefABCDEF" for c in tok):
                    md.extend(bytes.fromhex(tok))
                elif len(tok) in (2, 4, 6) and all(c in "0123456789abcdefABCDEF" for c in tok):
                    md.extend(bytes.fromhex(tok))
    assert len(md) >= 16, f"Short .tpc_metadata ({len(md)}B) in {path}"
    svlm, march, srfs = md[4], md[8], md[12]
    assert march == 4, f"march={march} != 4 in {path}"
    assert svlm == exp_svlm, f"small_vlm={svlm} != {exp_svlm} in {path}"
    assert srfs == exp_srfs, f"srfs={srfs} != {exp_srfs} in {path}"

    sym_out = subprocess.check_output(["readelf", "-sW", str(path)], text=True)
    has_main = False
    und_cnt = 0
    for line in sym_out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0].endswith(":"):
            val, ndx, name = parts[1], parts[6], parts[7]
            if name == "main" and int(val, 16) == 0:
                has_main = True
            if ndx == "UND" and parts[4] != "LOCAL":
                und_cnt += 1
    assert has_main, f"main@0x0 missing in {path}"
    assert und_cnt == 0, f"UND={und_cnt} != 0 in {path}"
    return text_sz, march, svlm, srfs


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for out_name, src_name, extra, exp_svlm, exp_srfs, max_text in TARGETS:
        src = ROOT / src_name
        dst = OUT_DIR / out_name
        with tempfile.NamedTemporaryFile(dir=OUT_DIR, suffix=".o.tmp", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            cmd = [
                TPC_CLANG, "-march=gaudi2", "-O2", "-Wall", "-Werror",
                f"-I{INC_EP4}", f"-I{ROOT}",
                *extra,
                "-c", str(src), "-o", str(tmp_path),
            ]
            subprocess.check_call(cmd)
            text_sz, march, svlm, srfs = verify_elf(tmp_path, exp_svlm, exp_srfs, max_text)
            os.replace(tmp_path, dst)
            print(f"[PASS] {out_name:24s} .text={text_sz:5d} B ({text_sz/1024:5.2f} KiB) "
                  f"march={march} small_vlm={svlm} srfs={srfs} main@0x0 UND=0")
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise


if __name__ == "__main__":
    main()
