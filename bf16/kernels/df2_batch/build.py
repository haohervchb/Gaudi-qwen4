#!/usr/bin/env python3
"""Build and ELF-verify all 8 batched DFlash2 TPC kernels in kernels/build_df2_batch/."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(os.path.dirname(HERE), "build_df2_batch")
os.makedirs(DIR, exist_ok=True)
SRC = os.path.join(HERE, "qwen4_dflash2_batch_ops.c")
INC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runtime")
CC = "/opt/habanalabs/bin/tpc-clang"

OPS = [
    (0, "df2_batch_grouped_conv.o"),
    (1, "df2_batch_conv_fin_res_norm.o"),
    (2, "df2_batch_qknorm_rope.o"),
    (3, "df2_batch_attn_split.o"),
    (4, "df2_batch_attn_merge.o"),
    (5, "df2_batch_tap_gather.o"),
    (6, "df2_batch_ingest_knorm_5l.o"),
    (7, "df2_batch_vocab_top16.o"),
    (8, "df2_batch_mme_gather.o"),
    (9, "df2_batch_qknorm_mme.o"),
    (10, "df2_batch_mme_softmax.o"),
    (11, "df2_batch_mme_finalize.o"),
]

ok = True
for op_id, name in OPS:
    out_o = os.path.join(DIR, name)
    tmp_o = out_o + ".tmp"
    cmd = [CC, "-march=gaudi2", "-O2", "-Wall", "-Werror", f"-I{INC}",
           f"-DDF2B_OP={op_id}", "-c", SRC, "-o", tmp_o]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if os.path.exists(tmp_o):
            os.remove(tmp_o)
        print(f"[FAIL] {name} compile failed:\n{r.stderr}")
        ok = False
        continue

    # Check .text size < 32768 B
    sec = subprocess.check_output(["readelf", "-SW", tmp_o], text=True)
    text_sz = -1
    for line in sec.splitlines():
        line_c = line.replace("[ ", "[")
        parts = line_c.split()
        if len(parts) >= 6 and parts[1] == ".text":
            text_sz = int(parts[5], 16)
            break

    # Check small_vlm == 0 in .tpc_metadata byte[4]
    meta = subprocess.check_output(["readelf", "-x", ".tpc_metadata", tmp_o], text=True)
    small_vlm = -1
    for line in meta.splitlines():
        if "0x00000000" in line:
            toks = line.split()
            word1 = toks[2]  # bytes 4..7
            small_vlm = int(word1[0:2], 16)
            break

    # Check UND == 0
    und = subprocess.check_output(["nm", "-u", tmp_o], text=True).strip()
    n_und = 0 if not und else len(und.splitlines())

    status = "PASS" if (0 < text_sz < 32768 and small_vlm == 0 and n_und == 0) else "FAIL"
    if status == "PASS":
        os.replace(tmp_o, out_o)
    else:
        ok = False
        if os.path.exists(tmp_o):
            os.remove(tmp_o)
    print(f"[{status}] {name:32s} .text={text_sz:5d} B (<32768)  small_vlm={small_vlm}  UND={n_und}")
    if n_und > 0:
        print("  UND symbols:", und)

sys.exit(0 if ok else 1)
