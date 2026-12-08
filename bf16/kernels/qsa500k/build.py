#!/usr/bin/env python3
"""Build and ELF-verify Zero-HBM-Score Streaming SRAM QSA 500K TPC kernels cleanly in kernels/build_qsa500k/."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_BASE = os.path.join(HERE, "qwen4_qsa_stream_500k.c")
SRC_FAST = os.path.join(HERE, "qwen4_qsa_stream_fast_500k.c")
SRC_REV  = os.path.join(HERE, "qwen4_qsa_rev_500k.c")
SRC_PF   = os.path.join(HERE, "qwen4_qsa_pf_500k.c")
SRC_C2L  = os.path.join(HERE, "qwen4_qsa_coarse2l_500k.c")
SRC_TM   = os.path.join(HERE, "qwen4_qsa_tilemax_500k.c")
OUT_DIR = os.path.join(os.path.dirname(HERE), "build_qsa500k")
os.makedirs(OUT_DIR, exist_ok=True)
INC  = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runtime")
CC   = "/opt/habanalabs/bin/tpc-clang"

TARGETS = [
    ("qsa500k_copy_q.o",                  SRC_BASE, ["-DQSA5K_OP=0"]),
    ("qsa500k_stream_tile_f32.o",         SRC_BASE, ["-DQSA5K_OP=1", "-DQSA5K_MODE=0"]),
    ("qsa500k_stream_tile_bf16_f32sum.o", SRC_BASE, ["-DQSA5K_OP=1", "-DQSA5K_MODE=1"]),
    ("qsa500k_stream_tile_bf16_pure.o",   SRC_BASE, ["-DQSA5K_OP=1", "-DQSA5K_MODE=2"]),
    ("qsa500k_finalize_pcie.o",           SRC_BASE, ["-DQSA5K_OP=2"]),
    ("qsa500k_filter_sqz_f32.o",          SRC_FAST, ["-DQSA5F_OP=0", "-DQSA5F_MODE=0"]),
    ("qsa500k_filter_sqz_bf16_f32sum.o",  SRC_FAST, ["-DQSA5F_OP=0", "-DQSA5F_MODE=1"]),
    ("qsa500k_filter_sqz_bf16_pure.o",    SRC_FAST, ["-DQSA5F_OP=0", "-DQSA5F_MODE=2"]),
    ("qsa500k_merge_surv_f32.o",          SRC_FAST, ["-DQSA5F_OP=1", "-DQSA5F_MODE=0"]),
    ("qsa500k_merge_surv_bf16_f32sum.o",  SRC_FAST, ["-DQSA5F_OP=1", "-DQSA5F_MODE=1"]),
    ("qsa500k_merge_surv_bf16_pure.o",    SRC_FAST, ["-DQSA5F_OP=1", "-DQSA5F_MODE=2"]),
    ("qsa500k_init_tile_f32.o",           SRC_FAST, ["-DQSA5F_OP=2", "-DQSA5F_MODE=0"]),
    ("qsa500k_init_tile_bf16_f32sum.o",   SRC_FAST, ["-DQSA5F_OP=2", "-DQSA5F_MODE=1"]),
    ("qsa500k_init_tile_bf16_pure.o",     SRC_FAST, ["-DQSA5F_OP=2", "-DQSA5F_MODE=2"]),
    ("qsa500k_rev_prescan_f32.o",         SRC_REV,  ["-DQSA5R_OP=0", "-DQSA5R_MODE=0"]),
    ("qsa500k_rev_prescan_bf16_f32sum.o", SRC_REV,  ["-DQSA5R_OP=0", "-DQSA5R_MODE=1"]),
    ("qsa500k_rev_prescan_bf16_pure.o",   SRC_REV,  ["-DQSA5R_OP=0", "-DQSA5R_MODE=2"]),
    ("qsa500k_rev_merge_f32.o",           SRC_REV,  ["-DQSA5R_OP=1", "-DQSA5R_MODE=0"]),
    ("qsa500k_rev_merge_bf16_f32sum.o",   SRC_REV,  ["-DQSA5R_OP=1", "-DQSA5R_MODE=1"]),
    ("qsa500k_rev_merge_bf16_pure.o",     SRC_REV,  ["-DQSA5R_OP=1", "-DQSA5R_MODE=2"]),
    ("qsa500k_pf_gather.o",               SRC_PF,   ["-DQSA5PF_OP=0"]),
    ("qsa500k_pf_gather_paged.o",         SRC_PF,   ["-DQSA5PF_OP=1"]),
    ("qsa500k_pf_fused_step.o",           SRC_PF,   ["-DQSA5PF_OP=2"]),
    ("qsa500k_pf_step8_core.o",           SRC_PF,   ["-DQSA5PF_OP=3"]),
    ("qsa500k_pf_step8_epi.o",            SRC_PF,   ["-DQSA5PF_OP=4"]),
    ("qsa500k_kblk_pool16.o",             SRC_C2L,  ["-DQSA5C_OP=0"]),
    ("qsa500k_coarse_reduce64.o",         SRC_C2L,  ["-DQSA5C_OP=1"]),
    ("qsa500k_coarse_top1024.o",          SRC_C2L,  ["-DQSA5C_OP=2"]),
    ("qsa500k_gather_fine16.o",           SRC_C2L,  ["-DQSA5C_OP=3"]),
    ("qsa500k_fine_top512_remap.o",       SRC_C2L,  ["-DQSA5C_OP=4"]),
    ("qsa500k_c2l_finalize.o",            SRC_C2L,  ["-DQSA5C_OP=5"]),
    ("qsa500k_fine_surv_top512.o",        SRC_C2L,  ["-DQSA5C_OP=6"]),
    ("qsa500k_tm_locmax.o",               SRC_TM,   ["-DQSA5TM_OP=0"]),
    ("qsa500k_tm_score_max.o",            SRC_TM,   ["-DQSA5TM_OP=1"]),
    ("qsa500k_tm_select.o",               SRC_TM,   ["-DQSA5TM_OP=2"]),
    ("qsa500k_tm_gather.o",               SRC_TM,   ["-DQSA5TM_OP=3"]),
    ("qsa500k_tm_gather_paged.o",         SRC_TM,   ["-DQSA5TM_OP=4"]),
    ("qsa500k_tm_causal_step8.o",         SRC_TM,   ["-DQSA5TM_OP=5"]),
    ("qsa500k_tm_causal_epi.o",           SRC_TM,   ["-DQSA5TM_OP=6"]),
]

ok = True
for name, src_path, defs in TARGETS:
    out_o = os.path.join(OUT_DIR, name)
    tmp_o = out_o + ".tmp"
    cmd = [CC, "-march=gaudi2", "-O2", "-Wall", "-Werror", f"-I{INC}", "-c", src_path, "-o", tmp_o] + defs
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if os.path.exists(tmp_o):
            os.remove(tmp_o)
        print(f"[FAIL] {name} compile failed:\n{r.stderr}")
        ok = False
        continue

    sec = subprocess.check_output(["readelf", "-SW", tmp_o], text=True)
    text_sz = -1
    for line in sec.splitlines():
        parts = line.replace("[ ", "[").split()
        if len(parts) >= 6 and parts[1] == ".text":
            text_sz = int(parts[5], 16)
            break

    meta = subprocess.check_output(["readelf", "-x", ".tpc_metadata", tmp_o], text=True)
    small_vlm = -1
    for line in meta.splitlines():
        if "0x00000000" in line:
            small_vlm = int(line.split()[2][0:2], 16)
            break

    und = subprocess.check_output(["nm", "-u", tmp_o], text=True).strip()
    n_und = 0 if not und else len(und.splitlines())

    status = "PASS" if (0 < text_sz < 32768 and small_vlm == 0 and n_und == 0) else "FAIL"
    if status == "PASS":
        os.replace(tmp_o, out_o)
    else:
        ok = False
        if os.path.exists(tmp_o):
            os.remove(tmp_o)
    print(f"[{status}] {name:34s} .text={text_sz:5d} B (<32768)  small_vlm={small_vlm}  UND={n_und}")
    if n_und > 0:
        print("  UND symbols:", und)

sys.exit(0 if ok else 1)
