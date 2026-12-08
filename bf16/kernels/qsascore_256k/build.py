#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build all 14 qsascore_256k QSA Top-512 TPC-C kernels into kernels/build_qsascore_256k/."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KDIR = HERE.parent
RUNTIME_DIR = KDIR.parent / "runtime"
OUT_DIR = KDIR / "build_qsascore_256k"
TPC_CLANG = os.environ.get("TPC_CLANG", "/opt/habanalabs/bin/tpc-clang")

MODES = [(0, "f32"), (1, "bf16_f32sum"), (2, "bf16_pure")]

TARGETS: list[tuple[str, list[str]]] = [
    ("qwen4_qsa_sram_to_pcie.o",   ["-DV7_STAGE=3"]),
    ("qwen4_qsa_merge_1024_512.o", ["-DV7_STAGE=5"]),
]
for mode_id, mname in MODES:
    TARGETS.append((f"qwen4_qsa_topk_v7_s0_{mname}.o",       ["-DV7_STAGE=0", f"-DV7_MODE={mode_id}"]))
    TARGETS.append((f"qwen4_qsa_topk_v7_s1_{mname}.o",       ["-DV7_STAGE=1", f"-DV7_MODE={mode_id}"]))
    TARGETS.append((f"qwen4_qsa_topk_v7_s2_{mname}.o",       ["-DV7_STAGE=2", f"-DV7_MODE={mode_id}"]))
    TARGETS.append((f"qwen4_qsa_topk_256k_chunk_{mname}.o",  ["-DV7_STAGE=4", f"-DV7_MODE={mode_id}"]))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = HERE / "qwen4_qsa_topk_256k.c"
    for out_name, defs in TARGETS:
        dst = OUT_DIR / out_name
        tmp = OUT_DIR / (out_name + ".tmp")
        cmd = [TPC_CLANG, "-march=gaudi2", "-O2", "-Wall", "-Werror", f"-I{RUNTIME_DIR}", *defs, "-c", str(src), "-o", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            if tmp.exists():
                tmp.unlink()
            sys.stderr.write(f"[FAIL] {out_name}:\n{r.stdout}{r.stderr}\n")
            return r.returncode
        tmp.replace(dst)
        print(f"  [OK] {dst.name} ({dst.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
