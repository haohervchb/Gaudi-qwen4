#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build standalone runtime TPC-C helper ELF (vocab argmax) into kernels/build/."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME_DIR = HERE.parent / "runtime"
BUILD_DIR = HERE / "build"
TPC_CLANG = os.environ.get("TPC_CLANG", "/opt/habanalabs/bin/tpc-clang")

SPECS = [
    ("direct_vocab_argmax.o", "direct_vocab_argmax.c", ["-O2", "-I", str(RUNTIME_DIR)]),
]


def main() -> int:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for out_name, src_name, extra in SPECS:
        src = RUNTIME_DIR / src_name
        dst = BUILD_DIR / out_name
        tmp = BUILD_DIR / (out_name + ".tmp")
        cmd = [TPC_CLANG, "-march=gaudi2", "-c", str(src), *extra, "-o", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(f"[FAIL] {' '.join(cmd)}\n{r.stdout}{r.stderr}\n")
            return r.returncode
        tmp.replace(dst)
        print(f"  [OK] {dst.name} ({dst.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
