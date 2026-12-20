#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and ELF-verify all standalone Gaudi2 TPC-C kernels in `qwen4/kernels/` (100% CPU-only).

Builds:
  1. All canonical `qwen4_*.c` (plus L1I split variants in SPLIT_VARIANTS) -> `qwen4/kernels/build/*.o` + `manifest.json`
  2. By default (`--with-opt`, disable with `--no-opt`), all Phase-6 optimized `opt_*.c`
     (`opt_dec_*.c`, `opt_gdn_*.c`, `opt_qsa_*.c`, `opt_df_*.c`, `opt_idx_*.c`)
     -> `qwen4/kernels/build_opt/*.o` + `manifest.json`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FP8_ROOT = HERE.parent
DIRECT_KERNELS_INC = FP8_ROOT / "runtime"
BUILD_DIR = HERE / "build"
BUILD_OPT_DIR = HERE / "build_opt"
TPC_CLANG = os.environ.get("TPC_CLANG", "/opt/habanalabs/bin/tpc-clang")

MAX_TEXT_BYTES = 65536
L1I_WARN_BYTES = 32768
GAUDI2_MARCH_CODE = 4

# Sources that are ONLY compiled via SPLIT_VARIANTS (skipping bare default compile)
SPLIT_ONLY_SRCS: set[str] = {
    "qwen4_df_attn.c",
    "qwen4_df_swiglu_topk16.c",
}

# Split 32 KiB L1I-resident variants: (output_name, source_filename, extra_cflags)
SPLIT_VARIANTS: list[tuple[str, str, list[str]]] = [
    ("qwen4_df_attn_direct", "qwen4_df_attn.c", ["-DDF_ATTN_MODE=1"]),
    ("qwen4_df_attn_split",  "qwen4_df_attn.c", ["-DDF_ATTN_MODE=2"]),
    ("qwen4_df_attn_merge",  "qwen4_df_attn.c", ["-DDF_ATTN_MODE=4"]),
    ("qwen4_df_swiglu",      "qwen4_df_swiglu_topk16.c", ["-DDF_ST_MODE=1"]),
    ("qwen4_df_topk16",      "qwen4_df_swiglu_topk16.c", ["-DDF_ST_MODE=2"]),
]

# Split 32 KiB L1I-resident variants for `opt_*.c`
OPT_SPLIT_ONLY_SRCS: set[str] = {
    "opt_pf_v11_qsa_c2l.c",
    "opt_pf_v11_gdn_c256.c",
}
OPT_SPLIT_VARIANTS: list[tuple[str, str, list[str]]] = [
    ("opt_pf_v11_qsa_c2l_pool16",   "opt_pf_v11_qsa_c2l.c",   ["-DQ4C2L_OP=0"]),
    ("opt_pf_v11_qsa_c2l_creduce",  "opt_pf_v11_qsa_c2l.c",   ["-DQ4C2L_OP=1"]),
    ("opt_pf_v11_qsa_c2l_ctop",     "opt_pf_v11_qsa_c2l.c",   ["-DQ4C2L_OP=2"]),
    ("opt_pf_v11_qsa_c2l_gather16", "opt_pf_v11_qsa_c2l.c",   ["-DQ4C2L_OP=3"]),
    ("opt_pf_v11_qsa_c2l_tilemax",  "opt_pf_v11_qsa_c2l.c",   ["-DQ4C2L_OP=4"]),
    ("opt_pf_v11_qsa_c2l_select",   "opt_pf_v11_qsa_c2l.c",   ["-DQ4C2L_OP=5"]),
    ("opt_pf_v11_gdn_c256_ab",      "opt_pf_v11_gdn_c256.c",  ["-DQ4_GDNV3_MODE_MASK=0x10"]),
    ("opt_pf_v11_gdn_c256_conv",    "opt_pf_v11_gdn_c256.c",  ["-DQ4_GDNV3_MODE_MASK=0x01"]),
    ("opt_pf_v11_gdn_c256_tril32",  "opt_pf_v11_gdn_c256.c",  ["-DQ4_GDNV3_MODE_MASK=0x02"]),
    ("opt_pf_v11_gdn_c256_pack",    "opt_pf_v11_gdn_c256.c",  ["-DQ4_GDNV3_MODE_MASK=0x04"]),
    ("opt_pf_v11_gdn_c256_comb",    "opt_pf_v11_gdn_c256.c",  ["-DQ4_GDNV3_MODE_MASK=0x08"]),
]


def run_cmd(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(f"[FAIL] {' '.join(cmd)}\n{r.stdout}{r.stderr}\n")
        raise RuntimeError(f"Command failed (rc={r.returncode}): {' '.join(cmd)}")
    return r.stdout + r.stderr


def inspect_elf(obj_path: Path, expected_march: int | None = GAUDI2_MARCH_CODE) -> dict:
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
        raise RuntimeError(f"{obj_path.name}: missing or empty .text section")
    if text_size > MAX_TEXT_BYTES:
        raise RuntimeError(
            f"{obj_path.name}: .text size {text_size} exceeds 64 KiB ({MAX_TEXT_BYTES} B) hard limit"
        )

    sym_out = run_cmd(["readelf", "-s", "-W", str(obj_path)])
    main_offset = None
    undef_syms: list[str] = []
    for line in sym_out.splitlines():
        parts = line.split()
        if len(parts) < 8 or not parts[0].endswith(":"):
            continue
        val_hex, _sz, stype, bind, _vis, ndx, name = parts[1:8]
        if ndx == "UND" and (stype != "NOTYPE" or name != ""):
            undef_syms.append(name)
        if name == "main" and bind == "GLOBAL" and stype == "FUNC":
            main_offset = int(val_hex, 16)
            if text_shndx is not None and ndx != text_shndx:
                raise RuntimeError(
                    f"{obj_path.name}: main in section {ndx}, expected .text ({text_shndx})"
                )
    if main_offset != 0:
        raise RuntimeError(f"{obj_path.name}: main offset={main_offset}, expected 0x0")
    if undef_syms:
        raise RuntimeError(f"{obj_path.name}: undefined symbols: {undef_syms}")

    meta_out = run_cmd(["readelf", "-x", ".tpc_metadata", str(obj_path)])
    meta_bytes = bytearray()
    for line in meta_out.splitlines():
        s = line.strip()
        if not s.startswith("0x"):
            continue
        for tok in s.split()[1:5]:
            if len(tok) in (2, 4, 6, 8) and all(c in "0123456789abcdefABCDEF" for c in tok):
                meta_bytes.extend(bytes.fromhex(tok))
    if len(meta_bytes) < 16:
        raise RuntimeError(f"{obj_path.name}: truncated .tpc_metadata ({len(meta_bytes)} bytes)")

    march_code = meta_bytes[8]
    if expected_march is not None and march_code != expected_march:
        raise RuntimeError(
            f"{obj_path.name}: march_code={march_code}, expected {expected_march} (Gaudi2)"
        )

    return {
        "text_bytes": text_size,
        "l1i_warn": text_size > L1I_WARN_BYTES,
        "main_offset": main_offset,
        "elf_bytes": obj_path.stat().st_size,
        "undef_symbols": 0,
        "march_code": march_code,
        "uses_hw_lut": bool(meta_bytes[4] & 1),
        "num_srfs": meta_bytes[12],
    }


def compile_one(
    name: str,
    src: Path,
    extra: list[str],
    out_dir: Path,
    arch: str,
    opt: str,
    no_asm: bool,
    expected_march: int | None,
) -> tuple[str, Path, Path, dict]:
    if not src.is_file():
        raise RuntimeError(f"Missing kernel source for '{name}': {src}")
    obj = out_dir / f"{name}.o"
    asm = out_dir / f"{name}.s"
    cmd = [
        TPC_CLANG,
        f"-march={arch}",
        opt,
        "-Wall",
        "-Werror",
        f"-I{DIRECT_KERNELS_INC}",
        f"-I{HERE}",
        *extra,
    ]
    run_cmd([*cmd, "-c", str(src), "-o", str(obj)])
    if not no_asm:
        run_cmd([*cmd, "-S", str(src), "-o", str(asm)])
    meta = inspect_elf(obj, expected_march=expected_march)
    return name, src, obj, meta


def build_group(
    label: str,
    jobs: list[tuple[str, Path, list[str]]],
    out_dir: Path,
    args: argparse.Namespace,
    expected_march: int | None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "group": label,
        "compiler": TPC_CLANG,
        "arch": args.arch,
        "opt": args.opt,
        "filter": args.filter,
        "kernels": {},
    }

    if not jobs:
        manifest["count"] = 0
        manifest["total_text_bytes"] = 0
        manifest["l1i_warnings"] = 0
        manifest["hw_lut_count"] = 0
        out_m = out_dir / "manifest.json"
        if not args.filter:
            out_m.write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest

    max_workers = max(1, min(args.jobs, len(jobs)))
    results: list[tuple[str, Path, Path, dict]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(
                compile_one,
                name,
                src,
                extra,
                out_dir,
                args.arch,
                args.opt,
                args.no_asm,
                expected_march,
            )
            for name, src, extra in jobs
        ]
        for fut in futs:
            results.append(fut.result())

    total_text = 0
    warn_count = 0
    lut_count = 0
    print(f"=== [{label}] Compiling & verifying {len(results)} Gaudi2 TPC kernels -> {out_dir} ===")
    for name, src, obj, meta in sorted(results, key=lambda x: x[0]):
        total_text += meta["text_bytes"]
        if meta["uses_hw_lut"]:
            lut_count += 1
        manifest["kernels"][name] = {"name": name, "src": str(src), "obj": str(obj), **meta}
        warn_tag = ""
        if meta["l1i_warn"]:
            warn_count += 1
            warn_tag = f"  [WARN: .text > {L1I_WARN_BYTES} B L1I budget!]"
        print(
            f"[OK] {name:34s} .text={meta['text_bytes']:6d} B  "
            f"main@0x{meta['main_offset']:x}  srfs={meta['num_srfs']:2d}  "
            f"uses_hw_lut={int(meta['uses_hw_lut'])}  march={meta['march_code']}  "
            f"UND={meta['undef_symbols']}{warn_tag}"
        )

    manifest["count"] = len(manifest["kernels"])
    manifest["total_text_bytes"] = total_text
    manifest["l1i_warnings"] = warn_count
    manifest["hw_lut_count"] = lut_count
    out_m = out_dir / "manifest.json"
    out_m.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[DONE:{label}] {manifest['count']} ELFs verified "
        f"(total .text={total_text} B, l1i_warnings={warn_count}, hw_lut={lut_count}) -> {out_m}\n"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile & ELF-verify Qwen4 Gaudi2 TPC-C kernels (canonical + opt).")
    ap.add_argument("--arch", default="gaudi2")
    ap.add_argument("--opt", default="-O2")
    ap.add_argument("--filter", default="", help="Only compile kernels whose name starts with PREFIX")
    ap.add_argument("--no-asm", action="store_true", help="Skip emitting .s disassembly files")
    ap.add_argument("--out-dir", default=str(BUILD_DIR), help="Output directory for canonical qwen4_* kernels")
    ap.add_argument("--opt-out-dir", default=str(BUILD_OPT_DIR), help="Output directory for opt_* kernels")
    ap.add_argument(
        "--with-opt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also compile & ELF-verify all opt_*.c kernels into build_opt/ (default: enabled)",
    )
    ap.add_argument("--only-opt", action="store_true", help="Only compile opt_*.c kernels into build_opt/")
    ap.add_argument("--all", action="store_true", help="Alias for --with-opt (compile both canonical + opt kernels)")
    ap.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(16, os.cpu_count() or 8),
        help="Parallel compilation worker count (default: min(16, nproc))",
    )
    args = ap.parse_args()

    build_canon = not args.only_opt
    build_opt = bool(args.with_opt or args.only_opt or args.all)
    expected_march = GAUDI2_MARCH_CODE if args.arch == "gaudi2" else None

    canon_jobs: list[tuple[str, Path, list[str]]] = []
    if build_canon:
        sources = sorted(HERE.glob("qwen4_*.c"))
        canon_jobs = [(s.stem, s, []) for s in sources if s.name not in SPLIT_ONLY_SRCS]
        for name, src_name, extra in SPLIT_VARIANTS:
            canon_jobs.append((name, HERE / src_name, extra))
        flush_src = DIRECT_KERNELS_INC / "direct_icache_flush_gaudi2.c"
        if flush_src.is_file():
            canon_jobs.append(("direct_icache_flush_gaudi2", flush_src, []))

    opt_jobs: list[tuple[str, Path, list[str]]] = []
    if build_opt:
        opt_sources = sorted(HERE.glob("opt_*.c"))
        opt_jobs = [(s.stem, s, []) for s in opt_sources if s.name not in OPT_SPLIT_ONLY_SRCS]
        for name, src_name, extra in OPT_SPLIT_VARIANTS:
            opt_jobs.append((name, HERE / src_name, extra))

    if args.filter:
        canon_jobs = [j for j in canon_jobs if j[0].startswith(args.filter)]
        opt_jobs = [j for j in opt_jobs if j[0].startswith(args.filter)]
        if not canon_jobs and not opt_jobs:
            raise SystemExit(f"No qwen4/opt kernels match --filter '{args.filter}' in {HERE}")

    total_built = 0
    total_l1i_warn = 0
    total_hw_lut = 0
    try:
        if build_canon and (canon_jobs or not args.filter):
            m = build_group("canonical", canon_jobs, Path(args.out_dir).resolve(), args, expected_march)
            total_built += m["count"]
            total_l1i_warn += m["l1i_warnings"]
            total_hw_lut += m["hw_lut_count"]
        if build_opt and (opt_jobs or not args.filter):
            m = build_group("opt", opt_jobs, Path(args.opt_out_dir).resolve(), args, expected_march)
            total_built += m["count"]
            total_l1i_warn += m["l1i_warnings"]
            total_hw_lut += m["hw_lut_count"]
    except RuntimeError as e:
        sys.stderr.write(f"[ERROR] {e}\n")
        raise SystemExit(1)

    print(
        f"[SUMMARY] Built & verified {total_built} total Gaudi2 TPC ELFs "
        f"(l1i_warnings={total_l1i_warn}, hw_lut={total_hw_lut}, UND=0)."
    )


if __name__ == "__main__":
    main()
