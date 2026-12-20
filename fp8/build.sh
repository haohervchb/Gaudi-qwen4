#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Full from-source builder for Gaudi-qwen4/fp8 (100% CPU-only, touches ZERO Gaudi2 GPUs!).
# Builds:
#   1. All Gaudi2 TPC-C kernels (.c -> .o via /opt/habanalabs/bin/tpc-clang, build/ + build_opt/ + direct_icache_flush_gaudi2.o)
#   2. Standalone C++20 Direct-SCAL FP8 engine, DFlash2 drafter, qwen4_serve, 5 CPU unit tests & 10 MME dumpers
#   3. All 10 CPU-only Synapse MME hardware descriptor suites (direct/mme_descs*)
set -euo pipefail

FP8_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export QWEN4_FP8_ROOT="${FP8_DIR}"
export HABANA_VISIBLE_MODULES=""
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
PYTHON_BIN="${QWEN4_PYTHON:-python3}"
JOBS="${JOBS:-$(nproc)}"
CLEAN=0
SKIP_KERNELS=0
SKIP_MME=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean)        CLEAN=1; shift ;;
        --skip-kernels) SKIP_KERNELS=1; shift ;;
        --skip-mme)     SKIP_MME=1; shift ;;
        --jobs|-j)      JOBS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--clean] [--skip-kernels] [--skip-mme] [-j N]"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ "${CLEAN}" == "1" ]]; then
    echo "[fp8/build] Cleaning previous build artifacts..."
    find "${FP8_DIR}/direct"  -maxdepth 1 -type d \( -name 'build' -o -name 'build_*' -o -name 'mme_descs' -o -name 'mme_descs_*' \) -exec rm -rf {} +
    find "${FP8_DIR}/kernels" -maxdepth 1 -type d \( -name 'build' -o -name 'build_*' \) -exec rm -rf {} +
fi

# ---------------------------------------------------------------------------
# Stage 1: Compile ALL Gaudi2 TPC-C kernels (.c -> .o)
# ---------------------------------------------------------------------------
if [[ "${SKIP_KERNELS}" == "0" ]]; then
    if [[ ! -x "${TPC_CLANG:-/opt/habanalabs/bin/tpc-clang}" ]]; then
        echo "FATAL: Gaudi2 tpc-clang not found at ${TPC_CLANG:-/opt/habanalabs/bin/tpc-clang}" >&2
        exit 1
    fi
    echo "[fp8/build] Stage 1/3: Compiling & ELF-verifying Gaudi2 TPC-C kernels (jobs=${JOBS})..."
    "${PYTHON_BIN}" "${FP8_DIR}/kernels/build_qwen4_kernels.py" --no-asm -j "${JOBS}"
    echo "[fp8/build] Stage 1/3 DONE ($(find "${FP8_DIR}/kernels"/build* -name '*.o' | wc -l) TPC ELFs built)."
fi

# ---------------------------------------------------------------------------
# Stage 2: Build C++20 qwen4_serve, CPU tests & 10 CPU-only MME dumpers
# ---------------------------------------------------------------------------
echo "[fp8/build] Stage 2/3: Building C++20 Direct-SCAL FP8 engine, qwen4_serve & MME dumpers (jobs=${JOBS})..."
cmake -S "${FP8_DIR}/direct" -B "${FP8_DIR}/direct/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${FP8_DIR}/direct/build" -j "${JOBS}"
echo "[fp8/build] Stage 2/3 DONE -> ${FP8_DIR}/direct/build/qwen4_serve"

# ---------------------------------------------------------------------------
# Stage 3: Dump all 10 CPU-only Synapse MME hardware descriptor suites (0 GPU!)
# ---------------------------------------------------------------------------
if [[ "${SKIP_MME}" == "0" ]]; then
    echo "[fp8/build] Stage 3/3: Dumping CPU-only Synapse MME hardware descriptors (zero GPU touched)..."
    BDIR="${FP8_DIR}/direct/build"
    DDIR="${FP8_DIR}/direct"

    run_dump() {
        local label="$1"; shift
        echo "  -> MME dump: ${label}"
        HABANA_VISIBLE_MODULES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 QWEN4_FP8_ROOT="${FP8_DIR}" "$@" >/dev/null
    }

    run_dump "mme_descs (all)"      "${BDIR}/dump_qwen4_mme_descs" --mode all --out-dir "${DDIR}/mme_descs"
    run_dump "mme_descs_df"         "${BDIR}/dump_df_mme_descs"    --out-dir "${DDIR}/mme_descs_df"
    run_dump "mme_descs_opt"        "${BDIR}/dump_opt_mme_descs"
    run_dump "mme_descs_idx"        "${BDIR}/dump_opt_idx_mme_descs"
    run_dump "mme_descs_ug"         "${BDIR}/dump_qsa_ug_mme_descs"
    run_dump "mme_descs_pf_v2"      "${BDIR}/dump_pf_v2_mme_descs"
    run_dump "mme_descs_pf_v4_b"    "${BDIR}/dump_pf_v4_b_mme"     --out-dir "${DDIR}/mme_descs_pf_v4_b"
    run_dump "mme_descs_pf_v5_gdn"  "${BDIR}/dump_pf_v5_gdn_mme"
    run_dump "mme_descs_pf_v5_moe"  "${BDIR}/dump_pf_v5_moe_mme"
    run_dump "mme_descs_pf_v5_qsa"  "${BDIR}/dump_pf_v5_qsa_mme"

    # Clean up any leftover Synapse _mme_dump_stage temp directories
    rm -rf "${DDIR}"/mme_descs*/_mme_dump_stage "${DDIR}"/mme_descs*/_stage "${DDIR}"/mme_descs*/_env
    echo "[fp8/build] Stage 3/3 DONE ($(find "${DDIR}"/mme_descs* -mindepth 1 -maxdepth 1 -type d | wc -l) MME templates ready)."
fi
