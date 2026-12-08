#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Full from-source builder for Gaudi-qwen4/bf16 (zero Gaudi2 GPU required to build!).
# Builds:
#   1. All Gaudi2 TPC-C kernels (.c -> .o via /opt/habanalabs/bin/tpc-clang)
#   2. Standalone C++20 Direct-SCAL engine, DFlash2 drafter, qwen4_serve & MME dumpers
#   3. All CPU-only Synapse MME hardware descriptor templates (direct/mme_descs*)
set -euo pipefail

BF16_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export QWEN4_BF16_ROOT="${BF16_DIR}"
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
    echo "[bf16/build] Cleaning previous build artifacts..."
    find "${BF16_DIR}/direct"  -maxdepth 1 -type d \( -name 'build' -o -name 'build_*' -o -name 'mme_descs' -o -name 'mme_descs_*' \) -exec rm -rf {} +
    find "${BF16_DIR}/kernels" -maxdepth 1 -type d \( -name 'build' -o -name 'build_*' \) -exec rm -rf {} +
fi

# ---------------------------------------------------------------------------
# Stage 1: Compile ALL Gaudi2 TPC-C kernels (.c -> .o)
# ---------------------------------------------------------------------------
if [[ "${SKIP_KERNELS}" == "0" ]]; then
    if [[ ! -x "${TPC_CLANG:-/opt/habanalabs/bin/tpc-clang}" ]]; then
        echo "FATAL: Gaudi2 tpc-clang not found at ${TPC_CLANG:-/opt/habanalabs/bin/tpc-clang}" >&2
        exit 1
    fi
    echo "[bf16/build] Stage 1/3: Compiling Gaudi2 TPC-C kernels..."
    KDIR="${BF16_DIR}/kernels"
    for builder in \
        build_qwen4_kernels.py \
        build_runtime_kernels.py \
        build_dflash2_kernels.py \
        build_dec_fast.py \
        build_dec_v2.py \
        build_gdn_pf_v2.py \
        build_gdn_pf_v2_turbo.py \
        build_gqa_dec_v2.py \
        build_hc_route_turbo.py \
        build_moe_turbo.py \
        build_qsa_pf_sparse.py \
        build_qsa_pf_sparse_v2.py \
        qsascore_256k/build.py \
        build_turbo_v2.py \
        build_batch8.py \
        df2_batch/build.py \
        build_paged64.py \
        build_paged512k.py \
        build_warroom_p3.py \
        build_warroom_p3_turbo.py \
        build_warroom_gdn.py \
        build_warroom_w2.py \
        qsa500k/build.py; do
        echo "  -> ${builder}"
        "${PYTHON_BIN}" "${KDIR}/${builder}"
    done
    # Mirror qsapf_v2 ELFs into build_qsapf_256k/ expected by Qwen4QsaPrefillSparseV2
    mkdir -p "${KDIR}/build_qsapf_256k"
    cp -f "${KDIR}"/build_qsapf_v2/*.o "${KDIR}/build_qsapf_256k/"
    # Promote Wave 5 GDN-v3 ELFs (qwen4_gdn_pf_v3_w2.c, Schedule Y2 + fused U/W) into build_warroom_gdn/
    mkdir -p "${KDIR}/build_warroom_gdn"
    cp -f "${KDIR}"/build_warroom_w2/qwen4_gdn_pf_v3_*.o "${KDIR}/build_warroom_gdn/"
    echo "[bf16/build] Stage 1/3 DONE ($(find "${KDIR}"/build* -name '*.o' | wc -l) TPC ELFs built)."
fi

# ---------------------------------------------------------------------------
# Stage 2: Build C++20 qwen4_serve + CPU-only MME dumpers via CMake
# ---------------------------------------------------------------------------
echo "[bf16/build] Stage 2/3: Building C++20 Direct-SCAL engine, qwen4_serve & MME dumpers (jobs=${JOBS})..."
cmake -S "${BF16_DIR}/direct" -B "${BF16_DIR}/direct/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BF16_DIR}/direct/build" -j "${JOBS}"
mkdir -p "${BF16_DIR}/direct/build_serve"
cp -f "${BF16_DIR}/direct/build/qwen4_serve" "${BF16_DIR}/direct/build_serve/qwen4_serve"
echo "[bf16/build] Stage 2/3 DONE -> ${BF16_DIR}/direct/build_serve/qwen4_serve"

# ---------------------------------------------------------------------------
# Stage 3: Dump CPU-only Synapse MME hardware descriptor templates (0 GPU!)
# ---------------------------------------------------------------------------
if [[ "${SKIP_MME}" == "0" ]]; then
    echo "[bf16/build] Stage 3/3: Dumping CPU-only Synapse MME hardware descriptors (zero GPU touched)..."
    BDIR="${BF16_DIR}/direct/build"
    DDIR="${BF16_DIR}/direct"

    run_dump() {
        local label="$1"; shift
        echo "  -> MME dump: ${label}"
        HABANA_VISIBLE_MODULES="" QWEN4_BF16_ROOT="${BF16_DIR}" "$@" >/dev/null
    }

    run_dump "mme_descs (all)"       "${BDIR}/dump_qwen4_mme_descs" --mode all     --out-dir "${DDIR}/mme_descs"
    run_dump "mme_descs_batch8"      "${BDIR}/dump_qwen4_mme_descs" --mode batch8  --out-dir "${DDIR}/mme_descs_batch8"
    run_dump "mme_descs_batch64"     "${BDIR}/dump_qwen4_mme_descs" --mode batch64 --out-dir "${DDIR}/mme_descs_batch64"
    run_dump "mme_descs_w2"          "${BDIR}/dump_qwen4_mme_descs" --mode wave2   --out-dir "${DDIR}/mme_descs_w2"
    run_dump "mme_descs_gdnv2"       "${BDIR}/dump_gdnv2_mme_descs"
    run_dump "mme_descs_gdnv3"       "${BDIR}/dump_gdnv3_mme_descs"
    run_dump "mme_descs_qsapf"       "${BDIR}/dump_qsapf_mme_descs"
    run_dump "mme_descs_qsapf_v2"    "${BDIR}/dump_qsapf_v2_mme_descs"
    run_dump "mme_descs_qsascore_v2" "${BDIR}/dump_qsascore_v2_descs"
    run_dump "mme_descs_qsa500k"     "${BDIR}/dump_qsa500k_mme"
    run_dump "mme_descs_df2 (base)"  "${BDIR}/dump_dflash2_mme_descs" --out-dir "${DDIR}/mme_descs_df2"
    run_dump "mme_descs_df2 (opt)"   "${BDIR}/dump_df2_opt_descs"
    run_dump "mme_descs_df2 (asym)"  "${BDIR}/dump_df2_asym_lm"
    run_dump "mme_descs_df2 (2048)"  "${BDIR}/dump_df2_2048"
    run_dump "mme_descs_df2_batch"   "${BDIR}/dump_df2_batch_mme"
    run_dump "mme_descs_df2_bgemm"   "${BDIR}/dump_df2_batch_bgemm"
    run_dump "mme_descs_df2_c64"     "${BDIR}/dump_df2_c64_mme"
    run_dump "mme_descs_df2_wave4"   "${BDIR}/dump_df2_wave4_mme"

    # Mirror shared Q8_K{512,1024,2048} GQA/DF2 attention templates dumped by dump_gdnv2_mme_descs
    for src in "${DDIR}"/mme_descs_gdnv2/df2_*; do
        [[ -d "${src}" ]] || continue
        dst="${DDIR}/mme_descs_df2/$(basename "${src}")"
        [[ -d "${dst}" ]] || cp -r "${src}" "${dst}"
    done
    for src in "${DDIR}"/mme_descs_gdnv2/gqa_*; do
        [[ -d "${src}" ]] || continue
        dst="${DDIR}/mme_descs_qsapf/$(basename "${src}")"
        [[ -d "${dst}" ]] || cp -r "${src}" "${dst}"
    done

    # Clean up Synapse _stage temp directories
    rm -rf "${DDIR}"/mme_descs*/_stage "${DDIR}"/mme_descs*/_env
    echo "[bf16/build] Stage 3/3 DONE! Full BF16 build ready."
fi
