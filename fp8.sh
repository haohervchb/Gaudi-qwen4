#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-command launcher for Qwen4-35B-A3B-FP8 on 1x Intel Gaudi2 (HL-225).
# Defaults to FULL 1M context (--kv-cap 1048576, 2M-token binary-buddy FP8-KV pool)
# and C=16 continuous batching with Batched DFlash2 (or MTP-1..5 / Non-Spec).
#
# Quick Examples:
#   ./fp8.sh --port 8086
#   ./fp8.sh -- 8086
#   ./fp8.sh --port 8086 --module 0 --model-dir /path/to/Qwen4-35B-A3B-FP8 --df2-dir /path/to/Qwen4-35B-A3B-Dflash2
#   ./fp8.sh --port 8086 --spec-mode mtp --mtp-k 5
#   ./fp8.sh stop   --port 8086 [--module 0]
#   ./fp8.sh status --port 8086 [--module 0]
#   ./fp8.sh test   --port 8086
#   ./fp8.sh build  [--clean]
#   ./fp8.sh pack   --model-dir /path/to/Qwen4-35B-A3B-FP8 [--df2-dir /path/to/Qwen4-35B-A3B-Dflash2] [--pack-dir ./fp8/packs]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FP8_DIR="${REPO_ROOT}/fp8"
export QWEN4_FP8_ROOT="${FP8_DIR}"

usage() {
    cat <<'EOF'
Usage:
  ./fp8.sh [start] --port <PORT> [options]
  ./fp8.sh -- <PORT> [options]
  ./fp8.sh stop   [--port <PORT>] [--module <ID>]
  ./fp8.sh status [--port <PORT>] [--module <ID>]
  ./fp8.sh test   [--port <PORT>]
  ./fp8.sh build  [--clean] [--skip-kernels] [--skip-mme] [-j N]
  ./fp8.sh pack   --model-dir <HF_FP8_DIR> [--df2-dir <DF2_HF_DIR>] [--pack-dir <DIR>]

Core Options (defaults give FULL 1M context + C=16 continuous batching + Shadow Preload):
  --port <N>          HTTP OpenAI API port (default: 8086)
  --host <ADDR>       Bind address (default: 0.0.0.0)
  --module <ID>       Gaudi2 module_id 0..7 (default: auto-detect first idle card, or 0)
  --spec-mode <MODE>  auto (dflash2 if DF2 pack exists, else mtp) |
                      dflash2 (1M + C=16 batched DFlash2) |
                      mtp     (1M + C=1..8 MTP K=1..5) |
                      none    (1M + C=16 non-speculative)
  --mtp-k <K>         MTP draft horizon 1..5 (default: 3; used with --spec-mode mtp)
  --kv-cap <N>        Per-slot max context length up to 1048576 (default: 1048576 = 1M)
  --max-slots <N>     Max concurrent active requests 1..16 (default: 16)
  --dense-mode <MODE> fp8_core (default) | bf16
  --kv-ram-gb <N>     Tier-1 Host-RAM (/dev/shm MOVNTDQ) prefix KV cache GiB, 0=off (default: 64)
  --kv-ssd-dir <DIR>  Tier-2 O_DIRECT NVMe SSD KV spill dir (default: disabled)
  --kv-ssd-gb <N>     Tier-2 O_DIRECT NVMe SSD KV spill cap GiB (default: 0)
  --kv-ckpt-step <N>  Mid-prefill checkpoint interval in tokens, 0=off (default: 0)
  --no-prefix-cache   Disable warm HBM & tiered RAM/SSD prefix reuse
  --no-warmup         Skip startup DirectPlan pre-compilation warmup
  --mock              Pure-CPU deterministic mock backend (touches 0 GPUs)
  --model-dir <DIR>   HuggingFace Qwen4-35B-A3B-FP8 directory (tokenizer + safetensors)
  --df2-dir <DIR>     Optional HuggingFace Qwen4-35B-A3B-Dflash2 directory
  --pack-dir <DIR>    Directory containing qwen4_full.ep4w, ple_ngram_fp8.bin, ple_ngram_meta.json
  --python <BIN>      Python interpreter with fastapi, uvicorn, tiktoken
  --socket <PATH>     Unix IPC socket (default: /tmp/qwen4_fp8_p<PORT>.sock)
EOF
}

# Parse subcommand (defaults to `start` if first arg is a flag, `--`, or a port number)
CMD="start"
if [[ $# -gt 0 ]]; then
    case "$1" in
        start|stop|status|test|build|pack)
            CMD="$1"; shift ;;
        -h|--help)
            usage; exit 0 ;;
    esac
fi

if [[ "${CMD}" == "build" ]]; then
    exec bash "${FP8_DIR}/build.sh" "$@"
fi

# Defaults: FULL 1M context + C=16 concurrency + Batched DFlash2/MTP!
PORT="${QWEN4_PORT:-8086}"
HOST="${QWEN4_HOST:-0.0.0.0}"
MODULE_ID="${QWEN4_MODULE_ID:-}"
SOCK_PATH="${QWEN4_SOCK:-}"
SPEC_MODE="${QWEN4_SPEC_MODE:-auto}"
MTP_K="${QWEN4_MTP_K:-3}"
KV_CAP="${QWEN4_KV_CAP:-1048576}"
MAX_SLOTS="${QWEN4_MAX_SLOTS:-16}"
DENSE_MODE="${QWEN4_DENSE_MODE:-fp8_core}"
KV_RAM_GB="${QWEN4_KV_RAM_GB:-64}"
KV_SSD_DIR="${QWEN4_KV_SSD_DIR:-}"
KV_SSD_GB="${QWEN4_KV_SSD_GB:-0}"
KV_CKPT_STEP="${QWEN4_KV_CKPT_STEP:-0}"
NO_PREFIX_CACHE=0
NO_WARMUP=0
MOCK_MODE=0
MODEL_DIR="${QWEN4_MODEL_DIR:-}"
DF2_DIR="${QWEN4_DF2_DIR:-}"
PACK_DIR="${QWEN4_PACK_DIR:-}"
PYTHON_BIN="${QWEN4_PYTHON:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --)
            shift
            if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
                PORT="$1"; shift
            fi ;;
        --port|-p)          PORT="$2"; shift 2 ;;
        --host)             HOST="$2"; shift 2 ;;
        --module|--module-id|-m) MODULE_ID="$2"; shift 2 ;;
        --socket|--sock)    SOCK_PATH="$2"; shift 2 ;;
        --spec-mode|--spec) SPEC_MODE="$2"; shift 2 ;;
        --mtp-k)            MTP_K="$2"; shift 2 ;;
        --kv-cap)           KV_CAP="$2"; shift 2 ;;
        --max-slots)        MAX_SLOTS="$2"; shift 2 ;;
        --dense-mode)       DENSE_MODE="$2"; shift 2 ;;
        --kv-ram-gb)        KV_RAM_GB="$2"; shift 2 ;;
        --kv-ssd-dir)       KV_SSD_DIR="$2"; shift 2 ;;
        --kv-ssd-gb)        KV_SSD_GB="$2"; shift 2 ;;
        --kv-ckpt-step)     KV_CKPT_STEP="$2"; shift 2 ;;
        --no-prefix-cache)  NO_PREFIX_CACHE=1; shift ;;
        --no-warmup)        NO_WARMUP=1; shift ;;
        --mock)             MOCK_MODE=1; shift ;;
        --model-dir)        MODEL_DIR="$2"; shift 2 ;;
        --df2-dir)          DF2_DIR="$2"; shift 2 ;;
        --pack-dir)         PACK_DIR="$2"; shift 2 ;;
        --python)           PYTHON_BIN="$2"; shift 2 ;;
        -h|--help)          usage; exit 0 ;;
        *)
            if [[ "$1" =~ ^[0-9]+$ ]]; then
                PORT="$1"; shift
            else
                echo "Unknown option: $1" >&2
                usage >&2
                exit 2
            fi ;;
    esac
done

# Resolve Python interpreter
resolve_python() {
    if [[ -n "${PYTHON_BIN}" ]]; then echo "${PYTHON_BIN}"; return; fi
    if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then echo "${VIRTUAL_ENV}/bin/python"; return; fi
    for cand in \
        "${REPO_ROOT}/.venv/bin/python" \
        "${FP8_DIR}/.venv/bin/python" \
        "$(command -v python3 || true)"; do
        if [[ -n "${cand}" && -x "${cand}" ]]; then
            if "${cand}" -c "import fastapi, uvicorn, tiktoken" 2>/dev/null; then
                echo "${cand}"; return
            fi
        fi
    done
    command -v python3 || echo "python3"
}
PYTHON_BIN="$(resolve_python)"

# Resolve pack directory
if [[ -z "${PACK_DIR}" ]]; then
    for cand in "${FP8_DIR}/packs" "${REPO_ROOT}/packs" "${HOME}/qwen4_fp8_packs"; do
        if [[ -f "${cand}/qwen4_full.ep4w" ]]; then
            PACK_DIR="${cand}"; break
        fi
    done
    PACK_DIR="${PACK_DIR:-${FP8_DIR}/packs}"
fi
export QWEN4_PACK_DIR="${PACK_DIR}"

# Resolve HF model dir (needed by gateway tokenizer and optional auto-pack)
if [[ -z "${MODEL_DIR}" ]]; then
    for cand in \
        "${REPO_ROOT}/models/Qwen4-35B-A3B-FP8" \
        "${FP8_DIR}/models/Qwen4-35B-A3B-FP8" \
        "${HOME}/models/Qwen4-35B-A3B-FP8"; do
        if [[ -d "${cand}" ]]; then MODEL_DIR="${cand}"; break; fi
    done
fi

# Resolve optional DFlash2 HF dir
if [[ -z "${DF2_DIR}" ]]; then
    for cand in \
        "${REPO_ROOT}/models/Qwen4-35B-A3B-Dflash2" \
        "${FP8_DIR}/models/Qwen4-35B-A3B-Dflash2" \
        "${HOME}/models/Qwen4-35B-A3B-Dflash2"; do
        if [[ -d "${cand}" ]]; then DF2_DIR="${cand}"; break; fi
    done
fi

# Handle `pack` subcommand (100% CPU-only)
do_pack() {
    if [[ -z "${MODEL_DIR}" || ! -d "${MODEL_DIR}" ]]; then
        echo "FATAL: --model-dir <HF Qwen4-35B-A3B-FP8 dir> is required to pack weights." >&2
        exit 1
    fi
    mkdir -p "${PACK_DIR}"
    if [[ ! -f "${PACK_DIR}/qwen4_full.ep4w" || ! -f "${PACK_DIR}/ple_ngram_meta.json" || ! -f "${PACK_DIR}/ple_ngram_fp8.bin" ]]; then
        echo "[fp8.sh] Packing Qwen4-35B-A3B-FP8 weights + Host-RAM PLE table -> ${PACK_DIR}..."
        HABANA_VISIBLE_MODULES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
            "${PYTHON_BIN}" "${FP8_DIR}/pack/pack_qwen4_weights.py" \
            --model-dir "${MODEL_DIR}" \
            --out "${PACK_DIR}/qwen4_full.ep4w" \
            --all --include-mtp --dense-mode both --pack-ple --workers 16
    else
        echo "[fp8.sh] Backbone pack + PLE already exist in ${PACK_DIR}"
    fi
    if [[ -n "${DF2_DIR}" && -d "${DF2_DIR}" && ! -f "${PACK_DIR}/qwen4_dflash2.ep4w" ]]; then
        echo "[fp8.sh] Packing DFlash2 weights -> ${PACK_DIR}/qwen4_dflash2.ep4w..."
        HABANA_VISIBLE_MODULES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
            "${PYTHON_BIN}" "${FP8_DIR}/pack/pack_qwen4_dflash2.py" \
            --model-dir "${DF2_DIR}" \
            --out "${PACK_DIR}/qwen4_dflash2.ep4w" \
            --dense-mode both --workers 8
    fi
}

if [[ "${CMD}" == "pack" ]]; then
    do_pack
    exit 0
fi

# Resolve module_id (auto-pick first idle Gaudi2 card if unspecified on start, respecting QWEN4_ALLOWED_MODULES)
detect_idle_module() {
    if command -v hl-smi >/dev/null 2>&1; then
        hl-smi -Q module_id,memory.used -f csv,noheader 2>/dev/null \
            | awk -F',' -v allow="${QWEN4_ALLOWED_MODULES:-}" '
                {
                    gsub(/ /,"",$1); gsub(/[^0-9]/,"",$2);
                    if (allow != "" && index("," allow ",", "," $1 ",") == 0) next;
                    if ($2+0 < 1024) {print $1; exit}
                }'
    fi
}

if [[ -z "${MODULE_ID}" ]]; then
    if [[ "${CMD}" == "start" && "${MOCK_MODE}" == "0" ]]; then
        MODULE_ID="$(detect_idle_module || true)"
    else
        shopt -s nullglob
        for pf in /tmp/qwen4_fp8_serve_m*_p"${PORT}".pid; do
            if [[ "$(basename "${pf}")" =~ ^qwen4_fp8_serve_m([0-7])_p ]]; then
                MODULE_ID="${BASH_REMATCH[1]}"; break
            fi
        done
        shopt -u nullglob
    fi
    MODULE_ID="${MODULE_ID:-0}"
fi

# Resolve NUMA node for module_id
NUMA_NODE="${QWEN4_NUMA_NODE:-}"
if [[ -z "${NUMA_NODE}" ]]; then
    if [[ "${MODULE_ID}" -lt 4 ]]; then NUMA_NODE=0; else NUMA_NODE=1; fi
fi

SOCK_PATH="${SOCK_PATH:-/tmp/qwen4_fp8_p${PORT}.sock}"
SERVE_BIN="${QWEN4_SERVE_BIN:-${FP8_DIR}/direct/build/qwen4_serve}"
GATEWAY_PY="${FP8_DIR}/gateway/qwen4_gateway.py"
SERVE_PID_FILE="/tmp/qwen4_fp8_serve_m${MODULE_ID}_p${PORT}.pid"
GW_PID_FILE="/tmp/qwen4_fp8_gw_p${PORT}.pid"
SERVE_LOG="/tmp/qwen4_fp8_serve_m${MODULE_ID}_p${PORT}.log"
GW_LOG="/tmp/qwen4_fp8_gw_p${PORT}.log"

is_pid_alive() { [[ -n "$1" ]] && kill -0 "$1" 2>/dev/null; }

get_card_mem_mib() {
    hl-smi -Q module_id,memory.used -f csv,noheader 2>/dev/null \
        | awk -F',' -v m="${MODULE_ID}" '{gsub(/ /,"",$1); if ($1 == m) {gsub(/[^0-9]/,"",$2); print $2; exit}}'
}

send_engine_shutdown() {
    [[ -S "${SOCK_PATH}" ]] || return 0
    "${PYTHON_BIN}" - "${SOCK_PATH}" <<'PY' || true
import socket, struct, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(2.0)
try:
    s.connect(sys.argv[1])
    s.sendall(struct.pack("<III", 0x51573431, 5, 0))
except Exception:
    pass
finally:
    s.close()
PY
}

probe_engine_ping() {
    "${PYTHON_BIN}" - "${SOCK_PATH}" <<'PY'
import json, socket, struct, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(2.0)
try:
    s.connect(sys.argv[1])
    s.sendall(struct.pack("<III", 0x51573431, 1, 0))
    hdr = b""
    while len(hdr) < 12:
        c = s.recv(12 - len(hdr))
        if not c: sys.exit(1)
        hdr += c
    m, t, l = struct.unpack("<III", hdr)
    if m != 0x51573431 or t != 2: sys.exit(1)
    body = b""
    while len(body) < l:
        c = s.recv(l - len(body))
        if not c: sys.exit(1)
        body += c
    data = json.loads(body.decode("utf-8")) if body else {"ready": True}
    print(json.dumps(data))
    sys.exit(0 if data.get("ready") else 2)
except Exception:
    sys.exit(1)
finally:
    s.close()
PY
}

do_stop() {
    if [[ -f "${GW_PID_FILE}" ]]; then
        local gw_pid; gw_pid="$(cat "${GW_PID_FILE}" 2>/dev/null || true)"
        if is_pid_alive "${gw_pid}"; then
            echo "[fp8.sh] Stopping gateway (PID ${gw_pid}, port ${PORT})..."
            kill -TERM "${gw_pid}" 2>/dev/null || true
            for _ in $(seq 1 40); do is_pid_alive "${gw_pid}" || break; sleep 0.25; done
        fi
        rm -f "${GW_PID_FILE}"
    fi
    send_engine_shutdown
    local pid_files=("${SERVE_PID_FILE}")
    if [[ ! -f "${SERVE_PID_FILE}" ]]; then
        shopt -s nullglob
        pid_files=(/tmp/qwen4_fp8_serve_m*_p"${PORT}".pid)
        shopt -u nullglob
    fi
    for pf in "${pid_files[@]}"; do
        [[ -f "${pf}" ]] || continue
        local spid; spid="$(cat "${pf}" 2>/dev/null || true)"
        if is_pid_alive "${spid}"; then
            # Wait briefly for MSG_SHUTDOWN to drain cleanly, then fall back to graceful SIGTERM (never SIGKILL!)
            for _ in $(seq 1 20); do is_pid_alive "${spid}" || break; sleep 0.25; done
            if is_pid_alive "${spid}"; then
                echo "[fp8.sh] Sending graceful SIGTERM to qwen4_serve (PID ${spid})..."
                kill -TERM "${spid}" 2>/dev/null || true
            fi
            local exited=0
            for _ in $(seq 1 120); do
                if ! is_pid_alive "${spid}"; then exited=1; break; fi
                sleep 0.25
            done
            if [[ "${exited}" -ne 1 ]]; then
                echo "WARNING: qwen4_serve (PID ${spid}) still exiting; NOT sending SIGKILL to protect Gaudi2 driver!" >&2
            fi
        fi
        rm -f "${pf}"
    done
    rm -f "${SOCK_PATH}"
    if [[ "${MOCK_MODE}" == "0" ]]; then
        echo "[fp8.sh] Stopped cleanly (module ${MODULE_ID} mem=$(get_card_mem_mib || echo '?') MiB)."
    else
        echo "[fp8.sh] Stopped mock server cleanly."
    fi
}

do_start() {
    # 1. Auto-build from source if qwen4_serve / kernels / MME descriptors are missing
    if [[ ! -x "${SERVE_BIN}" || ! -d "${FP8_DIR}/kernels/build_opt" || ! -d "${FP8_DIR}/direct/mme_descs_pf_v5_qsa" || ! -d "${FP8_DIR}/direct/mme_descs_pf_v4_b" ]]; then
        echo "[fp8.sh] Build artifacts missing — running one-time CPU-only build (fp8/build.sh)..."
        QWEN4_PYTHON="${PYTHON_BIN}" bash "${FP8_DIR}/build.sh"
    fi

    # 2. Auto-pack weights if missing (skip in --mock mode)
    if [[ "${MOCK_MODE}" == "0" ]]; then
        if [[ ! -f "${PACK_DIR}/qwen4_full.ep4w" || ! -f "${PACK_DIR}/ple_ngram_meta.json" || ! -f "${PACK_DIR}/ple_ngram_fp8.bin" ]]; then
            if [[ -n "${MODEL_DIR}" && -d "${MODEL_DIR}" ]]; then
                do_pack
            else
                echo "FATAL: Missing packed weights in ${PACK_DIR}. Pass --pack-dir <DIR> or --model-dir <HF_FP8_DIR>." >&2
                exit 1
            fi
        fi
    fi

    if [[ -z "${MODEL_DIR}" || ! -d "${MODEL_DIR}" ]]; then
        echo "FATAL: Gateway requires tokenizer files in --model-dir <HF Qwen4-35B-A3B-FP8 dir>." >&2
        exit 1
    fi

    # 3. Resolve spec mode (auto: dflash2 if DF2 pack exists; else mtp)
    if [[ "${SPEC_MODE}" == "auto" ]]; then
        if [[ -f "${PACK_DIR}/qwen4_dflash2.ep4w" ]]; then
            SPEC_MODE="dflash2"
        else
            SPEC_MODE="mtp"
            echo "[fp8.sh] Note: ${PACK_DIR}/qwen4_dflash2.ep4w not found; starting in spec_mode=mtp (K=${MTP_K}, 1M context)."
        fi
    fi

    # 4. Guard against occupied card (skip in --mock mode)
    if [[ "${MOCK_MODE}" == "0" ]]; then
        local mem_before; mem_before="$(get_card_mem_mib || echo "0")"
        if [[ -n "${mem_before}" && "${mem_before}" -gt 1024 ]]; then
            echo "FATAL: Gaudi2 module ${MODULE_ID} already has ${mem_before} MiB used (>1024 MiB). Pass --module <free_id>." >&2
            exit 1
        fi
    fi

    if ! "${PYTHON_BIN}" -c "import fastapi, uvicorn, tiktoken" 2>/dev/null; then
        echo "FATAL: ${PYTHON_BIN} is missing gateway deps. Run: ${PYTHON_BIN} -m pip install -r ${FP8_DIR}/requirements.txt" >&2
        exit 1
    fi

    ulimit -n 8192 2>/dev/null || true
    rm -f "${SOCK_PATH}"

    local serve_args=(
        --sock "${SOCK_PATH}"
        --module-id "${MODULE_ID}"
        --spec "${SPEC_MODE}"
        --mtp-k "${MTP_K}"
        --kv-cap "${KV_CAP}"
        --max-slots "${MAX_SLOTS}"
        --dense-mode "${DENSE_MODE}"
        --scal-cfg "${FP8_DIR}/runtime/scal-gaudi2-direct.json"
        --pack "${PACK_DIR}/qwen4_full.ep4w"
        --ple-bin "${PACK_DIR}/ple_ngram_fp8.bin"
        --ple-meta "${PACK_DIR}/ple_ngram_meta.json"
        --dflash2-pack "${PACK_DIR}/qwen4_dflash2.ep4w"
        --kv-ram-gb "${KV_RAM_GB}"
        --kv-ssd-dir "${KV_SSD_DIR}"
        --kv-ssd-gb "${KV_SSD_GB}"
        --kv-ckpt-step "${KV_CKPT_STEP}"
    )
    if [[ "${NO_PREFIX_CACHE}" == "1" ]]; then serve_args+=(--no-prefix-cache); fi
    if [[ "${NO_WARMUP}" == "1" ]]; then serve_args+=(--no-warmup); fi
    if [[ "${MOCK_MODE}" == "1" ]]; then serve_args+=(--mock); fi

    if [[ "${MOCK_MODE}" == "1" ]]; then
        echo "[fp8.sh] Launching Qwen4-35B-A3B-FP8 in pure-CPU MOCK mode (port=${PORT}, spec=${SPEC_MODE})..."
        HABANA_VISIBLE_MODULES="" \
        QWEN4_FP8_ROOT="${FP8_DIR}" \
        QWEN4_PACK_DIR="${PACK_DIR}" \
        setsid nohup "${SERVE_BIN}" "${serve_args[@]}" \
            </dev/null > "${SERVE_LOG}" 2>&1 &
    else
        echo "[fp8.sh] Launching Qwen4-35B-A3B-FP8 on module=${MODULE_ID} (NUMA ${NUMA_NODE}), port=${PORT}, spec=${SPEC_MODE}, max_ctx=${KV_CAP}, max_slots=${MAX_SLOTS}, kv_ram=${KV_RAM_GB}GiB..."
        local numa_prefix=()
        if command -v numactl >/dev/null 2>&1; then
            numa_prefix=(numactl --cpunodebind="${NUMA_NODE}" --preferred="${NUMA_NODE}")
        fi

        EP4_DIRECT_SHADOW_PRELOAD="${EP4_DIRECT_SHADOW_PRELOAD:-1}" \
        QWEN4_PF_QSA_TILE_UNION="${QWEN4_PF_QSA_TILE_UNION:-1}" \
        QWEN4_DEC_V3_HYBRID_MOE="${QWEN4_DEC_V3_HYBRID_MOE:-1}" \
        QWEN4_DEC_V7_EXACT_HYBRID_MOE="${QWEN4_DEC_V7_EXACT_HYBRID_MOE:-0}" \
        QWEN4_DEC_V5_GDN_WY="${QWEN4_DEC_V5_GDN_WY:-1}" \
        QWEN4_DEC_V8_C1_LAZY_GDN="${QWEN4_DEC_V8_C1_LAZY_GDN:-0}" \
        HABANA_VISIBLE_MODULES="${MODULE_ID}" \
        HLS_MODULE_ID="${MODULE_ID}" \
        QWEN4_FP8_ROOT="${FP8_DIR}" \
        QWEN4_PACK_DIR="${PACK_DIR}" \
        LOG_LEVEL_ALL=6 \
        LOG_LEVEL_SYN_API=5 \
        LOG_LEVEL_SYN_STREAM=5 \
        LOG_LEVEL_HCL=6 \
        setsid nohup "${numa_prefix[@]}" "${SERVE_BIN}" "${serve_args[@]}" \
            </dev/null > "${SERVE_LOG}" 2>&1 &
    fi
    local serve_pid=$!
    echo "${serve_pid}" > "${SERVE_PID_FILE}"

    echo "[fp8.sh] Waiting for qwen4_serve (PID ${serve_pid}) to report ready on ${SOCK_PATH}..."
    local ready=0
    for _ in $(seq 1 360); do
        if ! is_pid_alive "${serve_pid}"; then
            echo "FATAL: qwen4_serve exited prematurely! Tail of ${SERVE_LOG}:" >&2
            tail -n 40 "${SERVE_LOG}" >&2
            rm -f "${SERVE_PID_FILE}"
            exit 1
        fi
        if [[ -S "${SOCK_PATH}" ]]; then
            if probe_engine_ping >/dev/null 2>&1; then
                ready=1; break
            fi
        fi
        sleep 0.5
    done
    if [[ "${ready}" -ne 1 ]]; then
        echo "FATAL: Timed out waiting for qwen4_serve on ${SOCK_PATH}" >&2
        do_stop
        exit 1
    fi

    setsid nohup "${PYTHON_BIN}" "${GATEWAY_PY}" \
        --host "${HOST}" --port "${PORT}" --sock "${SOCK_PATH}" --model-dir "${MODEL_DIR}" \
        </dev/null > "${GW_LOG}" 2>&1 &
    local gw_pid=$!
    echo "${gw_pid}" > "${GW_PID_FILE}"

    local gw_ready=0
    for _ in $(seq 1 40); do
        if ! is_pid_alive "${gw_pid}"; then
            echo "FATAL: Gateway exited prematurely! Tail of ${GW_LOG}:" >&2
            tail -n 30 "${GW_LOG}" >&2
            do_stop
            exit 1
        fi
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            gw_ready=1; break
        fi
        sleep 0.25
    done
    if [[ "${gw_ready}" -ne 1 ]]; then
        echo "FATAL: Timed out waiting for HTTP gateway on port ${PORT}" >&2
        do_stop
        exit 1
    fi

    echo "[fp8.sh] READY at http://${HOST}:${PORT}/v1/chat/completions"
    echo "  health    : $(curl -s "http://127.0.0.1:${PORT}/health")"
    echo "  serve_pid : ${serve_pid} (${SERVE_LOG})"
    echo "  gw_pid    : ${gw_pid} (${GW_LOG})"
}

do_status() {
    echo "=== Gaudi-qwen4 FP8 Status (module=${MODULE_ID}, port=${PORT}) ==="
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "HTTP /health : $(curl -s "http://127.0.0.1:${PORT}/health")"
    else
        echo "HTTP /health : DOWN (port ${PORT})"
    fi
    if [[ "${MOCK_MODE}" == "0" ]]; then
        echo "Gaudi2 mem   : $(get_card_mem_mib || echo '?') MiB"
    fi
}

do_test() {
    echo "=== Testing http://127.0.0.1:${PORT} ==="
    curl -sf "http://127.0.0.1:${PORT}/health"; echo ""
    curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B-FP8-Instant","messages":[{"role":"user","content":"Write a one-line Python function to compute factorial."}],"max_tokens":64,"temperature":0.0}'
    echo ""
}

case "${CMD}" in
    start)  do_start ;;
    stop)   do_stop ;;
    status) do_status ;;
    test)   do_test ;;
esac
