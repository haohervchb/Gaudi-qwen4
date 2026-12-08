#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-command launcher for Qwen4-35B-A3B Pure-BF16 on 1x Intel Gaudi2 (HL-225).
# Defaults to FULL 512K context (--kv-cap 524288) and FULL C=64 concurrency (--max-slots 64, 3072 KV pages = 786,432 shared tokens).
#
# Quick Examples:
#   ./bf16.sh --port 8086
#   ./bf16.sh -- 8086
#   ./bf16.sh --port 8086 --module 0 --model-dir /path/to/Qwen4-35B-A3B --df2-dir /path/to/Qwen4-35B-A3B-Dflash2
#   ./bf16.sh stop   --port 8086 [--module 0]
#   ./bf16.sh status --port 8086 [--module 0]
#   ./bf16.sh test   --port 8086
#   ./bf16.sh build  [--clean]
#   ./bf16.sh pack   --model-dir /path/to/Qwen4-35B-A3B [--df2-dir /path/to/Qwen4-35B-A3B-Dflash2] [--pack-dir ./bf16/packs]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BF16_DIR="${REPO_ROOT}/bf16"
export QWEN4_BF16_ROOT="${BF16_DIR}"

usage() {
    cat <<'EOF'
Usage:
  ./bf16.sh [start] --port <PORT> [options]
  ./bf16.sh -- <PORT> [options]
  ./bf16.sh stop   [--port <PORT>] [--module <ID>]
  ./bf16.sh status [--port <PORT>] [--module <ID>]
  ./bf16.sh test   [--port <PORT>]
  ./bf16.sh build  [--clean] [--skip-kernels] [--skip-mme] [-j N]
  ./bf16.sh pack   --model-dir <HF_DIR> [--df2-dir <DF2_HF_DIR>] [--pack-dir <DIR>]

Core Options (defaults give FULL 512K context + FULL C=64 concurrency):
  --port <N>          HTTP OpenAI API port (default: 8086)
  --host <ADDR>       Bind address (default: 0.0.0.0)
  --module <ID>       Gaudi2 module_id 0..7 (default: auto-detect first idle card, or 0)
  --spec-mode <MODE>  dflash2 (default if DF2 pack exists: 512K + C=64) |
                      none    (512K + C=64, no draft weights) |
                      mtp     (single-slot MTP K=1..3)
  --kv-cap <N>        Max context length per request (default: 524288 = 512K)
  --max-slots <N>     Max concurrent requests 1..64 (default: 64)
  --kv-pages <N>      Shared 256-tok KV pool pages (default: 3072 = 786,432 tokens)
  --model-dir <DIR>   HuggingFace Qwen4-35B-A3B directory (tokenizer + safetensors for packing)
  --df2-dir <DIR>     Optional HuggingFace DFlash2 directory (for packing)
  --pack-dir <DIR>    Directory containing qwen4_bf16.ep4w & ple_mmap_manifest.json
  --mtp-k <K>         MTP self-draft steps 1..3 (default: 3; used with --spec-mode mtp)
  --python <BIN>      Python interpreter with fastapi/uvicorn/tiktoken
  --socket <PATH>     Unix IPC socket (default: /tmp/qwen4_bf16_p<PORT>.sock)
  --force-greedy      Force greedy decoding in gateway
EOF
}

# Parse subcommand (defaults to `start` if first arg is a flag, `--`, or a port number!)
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
    exec bash "${BF16_DIR}/build.sh" "$@"
fi

# Defaults: FULL 512K context + FULL C=64 concurrency!
PORT="${QWEN4_PORT:-8086}"
HOST="${QWEN4_HOST:-0.0.0.0}"
MODULE_ID="${QWEN4_MODULE_ID:-}"
SOCK_PATH="${QWEN4_SOCK:-}"
SPEC_MODE="${QWEN4_SPEC_MODE:-auto}"
KV_CAP="${QWEN4_KV_CAP:-524288}"
MAX_SLOTS="${QWEN4_MAX_SLOTS:-64}"
KV_PAGES="${QWEN4_KV_PAGES:-3072}"
MTP_K="${QWEN4_MTP_K:-3}"
FORCE_GREEDY="${QWEN4_FORCE_GREEDY:-0}"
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
        --module|-m)        MODULE_ID="$2"; shift 2 ;;
        --socket|--sock)    SOCK_PATH="$2"; shift 2 ;;
        --spec-mode)        SPEC_MODE="$2"; shift 2 ;;
        --kv-cap)           KV_CAP="$2"; shift 2 ;;
        --max-slots)        MAX_SLOTS="$2"; shift 2 ;;
        --kv-pages)         KV_PAGES="$2"; shift 2 ;;
        --mtp-k)            MTP_K="$2"; shift 2 ;;
        --model-dir)        MODEL_DIR="$2"; shift 2 ;;
        --df2-dir)          DF2_DIR="$2"; shift 2 ;;
        --pack-dir)         PACK_DIR="$2"; shift 2 ;;
        --python)           PYTHON_BIN="$2"; shift 2 ;;
        --force-greedy)     FORCE_GREEDY=1; shift ;;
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
        "${BF16_DIR}/.venv/bin/python" \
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
    for cand in "${BF16_DIR}/packs" "${REPO_ROOT}/packs" "${HOME}/qwen4_bf16_packs"; do
        if [[ -f "${cand}/qwen4_bf16.ep4w" ]]; then
            PACK_DIR="${cand}"; break
        fi
    done
    PACK_DIR="${PACK_DIR:-${BF16_DIR}/packs}"
fi
export QWEN4_PACK_DIR="${PACK_DIR}"

# Resolve HF model dir (needed by gateway tokenizer and optional auto-pack)
if [[ -z "${MODEL_DIR}" ]]; then
    for cand in "${REPO_ROOT}/models/Qwen4-35B-A3B" "${BF16_DIR}/models/Qwen4-35B-A3B" "${HOME}/models/Qwen4-35B-A3B"; do
        if [[ -d "${cand}" ]]; then MODEL_DIR="${cand}"; break; fi
    done
fi

# Resolve optional DFlash2 HF dir
if [[ -z "${DF2_DIR}" ]]; then
    for cand in "${REPO_ROOT}/models/Qwen4-35B-A3B-Dflash2" "${HOME}/models/Qwen4-35B-A3B-Dflash2"; do
        if [[ -d "${cand}" ]]; then DF2_DIR="${cand}"; break; fi
    done
fi

# Handle `pack` subcommand
do_pack() {
    if [[ -z "${MODEL_DIR}" || ! -d "${MODEL_DIR}" ]]; then
        echo "FATAL: --model-dir <HF Qwen4-35B-A3B dir> is required to pack weights." >&2
        exit 1
    fi
    mkdir -p "${PACK_DIR}"
    if [[ ! -f "${PACK_DIR}/qwen4_bf16.ep4w" || ! -f "${PACK_DIR}/ple_mmap_manifest.json" ]]; then
        echo "[bf16.sh] Packing Qwen4-35B-A3B BF16 weights -> ${PACK_DIR}..."
        "${PYTHON_BIN}" "${BF16_DIR}/pack/pack_qwen4_bf16.py" \
            --model-dir "${MODEL_DIR}" --out-dir "${PACK_DIR}"
    else
        echo "[bf16.sh] Backbone pack already exists at ${PACK_DIR}/qwen4_bf16.ep4w"
    fi
    if [[ -n "${DF2_DIR}" && -d "${DF2_DIR}" && ! -f "${PACK_DIR}/qwen4_dflash2_bf16.ep4w" ]]; then
        echo "[bf16.sh] Packing DFlash2 BF16 weights -> ${PACK_DIR}/qwen4_dflash2_bf16.ep4w..."
        "${PYTHON_BIN}" "${BF16_DIR}/pack/pack_dflash2_bf16.py" \
            --model-dir "${DF2_DIR}" --out "${PACK_DIR}/qwen4_dflash2_bf16.ep4w"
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
    if [[ "${CMD}" == "start" ]]; then
        MODULE_ID="$(detect_idle_module || true)"
    else
        shopt -s nullglob
        for pf in /tmp/qwen4_bf16_serve_m*_p"${PORT}".pid; do
            if [[ "$(basename "${pf}")" =~ ^qwen4_bf16_serve_m([0-7])_p ]]; then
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

SOCK_PATH="${SOCK_PATH:-/tmp/qwen4_bf16_p${PORT}.sock}"
SERVE_BIN="${QWEN4_SERVE_BIN:-${BF16_DIR}/direct/build_serve/qwen4_serve}"
GATEWAY_PY="${BF16_DIR}/gateway/qwen4_gateway.py"
SERVE_PID_FILE="/tmp/qwen4_bf16_serve_m${MODULE_ID}_p${PORT}.pid"
GW_PID_FILE="/tmp/qwen4_bf16_gw_p${PORT}.pid"
SERVE_LOG="/tmp/qwen4_bf16_serve_m${MODULE_ID}_p${PORT}.log"
GW_LOG="/tmp/qwen4_bf16_gw_p${PORT}.log"

is_pid_alive() { [[ -n "$1" ]] && kill -0 "$1" 2>/dev/null; }

get_card_mem_mib() {
    hl-smi -Q module_id,memory.used -f csv,noheader 2>/dev/null \
        | awk -F',' -v m="${MODULE_ID}" '{gsub(/ /,"",$1); if ($1 == m) {gsub(/[^0-9]/,"",$2); print $2; exit}}'
}

do_stop() {
    if [[ -f "${GW_PID_FILE}" ]]; then
        local gw_pid; gw_pid="$(cat "${GW_PID_FILE}" 2>/dev/null || true)"
        if is_pid_alive "${gw_pid}"; then
            echo "[bf16.sh] Stopping gateway (PID ${gw_pid}, port ${PORT})..."
            kill -TERM "${gw_pid}" 2>/dev/null || true
            for _ in $(seq 1 40); do is_pid_alive "${gw_pid}" || break; sleep 0.25; done
        fi
        rm -f "${GW_PID_FILE}"
    fi
    local pid_files=("${SERVE_PID_FILE}")
    if [[ ! -f "${SERVE_PID_FILE}" ]]; then
        shopt -s nullglob
        pid_files=(/tmp/qwen4_bf16_serve_m*_p"${PORT}".pid)
        shopt -u nullglob
    fi
    for pf in "${pid_files[@]}"; do
        [[ -f "${pf}" ]] || continue
        local spid; spid="$(cat "${pf}" 2>/dev/null || true)"
        if is_pid_alive "${spid}"; then
            echo "[bf16.sh] Sending graceful SIGTERM to qwen4_serve (PID ${spid})..."
            kill -TERM "${spid}" 2>/dev/null || true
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
    echo "[bf16.sh] Stopped cleanly (module ${MODULE_ID} mem=$(get_card_mem_mib || echo '?') MiB)."
}

do_start() {
    # 1. Auto-build from source if qwen4_serve / kernels / MME descriptors are missing
    if [[ ! -x "${SERVE_BIN}" || ! -d "${BF16_DIR}/kernels/build_qsa500k" || ! -d "${BF16_DIR}/direct/mme_descs_df2_batch" ]]; then
        echo "[bf16.sh] Build artifacts missing — running one-time from-source build (bf16/build.sh)..."
        QWEN4_PYTHON="${PYTHON_BIN}" bash "${BF16_DIR}/build.sh"
    fi

    # 2. Auto-pack weights if missing and HF model dir is available
    if [[ ! -f "${PACK_DIR}/qwen4_bf16.ep4w" || ! -f "${PACK_DIR}/ple_mmap_manifest.json" ]]; then
        if [[ -n "${MODEL_DIR}" && -d "${MODEL_DIR}" ]]; then
            do_pack
        else
            echo "FATAL: Missing packed weights at ${PACK_DIR}/qwen4_bf16.ep4w. Pass --pack-dir <DIR> or --model-dir <HF_DIR>." >&2
            exit 1
        fi
    fi

    if [[ -z "${MODEL_DIR}" || ! -d "${MODEL_DIR}" ]]; then
        echo "FATAL: Gateway requires tokenizer files in --model-dir <HF Qwen4-35B-A3B dir>." >&2
        exit 1
    fi

    # 3. Resolve spec mode (default: dflash2 for 512K + C=64 if DF2 pack exists; else none for 512K + C=64)
    if [[ "${SPEC_MODE}" == "auto" ]]; then
        if [[ -f "${PACK_DIR}/qwen4_dflash2_bf16.ep4w" ]]; then
            SPEC_MODE="dflash2"
        else
            SPEC_MODE="none"
            echo "[bf16.sh] Note: ${PACK_DIR}/qwen4_dflash2_bf16.ep4w not found; starting in spec_mode=none (full 512K context + C=${MAX_SLOTS} concurrency)."
        fi
    fi

    # 4. Guard against double-start / occupied card
    local mem_before; mem_before="$(get_card_mem_mib || echo "0")"
    if [[ -n "${mem_before}" && "${mem_before}" -gt 1024 ]]; then
        echo "FATAL: Gaudi2 module ${MODULE_ID} already has ${mem_before} MiB used (>1024 MiB). Pass --module <free_id>." >&2
        exit 1
    fi

    if ! "${PYTHON_BIN}" -c "import fastapi, uvicorn, tiktoken" 2>/dev/null; then
        echo "FATAL: ${PYTHON_BIN} is missing gateway deps. Run: ${PYTHON_BIN} -m pip install -r ${BF16_DIR}/requirements.txt" >&2
        exit 1
    fi

    ulimit -n 8192 2>/dev/null || true
    rm -f "${SOCK_PATH}"

    local serve_args=(
        --module "${MODULE_ID}"
        --socket "${SOCK_PATH}"
        --spec-mode "${SPEC_MODE}"
        --kv-cap "${KV_CAP}"
        --max-slots "${MAX_SLOTS}"
        --kv-pages "${KV_PAGES}"
        --slot-kv-cap "${KV_CAP}"
        --scal-cfg "${BF16_DIR}/runtime/scal-gaudi2-direct.json"
        --pack "${PACK_DIR}/qwen4_bf16.ep4w"
        --ple-manifest "${PACK_DIR}/ple_mmap_manifest.json"
        --mtp-k "${MTP_K}"
    )
    if [[ "${SPEC_MODE}" == "dflash2" ]]; then
        serve_args+=(--df2-pack "${PACK_DIR}/qwen4_dflash2_bf16.ep4w")
    else
        serve_args+=(--no-dflash2)
    fi

    echo "[bf16.sh] Launching Qwen4-35B-A3B BF16 on module=${MODULE_ID} (NUMA ${NUMA_NODE}), port=${PORT}, spec=${SPEC_MODE}, max_ctx=${KV_CAP}, max_slots=${MAX_SLOTS}, kv_pages=${KV_PAGES}..."
    local numa_prefix=()
    if command -v numactl >/dev/null 2>&1; then
        numa_prefix=(numactl --cpunodebind="${NUMA_NODE}" --membind="${NUMA_NODE}")
    fi

    HABANA_VISIBLE_MODULES="${MODULE_ID}" \
    HLS_MODULE_ID="${MODULE_ID}" \
    QWEN4_BF16_ROOT="${BF16_DIR}" \
    QWEN4_PACK_DIR="${PACK_DIR}" \
    OMP_NUM_THREADS=16 \
    GOMP_SPINCOUNT=1000000 \
    LOG_LEVEL_ALL=6 \
    LOG_LEVEL_SYN_API=6 \
    LOG_LEVEL_HCL=6 \
    setsid nohup "${numa_prefix[@]}" "${SERVE_BIN}" "${serve_args[@]}" \
        </dev/null > "${SERVE_LOG}" 2>&1 &
    local serve_pid=$!
    echo "${serve_pid}" > "${SERVE_PID_FILE}"

    echo "[bf16.sh] Waiting for qwen4_serve (PID ${serve_pid}) to load weights and initialize Gaudi2 module ${MODULE_ID}..."
    local ready=0
    for _ in $(seq 1 240); do
        if ! is_pid_alive "${serve_pid}"; then
            echo "FATAL: qwen4_serve exited prematurely! Tail of ${SERVE_LOG}:" >&2
            tail -n 40 "${SERVE_LOG}" >&2
            rm -f "${SERVE_PID_FILE}"
            exit 1
        fi
        if [[ -S "${SOCK_PATH}" ]]; then
            if "${PYTHON_BIN}" -c "
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(2.0)
s.connect('${SOCK_PATH}')
s.sendall(struct.pack('<3I', 0x51574E34, 1, 0))
m, t, l = struct.unpack('<3I', s.recv(12))
assert m == 0x51574E34 and t == 2
print(s.recv(l).decode())
s.close()
" 2>/dev/null; then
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

    local gw_args=(--host "${HOST}" --port "${PORT}" --sock "${SOCK_PATH}" --model-dir "${MODEL_DIR}")
    if [[ "${FORCE_GREEDY}" == "1" ]]; then gw_args+=(--force-greedy); fi
    setsid nohup "${PYTHON_BIN}" "${GATEWAY_PY}" "${gw_args[@]}" \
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

    echo "[bf16.sh] READY at http://${HOST}:${PORT}/v1/chat/completions"
    echo "  health    : $(curl -s "http://127.0.0.1:${PORT}/health")"
    echo "  serve_pid : ${serve_pid} (${SERVE_LOG})"
    echo "  gw_pid    : ${gw_pid} (${GW_LOG})"
}

do_status() {
    echo "=== Gaudi-qwen4 BF16 Status (module=${MODULE_ID}, port=${PORT}) ==="
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "HTTP /health : $(curl -s "http://127.0.0.1:${PORT}/health")"
    else
        echo "HTTP /health : DOWN (port ${PORT})"
    fi
    echo "Gaudi2 mem   : $(get_card_mem_mib || echo '?') MiB"
}

do_test() {
    echo "=== Testing http://127.0.0.1:${PORT} ==="
    curl -sf "http://127.0.0.1:${PORT}/health"; echo ""
    curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Write a one-line Python function to compute factorial."}],"max_tokens":64,"temperature":0.0}'
    echo ""
}

case "${CMD}" in
    start)  do_start ;;
    stop)   do_stop ;;
    status) do_status ;;
    test)   do_test ;;
esac
