#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-command launcher for Qwen4-35B-A3B (BF16) 1-GPU Direct-SCAL Engine + OpenAI SSE Gateway.
#
# Usage:
#   scripts/run_qwen4_bf16.sh start  [--module 7] [--port 8086] [--socket /tmp/qwen4_bf16.sock] [--spec-mode dflash2] [--kv-cap 524288] [--max-slots 64] [--kv-pages 3072]
#   scripts/run_qwen4_bf16.sh stop   [--module 7] [--port 8086] [--socket /tmp/qwen4_bf16.sock]
#   scripts/run_qwen4_bf16.sh status [--module 7] [--port 8086]
#   scripts/run_qwen4_bf16.sh test   [--port 8086]
#
# STRICT HARDWARE ISOLATION:
#   - ONLY reserved Gaudi2 modules {1, 4, 6, 7} are permitted!
#   - NEVER touches modules {0, 2, 3, 5}!
#   - NEVER sends SIGKILL to qwen4_serve (always graceful SIGTERM + clean wait!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SERVE_BIN="${QWEN4_SERVE_BIN:-${ROOT_DIR}/direct/build_serve/qwen4_serve}"
GATEWAY_PY="${ROOT_DIR}/gateway/qwen4_gateway.py"
PYTHON_BIN="${QWEN4_PYTHON:-python3}"
MODEL_DIR="${QWEN4_MODEL_DIR:-${HOME}/models/Qwen4-35B-A3B}"

CMD="${1:-}"
if [[ -z "${CMD}" ]]; then
    echo "Usage: $0 {start|stop|status|test} [--module 7] [--port 8086] [--socket /tmp/qwen4_bf16.sock] [--spec-mode dflash2|mtp|none] [--kv-cap 524288] [--max-slots 64] [--kv-pages 3072] [--mtp-k 3]" >&2
    exit 2
fi
shift || true

MODULE_ID="${QWEN4_MODULE_ID:-7}"
PORT="${QWEN4_PORT:-8086}"
HOST="${QWEN4_HOST:-0.0.0.0}"
SOCK_PATH="${QWEN4_SOCK:-/tmp/qwen4_bf16.sock}"
SPEC_MODE="${QWEN4_SPEC_MODE:-dflash2}"
KV_CAP="${QWEN4_KV_CAP:-524288}"
MAX_SLOTS="${QWEN4_MAX_SLOTS:-64}"
KV_PAGES="${QWEN4_KV_PAGES:-3072}"
SLOT_KV_CAP="${QWEN4_SLOT_KV_CAP:-524288}"
MTP_K="${QWEN4_MTP_K:-3}"
FORCE_GREEDY="${QWEN4_FORCE_GREEDY:-0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --module)       MODULE_ID="$2"; shift 2 ;;
        --port)         PORT="$2"; shift 2 ;;
        --host)         HOST="$2"; shift 2 ;;
        --socket|--sock) SOCK_PATH="$2"; shift 2 ;;
        --spec-mode)    SPEC_MODE="$2"; shift 2 ;;
        --kv-cap)       KV_CAP="$2"; shift 2 ;;
        --max-slots)    MAX_SLOTS="$2"; shift 2 ;;
        --kv-pages)     KV_PAGES="$2"; shift 2 ;;
        --slot-kv-cap)  SLOT_KV_CAP="$2"; shift 2 ;;
        --mtp-k)        MTP_K="$2"; shift 2 ;;
        --force-greedy) FORCE_GREEDY=1; shift 1 ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -n "${QWEN4_ALLOWED_MODULES:-}" && ",${QWEN4_ALLOWED_MODULES}," != *",${MODULE_ID},"* ]]; then
    echo "FATAL: BLOCKED module_id=${MODULE_ID} (QWEN4_ALLOWED_MODULES=${QWEN4_ALLOWED_MODULES})" >&2
    exit 2
fi
NUMA_NODE="${QWEN4_NUMA_NODE:-$(( MODULE_ID < 4 ? 0 : 1 ))}"

SERVE_PID_FILE="/tmp/qwen4_bf16_serve_m${MODULE_ID}.pid"
GW_PID_FILE="/tmp/qwen4_bf16_gw_p${PORT}.pid"
SERVE_LOG="/tmp/qwen4_bf16_serve_m${MODULE_ID}.log"
GW_LOG="/tmp/qwen4_bf16_gw_p${PORT}.log"

is_pid_alive() {
    local pid="$1"
    [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}

get_card_mem_mib() {
    hl-smi -Q module_id,memory.used -f csv,noheader 2>/dev/null \
        | awk -F',' -v m="${MODULE_ID}" '{gsub(/ /,"",$1); if ($1 == m) {gsub(/[^0-9]/,"",$2); print $2; exit}}'
}

do_start() {
    if [[ ! -x "${SERVE_BIN}" ]]; then
        echo "FATAL: Missing qwen4_serve binary at ${SERVE_BIN}" >&2
        exit 1
    fi
    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "FATAL: Missing Python binary at ${PYTHON_BIN}" >&2
        exit 1
    fi

    if [[ -f "${SERVE_PID_FILE}" ]]; then
        local old_pid
        old_pid="$(cat "${SERVE_PID_FILE}" 2>/dev/null || true)"
        if is_pid_alive "${old_pid}"; then
            echo "qwen4_serve (module ${MODULE_ID}) is already running (PID ${old_pid})."
            exit 1
        fi
        rm -f "${SERVE_PID_FILE}"
    fi

    local mem_before
    mem_before="$(get_card_mem_mib || echo "0")"
    if [[ -n "${mem_before}" && "${mem_before}" -gt 1024 ]]; then
        echo "FATAL: Gaudi2 module ${MODULE_ID} already has ${mem_before} MiB allocated (> 1024 MiB)! Refusing to start." >&2
        exit 1
    fi

    # Raise FD limit cleanly for C=64+ concurrent Unix + HTTP SSE connections
    ulimit -n 8192 2>/dev/null || true

    echo "[run_qwen4_bf16] Launching qwen4_serve on module=${MODULE_ID} (NUMA ${NUMA_NODE}), spec=${SPEC_MODE}, slots=${MAX_SLOTS}, kv_pages=${KV_PAGES} (max_ctx=${KV_CAP}), sock=${SOCK_PATH}..."
    rm -f "${SOCK_PATH}"
    if [[ -n "${QWEN4_QSA_SCORE_500K_MODE:-}" ]]; then
        export QWEN4_QSA_SCORE_500K_MODE
    fi
    HABANA_VISIBLE_MODULES="${MODULE_ID}" \
    HLS_MODULE_ID="${MODULE_ID}" \
    OMP_NUM_THREADS=8 \
    GOMP_SPINCOUNT=1000000 \
    LOG_LEVEL_ALL=6 \
    LOG_LEVEL_SYN_API=6 \
    LOG_LEVEL_HCL=6 \
    setsid nohup numactl --cpunodebind="${NUMA_NODE}" --membind="${NUMA_NODE}" \
        "${SERVE_BIN}" \
        --module "${MODULE_ID}" \
        --socket "${SOCK_PATH}" \
        --spec-mode "${SPEC_MODE}" \
        --kv-cap "${KV_CAP}" \
        --max-slots "${MAX_SLOTS}" \
        --kv-pages "${KV_PAGES}" \
        --slot-kv-cap "${SLOT_KV_CAP}" \
        --mtp-k "${MTP_K}" \
        </dev/null > "${SERVE_LOG}" 2>&1 &
    local serve_pid=$!
    echo "${serve_pid}" > "${SERVE_PID_FILE}"

    # Wait up to 90s for Unix socket + MSG_PING readiness
    echo "[run_qwen4_bf16] Waiting for qwen4_serve (PID ${serve_pid}) to load 66 GiB BF16 weights and listen..."
    local ready=0
    for _ in $(seq 1 180); do
        if ! is_pid_alive "${serve_pid}"; then
            echo "FATAL: qwen4_serve exited prematurely! Tail of ${SERVE_LOG}:" >&2
            tail -n 40 "${SERVE_LOG}" >&2
            rm -f "${SERVE_PID_FILE}"
            exit 1
        fi
        if [[ -S "${SOCK_PATH}" ]]; then
            if "${PYTHON_BIN}" -c "
import socket, struct, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(2.0)
s.connect('${SOCK_PATH}')
s.sendall(struct.pack('<3I', 0x51574E34, 1, 0))
hdr = s.recv(12)
m, t, l = struct.unpack('<3I', hdr)
assert m == 0x51574E34 and t == 2
data = s.recv(l)
s.close()
print(data.decode())
" 2>/dev/null; then
                ready=1
                break
            fi
        fi
        sleep 0.5
    done
    if [[ "${ready}" -ne 1 ]]; then
        echo "FATAL: Timed out waiting for qwen4_serve on ${SOCK_PATH}" >&2
        do_stop
        exit 1
    fi

    echo "[run_qwen4_bf16] Launching OpenAI SSE gateway on http://${HOST}:${PORT} -> ${SOCK_PATH} (force_greedy=${FORCE_GREEDY})..."
    local gw_extra=()
    if [[ "${FORCE_GREEDY}" == "1" ]]; then
        gw_extra+=(--force-greedy)
    fi
    setsid nohup "${PYTHON_BIN}" "${GATEWAY_PY}" \
        --host "${HOST}" \
        --port "${PORT}" \
        --sock "${SOCK_PATH}" \
        --model-dir "${MODEL_DIR}" \
        "${gw_extra[@]}" \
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
            gw_ready=1
            break
        fi
        sleep 0.25
    done
    if [[ "${gw_ready}" -ne 1 ]]; then
        echo "FATAL: Timed out waiting for gateway on port ${PORT}" >&2
        do_stop
        exit 1
    fi

    echo "[run_qwen4_bf16] READY! health=$(curl -s "http://127.0.0.1:${PORT}/health")"
    echo "  serve_pid=${serve_pid} (${SERVE_LOG})"
    echo "  gw_pid=${gw_pid} (${GW_LOG})"
}

do_stop() {
    # 1. Stop gateway first
    if [[ -f "${GW_PID_FILE}" ]]; then
        local gw_pid
        gw_pid="$(cat "${GW_PID_FILE}" 2>/dev/null || true)"
        if is_pid_alive "${gw_pid}"; then
            echo "[run_qwen4_bf16] Stopping gateway (PID ${gw_pid})..."
            kill -TERM "${gw_pid}" 2>/dev/null || true
            for _ in $(seq 1 40); do
                if ! is_pid_alive "${gw_pid}"; then break; fi
                sleep 0.25
            done
        fi
        rm -f "${GW_PID_FILE}"
    fi

    # 2. Gracefully stop qwen4_serve with SIGTERM ONLY (NEVER SIGKILL a Gaudi2 process!)
    if [[ -f "${SERVE_PID_FILE}" ]]; then
        local serve_pid
        serve_pid="$(cat "${SERVE_PID_FILE}" 2>/dev/null || true)"
        if is_pid_alive "${serve_pid}"; then
            echo "[run_qwen4_bf16] Sending graceful SIGTERM to qwen4_serve (PID ${serve_pid}, module ${MODULE_ID})..."
            kill -TERM "${serve_pid}" 2>/dev/null || true
            local exited=0
            for _ in $(seq 1 120); do
                if ! is_pid_alive "${serve_pid}"; then
                    exited=1
                    break
                fi
                sleep 0.25
            done
            if [[ "${exited}" -ne 1 ]]; then
                echo "WARNING: qwen4_serve (PID ${serve_pid}) still shutting down after 30s; NOT sending SIGKILL to protect Gaudi2 driver!" >&2
                exit 1
            fi
        fi
        rm -f "${SERVE_PID_FILE}"
    fi

    rm -f "${SOCK_PATH}"
    local mem_after
    mem_after="$(get_card_mem_mib || echo "?")"
    echo "[run_qwen4_bf16] Stopped cleanly. Gaudi2 module ${MODULE_ID} memory: ${mem_after} MiB."
}

do_status() {
    local serve_pid="" gw_pid=""
    [[ -f "${SERVE_PID_FILE}" ]] && serve_pid="$(cat "${SERVE_PID_FILE}" 2>/dev/null || true)"
    [[ -f "${GW_PID_FILE}" ]] && gw_pid="$(cat "${GW_PID_FILE}" 2>/dev/null || true)"
    echo "Module ${MODULE_ID} memory : $(get_card_mem_mib || echo "?") MiB"
    if is_pid_alive "${serve_pid}"; then
        echo "qwen4_serve  : RUNNING (PID ${serve_pid}, sock=${SOCK_PATH})"
    else
        echo "qwen4_serve  : STOPPED"
    fi
    if is_pid_alive "${gw_pid}"; then
        echo "gateway      : RUNNING (PID ${gw_pid}, port=${PORT})"
        echo "health       : $(curl -s "http://127.0.0.1:${PORT}/health" || echo "UNREACHABLE")"
    else
        echo "gateway      : STOPPED"
    fi
}

do_test() {
    echo "=== GET /health ==="
    curl -sf "http://127.0.0.1:${PORT}/health" && echo
    echo "=== GET /v1/models ==="
    curl -sf "http://127.0.0.1:${PORT}/v1/models" && echo
    echo "=== POST /v1/chat/completions (streaming SSE, reasoning_effort=off) ==="
    curl -sfN "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Reply in one short sentence: what is 6 * 7?"}],"max_tokens":32,"temperature":0.0,"reasoning_effort":"off","stream":true}'
    echo
}

case "${CMD}" in
    start)  do_start ;;
    stop)   do_stop ;;
    status) do_status ;;
    test)   do_test ;;
    *)
        echo "Unknown command: ${CMD} (expected start|stop|status|test)" >&2
        exit 2
        ;;
esac
