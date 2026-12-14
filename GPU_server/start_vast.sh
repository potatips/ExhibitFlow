#!/usr/bin/env bash
# ExhibitFlow GPU Worker — One-Command Vast.ai Launcher
#
# Usage:
#   HF_TOKEN=hf_xxx bash start_vast.sh
#
# Optional env vars:
#   PORT=8001  MODE=full|tracking_seg|tracking  LOCAL=1
#   TUNNEL=quick|named|none  CLOUDFLARE_TUNNEL_TOKEN=...  PUBLIC_GPU_URL=...
#   DATA_DIR=/workspace/gpu_data  HF_HOME=/workspace/.hf_home  GPU_TOKEN=...
set -Eeuo pipefail
trap 'echo "[vast] ERROR at line $LINENO (cmd: $BASH_COMMAND)" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

_load_env_file() {
    local f="$1"
    [ -f "$f" ] || return 0
    echo "[vast] Loading env from $f"
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        case "$line" in
            ''|'#'*) continue ;;
        esac
        line="${line#export }"
        case "$line" in
            *=*)
                local key="${line%%=*}"
                local val="${line#*=}"
                key="${key#"${key%%[![:space:]]*}"}"
                key="${key%"${key##*[![:space:]]}"}"
                [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
                if [[ "$val" =~ ^\"(.*)\"$ ]] || [[ "$val" =~ ^\'(.*)\'$ ]]; then
                    val="${BASH_REMATCH[1]}"
                fi
                if [ -z "${!key:-}" ] && [ -n "$val" ]; then
                    export "$key=$val"
                fi
                ;;
        esac
    done < "$f"
}

if [ -n "${VAST_ENV_FILE:-}" ]; then
    _load_env_file "$VAST_ENV_FILE"
else
    _load_env_file "$SCRIPT_DIR/.env.vast"
    _load_env_file "/workspace/.env.vast"
fi

if [ -f /venv/main/bin/activate ]; then
    # shellcheck disable=SC1091
    . /venv/main/bin/activate
fi
PY="$(command -v python3)"

if [ -d /workspace ] && [ -w /workspace ]; then
    DEFAULT_DATA_DIR="/workspace/gpu_data"
    DEFAULT_HF_HOME="/workspace/.hf_home"
else
    DEFAULT_DATA_DIR="$SCRIPT_DIR/gpu_data"
    DEFAULT_HF_HOME="${XDG_CACHE_HOME:-$HOME/.cache}/huggingface"
fi

PORT="${PORT:-8001}"
MODE="${MODE:-full}"
if [ -z "${TUNNEL:-}" ]; then
    if [ -n "${CLOUDFLARE_TUNNEL_TOKEN:-}" ] && [ -n "${PUBLIC_GPU_URL:-}" ]; then
        TUNNEL="named"
    else
        TUNNEL="quick"
    fi
fi
LOCAL="${LOCAL:-}"
DATA_DIR="${DATA_DIR:-$DEFAULT_DATA_DIR}"
LOG_FILE="${LOG_FILE:-$SCRIPT_DIR/.make/worker.log}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-300}"

export HF_HOME="${HF_HOME:-$DEFAULT_HF_HOME}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export EF_WEIGHTS_DIR="${EF_WEIGHTS_DIR:-$SCRIPT_DIR/weights}"
export EXHIBITFLOW_WORK="${EXHIBITFLOW_WORK:-$SCRIPT_DIR/.make/work}"
export EXHIBITFLOW_SITE_PARALLEL="${EXHIBITFLOW_SITE_PARALLEL:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[vast] Cleaning up any leftover worker / model / tunnel processes..."
if [ -f "$SCRIPT_DIR/.make/worker.pid" ] && kill -0 "$(cat "$SCRIPT_DIR/.make/worker.pid")" 2>/dev/null; then
    echo "[vast] Stopping previous background worker..."
    make stop PY="$PY" || true
fi
STALE_PATTERN='python.*-m worker\.app|llama-server.*--port|exhibitflow_gpu\.tracker_worker|cloudflared.*(--url|run --token)'
if pgrep -f "$STALE_PATTERN" >/dev/null 2>&1; then
    pkill -TERM -f "$STALE_PATTERN" 2>/dev/null || true
    sleep 1
    pkill -KILL -f "$STALE_PATTERN" 2>/dev/null || true
    sleep 0.5
fi

EFFECTIVE_MODE="$MODE"
prev=""
for arg in "$@"; do
    if [ "$prev" = "--mode" ]; then
        EFFECTIVE_MODE="$arg"
        prev=""
        continue
    fi
    case "$arg" in
        --mode) prev="--mode" ;;
        --mode=*) EFFECTIVE_MODE="${arg#--mode=}" ;;
    esac
done

echo "[vast] Checking GPU & idempotent setup (mode=$EFFECTIVE_MODE)..."
make setup PY="$PY" MODE="$EFFECTIVE_MODE" SKIP_LLAMA="${SKIP_LLAMA:-}"

mkdir -p "$DATA_DIR" "$(dirname "$LOG_FILE")"

ARGS=(
    launch.py
    --host 0.0.0.0
    --port "$PORT"
    --mode "$MODE"
    --tunnel "$TUNNEL"
    --data-dir "$DATA_DIR"
    --log-file "$LOG_FILE"
    --health-timeout "$HEALTH_TIMEOUT"
)
if [ -n "$LOCAL" ]; then
    ARGS+=(--local)
fi

echo "[vast] Launching GPU worker in foreground (Ctrl+C to stop)..."
exec "$PY" "${ARGS[@]}" "$@"
