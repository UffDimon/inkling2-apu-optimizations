#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Step 3: Auto-detect CPU physical cores and system RAM (16GB vs 32GB preset),
# verify AMD GTT memory pool headroom, and launch llama-server + built-in WebUI.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work}"
MODEL_DIR="${MODEL_DIR:-$WORK_DIR/models}"
BIN_DIR="${BIN_DIR:-$WORK_DIR/llama.cpp-v1.1.1/build-vk/bin}"

PRESET="auto"
CTX=""
HOST="127.0.0.1"
PORT="8080"
USE_VISION=0
USE_DRAFT=1
USE_PRUNE=1
THREADS=""
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./scripts/03-run-server.sh [options] [-- extra llama-server args]

Options:
  --preset auto|16gb|32gb  Memory/context preset (default: auto-detected from RAM)
                             16gb: 32,768 ctx (+6.3 GiB GTT text / +7.1 GiB vision)
                             32gb: 131,072 ctx (+9.0 GiB GTT full text + vision)
  --ctx N                  Override context window size (e.g. 16384, 32768, 65536, 131072)
  --vision                 Enable Vision via mmproj-Inkling-2-Mini-BF16.gguf if present
  --no-draft               Disable speculative draft head (saves ~0.6 GiB GTT)
  --no-prune               Disable recurrent Top-K=6 MoE pruning (run pure K=8)
  --threads N              CPU threads (default: auto-detected physical cores)
  --host ADDR              Listen host (default: 127.0.0.1)
  --port PORT              Listen port (default: 8080)
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --preset)   PRESET="$2"; shift 2 ;;
        --ctx)      CTX="$2"; shift 2 ;;
        --vision)   USE_VISION=1; shift ;;
        --no-draft) USE_DRAFT=0; shift ;;
        --no-prune) USE_PRUNE=0; shift ;;
        --threads)  THREADS="$2"; shift 2 ;;
        --host)     HOST="$2"; shift 2 ;;
        --port)     PORT="$2"; shift 2 ;;
        -h|--help)  usage; exit 0 ;;
        --)         shift; EXTRA_ARGS+=("$@"); break ;;
        *)          EXTRA_ARGS+=("$1"); shift ;;
    esac
done

SERVER_BIN="$BIN_DIR/llama-server"
MODEL_GGUF="$MODEL_DIR/neutrino-2-packed.gguf"
DRAFT_GGUF="$MODEL_DIR/neutrino-2-draft.gguf"
MMPROJ_GGUF="$MODEL_DIR/mmproj-Inkling-2-Mini-BF16.gguf"
TEMPLATE_FILE="$MODEL_DIR/chat_template.jinja"

if [[ ! -x "$SERVER_BIN" ]]; then
    echo "Error: $SERVER_BIN not found. Run ./scripts/01-build-engine.sh first." >&2
    exit 1
fi
if [[ ! -f "$MODEL_GGUF" ]]; then
    echo "Error: $MODEL_GGUF not found. Run ./scripts/02-convert-weights.sh first." >&2
    exit 1
fi

# Detect physical core count cleanly across 4C/6C/8C+ Ryzen APUs
if [[ -z "$THREADS" ]]; then
    if command -v lscpu >/dev/null 2>&1; then
        THREADS="$(lscpu -p=CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)"
    fi
    if [[ -z "$THREADS" || "$THREADS" -lt 1 ]]; then
        THREADS="$(( $(nproc) / 2 ))"
        (( THREADS < 1 )) && THREADS=1
    fi
fi

# Detect total system RAM in GiB
MEM_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
MEM_GIB="$(( MEM_KB / 1048576 ))"
if [[ "$PRESET" == "auto" ]]; then
    if (( MEM_GIB >= 24 )); then
        PRESET="32gb"
    else
        PRESET="16gb"
    fi
fi

if [[ -z "$CTX" ]]; then
    case "$PRESET" in
        16gb) CTX=32768 ;;
        32gb) CTX=131072 ;;
        *)    echo "Unknown preset: $PRESET (use auto, 16gb, or 32gb)" >&2; exit 1 ;;
    esac
fi

# Friendly non-fatal check of Linux amdgpu GTT pool size
GTT_PATH="$(ls /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null | head -n 1 || true)"
if [[ -n "$GTT_PATH" ]]; then
    GTT_BYTES="$(cat "$GTT_PATH")"
    GTT_GIB="$(( GTT_BYTES / 1073741824 ))"
    NEED_GIB=8
    [[ "$PRESET" == "32gb" ]] && NEED_GIB=11
    if (( GTT_GIB < NEED_GIB )); then
        echo "WARNING: Detected amdgpu GTT pool is only ${GTT_GIB} GiB (recommend >= ${NEED_GIB} GiB for preset '$PRESET')." >&2
        echo "         See README.md Step 0 to increase amdgpu.gttsize / ttm.pages_limit on your kernel command line." >&2
    fi
fi

export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_VK_MAX_NODES_PER_SUBMIT="${GGML_VK_MAX_NODES_PER_SUBMIT:-400}"

if [[ "$USE_PRUNE" -eq 1 ]]; then
    # Verified Pareto optimum on Vega 7: keeps full K=8 on Prelude, Pass 0, Coda,
    # and physical layers 9,11,17 (incl. both recurrent Global Full Attention layers),
    # while pruning the 9 local SWA loop layers to K=6 (+4.8% speed, -52% Max KLD vs uniform K=6).
    export INK_MOE_TOP_K="${INK_MOE_TOP_K:-6}"
    export INK_MOE_RECURRENT_ONLY="${INK_MOE_RECURRENT_ONLY:-1}"
    export INK_MOE_MAX_TOKENS="${INK_MOE_MAX_TOKENS:-4}"
    export INK_MOE_EXEMPT_LAYERS="${INK_MOE_EXEMPT_LAYERS:-9,11,17}"
else
    export INK_MOE_TOP_K=8
fi

CMD=(
    "$SERVER_BIN"
    -m "$MODEL_GGUF"
    --alias "Neutrino-2"
    --host "$HOST" --port "$PORT"
    -ngl 99
    -t "$THREADS"
    -fa on
    -ctk q8_0 -ctv q8_0
    -c "$CTX"
    -np 1 -ub 512
    --temp 0.6 --top-p 0.95 --top-k 0
    --reasoning-effort low --reasoning-budget 256 --no-reasoning-preserve
    --jinja
)

if [[ -f "$TEMPLATE_FILE" ]]; then
    CMD+=(--chat-template-file "$TEMPLATE_FILE")
fi

if [[ "$USE_DRAFT" -eq 1 && -f "$DRAFT_GGUF" ]]; then
    CMD+=(
        -md "$DRAFT_GGUF" -ngld 99
        --spec-type ngram-mod,draft-dspark
        --spec-draft-n-max 2 --spec-draft-n-ubatch 128
        --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 8
    )
fi

if [[ "$USE_VISION" -eq 1 ]]; then
    if [[ -f "$MMPROJ_GGUF" ]]; then
        CMD+=(--mmproj "$MMPROJ_GGUF")
    else
        echo "WARNING: --vision requested but $MMPROJ_GGUF not found. Re-run ./scripts/02-convert-weights.sh --vision" >&2
    fi
fi

CMD+=("${EXTRA_ARGS[@]}")

echo "==> Starting Neutrino-2 on Vega Vulkan"
echo "    RAM detected : ${MEM_GIB} GiB | Preset: ${PRESET} | Context: ${CTX} (Q8_0 KV)"
echo "    CPU threads  : ${THREADS} physical cores | MoE Top-K: ${INK_MOE_TOP_K} (exempt: ${INK_MOE_EXEMPT_LAYERS:-none})"
echo "    WebUI & API  : http://${HOST}:${PORT}/"
echo ""
exec "${CMD[@]}"
