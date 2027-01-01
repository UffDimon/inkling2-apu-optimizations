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
BASIN_KV="0"
BASIN_REFRESH="16"
HOST="127.0.0.1"
PORT="8080"
USE_VISION=0
USE_DRAFT=1
USE_PRUNE=1
DGPU_PIN_EMBD=0
THREADS=""
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./scripts/03-run-server.sh [options] [-- extra llama-server args]

Options:
  --preset auto|16gb|16gb-131k|32gb
                           Memory/context preset (default: auto-detected from RAM)
                             16gb     : 32,768 ctx (+6.3 GiB text / +6.6 GiB Q8_0 vision — zero reboot on 2 GiB VRAM laptops)
                             16gb-131k: 131,072 ctx via --basin-kv 4096 (+5.87 GiB text — zero reboot on 16 GB APUs / 8 GB dGPUs)
                             32gb     : 131,072 dense ctx (+8.69 GiB full text + Q8_0 vision)
  --ctx N                  Override context window size (e.g. 16384, 32768, 65536, 131072)
  --basin-kv W             Enable BasinKV bounded-VRAM sparse global KV cache (e.g. 4096 or 8192; 0 = off)
  --vision                 Enable Vision via mmproj-Inkling-2-Mini-Q8_0.gguf (or BF16 fallback)
  --no-draft               Disable speculative draft head (saves ~0.6 GiB GPU memory; faster on ~15W laptop battery)
  --no-prune               Disable recurrent Top-K=6 MoE pruning (run pure K=8)
  --dgpu-pin-embd          Pin token_embd.weight (~467 MiB) to CPU RAM (useful on 6-8 GB discrete GPUs; omit on UMA APUs)
  --threads N              CPU threads (default: auto-detected physical cores)
  --host ADDR              Listen host (default: 127.0.0.1)
  --port PORT              Listen port (default: 8080)
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --preset)         PRESET="$2"; shift 2 ;;
        --ctx)            CTX="$2"; shift 2 ;;
        --basin-kv)       BASIN_KV="$2"; shift 2 ;;
        --vision)         USE_VISION=1; shift ;;
        --no-draft)       USE_DRAFT=0; shift ;;
        --no-prune)       USE_PRUNE=0; shift ;;
        --dgpu-pin-embd)  DGPU_PIN_EMBD=1; shift ;;
        --threads)        THREADS="$2"; shift 2 ;;
        --host)           HOST="$2"; shift 2 ;;
        --port)           PORT="$2"; shift 2 ;;
        -h|--help)        usage; exit 0 ;;
        --)               shift; EXTRA_ARGS+=("$@"); break ;;
        *)                EXTRA_ARGS+=("$1"); shift ;;
    esac
done

SERVER_BIN="$BIN_DIR/llama-server"
MODEL_GGUF="$MODEL_DIR/neutrino-2-packed.gguf"
DRAFT_GGUF="$MODEL_DIR/neutrino-2-draft.gguf"
MMPROJ_Q8="$MODEL_DIR/mmproj-Inkling-2-Mini-Q8_0.gguf"
MMPROJ_BF16="$MODEL_DIR/mmproj-Inkling-2-Mini-BF16.gguf"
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
        16gb)      CTX=32768 ;;
        16gb-131k) CTX=131072; [[ "$BASIN_KV" == "0" ]] && BASIN_KV=4096 ;;
        32gb)      CTX=131072 ;;
        *)         echo "Unknown preset: $PRESET (use auto, 16gb, 16gb-131k, or 32gb)" >&2; exit 1 ;;
    esac
fi

# Friendly non-fatal check of combined Linux amdgpu GPU pool (BIOS VRAM + GTT)
GTT_PATH="$(ls /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null | head -n 1 || true)"
GPU_POOL_STR=""
if [[ -n "$GTT_PATH" ]]; then
    DEV_DIR="$(dirname "$GTT_PATH")"
    GTT_BYTES="$(cat "$GTT_PATH")"
    VRAM_BYTES=0
    [[ -f "$DEV_DIR/mem_info_vram_total" ]] && VRAM_BYTES="$(cat "$DEV_DIR/mem_info_vram_total")"
    TOTAL_MIB="$(( (GTT_BYTES + VRAM_BYTES) / 1048576 ))"
    GTT_GIB="$(awk -v b="$GTT_BYTES" 'BEGIN {printf "%.1f", b/1073741824}')"
    VRAM_GIB="$(awk -v b="$VRAM_BYTES" 'BEGIN {printf "%.1f", b/1073741824}')"
    TOTAL_GIB="$(awk -v b="$((GTT_BYTES + VRAM_BYTES))" 'BEGIN {printf "%.1f", b/1073741824}')"
    GPU_POOL_STR="${TOTAL_GIB} GiB (${VRAM_GIB} VRAM + ${GTT_GIB} GTT)"
    NEED_MIB=7900
    [[ "$PRESET" == "32gb" && "$BASIN_KV" == "0" ]] && NEED_MIB=10800
    if (( TOTAL_MIB < NEED_MIB )); then
        NEED_GIB="$(awk -v m="$NEED_MIB" 'BEGIN {printf "%.1f", m/1024}')"
        echo "WARNING: Detected combined amdgpu pool is ${GPU_POOL_STR} (recommend >= ${NEED_GIB} GiB for preset '$PRESET')." >&2
        echo "         Tip: pass --preset 16gb-131k (--basin-kv 4096) to fit in <7 GiB, or see README.md Step 0 to increase amdgpu.gttsize." >&2
    fi
fi

export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_VK_MAX_NODES_PER_SUBMIT="${GGML_VK_MAX_NODES_PER_SUBMIT:-400}"
export GGML_VK_ALLOW_GRAPHICS_QUEUE="${GGML_VK_ALLOW_GRAPHICS_QUEUE:-1}"

if [[ "$USE_PRUNE" -eq 1 ]]; then
    # Verified Pareto optimum: keeps full K=8 on Prelude, Pass 0, Coda, and physical
    # layers 9,11,17 (incl. both recurrent Global Full Attention layers), while pruning
    # the 9 local SWA loop layers to K=6 (+4.8% speed, -52% Max KLD vs uniform K=6).
    # INK_MOE_MAX_TOKENS=8 matches --spec-ngram-mod-n-max 7 (1 + 7 = 8 <= GGML_VK_TB_GROUP_FEW=8).
    export INK_MOE_TOP_K="${INK_MOE_TOP_K:-6}"
    export INK_MOE_RECURRENT_ONLY="${INK_MOE_RECURRENT_ONLY:-1}"
    export INK_MOE_MAX_TOKENS="${INK_MOE_MAX_TOKENS:-8}"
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
    --chat-template-kwargs '{"add_generation_prompt":false}'
    --jinja
)

if [[ -f "$TEMPLATE_FILE" ]]; then
    CMD+=(--chat-template-file "$TEMPLATE_FILE")
fi

if (( BASIN_KV > 0 )); then
    CMD+=(--basin-kv "$BASIN_KV" --basin-kv-refresh "$BASIN_REFRESH")
fi

if [[ "$DGPU_PIN_EMBD" -eq 1 ]]; then
    CMD+=(-ot 'token_embd\.weight=CPU')
fi

if [[ "$USE_DRAFT" -eq 1 && -f "$DRAFT_GGUF" ]]; then
    CMD+=(
        -md "$DRAFT_GGUF" -ngld 99
        --spec-type ngram-mod,draft-dspark
        --spec-draft-n-max 2 --spec-draft-n-ubatch 128
        --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 7
    )
fi

if [[ "$USE_VISION" -eq 1 ]]; then
    if [[ -f "$MMPROJ_Q8" ]]; then
        CMD+=(--mmproj "$MMPROJ_Q8")
    elif [[ -f "$MMPROJ_BF16" ]]; then
        CMD+=(--mmproj "$MMPROJ_BF16")
    else
        echo "WARNING: --vision requested but neither $MMPROJ_Q8 nor $MMPROJ_BF16 was found. Re-run ./scripts/02-convert-weights.sh --vision" >&2
    fi
fi

CMD+=("${EXTRA_ARGS[@]}")

echo "==> Starting Neutrino-2 v2 on AMD Vulkan"
echo "    RAM detected : ${MEM_GIB} GiB | Preset: ${PRESET} | Context: ${CTX} (Q8_0 KV, BasinKV=${BASIN_KV})"
[[ -n "$GPU_POOL_STR" ]] && echo "    AMD GPU pool : ${GPU_POOL_STR}"
echo "    CPU threads  : ${THREADS} physical cores | MoE Top-K: ${INK_MOE_TOP_K} (exempt: ${INK_MOE_EXEMPT_LAYERS:-none}, max_tok=${INK_MOE_MAX_TOKENS:-4})"
echo "    WebUI & API  : http://${HOST}:${PORT}/"
echo ""
exec "${CMD[@]}"
