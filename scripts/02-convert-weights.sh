#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Step 2: Download Neutrino-2 + Draft weights + fixed chat_template.jinja
# (+ optional Inkling-2-Mini Q8_0 mmproj for Vision) directly from Hugging Face,
# verify SHA-256 checksums, and convert to GGUF in an isolated Python venv.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work}"
MODEL_DIR="${MODEL_DIR:-$WORK_DIR/models}"
DANSLO_DIR="$WORK_DIR/neutrino2-vulkan"
VENV_DIR="$WORK_DIR/convert-venv"

WITH_VISION=0
WITH_VISION_BF16=0
CLEANUP_RAW=0

WEIGHTS_URL="https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-server.weights"
WEIGHTS_SHA="6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be"

DRAFT_URL="https://huggingface.co/FermionResearch/Neutrino-2-Draft/resolve/main/neutrino-2-draft-server.weights"
DRAFT_SHA="944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718"

TEMPLATE_URL="https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/chat_template.jinja"

# Official ggml-org Q8_0 vision projector (346 MB / 330 MiB): -282 MiB smaller than BF16,
# ~10% faster image prefill, ~5-8% faster vision decode, exact OCR/chart parity, and fits
# stock 16 GB laptops (2 GiB VRAM + 6.66 GiB GTT) without kernel parameters.
MMPROJ_Q8_URL="https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/mmproj-Inkling-2-Mini-Q8_0.gguf"
MMPROJ_Q8_SHA="233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb"

MMPROJ_BF16_URL="https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/mmproj-Inkling-2-Mini-BF16.gguf"

usage() {
    cat <<'EOF'
Usage: ./scripts/02-convert-weights.sh [options]

Options:
  --vision         Also download mmproj-Inkling-2-Mini-Q8_0.gguf (~346 MB, recommended) for image input
  --vision-bf16    Download full BF16 mmproj-Inkling-2-Mini-BF16.gguf (~642 MB) instead of Q8_0
  --cleanup-raw    Delete the ~4.9 GB raw .weights files after GGUF conversion succeeds
  --model-dir DIR  Output directory for weights/GGUFs (default: ./work/models)
  --work-dir DIR   Working directory from Step 1 (default: ./work)
  -h, --help       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --vision)        WITH_VISION=1; shift ;;
        --vision-bf16)   WITH_VISION_BF16=1; shift ;;
        --cleanup-raw)   CLEANUP_RAW=1; shift ;;
        --model-dir)     MODEL_DIR="$2"; shift 2 ;;
        --work-dir)      WORK_DIR="$2"; DANSLO_DIR="$WORK_DIR/neutrino2-vulkan"; VENV_DIR="$WORK_DIR/convert-venv"; shift 2 ;;
        -h|--help)       usage; exit 0 ;;
        *)               echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ ! -f "$DANSLO_DIR/convert_neutrino2_to_gguf.py" ]]; then
    echo "Error: $DANSLO_DIR/convert_neutrino2_to_gguf.py not found." >&2
    echo "Run ./scripts/01-build-engine.sh first." >&2
    exit 1
fi

cat <<'EOF'
==> License Notice:
    This script downloads Fermion Research's Neutrino-2 weights directly from Hugging Face.
    The weights and converted GGUF files are governed by the Fermion Community License 1.1:
      https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md
    (Free for personal/non-commercial, research/education, and orgs <$1M revenue & funding.)
EOF

mkdir -p "$MODEL_DIR"

fetch_checked() {
    local url="$1"
    local dst="$2"
    local sha="${3:-}"
    if [[ ! -f "$dst" ]]; then
        echo "==> Downloading $(basename "$dst")..."
        curl -L --fail -C - -o "${dst}.part" "$url"
        mv "${dst}.part" "$dst"
    else
        echo "==> Already present: $(basename "$dst")"
    fi
    if [[ -n "$sha" ]]; then
        echo "==> Verifying SHA-256 of $(basename "$dst")..."
        echo "$sha  $dst" | sha256sum -c -
    fi
}

WEIGHTS_FILE="$MODEL_DIR/neutrino-2-server.weights"
DRAFT_RAW="$MODEL_DIR/neutrino-2-draft-server.weights"
PACKED_GGUF="$MODEL_DIR/neutrino-2-packed.gguf"
DRAFT_GGUF="$MODEL_DIR/neutrino-2-draft.gguf"
TEMPLATE_FILE="$MODEL_DIR/chat_template.jinja"
MMPROJ_Q8_GGUF="$MODEL_DIR/mmproj-Inkling-2-Mini-Q8_0.gguf"
MMPROJ_BF16_GGUF="$MODEL_DIR/mmproj-Inkling-2-Mini-BF16.gguf"

fetch_checked "$WEIGHTS_URL" "$WEIGHTS_FILE" "$WEIGHTS_SHA"
fetch_checked "$DRAFT_URL" "$DRAFT_RAW" "$DRAFT_SHA"
echo "==> Fetching latest chat_template.jinja (includes HF #14 tool_call_id & HF #34 tool-prefill fixes)..."
curl -sSL --fail -o "$TEMPLATE_FILE" "$TEMPLATE_URL"

if [[ "$WITH_VISION" -eq 1 ]]; then
    fetch_checked "$MMPROJ_Q8_URL" "$MMPROJ_Q8_GGUF" "$MMPROJ_Q8_SHA"
fi
if [[ "$WITH_VISION_BF16" -eq 1 ]]; then
    fetch_checked "$MMPROJ_BF16_URL" "$MMPROJ_BF16_GGUF"
fi

if [[ ! -f "$PACKED_GGUF" || ! -f "$DRAFT_GGUF" ]]; then
    echo "==> Setting up isolated Python venv ($VENV_DIR) with CPU-only PyTorch + fermion-research..."
    if [[ ! -d "$VENV_DIR" ]]; then
        python3 -m venv "$VENV_DIR"
    fi
    "$VENV_DIR/bin/pip" install --quiet --upgrade pip
    # Install CPU-only PyTorch first so pip does not pull multi-GB CUDA wheels on AMD APUs
    "$VENV_DIR/bin/pip" install --quiet --index-url https://download.pytorch.org/whl/cpu torch
    "$VENV_DIR/bin/pip" install --quiet numpy gguf pyyaml fermion-research

    if [[ ! -f "$PACKED_GGUF" ]]; then
        echo "==> Converting neutrino-2-server.weights -> neutrino-2-packed.gguf (~5.2 GB)..."
        "$VENV_DIR/bin/python" "$DANSLO_DIR/convert_neutrino2_to_gguf.py" \
            "$WEIGHTS_FILE" --mode packed --out "$PACKED_GGUF"
    fi
    if [[ ! -f "$DRAFT_GGUF" ]]; then
        echo "==> Converting neutrino-2-draft-server.weights -> neutrino-2-draft.gguf (~0.24 GB)..."
        "$VENV_DIR/bin/python" "$DANSLO_DIR/convert_neutrino2_to_gguf.py" \
            "$WEIGHTS_FILE" --draft "$DRAFT_RAW" --out "$DRAFT_GGUF"
    fi
else
    echo "==> Both GGUF files already converted in $MODEL_DIR."
fi

if [[ "$CLEANUP_RAW" -eq 1 && -f "$PACKED_GGUF" && -f "$DRAFT_GGUF" ]]; then
    echo "==> Removing raw .weights files (--cleanup-raw)..."
    rm -f "$WEIGHTS_FILE" "$DRAFT_RAW"
fi

echo ""
echo "Weights ready in $MODEL_DIR:"
ls -lh "$PACKED_GGUF" "$DRAFT_GGUF" "$TEMPLATE_FILE"
[[ -f "$MMPROJ_Q8_GGUF" ]] && ls -lh "$MMPROJ_Q8_GGUF"
[[ -f "$MMPROJ_BF16_GGUF" ]] && ls -lh "$MMPROJ_BF16_GGUF"
echo ""
echo "Next step: ./scripts/03-run-server.sh"
