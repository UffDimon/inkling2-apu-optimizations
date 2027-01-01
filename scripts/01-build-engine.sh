#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Step 1: Clone pinned llama.cpp v1.1.1 + danslo/neutrino2-vulkan (8269598),
# apply upstream Vega/Neutrino-2 patches + v2 stability backports, Zen 3/Vega 7
# AVX2/shader add-on, and v2 runtime optimizations (lazy tool grammar, draft
# h_nextn fast-path, BasinKV), and build Vulkan binaries + verification tests.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work}"
LLAMA_TAG="v1.1.1"
DANSLO_REV="82695989d15d"
APPLY_BACKPORTS=1
APPLY_ADDON=1
APPLY_V2_RUNTIME=1
JOBS="$(nproc)"

usage() {
    cat <<'EOF'
Usage: ./scripts/01-build-engine.sh [options]

Options:
  --upstream-only    Build with only danslo/neutrino2-vulkan patches (skip optional
                     backports, AVX2/MoE add-on, and v2 runtime optimizations)
  --no-backports     Skip patches/upstream-llama-cpp-backports.patch (12 upstream PRs)
  --no-addon         Skip patches/neutrino2-vega7-addon.patch (AVX2 + MoE exempt + SINGLE_DOT)
  --no-v2-runtime    Skip patches/neutrino2-v2-runtime-opt.patch (lazy tool grammar + draft fast-path + BasinKV)
  --jobs N           Parallel build jobs (default: nproc)
  --work-dir DIR     Build directory (default: ./work)
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --upstream-only)  APPLY_BACKPORTS=0; APPLY_ADDON=0; APPLY_V2_RUNTIME=0; shift ;;
        --no-backports)   APPLY_BACKPORTS=0; shift ;;
        --no-addon)       APPLY_ADDON=0; shift ;;
        --no-v2-runtime)  APPLY_V2_RUNTIME=0; shift ;;
        --jobs)           JOBS="$2"; shift 2 ;;
        --work-dir)       WORK_DIR="$2"; shift 2 ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

echo "==> Checking build prerequisites..."
missing=()
for bin in git cmake ninja g++ glslc curl; do
    command -v "$bin" >/dev/null 2>&1 || missing+=("$bin")
done
if [[ ! -f /usr/include/vulkan/vulkan.h ]]; then
    missing+=("vulkan-headers")
fi
if [[ ! -f /usr/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake && ! -f /usr/lib/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake && ! -f /usr/include/spirv/unified1/spirv.h ]]; then
    missing+=("spirv-headers")
fi
if (( ${#missing[@]} > 0 )); then
    echo "Missing required tools/headers: ${missing[*]}" >&2
    echo "On Arch / CachyOS Linux, install them with:" >&2
    echo "  sudo pacman -S --needed base-devel git cmake ninja shaderc vulkan-headers spirv-headers vulkan-icd-loader vulkan-radeon curl python" >&2
    exit 1
fi

if command -v vulkaninfo >/dev/null 2>&1; then
    echo "==> Detected Vulkan GPU(s):"
    vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo' || true
fi

mkdir -p "$WORK_DIR"
LLAMA_DIR="$WORK_DIR/llama.cpp-$LLAMA_TAG"
DANSLO_DIR="$WORK_DIR/neutrino2-vulkan"

if [[ ! -d "$DANSLO_DIR/.git" ]]; then
    echo "==> Cloning danslo/neutrino2-vulkan..."
    git clone https://github.com/danslo/neutrino2-vulkan.git "$DANSLO_DIR"
fi
echo "==> Checking out tested danslo/neutrino2-vulkan revision ($DANSLO_REV)..."
git -C "$DANSLO_DIR" fetch --quiet origin || true
git -C "$DANSLO_DIR" checkout --quiet "$DANSLO_REV"

if [[ -d "$LLAMA_DIR" ]]; then
    echo "==> Resetting existing $LLAMA_DIR to clean $LLAMA_TAG..."
    git -C "$LLAMA_DIR" reset --hard --quiet HEAD
    git -C "$LLAMA_DIR" clean -fdx -e build-vk --quiet
    git -C "$LLAMA_DIR" checkout --quiet "$LLAMA_TAG"
else
    echo "==> Cloning ggml-org/llama.cpp ($LLAMA_TAG)..."
    git clone --branch "$LLAMA_TAG" --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

echo "==> Applying danslo/neutrino2-vulkan patches (15 patches, incl. Vega 7 emulated-dot-product)..."
DANSLO_PATCHES=(
    llama.cpp-neutrino2
    opt-1-merged-ops
    opt-2-expert-shader
    opt-3-native-bits
    opt-4-merged-bias
    opt-5-decoder
    opt-6-control-gates
    opt-7-parallel-attention
    opt-8-cache-lines
    opt-9-submissions
    opt-10-small-batches
    opt-11-split-tiles
    opt-12-fewer-waits
    emulated-dot-product
    draft-head
)
for p in "${DANSLO_PATCHES[@]}"; do
    git -C "$LLAMA_DIR" apply "$DANSLO_DIR/patches/${p}.patch"
done

if [[ "$APPLY_BACKPORTS" -eq 1 ]]; then
    echo "==> Applying 12 upstream llama.cpp Vulkan stability/perf backports..."
    git -C "$LLAMA_DIR" apply "$REPO_ROOT/patches/upstream-llama-cpp-backports.patch"
fi

if [[ "$APPLY_ADDON" -eq 1 ]]; then
    echo "==> Applying Vega 7 / Zen 3 add-on (AVX2 nf/trellis/expf4 + INK_MOE_EXEMPT_LAYERS + SINGLE_DOT)..."
    git -C "$LLAMA_DIR" apply "$REPO_ROOT/patches/neutrino2-vega7-addon.patch"
fi

TARGETS=(llama-server llama-bench llama-cli test-backend-ops)
if [[ "$APPLY_V2_RUNTIME" -eq 1 ]]; then
    echo "==> Applying v2 runtime optimizations (lazy tool grammar + draft h_nextn fast-path + Vulkan BasinKV)..."
    git -C "$LLAMA_DIR" apply "$REPO_ROOT/patches/neutrino2-v2-runtime-opt.patch"
    TARGETS+=(test-basin-kv)
fi

echo "==> Configuring CMake (Vulkan + Native CPU + Release)..."
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build-vk" -G Ninja \
    -DGGML_VULKAN=ON \
    -DGGML_NATIVE=ON \
    -DCMAKE_BUILD_TYPE=Release

echo "==> Building ${TARGETS[*]} (-j $JOBS)..."
cmake --build "$LLAMA_DIR/build-vk" \
    --target "${TARGETS[@]}" \
    -j "$JOBS"

echo ""
echo "Build complete!"
echo "  Binaries: $LLAMA_DIR/build-vk/bin/"
echo "  Optional GPU self-test: ./scripts/04-check-vulkan.sh"
echo "  Next step: ./scripts/02-convert-weights.sh"
