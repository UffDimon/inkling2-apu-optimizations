#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Step 4 (Optional): Zero-weight Vulkan GPU capability & operator verification check.
# Inspired by paul-cch/which-gguf: catches silent CPU fallback or missing Linux GTT pool
# before you download 5 GB of model weights.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work}"
BIN_DIR="${BIN_DIR:-$WORK_DIR/llama.cpp-v1.1.1/build-vk/bin}"

echo "==> 1. Vulkan Device & Driver Summary"
if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverID|driverInfo|apiVersion' || true
else
    echo "  (vulkaninfo not installed; continuing with ggml-vulkan probe)"
fi

echo ""
echo "==> 2. Linux AMD UMA Pool (BIOS VRAM + GTT) & vm.swappiness"
GTT_PATH="$(ls /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null | head -n 1 || true)"
if [[ -n "$GTT_PATH" ]]; then
    DEV_DIR="$(dirname "$GTT_PATH")"
    GTT_MIB="$(( $(cat "$GTT_PATH") / 1048576 ))"
    VRAM_MIB=0
    [[ -f "$DEV_DIR/mem_info_vram_total" ]] && VRAM_MIB="$(( $(cat "$DEV_DIR/mem_info_vram_total") / 1048576 ))"
    TOT_MIB="$(( VRAM_MIB + GTT_MIB ))"
    echo "  VRAM carve-out : ${VRAM_MIB} MiB"
    echo "  Shared GTT pool: ${GTT_MIB} MiB"
    echo "  Combined pool  : ${TOT_MIB} MiB ($(awk -v m="$TOT_MIB" 'BEGIN {printf "%.2f", m/1024}') GiB)"
    if (( TOT_MIB < 7900 )); then
        echo "  NOTE: Combined pool < 7.8 GiB — either pass '--preset 16gb-131k' (--basin-kv 4096) or add amdgpu.gttsize kernel params."
    else
        echo "  OK: Combined pool >= 7.8 GiB (ready for 32K + Draft + mmproj-Q8_0 Vision)."
    fi
else
    echo "  (/sys/class/drm/card*/device/mem_info_gtt_total not found — discrete GPU or non-amdgpu driver)"
fi
if [[ -f /proc/sys/vm/swappiness ]]; then
    SWP="$(cat /proc/sys/vm/swappiness)"
    echo "  vm.swappiness  : ${SWP} $( (( SWP > 60 )) && echo '(Tip: set vm.swappiness=10 on Arch/CachyOS zram systems)' || echo '(OK)' )"
fi

if [[ ! -x "$BIN_DIR/test-backend-ops" ]]; then
    echo ""
    echo "Skipping operator self-test ($BIN_DIR/test-backend-ops not built yet — run ./scripts/01-build-engine.sh first)."
    exit 0
fi

export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_VK_ALLOW_GRAPHICS_QUEUE=1

if [[ -x "$BIN_DIR/test-basin-kv" ]]; then
    echo ""
    echo "==> 3. Running BasinKV Unit Tests (test-basin-kv)"
    "$BIN_DIR/test-basin-kv"
fi

echo ""
echo "==> 4. Verifying Neutrino-2 Packed Trellis & Normal-Float Shaders on Vulkan0 (zero weights needed)"
for op in MUL_MAT_ID_TB INKLING2_nf INKLING2_mix INKLING2_ctrl_down TOP_K ARGMAX; do
    printf "  Testing %-20s ... " "$op"
    if "$BIN_DIR/test-backend-ops" test -b Vulkan0 -o "$op" >/tmp/n2_vk_check.log 2>&1; then
        if grep -q "0/0 tests passed" /tmp/n2_vk_check.log || grep -q "not supported" /tmp/n2_vk_check.log; then
            echo "FAIL (unsupported on Vulkan0 — check Mesa RADV / Vulkan driver!)"
            cat /tmp/n2_vk_check.log
            exit 1
        fi
        echo "PASS"
    else
        echo "FAIL"
        cat /tmp/n2_vk_check.log
        exit 1
    fi
done
rm -f /tmp/n2_vk_check.log
echo ""
echo "All Neutrino-2 Vulkan GPU capability & shader checks PASSED!"
