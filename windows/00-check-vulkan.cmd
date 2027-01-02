@echo off
rem SPDX-License-Identifier: MIT
rem Step 0 (Windows): Zero-weight Vulkan GPU capability & operator self-test.
rem Catches WSL2 Dozen translation, outdated Adrenalin drivers, or 512 MB BIOS UMA issues
rem before downloading 5 GB of model weights.
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ========================================================================
echo  Neutrino-2 v2 Windows Vulkan GPU ^& Operator Self-Test
echo ========================================================================
echo.

if defined WSL_DISTRO_NAME (
    echo [WARNING] WSL2 environment detected ^(%WSL_DISTRO_NAME%^)!
    echo           WSL2 routes Vulkan through Microsoft's non-conformant Dozen ^(dzn^)
    echo           Vulkan-on-D3D12 layer, which crashes the speculative draft head
    echo           ^(GGML_ASSERT allow_misalign^) and adds translation overhead.
    echo           Run these scripts natively in Windows PowerShell / Command Prompt instead.
    echo.
)

echo ==^> 1. System RAM ^& Windows WDDM Shared GPU Memory Info
powershell.exe -NoProfile -Command "$cs = Get-CimInstance Win32_ComputerSystem; $ramGiB = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1); $wddmGiB = [math]::Round($ramGiB / 2, 1); Write-Host ('  Total System RAM          : ' + $ramGiB + ' GiB'); Write-Host ('  Expected WDDM Shared Pool : ~' + $wddmGiB + ' GiB (+ dedicated/BIOS UMA VRAM)'); if ($ramGiB -lt 18) { Write-Host '  16 GB Tip: Use -Preset 16gb (32K ctx) or -Preset 16gb-131k (131K ctx via BasinKV, <7 GiB GPU)!' }"
echo.

echo ==^> 2. Vulkan Runtime ^& AMD Adrenalin Driver Check
where vulkaninfo >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    vulkaninfo --summary 2>nul | findstr /I "deviceName driverID driverInfo apiVersion"
    echo.
    echo   Note for AMD Ryzen APU users ^(Vega / 680M / 780M / 890M^):
    echo   - Install latest AMD Software: Adrenalin Edition from amd.com ^(not generic Windows Update display driver^).
    echo   - If an app reports only 0.5 GB GPU memory on Windows, Fermion's standalone CLI ignores
    echo     Windows WDDM host-visible shared Vulkan heaps; this llama.cpp Vulkan build uses full
    echo     shared GPU memory automatically ^(and includes PR #35074 for Adrenalin 26.12.1+ FlashAttention^).
) else (
    echo   ^(vulkaninfo.exe not on PATH — install Vulkan Runtime / AMD Adrenalin or LunarG Vulkan SDK^)
)
echo.

set "BIN_DIR=%~dp0"
if not exist "%BIN_DIR%test-backend-ops.exe" set "BIN_DIR=%~dp0..\work\llama.cpp-v1.1.1\build-vk\bin\"
if not exist "%BIN_DIR%test-backend-ops.exe" set "BIN_DIR=%~dp0..\work\llama.cpp-v1.1.1\build-vk\bin\Release\"

if exist "%BIN_DIR%test-basin-kv.exe" (
    echo ==^> 3. Running BasinKV Unit Tests ^(test-basin-kv.exe^)
    "%BIN_DIR%test-basin-kv.exe"
    if errorlevel 1 (
        echo [FAIL] test-basin-kv.exe failed!
        if "%~1" NEQ "--no-pause" pause
        exit /b 1
    )
    echo.
)

if not exist "%BIN_DIR%test-backend-ops.exe" (
    echo Skipping Vulkan shader self-test ^(test-backend-ops.exe not built yet — run 01-build-windows.ps1 first^).
    if "%~1" NEQ "--no-pause" pause
    exit /b 0
)

set "GGML_VK_ALLOW_GRAPHICS_QUEUE=1"
echo ==^> 4. Verifying Neutrino-2 Packed Trellis ^& Normal-Float Shaders on Vulkan0
for %%O in (MUL_MAT_ID_TB INKLING2_nf INKLING2_mix INKLING2_ctrl_down TOP_K ARGMAX) do (
    <nul set /p "=  Testing %%O ... "
    "%BIN_DIR%test-backend-ops.exe" test -b Vulkan0 -o %%O >"%TEMP%\n2_vk_check.log" 2>&1
    if errorlevel 1 (
        echo FAIL
        type "%TEMP%\n2_vk_check.log"
        del /q "%TEMP%\n2_vk_check.log" 2>nul
        if "%~1" NEQ "--no-pause" pause
        exit /b 1
    )
    findstr /C:"0/0 tests passed" /C:"not supported" "%TEMP%\n2_vk_check.log" >nul 2>&1
    if not errorlevel 1 (
        echo FAIL ^(unsupported on Vulkan0 — update AMD Adrenalin / Vulkan driver!^)
        type "%TEMP%\n2_vk_check.log"
        del /q "%TEMP%\n2_vk_check.log" 2>nul
        if "%~1" NEQ "--no-pause" pause
        exit /b 1
    )
    echo PASS
)
del /q "%TEMP%\n2_vk_check.log" 2>nul

echo.
echo All Neutrino-2 Windows Vulkan GPU capability ^& shader checks PASSED!
if "%~1" NEQ "--no-pause" pause
exit /b 0
