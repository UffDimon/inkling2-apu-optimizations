@echo off
rem SPDX-License-Identifier: MIT
rem Double-click Windows launcher for Neutrino-2 v2 on Vulkan.
rem Also supports dragging and dropping a *packed.gguf file onto start.cmd.
setlocal
cd /d "%~dp0"

if "%~1" NEQ "" (
    if exist "%~1" (
        powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp003-run-server.ps1" -Model "%~1"
        goto :done
    )
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp003-run-server.ps1" %*

:done
if errorlevel 1 (
    echo.
    echo [ERROR] llama-server exited with code %ERRORLEVEL%.
    echo         Tip: Run 00-check-vulkan.cmd to check your Vulkan driver ^& shared GPU memory,
    echo         or try: start.cmd -Preset 16gb-131k
    pause
    exit /b %ERRORLEVEL%
)
