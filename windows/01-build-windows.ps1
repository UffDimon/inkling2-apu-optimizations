# SPDX-License-Identifier: MIT
# Step 1 (Windows): Clone pinned llama.cpp v1.1.1 + danslo/neutrino2-vulkan (8269598),
# apply all 15 Neutrino-2 Vulkan patches + v2 backports (incl. PR #35074 AMD Windows
# Adrenalin FlashAttention fix) + AVX2/MoE add-on + v2 runtime optimizations (lazy tool
# grammar, draft h_nextn fast-path, Vulkan BasinKV), and build standalone x64 .exe binaries.
#
# Prerequisites on Windows 10 / 11 (x64):
#   1. Git for Windows          : winget install Git.Git
#   2. LunarG Vulkan SDK (glslc): winget install KhronosGroup.VulkanSDK
#   3. Visual Studio 2022 C++   : winget install Microsoft.VisualStudio.2022.BuildTools
#      (Select workload "Desktop development with C++" — includes MSVC, CMake, and Ninja)

[CmdletBinding()]
param(
    [string]$WorkDir = "",
    [int]$Jobs = 0,
    [switch]$UpstreamOnly,
    [switch]$NoBackports,
    [switch]$NoAddon,
    [switch]$NoV2Runtime
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $WorkDir) {
    $WorkDir = Join-Path $RepoRoot "work"
}
if ($Jobs -le 0) {
    $Jobs = [Environment]::ProcessorCount
}

$LlamaTag  = "v1.1.1"
$LlamaSha  = "1579b02545274244eb159d204218d8dfab37baf0"
$DansloRev = "82695989d15d"

$ApplyBackports = -not ($UpstreamOnly -or $NoBackports)
$ApplyAddon     = -not ($UpstreamOnly -or $NoAddon)
$ApplyV2Runtime = -not ($UpstreamOnly -or $NoV2Runtime)

if ($env:WSL_DISTRO_NAME) {
    Write-Warning "WSL2 detected. Build and run natively in Windows PowerShell (not WSL2 Dozen, which crashes the draft head) for full AMD/NVIDIA/Intel Vulkan performance."
}

function Import-VsDevEnv {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
        Write-Host "==> MSVC cl.exe already active in current shell."
        return
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "vswhere.exe not found. Install Visual Studio 2022 Build Tools with 'Desktop development with C++':`n  winget install Microsoft.VisualStudio.2022.BuildTools"
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "Visual Studio C++ x64 tools not found. Open Visual Studio Installer and enable 'Desktop development with C++'."
    }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) {
        throw "vcvars64.bat not found at $vcvars"
    }
    Write-Host "==> Importing MSVC x64 environment from $vsPath..."
    $envLines = cmd.exe /c "`"$vcvars`" >nul && set"
    foreach ($line in $envLines) {
        if ($line -match "^([^=]+)=(.*)$") {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

function Assert-Tool([string]$Name, [string]$InstallHint) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Missing required tool '$Name'. $InstallHint"
    }
}

Import-VsDevEnv

# Pick up LunarG Vulkan SDK if installed in default location and shell wasn't restarted
if (-not $env:VULKAN_SDK -and (Test-Path "C:\VulkanSDK")) {
    $latestSdk = Get-ChildItem "C:\VulkanSDK" -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if ($latestSdk) {
        $env:VULKAN_SDK = $latestSdk.FullName
    }
}
if ($env:VULKAN_SDK) {
    $sdkBin = Join-Path $env:VULKAN_SDK "Bin"
    if ((Test-Path $sdkBin) -and ($env:PATH -notlike "*$sdkBin*")) {
        $env:PATH = "$sdkBin;$env:PATH"
    }
}

Assert-Tool "git.exe"   "Install Git for Windows: winget install Git.Git"
Assert-Tool "cmake.exe" "Install CMake (bundled with VS 2022 C++ Build Tools or: winget install Kitware.CMake)"
Assert-Tool "ninja.exe" "Install Ninja (bundled with VS 2022 C++ Build Tools or: winget install Ninja-build.Ninja)"
Assert-Tool "glslc.exe" "Install LunarG Vulkan SDK and reopen PowerShell: winget install KhronosGroup.VulkanSDK"
Assert-Tool "cl.exe"    "Install Visual Studio 2022 C++ Build Tools."

New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$LlamaDir  = Join-Path $WorkDir "llama.cpp-$LlamaTag"
$DansloDir = Join-Path $WorkDir "neutrino2-vulkan"

if (-not (Test-Path (Join-Path $DansloDir ".git"))) {
    Write-Host "==> Cloning danslo/neutrino2-vulkan..."
    & git -c core.autocrlf=false clone https://github.com/danslo/neutrino2-vulkan.git $DansloDir
    if ($LASTEXITCODE -ne 0) { throw "git clone neutrino2-vulkan failed" }
}
Write-Host "==> Checking out tested danslo/neutrino2-vulkan revision ($DansloRev)..."
& git -C $DansloDir fetch --quiet origin
& git -C $DansloDir checkout --quiet $DansloRev
if ($LASTEXITCODE -ne 0) { throw "git checkout $DansloRev failed" }

if (Test-Path (Join-Path $LlamaDir ".git")) {
    Write-Host "==> Resetting existing $LlamaDir to clean $LlamaTag..."
    & git -C $LlamaDir config core.autocrlf false
    & git -C $LlamaDir reset --hard --quiet HEAD
    & git -C $LlamaDir clean -fdx -e build-vk --quiet
    & git -C $LlamaDir checkout --quiet $LlamaTag
    if ($LASTEXITCODE -ne 0) { throw "git checkout $LlamaTag failed" }
} else {
    Write-Host "==> Cloning ggml-org/llama.cpp ($LlamaTag)..."
    & git -c core.autocrlf=false clone --branch $LlamaTag --depth 1 https://github.com/ggml-org/llama.cpp.git $LlamaDir
    if ($LASTEXITCODE -ne 0) { throw "git clone llama.cpp failed" }
    & git -C $LlamaDir config core.autocrlf false
}

$headSha = (& git -C $LlamaDir rev-parse HEAD).Trim()
if ($headSha -ne $LlamaSha) {
    throw "Unexpected llama.cpp $LlamaTag commit: $headSha (expected $LlamaSha)"
}

function Apply-LfPatch([string]$RepoDir, [string]$PatchPath) {
    if (-not (Test-Path $PatchPath)) {
        throw "Missing patch file: $PatchPath"
    }
    # Normalize CRLF -> LF on a temp file so git apply succeeds regardless of Windows git autocrlf settings
    $raw = [System.IO.File]::ReadAllText($PatchPath).Replace("`r`n", "`n")
    $tmp = [System.IO.Path]::GetTempFileName()
    try {
        [System.IO.File]::WriteAllText($tmp, $raw, (New-Object System.Text.UTF8Encoding($false)))
        & git -C $RepoDir apply --whitespace=nowarn $tmp
        if ($LASTEXITCODE -ne 0) {
            throw "git apply failed for $(Split-Path -Leaf $PatchPath)"
        }
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmp
    }
}

Write-Host "==> Applying danslo/neutrino2-vulkan patches (15 patches, incl. Vega 7 emulated-dot-product)..."
$DansloPatches = @(
    "llama.cpp-neutrino2",
    "opt-1-merged-ops",
    "opt-2-expert-shader",
    "opt-3-native-bits",
    "opt-4-merged-bias",
    "opt-5-decoder",
    "opt-6-control-gates",
    "opt-7-parallel-attention",
    "opt-8-cache-lines",
    "opt-9-submissions",
    "opt-10-small-batches",
    "opt-11-split-tiles",
    "opt-12-fewer-waits",
    "emulated-dot-product",
    "draft-head"
)
foreach ($p in $DansloPatches) {
    Apply-LfPatch $LlamaDir (Join-Path $DansloDir "patches\$p.patch")
}

if ($ApplyBackports) {
    Write-Host "==> Applying 12 upstream llama.cpp Vulkan stability/perf backports (incl. PR #35074 AMD Windows Adrenalin FA fix)..."
    Apply-LfPatch $LlamaDir (Join-Path $RepoRoot "patches\upstream-llama-cpp-backports.patch")
}

if ($ApplyAddon) {
    Write-Host "==> Applying Vega 7 / Zen 3 add-on (AVX2 nf/trellis + INK_MOE_EXEMPT_LAYERS + SINGLE_DOT)..."
    Apply-LfPatch $LlamaDir (Join-Path $RepoRoot "patches\neutrino2-vega7-addon.patch")
}

$Targets = @("llama-server", "llama-bench", "llama-cli", "test-backend-ops")
if ($ApplyV2Runtime) {
    Write-Host "==> Applying v2 runtime optimizations (lazy tool grammar + draft h_nextn fast-path + Vulkan BasinKV)..."
    Apply-LfPatch $LlamaDir (Join-Path $RepoRoot "patches\neutrino2-v2-runtime-opt.patch")
    $Targets += "test-basin-kv"
}

$BuildDir = Join-Path $LlamaDir "build-vk"
Write-Host "==> Configuring CMake (Static x64 + Vulkan + Portable AVX2/FMA + Release)..."
# Disable OpenSSL & OpenMP so packaged .exe binaries are standalone (no external
# libcrypto-3-x64.dll / libssl-3-x64.dll / vcomp140.dll dependency on user PCs).
# GGML_AVX2 passes /arch:AVX2 + GGML_FMA on MSVC, activating paul-cch's AVX2 trellis/nf LUTs
# while preserving CMake's default /DWIN32 /D_WINDOWS /EHsc flags.
& cmake -S $LlamaDir -B $BuildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    -DBUILD_SHARED_LIBS=OFF `
    -DLLAMA_OPENSSL=OFF `
    -DGGML_OPENMP=OFF `
    -DGGML_VULKAN=ON `
    -DGGML_NATIVE=OFF `
    -DGGML_AVX=ON `
    -DGGML_AVX2=ON `
    -DGGML_FMA=ON `
    -DGGML_F16C=ON `
    -DGGML_BMI2=ON `
    -DGGML_AVX512=OFF
if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed" }

Write-Host "==> Building $($Targets -join ', ') (-j $Jobs)..."
$buildArgs = @("--build", $BuildDir, "--config", "Release", "-j", "$Jobs", "--target") + $Targets
& cmake @buildArgs
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

$BinDir = Join-Path $BuildDir "bin"
Write-Host ""
Write-Host "Build complete!"
Write-Host "  Binaries          : $BinDir"
Write-Host "  GPU self-test     : .\windows\00-check-vulkan.cmd"
Write-Host "  Convert weights   : .\windows\02-convert-weights.ps1 -Vision"
