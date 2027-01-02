# SPDX-License-Identifier: MIT
# Step 2 (Windows): Download Neutrino-2 + Draft weights + fixed chat_template.jinja
# (+ optional Inkling-2-Mini Q8_0 mmproj for Vision) directly from Hugging Face,
# verify SHA-256 checksums, and convert to GGUF in an isolated CPU-only PyTorch venv.

[CmdletBinding()]
param(
    [switch]$Vision,
    [switch]$VisionBF16,
    [switch]$CleanupRaw,
    [string]$WorkDir = "",
    [string]$ModelDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $WorkDir)  { $WorkDir  = Join-Path $RepoRoot "work" }
if (-not $ModelDir) { $ModelDir = Join-Path $WorkDir  "models" }
$DansloDir = Join-Path $WorkDir "neutrino2-vulkan"
$VenvDir   = Join-Path $WorkDir "convert-venv"
$Converter = Join-Path $DansloDir "convert_neutrino2_to_gguf.py"

if (-not (Test-Path $Converter)) {
    throw "Converter script not found at $Converter.`nRun .\windows\01-build-windows.ps1 first (or git clone https://github.com/danslo/neutrino2-vulkan.git `"$DansloDir`")."
}

$PyCmd = $null
foreach ($candidate in @("python.exe", "py.exe")) {
    if (Get-Command $candidate -ErrorAction SilentlyContinue) {
        $PyCmd = $candidate
        break
    }
}
if (-not $PyCmd) {
    throw "Python 3.10+ not found on PATH. Install Python from python.org or: winget install Python.Python.3.12"
}

Write-Host @"
==> License Notice:
    This script downloads Fermion Research's Neutrino-2 weights directly from Hugging Face.
    The weights and converted GGUF files are governed by the Fermion Community License 1.1:
      https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md
    (Free for personal/non-commercial, research/education, and orgs <`$1M revenue & funding.)
"@

New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null

$WeightsUrl = "https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-server.weights"
$WeightsSha = "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be"

$DraftUrl   = "https://huggingface.co/FermionResearch/Neutrino-2-Draft/resolve/main/neutrino-2-draft-server.weights"
$DraftSha   = "944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718"

$TemplateUrl = "https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/chat_template.jinja"

$MmprojQ8Url   = "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/mmproj-Inkling-2-Mini-Q8_0.gguf"
$MmprojQ8Sha   = "233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb"
$MmprojBf16Url = "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/mmproj-Inkling-2-Mini-BF16.gguf"

function Fetch-Checked([string]$Url, [string]$Dst, [string]$ExpectedSha = "") {
    $leaf = Split-Path -Leaf $Dst
    if (-not (Test-Path $Dst)) {
        Write-Host "==> Downloading $leaf..."
        $part = "$Dst.part"
        if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
            & curl.exe -L --fail -C - -o $part $Url
            if ($LASTEXITCODE -ne 0) { throw "Download failed for $leaf" }
        } else {
            Invoke-WebRequest -Uri $Url -OutFile $part
        }
        Move-Item -Force $part $Dst
    } else {
        Write-Host "==> Already present: $leaf"
    }
    if ($ExpectedSha) {
        Write-Host "==> Verifying SHA-256 of $leaf..."
        $actual = (Get-FileHash -Algorithm SHA256 -Path $Dst).Hash.ToLowerInvariant()
        if ($actual -ne $ExpectedSha.ToLowerInvariant()) {
            throw "SHA-256 mismatch for $Dst`n  Expected: $ExpectedSha`n  Actual  : $actual"
        }
    }
}

$WeightsFile = Join-Path $ModelDir "neutrino-2-server.weights"
$DraftRaw    = Join-Path $ModelDir "neutrino-2-draft-server.weights"
$PackedGguf  = Join-Path $ModelDir "neutrino-2-packed.gguf"
$DraftGguf   = Join-Path $ModelDir "neutrino-2-draft.gguf"
$TemplateDst = Join-Path $ModelDir "chat_template.jinja"
$MmprojQ8    = Join-Path $ModelDir "mmproj-Inkling-2-Mini-Q8_0.gguf"
$MmprojBf16  = Join-Path $ModelDir "mmproj-Inkling-2-Mini-BF16.gguf"

if (-not (Test-Path $PackedGguf) -or -not (Test-Path $DraftGguf)) {
    Fetch-Checked $WeightsUrl $WeightsFile $WeightsSha
    Fetch-Checked $DraftUrl   $DraftRaw    $DraftSha
}

Write-Host "==> Fetching latest chat_template.jinja (includes HF #14 tool_call_id & HF #34 tool-prefill fixes)..."
if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
    & curl.exe -sSL --fail -o $TemplateDst $TemplateUrl
    if ($LASTEXITCODE -ne 0) { throw "Failed to download chat_template.jinja" }
} else {
    Invoke-WebRequest -Uri $TemplateUrl -OutFile $TemplateDst
}

if ($Vision) {
    Fetch-Checked $MmprojQ8Url $MmprojQ8 $MmprojQ8Sha
}
if ($VisionBF16) {
    Fetch-Checked $MmprojBf16Url $MmprojBf16
}

if (-not (Test-Path $PackedGguf) -or -not (Test-Path $DraftGguf)) {
    Write-Host "==> Setting up isolated Python venv ($VenvDir) with CPU-only PyTorch + fermion-research..."
    $VenvPy  = Join-Path $VenvDir "Scripts\python.exe"
    $VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
    if (-not (Test-Path $VenvPy)) {
        if ($PyCmd -eq "py.exe") {
            & py.exe -3 -m venv $VenvDir
        } else {
            & python.exe -m venv $VenvDir
        }
        if ($LASTEXITCODE -ne 0) { throw "Failed to create Python venv at $VenvDir" }
    }
    & $VenvPy -m pip install --quiet --upgrade pip
    # Install CPU-only PyTorch first so pip does not pull 2.5+ GB CUDA wheels on AMD Windows PCs
    & $VenvPip install --quiet --index-url https://download.pytorch.org/whl/cpu torch
    if ($LASTEXITCODE -ne 0) { throw "pip install CPU torch failed" }
    & $VenvPip install --quiet numpy gguf pyyaml fermion-research
    if ($LASTEXITCODE -ne 0) { throw "pip install dependencies failed" }

    if (-not (Test-Path $PackedGguf)) {
        Write-Host "==> Converting neutrino-2-server.weights -> neutrino-2-packed.gguf (~5.2 GB)..."
        & $VenvPy -u $Converter $WeightsFile --mode packed --out $PackedGguf
        if ($LASTEXITCODE -ne 0) { throw "Packed GGUF conversion failed" }
    }
    if (-not (Test-Path $DraftGguf)) {
        Write-Host "==> Converting neutrino-2-draft-server.weights -> neutrino-2-draft.gguf (~0.24 GB)..."
        & $VenvPy -u $Converter $WeightsFile --draft $DraftRaw --out $DraftGguf
        if ($LASTEXITCODE -ne 0) { throw "Draft GGUF conversion failed" }
    }
} else {
    Write-Host "==> Both GGUF files already converted in $ModelDir."
}

if ($CleanupRaw -and (Test-Path $PackedGguf) -and (Test-Path $DraftGguf)) {
    Write-Host "==> Removing raw .weights files (-CleanupRaw)..."
    Remove-Item -Force -ErrorAction SilentlyContinue $WeightsFile, $DraftRaw
}

Write-Host ""
Write-Host "Weights ready in ${ModelDir}:"
Get-ChildItem $ModelDir -Filter "*.gguf" | Select-Object Name, @{N="SizeMB";E={[math]::Round($_.Length / 1MB, 1)}} | Format-Table -AutoSize
Write-Host "Next step: .\windows\start.cmd (or .\windows\03-run-server.ps1 -Vision)"
