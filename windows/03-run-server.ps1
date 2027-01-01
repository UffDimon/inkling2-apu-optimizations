# SPDX-License-Identifier: MIT
# Step 3 (Windows): Auto-detect CPU physical cores and system RAM, configure
# Vulkan + MoE + BasinKV parameters, and launch llama-server + built-in WebUI.
# Works both from a source build (.\work\...) and from a standalone prebuilt release zip.

[CmdletBinding(PositionalBinding=$false)]
param(
    [ValidateSet("auto", "16gb", "16gb-131k", "32gb", "dgpu-8gb")]
    [string]$Preset = "auto",
    [int]$Ctx = 0,
    [int]$BasinKv = 0,
    [int]$BasinRefresh = 16,
    [string]$Model = "",
    [string]$ModelDir = "",
    [string]$BinDir = "",
    [switch]$Vision,
    [switch]$NoDraft,
    [switch]$NoPrune,
    [switch]$DgpuPinEmbd,
    [int]$Threads = 0,
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8080,
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = $PSScriptRoot
$RepoRoot  = (Resolve-Path (Join-Path $ScriptDir "..")).Path

# Locate llama-server.exe (supports standalone release zip OR source build tree)
$CandidateBins = @()
if ($BinDir) { $CandidateBins += $BinDir }
$CandidateBins += @(
    $ScriptDir,
    $RepoRoot,
    (Join-Path $RepoRoot "work\llama.cpp-v1.1.1\build-vk\bin"),
    (Join-Path $RepoRoot "work\llama.cpp-v1.1.1\build-vk\bin\Release")
)
$ServerBin = $null
foreach ($dir in $CandidateBins) {
    $cand = Join-Path $dir "llama-server.exe"
    if (Test-Path $cand) {
        $ServerBin = (Resolve-Path $cand).Path
        $BinDir    = Split-Path -Parent $ServerBin
        break
    }
}
if (-not $ServerBin) {
    throw "llama-server.exe not found.`nRun .\windows\01-build-windows.ps1 first (or extract llama-server.exe into this folder)."
}

# Locate model GGUF
if ($Model -and (Test-Path $Model)) {
    $ModelGguf = (Resolve-Path $Model).Path
    if (-not $ModelDir) { $ModelDir = Split-Path -Parent $ModelGguf }
} else {
    $CandidateModelDirs = @()
    if ($ModelDir) { $CandidateModelDirs += $ModelDir }
    $CandidateModelDirs += @(
        (Join-Path $RepoRoot "work\models"),
        (Join-Path $RepoRoot "models"),
        $ScriptDir,
        $RepoRoot
    )
    $ModelGguf = $null
    foreach ($mdir in $CandidateModelDirs) {
        if (Test-Path $mdir) {
            $found = Get-ChildItem -Path $mdir -Filter "*neutrino-2*packed*.gguf" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($found) {
                $ModelGguf = $found.FullName
                $ModelDir  = $mdir
                break
            }
        }
    }
}
if (-not $ModelGguf) {
    throw "neutrino-2-packed.gguf not found.`nRun .\windows\02-convert-weights.ps1 first, or place neutrino-2-packed.gguf next to start.cmd."
}

$DraftGguf  = Get-ChildItem -Path $ModelDir -Filter "*neutrino-2*draft*.gguf" -ErrorAction SilentlyContinue | Select-Object -First 1
$MmprojQ8   = Join-Path $ModelDir "mmproj-Inkling-2-Mini-Q8_0.gguf"
$MmprojBf16 = Join-Path $ModelDir "mmproj-Inkling-2-Mini-BF16.gguf"
$Template   = Join-Path $ModelDir "chat_template.jinja"

# Detect physical CPU cores
if ($Threads -le 0) {
    try {
        $cores = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
        $Threads = [int]$cores
    } catch {
        $Threads = [Math]::Max(1, [int]([Environment]::ProcessorCount / 2))
    }
    if ($Threads -lt 1) { $Threads = 4 }
}

# Detect total system RAM in GiB
try {
    $memBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    $MemGiB   = [int][Math]::Floor($memBytes / 1GB)
} catch {
    $MemGiB = 16
}

if ($Preset -eq "auto") {
    if ($MemGiB -ge 24) {
        $Preset = "32gb"
    } else {
        $Preset = "16gb"
    }
}

if ($Ctx -le 0) {
    switch ($Preset) {
        "16gb"      { $Ctx = 32768 }
        "16gb-131k" { $Ctx = 131072; if ($BasinKv -le 0) { $BasinKv = 4096 } }
        "dgpu-8gb"  { $Ctx = 131072; if ($BasinKv -le 0) { $BasinKv = 4096 }; $DgpuPinEmbd = $true }
        "32gb"      { $Ctx = 131072 }
    }
}

if (-not $env:GGML_VK_MAX_NODES_PER_SUBMIT) { $env:GGML_VK_MAX_NODES_PER_SUBMIT = "400" }
if (-not $env:GGML_VK_ALLOW_GRAPHICS_QUEUE) { $env:GGML_VK_ALLOW_GRAPHICS_QUEUE = "1" }

if (-not $NoPrune) {
    if (-not $env:INK_MOE_TOP_K)          { $env:INK_MOE_TOP_K = "6" }
    if (-not $env:INK_MOE_RECURRENT_ONLY) { $env:INK_MOE_RECURRENT_ONLY = "1" }
    if (-not $env:INK_MOE_MAX_TOKENS)     { $env:INK_MOE_MAX_TOKENS = "8" }
    if (-not $env:INK_MOE_EXEMPT_LAYERS)  { $env:INK_MOE_EXEMPT_LAYERS = "9,11,17" }
} else {
    $env:INK_MOE_TOP_K = "8"
}

$ArgsList = @(
    "-m", $ModelGguf,
    "--alias", "Neutrino-2",
    "--host", $HostAddr,
    "--port", "$Port",
    "-ngl", "99",
    "-t", "$Threads",
    "-fa", "on",
    "-ctk", "q8_0", "-ctv", "q8_0",
    "-c", "$Ctx",
    "-np", "1", "-ub", "512",
    "--temp", "0.6", "--top-p", "0.95", "--top-k", "0",
    "--reasoning-effort", "low", "--reasoning-budget", "256", "--no-reasoning-preserve",
    "--chat-template-kwargs", '{"add_generation_prompt":false}',
    "--jinja"
)

if (Test-Path $Template) {
    $ArgsList += @("--chat-template-file", $Template)
}

if ($BasinKv -gt 0) {
    $ArgsList += @("--basin-kv", "$BasinKv", "--basin-kv-refresh", "$BasinRefresh")
}

if ($DgpuPinEmbd) {
    $ArgsList += @("-ot", "token_embd\.weight=CPU")
}

if ((-not $NoDraft) -and $DraftGguf) {
    $ArgsList += @(
        "-md", $DraftGguf.FullName, "-ngld", "99",
        "--spec-type", "ngram-mod,draft-dspark",
        "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "128",
        "--spec-ngram-mod-n-match", "16", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "7"
    )
}

# Auto-enable vision in standalone mode if mmproj is placed next to model, or when -Vision is passed
if ($Vision -or (($ScriptDir -eq $BinDir) -and ((Test-Path $MmprojQ8) -or (Test-Path $MmprojBf16)))) {
    if (Test-Path $MmprojQ8) {
        $ArgsList += @("--mmproj", $MmprojQ8)
    } elseif (Test-Path $MmprojBf16) {
        $ArgsList += @("--mmproj", $MmprojBf16)
    } elseif ($Vision) {
        Write-Warning "-Vision requested, but mmproj-Inkling-2-Mini-Q8_0.gguf was not found in $ModelDir. Run .\windows\02-convert-weights.ps1 -Vision"
    }
}

if ($ExtraArgs.Count -gt 0) {
    $ArgsList += $ExtraArgs
}

Write-Host "==> Starting Neutrino-2 v2 on Windows Vulkan"
Write-Host "    Model        : $ModelGguf"
Write-Host "    RAM detected : $MemGiB GiB | Preset: $Preset | Context: $Ctx (Q8_0 KV, BasinKV=$BasinKv)"
Write-Host "    CPU threads  : $Threads physical cores | MoE Top-K: $($env:INK_MOE_TOP_K) (exempt: $($env:INK_MOE_EXEMPT_LAYERS), max_tok=$($env:INK_MOE_MAX_TOKENS))"
Write-Host "    WebUI & API  : http://${HostAddr}:${Port}/"
Write-Host ""

& $ServerBin @ArgsList
exit $LASTEXITCODE
