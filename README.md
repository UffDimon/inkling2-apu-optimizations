# Neutrino-2 v2 (26.4B Looped Reasoning + Vision MoE) on AMD Vega & RDNA Mini-PCs / Laptops (Linux & Windows Vulkan)

Run **Fermion Research's Neutrino-2** (a 4.86 GB QAT 1.34-bit trellis-compressed version of Thinking Machines Lab's 26.4B **Inkling 2 Mini** reasoning, coding, tool-calling, and vision MoE) natively on integrated **AMD Vega (`gfx90c` / `gfx902`)** and **RDNA2 / RDNA3 / RDNA4 (`680M` / `780M` / `890M`)** graphics under **Linux (`Mesa RADV`)** and **Windows 10/11 (`AMD Adrenalin Vulkan`)** at **16–24 tok/s on 35W Vega 7** and **30–42 tok/s sustained (up to ~50 tok/s cool burst) on 16 GB Radeon 680M** with **32K–131K context**.

> [!IMPORTANT]
> **Hobbyist / Run-At-Your-Own-Risk Disclaimer:**
> I am a homelab hobbyist, not a full-time C++ developer. These scripts, patches, and benchmarks were built and KLD-verified iteratively with AI coding assistants on my own **35W AMD Ryzen 5 PRO 5600GE (`Vega 7`, 32 GB)** and **16 GB Lenovo Yoga 7 (`Ryzen 7 7735U` / `Radeon 680M`)** running CachyOS (Arch Linux). Everything is shared **as-is** — **please do not expect active tech support**, though forks and PRs are welcome.
>
> **Zero weights or binaries are hosted in Git** — scripts fetch directly from upstream GitHub / Hugging Face with SHA-256 verification under their respective licenses, and `.github/workflows/release-windows-vulkan.yml` builds clean zero-weight static Windows x64 Vulkan zips.

---

## What's New in v2.0

1. **Zero-Cost Lazy Tool Grammar (`-23.6%` CPU EBNF cliff eliminated):** Replaces eager full-vocab Aho-Corasick grammar scanning on `tool_choice="auto"` with an $O(1)$ integer trigger on `<|content_invoke_tool_json|>` (`0` GBNF overhead during thinking and normal text; verified live up to 16 simultaneous tool schemas).
2. **Zero-Split Vulkan `BasinKV` (`--preset 16gb-131k` / `--basin-kv 4096`):** Runs full **`131,072` context + Draft** inside **`~6.6 GiB` total GPU memory** (zero custom shaders, zero CPU graph splits, `4/4` NIAH recall verified beyond window `W`) — unlocking `131K` context on **stock 16 GB laptops/Mini-PCs** (no kernel parameters or BIOS edits!) and **8 GB discrete GPUs**.
3. **Carry-Free 1-Dot SWAR Trellis Shader for Vega (`+3.7%` plain decode, `+5.5%` w/ graphics queue, bit-identical KLD):** Auto-enables a single-dot carry-free SWAR decode path on emulated-`dp4a` GCN5 Vega GPUs (`16.21 → 16.80 ± 0.02 tok/s` `tg64`, `13.75 → 14.18 t/s` @ 8K, 6-decimal bit-identical KLD).
4. **Draft `h_nextn` Fast-Path + `ngram-mod` Batch-Cliff Fix (`+1.5–2.4%` equal-thermal decode, `+15%` structured YAML):** Skips building/copying the dead `2.40 MB` (`200,058 × 3`) full-vocab `t_logits` tensor on every draft round while keeping greedy & stochastic top-64 softmax draws in `h_nextn`, and aligns `--spec-ngram-mod-n-max 7` + `INK_MOE_MAX_TOKENS=8` (`1 + 7 = 8 <= GGML_VK_TB_GROUP_FEW`).
5. **Zero-Reboot `mmproj-Q8_0` Vision (`-282 MiB`, `+10%` faster image prefill) & Native Windows 10/11 Vulkan Kit (`windows/`):** Official `ggml-org` `mmproj-Inkling-2-Mini-Q8_0.gguf` (`346 MB`) fits `32K` + Draft + Vision on stock 16 GB laptops without rebooting, and `windows/` provides native PowerShell/CMD build, conversion, pre-flight check, and double-click `start.cmd` scripts (including `PR #35074` fixing FlashAttention on AMD Windows Adrenalin `26.12.1+`).

---

## Why This Starter Kit Exists

Most owners of budget $150–$350 AMD Ryzen Mini-PCs or 16 GB laptops assume *"no ROCm + 512 MB BIOS VRAM = useless for local AI."* In practice, unified memory + Vulkan runs this 26.4B reasoning, coding, and vision MoE remarkably well:

- **Why not official `fermion-research --backend vulkan`?** Tested on Vega 7 (`fermion-research 0.3.46`, Mesa `26.3.3`): Fermion's closed Vulkan backend loads without draft head or vision, hard-resets Vega 7 on token 1 (`radv/amdgpu: context lost`, HTTP 500 `-2`), and on Windows Ryzen APUs misreads 512 MB dedicated UMA without tapping Windows WDDM Shared GPU Memory.
- **This open `llama.cpp` + [`danslo/neutrino2-vulkan`](https://github.com/danslo/neutrino2-vulkan) + v2 kit** runs rock-solid across Vega and RDNA with **full `Q8_0` KV**, **`ngram-mod,draft-dspark` speculative decoding**, **`mmproj-Q8_0` Vision**, **`BasinKV` 131K sparse KV**, **AVX2 CPU fallback LUTs**, and **Global-attention-preserving MoE pruning** (`INK_MOE_EXEMPT_LAYERS=9,11,17`).

---

## Verified v2.0 Speed & Memory Presets (35W Vega 7 Mini-PC & 16 GB RDNA2 680M Laptop)

*(Dual-channel / 2-stick RAM matters enormously on APUs — single-channel cuts decode speed ~50%.)*

| Hardware & Preset | System RAM | Context (`Q8_0` KV) | Components | GPU Mem Delta | Plain `tg64` (`pp512`) | Live v2 Decode (`ngram-mod,draft-dspark`) | Deep Recall / Quality |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Vega 7 `16gb` (text / vision)** *(35W 5600GE)* | 16 GB | `32,768` | Packed + Draft (+ `mmproj-Q8_0`) | **`+6.30 / +6.82 GiB`** | **`16.8 t/s`** (`78.6 pp`) | **`15.8–23.7 t/s`** (`21.2` Vision) | `8/8` @ 32K; `VEGA7-V2-2027` OCR PASS |
| **Vega 7 `32gb` (full dense)** *(35W 5600GE)* | 32 GB+ | `131,072` | Packed + Draft + `mmproj-Q8_0` | **`+8.69 GiB`** | **`16.8 t/s`** (`14.2` @ 8K) | **`15.8–23.7 t/s`** (`19.2` w/ 10 tools @ 6.2K) | Mean KLD `0.0081` (`97.24%` Top-1) |
| **RDNA2 680M `16gb` (+ Q8_0 vision)** *(7735U laptop, AC)* | **16 GB** | `32,768` | Packed + Draft + `mmproj-Q8_0` | **`+6.45 GiB`** *(no reboot)* | **`34.0 t/s`** (`335 pp`) | **`30.1–41.6 t/s`** *(warm `73°C`; up to `50.8` cool burst)* | `4/4` @ 20.8K (`189 pp / 23.8 tg`) |
| **RDNA2 680M `16gb-131k` (`BasinKV`)** *(7735U laptop, AC)* | **16 GB** | **`131,072`** *(W=4096)* | Packed + Draft + `BasinKV` | **`+5.73 GiB`** *(no reboot)* | `34.0 t/s` (`251 pp`) | **`31.1–41.6 t/s`** (`31.1` @ 12.9K) | **`4/4` NIAH beyond `W=4096`** |

- **35W Vega 7 (`Ryzen 5 PRO 5600GE`, DDR4-3200, `28–32W` PPT, zero thermal throttling):** **`16.80 ± 0.02 t/s` plain `tg64`** (`14.18 t/s` @ 8K, `78.6 t/s` `pp512`), `15.8 t/s` prose (`43%` acc), **`20.0 t/s` C89 refactor (`89%`)**, **`23.6 t/s` Math (`88.5%`)**, **`23.7 t/s` YAML (`83.5%`)**, **`21.2 t/s` Vision (`mmproj-Q8_0`)**, and **`19.2 t/s` with 10+ OpenAI tools attached at `6.2K` KV depth**. Estimated GCN5 Vega range: `~10–15 t/s` on 15W `gfx902`/Vega 6 up to `~24–30 t/s` on Vega 8 with fast DDR4/LPDDR4X.
- **16 GB RDNA2 Radeon 680M (`Ryzen 7 7735U`, LPDDR5-6400, AC, zero kernel params):**
  - *Matched warm-soak (`73–77°C` STAPM) multi-domain prompts:* **`30.1 t/s` prose (`t=0.6`, `38.7%` acc)**, **`36.0 t/s` from-scratch C89 (`t=0.4`, `65.4%`)**, **`37.8 t/s` Python (`t=0.4`, `70.6%`, `PY_AST_OK`)**, **`41.6 t/s` Math (`t=0.0`, `80.7%`)**, **`39.9 t/s` Vision (`mmproj-Q8_0`)**.
  - *Cool AC burst (`~50°C`, `31W` PPT) `t=0.0` refactors / YAML:* up to **`50.8 t/s` C89 (`87.9%` acc)**, **`50.5 t/s` YAML (`81.9%`, `46.8 t/s` @ `t=0.6`)**, **`48.3 t/s` Math (`88.1%`)**. *(Battery tip: on ~15W laptop battery power, pass `--no-draft` for `+20–51%` faster sustained decode without STAPM clock throttling; newer `780M`/`890M`/Strix Halo APUs scale higher still.)*

---

## Quick Start — Linux (Arch / CachyOS / Ubuntu / Fedora)

### Step 0: Install Build Tools & (Optional) Increase `amdgpu` GTT Pool

1. Install dependencies (Arch / CachyOS shown):
   ```bash
   sudo pacman -S --needed base-devel git cmake ninja shaderc vulkan-headers spirv-headers vulkan-icd-loader vulkan-radeon curl python
   ```
2. **Check whether you even need kernel parameters:**
   - **Zero-reboot 16 GB path:** On a 16 GB laptop with a 2 GiB BIOS UMA carve-out (`~8.66 GiB` combined VRAM+GTT), both `--preset 16gb --vision` (`32K` + Draft + `mmproj-Q8_0`, `+6.45 GiB`) and `--preset 16gb-131k` (`131K` via `--basin-kv 4096`, `+5.73 GiB`) fit **out of the box without editing bootloader params**. On a 16 GB Mini-PC with a 512 MB BIOS carve-out (`~8.1 GiB` combined), `--preset 16gb-131k` also fits with zero reboot!
   - **Full dense GTT unlock (optional, for heavy multitasking or dense 131K without BasinKV):** Add to your bootloader ([Arch Wiki: Kernel parameters](https://wiki.archlinux.org/title/Kernel_parameters)) and reboot:

     | System RAM | Optional Kernel Parameters | Usable GPU GTT Pool |
     | :--- | :--- | :---: |
     | **16 GB RAM** | `amdgpu.gttsize=11264 ttm.pages_limit=2883584` | `11 GiB` |
     | **32 GB RAM** | `amdgpu.gttsize=26624 ttm.pages_limit=6815744` | `26 GiB` |

### Step 1: Clone, Build & Self-Test the Vulkan Engine
```bash
git clone https://github.com/UffDimon/inkling2-apu-optimizations.git
cd inkling2-apu-optimizations
./scripts/01-build-engine.sh
./scripts/04-check-vulkan.sh   # optional 12-second zero-weight GPU shader & BasinKV self-test
```

### Step 2: Download & Convert Weights from Hugging Face
```bash
# Text + Draft Head (~5.0 GB download -> ~5.4 GB GGUFs):
./scripts/02-convert-weights.sh

# Recommended: add --vision (346 MB mmproj-Inkling-2-Mini-Q8_0.gguf) and/or --cleanup-raw:
./scripts/02-convert-weights.sh --vision --cleanup-raw
```

### Step 3: Launch `llama-server` & Open WebUI
```bash
# Auto-detects CPU physical cores and RAM (16gb = 32K ctx, 32gb = 131K ctx):
./scripts/03-run-server.sh --vision

# 131K context on a 16 GB laptop/Mini-PC (<7 GiB GPU memory via BasinKV):
./scripts/03-run-server.sh --preset 16gb-131k
```
Open **`http://127.0.0.1:8080/`** in your browser (or point any OpenAI client / coding agent at `http://127.0.0.1:8080/v1`).

---

## Quick Start — Windows 10 / 11 (Native Vulkan, x64)

> [!WARNING]
> **Run natively on Windows — NOT inside WSL2!** WSL2 routes Vulkan through Microsoft's non-conformant `Dozen` (`dzn`) Vulkan-on-D3D12 translation layer, which crashes the speculative draft head (`GGML_ASSERT(allow_misalign || misalign_bytes == 0)`, see [`danslo/neutrino2-vulkan#8`](https://github.com/danslo/neutrino2-vulkan/issues/8)) and adds translation overhead. Install the latest **AMD Software: Adrenalin Edition** driver directly from `amd.com` (our build includes `llama.cpp PR #35074` fixing FlashAttention on Adrenalin `26.12.1+`, and automatically taps full Windows WDDM Shared GPU Memory even when BIOS UMA is 512 MB).

### Option A: Build Locally on Windows (PowerShell)
1. Install prerequisites via `winget` (PowerShell):
   ```powershell
   winget install Git.Git Python.Python.3.12 KhronosGroup.VulkanSDK Microsoft.VisualStudio.2022.BuildTools
   # In Visual Studio Installer, enable "Desktop development with C++" (includes MSVC, CMake, and Ninja)
   ```
2. Build, verify your Vulkan GPU, convert weights, and start:
   ```powershell
   git clone https://github.com/UffDimon/inkling2-apu-optimizations.git
   cd inkling2-apu-optimizations
   .\windows\01-build-windows.ps1
   .\windows\00-check-vulkan.cmd
   .\windows\02-convert-weights.ps1 -Vision -CleanupRaw
   .\windows\start.cmd -Vision
   ```
   *(On 16 GB Windows APUs where Windows caps WDDM Shared GPU Memory at 8 GB, pass `.\windows\start.cmd -Preset 16gb` for 32K or `.\windows\start.cmd -Preset 16gb-131k` for 131K via BasinKV; on 8 GB discrete GPUs, pass `-Preset dgpu-8gb`.)*

### Option B: Standalone Zero-Weight Release Zip (Prebuilt via GitHub Actions)
- Download `Neutrino-2-v2-Windows-Vulkan-x64.zip` (+ `.sha256`) from [**GitHub Releases**](https://github.com/UffDimon/inkling2-apu-optimizations/releases) (or trigger [`.github/workflows/release-windows-vulkan.yml`](./.github/workflows/release-windows-vulkan.yml) via `workflow_dispatch`), extract it, run `00-check-vulkan.cmd` + `02-convert-weights.ps1 -Vision -CleanupRaw` (or drop your converted `neutrino-2-packed.gguf` + `neutrino-2-draft.gguf` + `mmproj-Inkling-2-Mini-Q8_0.gguf` next to `start.cmd`), and double-click **`start.cmd`**.
- **Standalone guarantee:** Verified in CI via `dumpbin /dependents` (links only `vulkan-1.dll`, core Windows DLLs, and standard VC++ 2015–2022 Redistributable — zero OpenSSL or OpenMP DLLs) and `test-basin-kv.exe`.

---

## Optional Extras (Not Required to Test)

1. **Zero-Dependency Loop-Guard Proxy ([extras/loop-guard-proxy.py](./extras/loop-guard-proxy.py)):**
   Stdlib-only Python proxy (`python3 extras/loop-guard-proxy.py --upstream http://127.0.0.1:8080 --port 8081`) adding:
   - Streaming & non-streaming repetition / empty `<|content_thinking|>` tag-loop circuit breaker
   - Cross-turn **3-strike identical `tool_calls` circuit breaker** (`HF #18`)
   - `max_tokens > reasoning_budget` clamp + `reasoning_budget=0 → 64` rescue when tools/schemas are attached
   - `@code `, `@think `, and `@minimal ` prompt shortcuts
2. **Terminal Coding Agent:** Works directly with Fermion's Apache-2.0 [**Collider**](https://github.com/fermionresearch/collider) CLI or any OpenAI-compatible agent pointed at `http://127.0.0.1:8080/v1`.

---

## For Developers & AI Agents

All deep technical findings, KLD/perplexity Pareto sweeps, shader constants, C++ patch rationale, and negative results live in **[docs/ENGINEERING_NOTES.md](./docs/ENGINEERING_NOTES.md)**:
- **Stage 1 → Stage 13 (`v2.0`)** progression (`6.2 → 23.7 tok/s` on 35W Vega 7; `50.8 tok/s` on 16 GB RDNA2 680M)
- **v2.0 Breakthroughs (§9):** Draft `h_nextn` fast-path & 5-arm `p_min` sweep, $O(1)$ lazy tool grammar, zero-split GGML/Vulkan `BasinKV`, Vega 7 `SINGLE_DOT=1` (`+3.7%`), `mmproj-Q8_0` (`-282 MiB`), Windows Adrenalin `PR #35074` + MSVC `/D__FMA__`
- **Global vs. SWA MoE Pruning (§2):** `INK_MOE_EXEMPT_LAYERS=9,11,17` (`-52%` Max KLD, `-36%` Mean KLD), the `il` vs. `ip` virtual-slot trap, and `LOOP=2/3/4` fixed-loop collapse receipts

---

## Credits & Upstream Licenses

| Project | Role | License |
| :--- | :--- | :--- |
| **This repository** (`scripts/`, `windows/`, `patches/`, `extras/`, `docs/`) | Linux + Windows Vulkan starter kit, v2 runtime/shader/BasinKV patches, engineering notes | [MIT](./LICENSE) |
| [**`danslo/neutrino2-vulkan`**](https://github.com/danslo/neutrino2-vulkan) (Daniel Oliveira + `mziada`) | Core 15 Vulkan / Neutrino-2 patches (`opt-1`..`opt-12`, `emulated-dot-product`, `draft-head`) & GGUF converter | MIT |
| [**`ggml-org/llama.cpp`**](https://github.com/ggml-org/llama.cpp) & [**`unslothai/llama.cpp`**](https://github.com/unslothai/llama.cpp) | Inference engine, `inkling2_loop`, `mmproj-Q8_0`, 12 backported Vulkan PRs (incl. `#35074`, `#35717`, `#35992`, `#36316`), `#447` `expf4` | MIT |
| [**`paul-cch/which-gguf`**](https://github.com/paul-cch/which-gguf) | AVX2 CPU trellis/normal-float kernels (`nf.h`, `trellis.h`), `test-backend-ops` `independent` fix & pre-flight check pattern | MIT |
| [**`hirokidesuyo/neutrino2-cuda`**](https://github.com/hirokidesuyo/neutrino2-cuda) | `llama-basin-kv` bounded-VRAM sparse KV core adapted to zero-split GGML/Vulkan | MIT |
| [**Thinking Machines Lab**](https://thinkingmachines.ai) | Base **Inkling 2 Mini** architecture & weights | Apache 2.0 |
| [**Fermion Research**](https://huggingface.co/FermionResearch/Neutrino-2) | **Neutrino-2** + **Neutrino-2-Draft** QAT weights & `chat_template.jinja` (`HF #14` fix) | [**Fermion Community License 1.1**](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) *(free for personal, research, & orgs <$1M rev/funding; converted GGUFs are Derivatives)* |
| [**`numinousmuses/Inkling-2-Mini-8GB-GGUF`**](https://huggingface.co/numinousmuses/Inkling-2-Mini-8GB-GGUF) | Sensitive-layer (`9, 11, 17`) Hessian insight motivating `INK_MOE_EXEMPT_LAYERS` | Apache 2.0 |
