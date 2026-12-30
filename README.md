# Neutrino-2 (26.4B Looped Reasoning + Vision MoE) on AMD Vega Mini-PCs & Laptops (Linux)

Run **Fermion Research's Neutrino-2** (a 4.86 GB QAT-compressed version of Thinking Machines Lab's 26.4B **Inkling 2 Mini** reasoning + vision MoE) natively on integrated **AMD Vega (`gfx90c` / `gfx902`)** graphics under Linux at **16–21 tok/s** with **32K–131K context** — using open-source `llama.cpp` + Vulkan (`Mesa RADV`).

> [!IMPORTANT]
> **Hobbyist / Run-At-Your-Own-Risk Disclaimer:**
> I am a homelab hobbyist, not a full-time C++ developer. These scripts, patches, and benchmarks were built and verified iteratively with AI coding assistants on my own 35W AMD Ryzen 5 PRO 5600GE running CachyOS (Arch Linux). Everything is shared **as-is** in case other Mini-PC owners want to try it out — **please do not expect active tech support**, though forks and PRs are welcome.
>
> **Linux Only (Arch / CachyOS tested):** Not tested on Windows or macOS. **Zero weights or binaries are hosted here** — scripts download directly from upstream GitHub / Hugging Face under their respective licenses.

---

## Why This Starter Kit Exists

Most owners of budget $150–$350 AMD Ryzen Vega Mini-PCs assume *"no ROCm + 512 MB BIOS VRAM = useless for local AI."* In practice, a 35W Vega 7 APU can run a genuinely capable 26.4B reasoning, coding, and vision model comfortably in unified memory:

- **Why not official `fermion-research --backend vulkan`?** Tested on **2026-12-29** (`fermion-research 0.3.46`, Mesa `26.3.3` on Vega 7 `RADV RENOIR`): Fermion's closed Vulkan backend loads without draft head or vision and **hard-resets the Vega 7 GPU on the very first token** (`radv/amdgpu: context lost / hard recovery`, HTTP 500 `-2`).
- **This open `llama.cpp` + [`danslo/neutrino2-vulkan`](https://github.com/danslo/neutrino2-vulkan) kit** runs rock-solid on Vega 7 with **full `Q8_0` KV**, **`draft-dspark` speculative decoding**, **Vision (`mmproj`)**, and our optional **Global-attention-preserving MoE pruning** (`INK_MOE_EXEMPT_LAYERS=9,11,17`).

---

## Compatible AMD Vega Hardware & Expected Range (Linux / Mesa RADV)

Verified on **Ryzen 5 PRO 5600GE (Vega 7, 35W, 2×16 GB Dual-Rank DDR4-3200, Mesa 26.3.3)**. Targets the **AMD GCN5 Vega APU lineup** (16 GB+ **dual-channel / 2-stick** RAM strongly recommended — single-channel RAM cuts decode speed roughly in half, and budget single-rank `1Rx16` sticks run ~5–10% slower than dual-rank `2Rx8` at the same speed):

- **Primary target (`gfx90c`, Vega 6/7/8):** Ryzen **4000 / 5000 / 7x30** desktop & mobile APUs (`G`, `GE`, `U`, `H` series — e.g., Beelink SER5, Lenovo ThinkCentre M75q Tiny, GMKtec M5, and budget Ryzen ThinkPads/laptops).
- **Older Vega (`gfx902`):** Ryzen **2000 / 3000** APUs (`2400G`, `3200G`, `3400G`, `3500U`, `3700U`) — same GCN5 Mesa RADV family, lower clocks/bandwidth.
- **Newer RDNA2 / RDNA3 APUs (`680M`, `780M`, `890M`, Strix Halo):** Pure Mesa RADV Vulkan with hardware `dp4a` — **verified on Radeon 680M** (`Ryzen 7 7735U`, 16 GB `LPDDR5-6400` laptop, Mesa `26.3.3`) at **`33.3 t/s` plain / `25.5–37.2 t/s` live draft / `307 t/s` prefill** (`21–25W` sustained `PPT`); `780M`/`890M`/Strix Halo will run faster still.

**Estimated GCN5 Vega range (dual-channel RAM, anchored to our measured 5600GE):**
- **Low end** *(15W `DDR4-2400/2666`, Vega 6 / `gfx902`)*: `~9–12 t/s` plain (`~10–15 t/s` with draft, `~35–55 t/s` prefill)
- **Verified mid-range** *(35W `5600GE`, Vega 7, `DDR4-3200`)*: **`15.9 t/s` plain (`16.0–21.1 t/s` with draft, `78.4 t/s` prefill)** *(measured)*
- **High end** *(Vega 8 `5700G`/`5800H`/`5800U` w/ fast `DDR4-4000+` or `LPDDR4X-4266`)*: `~20–23 t/s` plain (`~22–28 t/s` with draft, `~105–120 t/s` prefill)

---

## Verified Speed & Memory Presets (Vega 7 Mini-PC & RDNA2 680M Laptop)

| Hardware & Preset | System RAM | Context (`Q8_0` KV) | Components | GPU Mem Added | Plain `tg64` | Live Decode (`draft-dspark`) | Deep Recall (NIAH) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Vega 7 `16gb` (text)** *(35W 5600GE)* | 16 GB | `32,768` | Packed + Draft | **`+6.30 GiB`** | `15.9 t/s` | `16.0–21.1 t/s` | `4/4` @ 16K (`15.2 t/s`) |
| **Vega 7 `16gb` (+ vision)** *(35W 5600GE)* | 16 GB | `32,768` | Packed + Draft + `mmproj` | **`+7.10 GiB`** | `15.9 t/s` | `16.0–21.1 t/s` (`20.9` Vision) | `8/8` @ 32K (`12.4 t/s`) |
| **Vega 7 `32gb` (full)** *(35W 5600GE)* | 32 GB+ | `131,072` | Packed + Draft + `mmproj` | **`+8.97 GiB`** | `15.9 t/s` | `16.0–21.1 t/s` (`20.9` Vision) | `8/8` @ 32K (`12.4 t/s`) |
| **RDNA2 680M `16gb` (text)** *(7735U laptop)* | **16 GB** | `32,768` | Packed + Draft | **`+6.47 GiB`** *(no reboot)* | **`33.3 t/s`** | **`25.5–37.2 t/s`** | **`4/4` @ 20.8K (`23.8 t/s`, `189 pp`)** |

*Vega 7 (`5600GE`, DDR4-3200, `28–32W` PPT): `16.0 t/s` prose (`47%` acc), `17.5 t/s` C89 (`64%`), `19.9 t/s` Python (`82%`), `21.1 t/s` math (`79%`), `20.9 t/s` Vision; prefill `67.2 t/s` (`pp128`) / `78.4 t/s` (`pp512`).*
*RDNA2 680M (`7735U`, 16 GB LPDDR5-6400, `21–25W` sustained PPT): `25.5 t/s` prose, `29.0 t/s` C89, `33.4 t/s` Python, `37.2 t/s` math; prefill `269.2 t/s` (`pp128`) / `306.7 t/s` (`pp512`). Ran on stock `2 GiB` VRAM + `6.66 GiB` GTT (`6.31 GiB` OS RAM still free).*

---

## Quick Start (Arch / CachyOS Linux)

### Step 0: Install Dependencies & Increase Linux `amdgpu` GTT Pool

1. Install build tools and Vulkan RADV:
   ```bash
   sudo pacman -S --needed base-devel git cmake ninja shaderc vulkan-headers spirv-headers vulkan-icd-loader vulkan-radeon curl python
   ```
2. **Unlock GPU shared memory (GTT):** Linux defaults `amdgpu` GTT to 50% of OS RAM (so on a 16 GB Mini-PC with a 512 MB BIOS carve-out, combined VRAM + GTT is `~8.1 GiB`; on a 16 GB laptop with a 2 GiB BIOS carve-out, combined VRAM + GTT is `~8.66 GiB`, which actually fits the `16gb` text+draft preset without rebooting if you close heavy apps). For Vision, `131K` context, or comfortable multitasking, add the matching kernel parameters for your bootloader ([Arch Wiki: Kernel parameters](https://wiki.archlinux.org/title/Kernel_parameters)) and reboot:

   | System RAM | Recommended Kernel Parameters | Usable GPU GTT Pool |
   | :--- | :--- | :---: |
   | **16 GB RAM** | `amdgpu.gttsize=11264 ttm.pages_limit=2883584` | `11 GiB` |
   | **32 GB RAM** | `amdgpu.gttsize=26624 ttm.pages_limit=6815744` | `26 GiB` |

   *(Arch/CachyOS tip: if `zram0` resets `vm.swappiness` to `150`, see `docs/ENGINEERING_NOTES.md` §7 to pin `vm.swappiness=10`.)*

### Step 1: Clone & Build the Vulkan Engine
```bash
git clone https://github.com/UffDimon/inkling2-apu-optimizations.git
cd inkling2-apu-optimizations
./scripts/01-build-engine.sh
```
Clones pinned `llama.cpp v1.1.1` + pinned `danslo/neutrino2-vulkan` (`8269598`, all 15 patches incl. Vega 7 support), applies our 5 upstream stability backports + optional Zen 3/Vega 7 add-on, and compiles `llama-server` into `./work/`. *(Pass `--upstream-only` to skip our optional patches.)*

### Step 2: Download & Convert Weights from Hugging Face
```bash
# Text + Draft Head (~5.0 GB download -> ~5.4 GB GGUFs):
./scripts/02-convert-weights.sh

# Optional: add --vision (~642 MB mmproj) and/or --cleanup-raw (deletes raw .weights after conversion):
./scripts/02-convert-weights.sh --vision
```
Downloads directly from Hugging Face with SHA-256 verification and converts inside an isolated `./work/convert-venv` using CPU-only PyTorch (no multi-GB CUDA downloads).

### Step 3: Launch `llama-server` & Chat in Your Browser
```bash
# Auto-detects CPU cores and RAM (16gb = 32K ctx, 32gb = 131K ctx):
./scripts/03-run-server.sh

# With Vision enabled (if downloaded in Step 2):
./scripts/03-run-server.sh --vision
```
Open **`http://127.0.0.1:8080/`** in your browser (or point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`).

Useful flags: `--preset 16gb|32gb`, `--ctx 16384`, `--no-draft` (saves ~0.6 GiB GTT), `--no-prune` (runs pure `K=8` instead of `K=6` exempt `9,11,17`), `--port 8090`.

---

## Optional Extras (Not Required to Test)

1. **Zero-Dependency Loop-Guard Proxy ([extras/loop-guard-proxy.py](./extras/loop-guard-proxy.py)):**
   Neutrino-2 can occasionally get stuck in repetitive reasoning or empty `<|content_thinking|>` loops (Fermion even built `--stuck-detector` into their own server). If you run into loops, sit this tiny stdlib-only proxy in front of `llama-server`:
   ```bash
   python3 extras/loop-guard-proxy.py --upstream http://127.0.0.1:8080 --port 8081
   ```
   Open `http://127.0.0.1:8081/` — adds an automatic loop circuit breaker, clamps `max_tokens > reasoning_budget`, and unlocks `@code `, `@think `, and `@minimal ` prompt shortcuts.
2. **Terminal Coding Agent:** Works directly with Fermion's open-source Apache-2.0 [**Collider**](https://github.com/fermionresearch/collider) CLI (`--profile` pointing to `http://127.0.0.1:8080/v1`).

---

## For Developers & AI Agents

All deep technical findings, exact benchmarks, negative results, and C++ patch details live in **[docs/ENGINEERING_NOTES.md](./docs/ENGINEERING_NOTES.md)**, starting with a machine-readable YAML manifest:
- Full **Stage 1 → Stage 12** progression (`6.2 → 21.1 tok/s`, `8K → 131K` ctx on 35W Vega 7)
- **Global vs. SWA MoE Pruning Pareto Sweep (`9` configs)** — proving Global layers `11, 17` + `9` cut Max KLD spikes **`-52%`** (`0.3003 → 0.1438`) and Mean KLD **`-36%`** for `-0.26 t/s`, plus the `il` vs. `ip` virtual-slot trap in `inkling2-loop.cpp`
- **Variable Loop Depth (`LOOP=2/3/4`)** empirical collapse proof (`loop.varying=false`)
- **7-CU Speculative Math** (`n-max=2` sweet spot) and **5 Operational Edge Cases** (`max_tokens > reasoning_budget`, `reasoning_budget=0` tag loops, `--swa-full` 6× KV bloat, `LC_ALL=C` benching)

---

## Credits & Upstream Licenses

| Project | Role | License |
| :--- | :--- | :--- |
| **This repository** (`scripts/`, `patches/`, `extras/`, `docs/`) | Vega Mini-PC starter kit, `INK_MOE_EXEMPT_LAYERS` + `expf4` delta patch, engineering notes | [MIT](./LICENSE) |
| [**`danslo/neutrino2-vulkan`**](https://github.com/danslo/neutrino2-vulkan) (Daniel Oliveira + `mziada`) | All 15 Vulkan / Neutrino-2 patches (`opt-1`..`opt-12`, `emulated-dot-product`, `draft-head`) & GGUF converter | MIT |
| [**`ggml-org/llama.cpp`**](https://github.com/ggml-org/llama.cpp) & [**`unslothai/llama.cpp`**](https://github.com/unslothai/llama.cpp) | Inference engine, `inkling2_loop`, 5 backported PRs (`#34469`/`#34494`/`#35202`/`#35902`/`#34721`), `#447` `expf4` softmax | MIT |
| [**Thinking Machines Lab**](https://thinkingmachines.ai) | Base **Inkling 2 Mini** architecture & weights | Apache 2.0 |
| [**Fermion Research**](https://huggingface.co/FermionResearch/Neutrino-2) | **Neutrino-2** + **Neutrino-2-Draft** QAT weights & `chat_template.jinja` (`HF #14` fix) | [**Fermion Community License 1.1**](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) *(free for personal, research, & orgs <$1M rev/funding; converted GGUFs are Derivatives)* |
| [**`numinousmuses/Inkling-2-Mini-8GB-GGUF`**](https://huggingface.co/numinousmuses/Inkling-2-Mini-8GB-GGUF) | Sensitive-layer (`9, 11, 17`) Hessian insight motivating `INK_MOE_EXEMPT_LAYERS` | Apache 2.0 |
