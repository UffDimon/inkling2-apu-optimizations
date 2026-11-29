# Pushing Inkling 2 Mini (26.4B Looped MoE) from 22.5 to 63.6 tok/s Prefill (+182%) and 6.2 to 12.30 tok/s Decode (15.5 tok/s on Code) at 16K Context on a 35W AMD Ryzen 5600GE APU

> [!NOTE]
> **Sanitized & Ready to Share:** This write-up covers our complete multi-day optimization journey on a 35W AMD Ryzen 5 PRO 5600GE APU. It contains **zero** private IPs, domains, or personal data. The ~75-line C++ diff in Section 9 was authored from scratch and is released under the **MIT License** (matching upstream `llama.cpp`), with full attribution and links to every upstream paper, repository, and community post that contributed to or inspired the setup.

---

## 1. Hardware & Complete 8-Stage Progression Table

- **APU (CPU + iGPU):** AMD Ryzen 5 PRO 5600GE (6C/12T Zen 3, 35W TDP) + integrated Radeon Vega 7 (`RADV RENOIR` / `gfx90c`, 7 CUs, scalar Vulkan without `coopmat2`)
- **System Memory:** 32 GB Dual-Channel DDR4 (`~42 GB/s` sustained real-world bandwidth), shared between CPU and iGPU.
- **Model:** Thinking Machines Lab **Inkling 2 Mini** (`26.4B` total / `~2.8–3.5B` active per pass, 128 routed experts, top-8 routing, `200,064`-token vocabulary, 24 physical layers expanded to **48 effective layer-visits per token** via 6 Prelude + $3 \times 12$ Looped Core + 6 Coda; 40 Sliding-Window Attention `SWA` visits + 8 Global Full-Attention visits).

### The Full Journey on the Same 35W APU

| Stage | What Changed | Quant (`Size`) | Context (`KV Type`) | `pp128` (`tok/s`) | `pp512` (`tok/s`) | `tg64` / Decode (`tok/s`) | Notes / Bottleneck Removed |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Stage 1: Day-1 Baseline** | `llama.cpp` (`b12588`/`b12631`) CPU / partial offload | `UD-Q4_K_M` (`15.47 GiB`) | `8,192` (`K8/V8`) | `~18.4` | `22.48` | `~6.20` | Overflowed Linux's default `15.32 GiB` (50% RAM) `amdgpu` GTT limit by `900 MiB` at `-ngl 99`; CPU `q8_0` KV fell back to un-banded dense attention |
| **Stage 2: `UD-Q3_K_XL` + `b12651` Full Vulkan** | Unsloth `b12651-mix-c7059d6` (PR `#386` graph dedupe + PR `#399` `q8_0` banded attention) at `-ngl 99` | `UD-Q3_K_XL` (`12.68 GiB`) | `8,192` (`K8/V8`) | `24.95` | `30.80` | `7.52` | First 100% full-GPU Vulkan offload (`-ngl 99`), eliminating CPU $\leftrightarrow$ GPU split synchronization |
| **Stage 3: Unified `inkling2_loop` + 9 Custom Vulkan Shaders** | Forward-ported `vengeful180-dot`'s 9 custom GLSL Vulkan shaders (`DEPTH_MIX`, `LOOP_DOWN`, `LOOP_GATE`, `CONV_STEP`, `CLIP_NORM`, `SITU`, `REL_MASK`, `pool1d_rows`, strided `SCALE`/`MUL_MAT_ID_SCALED`) + load-time short-conv weight folding from unrolled `b12591` into `b12651` `inkling2_loop` | `UD-Q3_K_XL` (`12.68 GiB`) | `8,192` (`K8/V8`) | `30.30` | `40.62` | `8.50 – 9.20` | Stopped strided expert gate/up views from bouncing back to CPU **96 times per token**; collapsed 9-op `DEPTH_MIX` and 9-op `SITU` into 1 Vulkan dispatch each |
| **Stage 4: `GSQ-RCO-IQ3_S` + Vega `26 GiB` GTT UMA + `ngram-mod` + `--temp 1.0` DRY** | Switched to ISTA-DASLab Hessian `GSQ-RCO-IQ3_S` (exact `BF16` CPU `token_embd`) + `amdgpu.gttsize=26624` (`26 GiB` GTT, `-ub 1024`) + `30-zram.rules` `swappiness=10` udev fix + `--temp 1.0` + DRY + `--spec-type ngram-mod` (`n-match=16`) | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | `8,192` (`K8/V8`) | `30.55` | `~50.4` | `10.98 – 11.60` (**`15.5 tok/s` on code**) | Saved `2.05 GiB` RAM + reclaimed `6 GiB` from swap; `95%` draft acceptance (`15.5 tok/s`) on code blocks with `0%` prose penalty |
| **Stage 5: AVX2 4-Way 201K-Vocab Sampler (`#447`/`#459`)** | Merged `unslothai#447` AVX2+FMA 4-way vectorized `expf4` `dist` sampler for `--top-k 0 --temp 1.0` + `unslothai#459` single-thread small copies | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | `8,192` (`K8/V8`) | `39.04` | **`63.57`** | `12.00` | Removed CPU softmax/sampling overhead across Inkling 2's `200,064`-token vocabulary |
| **Stage 6: `LoopCD-Hidden` Last-Step Refinement** | Contrastive hidden-state refinement (`arXiv:2610.02185`) contrasting **Pass 2 vs. Pass 1** ($h_{\text{cd}} = 1.08\,h_2 - 0.08\,h_1$) before Coda layers `18–23` | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | `8,192` (`K8/V8`) | `37.88` | `62.06` | `11.62` | Cuts thinking-loop bloat by **`~30.5%`** on AIME math proofs (`226` $\rightarrow$ `157` tokens) at zero extra layer passes |
| **Stage 7: Recurrent-Only MoE Tail-Expert Pruning** | Dynamic per-pass `INK_MOE_TOP_K=6` (`INK_MOE_RECURRENT_ONLY=1`) + `llama-graph.cpp:2799` fix: keeps `8/128` experts on Prefill + Prelude + Pass 0 + Coda, prunes to `6/128` on Recurrent Passes 1 & 2 | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | `8,192` (`K8/V8`) | `38.01` | `61.98` | **`12.30 ± 0.01`** | **`+5.85%` decode bandwidth win** (`12.07 tok/s` in `llama-server`) with 100% 8-expert proof accuracy |
| **Stage 8: Asymmetric `K8/V4` (`q4_1`) @ `16K` Context** | Switched KV cache from symmetric `-ctk q8_0 -ctv q8_0 -c 8192` to asymmetric **`-ctk q8_0 -ctv q4_1 -c 16384`** | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | **`16,384` (`K8/V4 q4_1`)** | **`37.92`** | **`61.18`** | **`12.29 ± 0.01`** (**`15.5+ tok/s` on code**) | **Doubled context window (`8K` $\rightarrow$ `16K`)**, **`2.8x` faster prefill & `~2.0x` faster decode** vs. Stage 1 |

---

## 2. How We Nearly Tripled Prompt Prefill (`22.48` $\rightarrow$ `63.57 tok/s`) & Unlocked Full Vulkan (`-ngl 99`)

On a unified-memory APU, running a 26.4B looped MoE model quickly hits three walls that don't exist on a 24 GB discrete NVIDIA GPU. Fixing them drove our prefill speed from `22.48 tok/s` to `62–63.6 tok/s`:

### A. Breaking the 50% RAM `amdgpu` GTT Limit (`15.32 GiB` $\rightarrow$ `26.00 GiB`) & Fixing the `30-zram.rules` `swappiness=150` Trap
- By default, the Linux `amdgpu` kernel driver caps the Graphics Translation Table (`GTT` — zero-copy system RAM addressable by the iGPU) at 50% of physical RAM (`15.32 GiB` on a 32 GB system).
- Following insights from [`daimonionnn/amd-vega-rocm-vulkan-llm-toolkit`](https://github.com/daimonionnn/amd-vega-rocm-vulkan-llm-toolkit) (benchmarked on the 8-CU Ryzen 7 5700G `gfx90c`, the sibling of our 7-CU Ryzen 5 5600GE `gfx90c`), we passed `amdgpu.gttsize=26624 ttm.pages_limit=6815744` on the kernel command line (`/etc/default/limine` or GRUB) to expose a **`26.00 GiB` GTT pool** (`12.36 GiB` used by Inkling + KV cache, **`13.64 GiB` GTT free**), doubled the Vulkan micro-batch size to **`-ub 1024`**, and omitted `--mlock` (which double-pins pages against `amdgpu` TTM).
- **The Hidden Arch/CachyOS `30-zram.rules` Trap:** Even after setting `vm.swappiness = 10` in `/etc/sysctl.d/99-inkling-uma.conf`, `/usr/lib/udev/rules.d/30-zram.rules` silently overwrote `vm.swappiness` back to **`150`** whenever `zram0` initialized after `sysctl.d` on boot! At `swappiness = 150`, the kernel pushed `2.1 GiB` of anonymous RAM (including `GSQ-RCO-IQ3_S`'s `0.93 GB` exact `BF16` CPU token embedding table) out to swap whenever large files passed through the filesystem cache. Adding an override in `/etc/udev/rules.d/30-zram.rules` to lock `vm.swappiness = 10` dropped swap usage from `2.1 GiB` to `1.1 MiB` and freed `+6 GiB` of available RAM.

### B. Forward-Porting `vengeful180-dot`'s 9 Custom GLSL Vulkan Shaders into `inkling2_loop` (`b12651`)
- Upstream `unslothai/llama.cpp` wrote its fused Inkling 2 decode kernels (`PR #411–#418`) exclusively for **CUDA**. Meanwhile, `vengeful180-dot/llama.cpp` (`inkling2-vulkan`) wrote 9 custom GLSL Vulkan compute shaders and fused CPU ops — but against the older `b12591` unrolled `inkling2` GGUF layout.
- We forward-ported `vengeful180-dot`'s 9 Vulkan shaders and graph fusions into Unsloth's newer `b12651-mix-c7059d6` `inkling2_loop` architecture (which also includes **PR `#386` looped block-stack deduplication** and **PR `#399` quantized banded attention**):
  1. **Strided Vulkan `SCALE` + `MUL_MAT_ID_SCALED` (`07e5e745d8`):** Before this fix, strided expert gate/up views were rejected by `ggml-vulkan` and forced back to the CPU **96 times per token** (2× per visit across 48 layer-visits). Keeping them on Vulkan and fusing expert weight scaling directly into `MUL_MAT_ID` eliminated the single largest CPU $\leftrightarrow$ GPU bottleneck.
  2. **`GGML_OP_DEPTH_MIX` & `GGML_GLU_OP_SITU`:** Each collapses a 9-node `ggml` subgraph (RMS-norm + softmax block mixing; expert SiTU activation) into a single Vulkan compute shader dispatch across all 48 layer-visits.
  3. **`GGML_OP_CONV_STEP` + Load-Time Short-Conv Weight Folding (`inkling2_fold_conv`):** Folds the short-convolution residual and scale directly into the F32 conv weights once in device memory at load time ($w'_k = s\cdot w_k + \delta_{k,\text{last}}\cdot s$) and executes a single fused conv step per token.
  4. **`GGML_OP_LOOP_GATE`, `GGML_OP_LOOP_DOWN`, `GGML_OP_CLIP_NORM`, `pool1d_rows`, and `GGML_OP_REL_MASK`:** Collapses the recurrent loop message controllers, QK-clip L2 norm, and relative-position bias mask generation onto the GPU.

### C. ISTA-DASLab `GSQ-RCO-IQ3_S` (`10.63 GiB`) + AVX2 4-Way Vectorized 201K-Vocab Sampler (`unslothai#447`)
- Moving from `UD-Q4_K_M` (`15.47 GiB`) $\rightarrow$ `UD-Q3_K_XL` (`12.68 GiB`) $\rightarrow$ ISTA-DASLab's Hessian-calibrated **`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`10.63 GiB`, `3.4375 bpw`)** reduced expert memory traffic by **31%** while keeping exact **`BF16` token embeddings (`0.93 GB`)** at Layer 0 and `Q6_K`/`Q8_0` attention precision.
- Merging **`unslothai#447`** (4-way AVX2+FMA vectorized `expf4` `dist` sampler) + **`unslothai#459`** removed the CPU sampling bottleneck across Inkling 2's massive **`200,064`-token padded vocabulary** when running standard temperature sampling (`--temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.02`).

---

## 3. Finding #3: Speculative Decoding on a DDR4 APU (`--spec-type ngram-mod` `n-match=16` Hitting `15.5 tok/s` on Code vs. `DSpark` / `DFlash2`)

We benchmarked **four** speculative decoding configurations head-to-head on `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`:

| Speculative Config | Extra VRAM / GTT | General Prose Decode (`tok/s`) | Code Rewrite / Patch Decode (`tok/s`) | Draft Acceptance / Bottleneck Analysis |
| :--- | :---: | :---: | :---: | :--- |
| **1. No Speculation** | `0 MiB` | `11.60` (`12.30` w/ Stage 7) | `11.60` (`12.30` w/ Stage 7) | Baseline single-token decode |
| **2. Neural `DSpark` Drafter** (`dspark-Inkling-2-Mini-Q8_0.gguf` + `ggml-org#32773` Adaptive `LLAMA_SPEC_ADAPT`) | `404 – 480 MiB` | `6.70 – 9.10` (`-21%` to `-42%`) | `7.50 – 9.10` | Multi-token verification forces the MoE router to union the top-8 experts across 3–7 draft tokens simultaneously (**~2.3× more distinct experts read from DDR4 per step**). *(Note: `incoai/Inkling-2-Mini-DFlash2` `1.24 GiB` faces the same multi-token MoE bandwidth wall on DDR4).* |
| **3. `ngram-mod` with Short Match (`--spec-ngram-mod-n-match 6`)** | `0 MiB` | `9.40` (122 drafted / 18 accepted = `14.7%`) | `15.50` (`95%` acceptance) | Great on code, **but** a 6-gram match fires false-positive drafts on ordinary English prose, wasting Vulkan MoE verification batches |
| **🏆 4. `ngram-mod` with 16-Gram Match (`--spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 8`)** | **`0 MiB`** | **`11.60 – 12.30` (`0%` prose penalty)** | **`15.50` (`95%` acceptance on code/JSON/diffs)** | **Never fires false-positive drafts on normal prose, while automatically accelerating code patches, config edits, and JSON tool outputs whenever an exact 16-gram match exists in context** |

---

## 4. Finding #4: Stopping Coding Thinking Loops — Official Model-Card `--temp 1.0` + DRY Penalty + Hidden Jinja `reasoning_effort = 0.9` Fix

### A. Why Greedy / Low Temperature (`0.6`) Causes Coding Loops on Inkling 2 Mini
- In Thinking Machines' official `generation_config.json`, Inkling 2 Mini defaults to **`temperature: 1.0`**, and Section 7 of the official Model Card explicitly warns:
  > *"Repetitive reasoning: In internal testing the model sometimes became stuck in long reasoning loops, or repeatedly re-checked its own work without making progress, particularly when debugging code."*
- Because the 3-loop recurrent core was trained for `temperature: 1.0`, running at low temperatures (`0.5–0.6`) without repetition control traps the recurrent state in deterministic re-verification cycles.
- **Fix:** Align with the Model Card (**`--temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.02`**) and pair it with `llama.cpp`'s **DRY (Don't Repeat Yourself) sequence-repetition sampler** (**`--dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 256`**).

### B. The Hidden `reasoning_effort = 0.9` ("High") Default in Inkling 2's Embedded Jinja Template & `shortconv` Eviction Trap (`server-context.cpp:4251`)
Inspecting the raw Jinja `chat_template` embedded inside the Inkling 2 Mini GGUF (`/props`) revealed:
```jinja2
{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{{- "<|message_system|><|content_text|>Thinking effort level: " ~ num ~ "<|end_message|>" -}}
```
- Whenever `chat_template_kwargs.reasoning_effort` is omitted, the template injects **`Thinking effort level: 0.9` (`"high"`)** into the system prompt — even if `--reasoning-budget 256` is passed on the CLI (which only hard-truncates `<think>` at 256 tokens while the prompt still commands a `"high"`-effort essay).
- Furthermore, because Inkling 2 Mini uses recurrent `shortconv` state alongside its KV cache, `llama-server` (`server-context.cpp:4251`) **erases any saved slot checkpoint whenever `cur.n_tokens > n_prefix`**, and changing `reasoning_effort` dynamically between turns modifies `Thinking effort level: ...` at token ~15 of the system prompt, invalidating the entire system-prompt cache!
- **Fix for `0 ms` (`f_keep = 1.000`) System Prompt Reuse:**
  1. Pre-warm `POST /completion` (`n_predict: 0, cache_prompt: true`) at startup with your fixed system prompt ending at `<|message_user|><|content_text|>`.
  2. Keep `--reasoning-effort low` (`0.2`) **constant** in the template across all requests, and vary **`reasoning_budget_tokens`** per request (`0` for instant/no-think, `64` for minimal, `160–256` for default, `512` for medium, `-1` for deep thinking — handled natively by `server-common.cpp:1674` without altering the system prompt!).
  3. Append dynamic RAG context or tool schemas at the **end of the user turn** rather than inside the system header.

---

## 5. Finding #5: `LoopCD-Hidden` Must Contrast Pass 2 Against Pass 1 (`INK_LOOPCD_REF_PASS=1`), Not Pass 0

Inspired by Apple's **LoopCD** paper (`arXiv:2610.02185`, *"Contrastive Decoding for Looped Transformers"*) and `u/nokeepai`'s [r/LocalLLaMA post](https://www.reddit.com/r/LocalLLaMA/comments/1y8afab/testing_inkling_lora_adapters_loopcd_and_thinking/), we implemented hidden-state contrastive refinement directly inside `llama_model_inkling2_loop::graph::graph` (`src/models/inkling2-loop.cpp`):

$$h_{\text{cd}} = (1 + \omega)\,h_{\text{final pass}} - \omega\,h_{\text{ref pass}}$$

When testing on AIME-style number theory proofs (`Find all positive integers n such that n^2 + 19n + 92 is a perfect square`), we uncovered an architectural subtlety specific to Inkling 2:
- In `inkling2-loop.cpp`, **Pass 0** (`pass == 0`) runs the 12 core layers (`layers 6–17`) **without loop-controller messages** (`messages == nullptr`), whereas **Pass 1** and **Pass 2** both run under the trained `loop_layers` message controllers (`LOOP_CTRL_Q/K/V/FFN`).
- Contrasting **Pass 2 against Pass 0** (`ref_pass = 0`, the standard "final pass minus first pass" formula) at $\omega \ge 0.15$ subtracts the uncontrolled structural baseline from the controlled state — destabilizing confident algebraic proofs (`226` $\rightarrow$ `512` tokens).
- Contrasting **Pass 2 against Pass 1** (`INK_LOOPCD_REF_PASS=1`, **Last-Step Controlled Refinement**) at $\omega = 0.08$ right before the Coda layers (`INK_LOOPCD_MODE=1`, `INK_LOOPCD_DECODE_ONLY=1`) extrapolates strictly along the trained loop-controller refinement vector (and requires zero extra memory lifetime because Pass 1's output `bank_out` is already live throughout Pass 2).

| `LoopCD-Hidden` Config (`temp=0, seed=42`) | AIME Proof Tokens (Thinking Chars) | Coding/SSE Bugfix Tokens (Thinking Chars) | Agentic `<tool_call>` JSON Tokens | `tg64` (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline ($\omega = 0.00$)** | `226 tok` (`194 chars`) | `383 tok` (`915 chars`) | `363 tok` (Valid JSON) | `11.62 ± 0.01` |
| **Pass 2 vs. Pass 0 ($\omega = 0.15$, `ref=0`)** | `512 tok` (`753 chars`, second-guesses proof) | `348 tok` (`889 chars`) | `366 tok` (Valid JSON) | `11.62 ± 0.00` |
| **🏆 Pass 2 vs. Pass 1 ($\omega = 0.08$, `ref=1`, `mode=1`)** | **`157 tok` (`135 chars`, `-30.5%` tokens)** | **`358 tok` (`896 chars`, `-6.5%` tokens)** | **`363 tok` (Valid JSON)** | **`11.62 ± 0.00`** |

---

## 6. Finding #6: Recurrent-Refinement-Only MoE Tail-Expert Pruning (`INK_MOE_TOP_K=6`, `INK_MOE_RECURRENT_ONLY=1`)

Inspired by [`taeholee1/Inkling_expert_prefetch`](https://github.com/taeholee1/Inkling_expert_prefetch) — which showed that dropping the lowest-weight tail experts (`drop10` / `drop20`) on Inkling 2 Mini yields a negligible KL divergence (`0.00467 – 0.00802 nats/token`) because `expert_weights_norm = true` renormalizes the surviving sigmoid expert weights — we tested reducing `n_expert_used` from `8` to `7` and `6` out of `128` experts.

### First, a Bug in `llama-graph.cpp` (`llm_graph_context::build_moe_ffn`)
Passing a dynamic `n_expert_used < hparams.n_expert_used(il)` to `build_moe_ffn` triggers a `ggml_view_2d` assertion failure (`GGML_ASSERT(view_size + view_offs <= ggml_nbytes(view_src))`) because line 2799 of `src/llama-graph.cpp` ignores the `n_expert_used` argument and hardcodes:
```cpp
const uint32_t n_expert_used_il = hparams.n_expert_used(il);
```
Changing that line to:
```cpp
const uint32_t n_expert_used_il = std::min<uint32_t>(n_expert_used, hparams.n_expert_used(il));
```
allows per-pass, per-batch (`n_tokens == 1` vs. `n_tokens > 1`) dynamic `Top-K` expert routing within a single loaded model.

### Why Pruning Only Recurrent Passes 1 & 2 (`messages != nullptr`) Wins
Pruning experts during **Prompt Prefill (`n_tokens > 1`)** or **Pass 0 (`messages == nullptr`)** slightly shifts the foundational latent representation before loop-controller refinement starts, causing the model to double-check its algebra on the AIME proof. Keeping **all `8/128` experts** on Prefill, Prelude (`0–5`), Pass 0 (`6–17`), and Coda (`18–23`), and pruning the 2 lowest-weight tail experts to **`6/128` only on Recurrent Refinement Passes 1 & 2 (`n_tokens == 1 && messages != nullptr`)** gives the best of both worlds:

| Configuration | Prefill (`n_tokens > 1`) | Prelude, Pass 0 & Coda (`messages == nullptr`) | Recurrent Passes 1 & 2 (`messages != nullptr`) | `pp128` (`tok/s`) | `pp512` (`tok/s`) | `tg64` (`tok/s`) | AIME Math Proof + Coding + `<tool_call>` Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Top-K=8` Baseline** | `8 / 128` | `8 / 128` | `8 / 128` | `37.88` | `62.06` | `11.62 ± 0.01` | Clean (`100%` pass) |
| **`Top-K=7` All-Passes Decode** | `8 / 128` | `7 / 128` | `7 / 128` | `39.54` | `64.84` | `12.25 ± 0.01` | Coding & `<tool_call>` pass; AIME second-guesses & truncates at `512` tok |
| **`Top-K=6` All-Passes Decode** | `8 / 128` | `6 / 128` | `6 / 128` | `42.17` | `68.16` | `13.03 ± 0.01` | Coding & `<tool_call>` pass; AIME second-guesses & truncates at `512` tok |
| **🏆 `Top-K=6` Recurrent-Only** | **`8 / 128`** | **`8 / 128`** | **`6 / 128`** | **`38.01`** | **`61.98`** | **`12.30 ± 0.01` (`+5.85%`)** | **Clean (`100%` pass — full AIME proof completed in `509` tok)** |

---

## 7. Finding #7: Asymmetric `K8/V4` KV Cache Needs `q4_1` (`-ctk q8_0 -ctv q4_1 -c 16384`), Not Symmetric `q4_0` or `iq4_nl`

Inspired by [`Betelgeuse-AI/Betelgeuse`](https://github.com/Betelgeuse-AI/Betelgeuse) (`v0.7.0`/`v0.8.0`), which uses asymmetric **`K8/V4`** KV cache quantization at `16K` context (`40` SWA 128-token layer-visits + `8` Global Full-Attention layer-visits per token), we benchmarked all 4-bit and 5-bit Value cache types supported by `ggml-vulkan`'s `GGML_OP_FLASH_ATTN_EXT` (`fa_kv_ok`) at **`-c 16384`**:

| KV Cache Config (`-c 16384`) | `type_k` | `type_v` | `pp128` (`tok/s`) | `pp512` (`tok/s`) | `tg64` (`tok/s`) | Quality & Architecture Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`K8/V8` Baseline** (`8K` ctx) | `q8_0` | `q8_0` | `37.79 ± 0.94` | `62.07 ± 0.09` | `12.31 ± 0.01` | Reference (`8.5 bpw` on `V`) |
| **`K8/V4` (`q4_0`)** (`16K` ctx) | `q8_0` | `q4_0` | `37.69 ± 1.01` | `61.22 ± 0.12` | `12.29 ± 0.01` | Symmetric zero-point `q4_0` ($v_i = d(q_i - 8)$) clips skewed Value blocks across 48 recurrent visits $\rightarrow$ minor arithmetic slip ($x=5$ vs $x=3$) on AIME |
| **`K8/V4` (`iq4_nl`)** (`16K` ctx) | `q8_0` | `iq4_nl` | `37.52 ± 0.83` | `61.33 ± 0.22` | `12.13 ± 0.01` | `-1.5%` decode penalty from 16-entry non-linear LUT lookups inside scalar Vulkan Flash Attention |
| **🏆 `K8/V4` (`q4_1`)** (`16K` ctx) | **`q8_0`** | **`q4_1`** | **`37.92 ± 0.94`** | **`61.18 ± 0.20`** | **`12.29 ± 0.01`** | **Per-block scale $d$ + minimum offset $m$ ($v_i = d\cdot q_i + m$) eliminates Value clipping; completes boxed AIME proof cleanly in `504` tok (`12.05 tok/s` in `llama-server`) while doubling context to `16,384`** |

---

## 8. Production `llama-server` Command Line & Negative Results Summary

### Complete Production `llama-server` Flags on Ryzen 5 PRO 5600GE
```bash
llama-server \
  -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -ngl 99 \
  -t 6 --cpu-mask 0x555 --cpu-strict 1 \
  -fa on -ctk q8_0 -ctv q4_1 \
  -c 16384 -np 1 -ub 1024 --no-warmup \
  --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.02 \
  --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 256 \
  --spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 8 \
  --reasoning-effort low --reasoning-budget 256 --no-reasoning-preserve --jinja
```

### Negative Results That Save Time on APUs
1. **Dedicated `REL_MASK` Shader Beats Mainline `ggml-org#32898` Compact Bias on Scalar `RADV` (`gfx90c`):** On AMD APUs without `coopmat2`, `vengeful180-dot`'s dedicated `REL_MASK` shader achieves **`39.04 / 63.57 / 12.00 tok/s`** vs. **`38.06 / 61.53 / 10.51 tok/s`** (`-12.4%` decode) for mainline compact bias (`ggml-org#32898`), which adds extra `ggml_sub`/`ggml_cont` dispatches and per-tile VGPR register pressure inside scalar `flash_attn.comp`.
2. **External RL LoRAs (`Prime-LoRA` / `pi`) Add `+0.00` Accuracy Over `LoopCD-Hidden`:** Both community benchmarks (`u/nokeepai`) and our local tests show external LoRA adapters add no accuracy gain once `LoopCD` is active, while adding per-layer `build_lora_mm` memory-bandwidth overhead on an APU.

---

## 9. Standalone MIT-Licensed C++ Patch (`LoopCD-Hidden` + `Recurrent-Only Top-K=6` + `llama-graph.cpp` Fix)

```diff
# SPDX-License-Identifier: MIT
# Environment tunables (with compiled-in defaults):
#   INK_LOOPCD_OMEGA=0.08        (set 0 to disable LoopCD-Hidden)
#   INK_LOOPCD_REF_PASS=1        (contrasts Pass 2 against Pass 1)
#   INK_LOOPCD_MODE=1            (1 = pre-coda loop exit vector cur; 2 = post-coda blocks)
#   INK_LOOPCD_DECODE_ONLY=1     (1 = apply only during n_tokens == 1 decode)
#   INK_MOE_TOP_K=6              (set 8 or 0 to disable MoE tail-expert pruning)
#   INK_MOE_DECODE_ONLY=1        (1 = keep 8/128 experts during prefill n_tokens > 1)
#   INK_MOE_RECURRENT_ONLY=1     (1 = keep 8/128 experts on Prelude/Pass 0/Coda; prune only on Passes 1 & 2)

diff --git a/src/llama-graph.cpp b/src/llama-graph.cpp
--- a/src/llama-graph.cpp
+++ b/src/llama-graph.cpp
@@ -2796,7 +2796,7 @@ ggml_tensor * llm_graph_context::build_moe_ffn(
     // Use per-layer n_expert_used to bound the graph even during warmup (avoids
     // building a graph with n_expert views when n_expert_used is smaller).
-    const uint32_t n_expert_used_il = hparams.n_expert_used(il);
+    const uint32_t n_expert_used_il = std::min<uint32_t>(n_expert_used, hparams.n_expert_used(il));
     for (uint32_t i = 0; i < n_expert_used_il; ++i) {

diff --git a/src/models/inkling2.cpp b/src/models/inkling2.cpp
--- a/src/models/inkling2.cpp
+++ b/src/models/inkling2.cpp
@@ -776,7 +776,25 @@ ggml_tensor * llama_model_inkling2::graph::build_layer(
             layer.ffn_down_exps,
             layer.ffn_exp_probs_b,
             hparams.n_expert,
-            hparams.n_expert_used(il),
+            [&]() -> uint32_t {
+                static const uint32_t top_k_override = []() {
+                    const char * env = getenv("INK_MOE_TOP_K");
+                    return env ? (uint32_t) std::strtoul(env, nullptr, 10) : 6u;
+                }();
+                static const bool decode_only = []() {
+                    const char * env = getenv("INK_MOE_DECODE_ONLY");
+                    return !env || std::atoi(env) != 0;
+                }();
+                static const bool recurrent_only = []() {
+                    const char * env = getenv("INK_MOE_RECURRENT_ONLY");
+                    return !env || std::atoi(env) != 0;
+                }();
+                const uint32_t def_k = hparams.n_expert_used(il);
+                if (top_k_override > 0 && top_k_override < def_k && (!decode_only || n_tokens == 1) && (!recurrent_only || messages != nullptr)) {
+                    return top_k_override;
+                }
+                return def_k;
+            }(),
             LLM_FFN_SITU, true,
             hparams.expert_weights_scale,
             LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,

diff --git a/src/models/inkling2-loop.cpp b/src/models/inkling2-loop.cpp
--- a/src/models/inkling2-loop.cpp
+++ b/src/models/inkling2-loop.cpp
@@ -159,6 +159,25 @@ llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama
     // every pass starts from the prelude output
     auto * prelude = cur;
     const auto prelude_blocks = blocks;
+    ggml_tensor * loopcd_ref_cur = nullptr;
+    std::vector<ggml_tensor *> loopcd_ref_blocks;
+    static const float loopcd_omega = []() {
+        const char * env = getenv("INK_LOOPCD_OMEGA");
+        return env ? std::strtof(env, nullptr) : 0.08f;
+    }();
+    static const uint32_t loopcd_ref_pass = []() {
+        const char * env = getenv("INK_LOOPCD_REF_PASS");
+        return env ? (uint32_t) std::strtoul(env, nullptr, 10) : 1u;
+    }();
+    static const int loopcd_mode = []() {
+        const char * env = getenv("INK_LOOPCD_MODE");
+        return env ? std::atoi(env) : 1; // 1 = pre-coda cur-only (default), 2 = post-coda output-mix
+    }();
+    static const bool loopcd_decode_only = []() {
+        const char * env = getenv("INK_LOOPCD_DECODE_ONLY");
+        return !env || std::atoi(env) != 0;
+    }();
+    const bool apply_loopcd = loopcd_omega > 0.0f && m.n_passes > 1 && (!loopcd_decode_only || n_tokens == 1);
     for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
         // the bank of the previous pass: its blocks after the first core block, and its output
         std::vector<ggml_tensor *> bank;
@@ -178,13 +197,39 @@ llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama
             }
             const auto & loop = m.loop_layers[ip - start];
             cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query ? loop.msg_query : legacy_query(ip - start), il), &loop);
         }
+        if (apply_loopcd && pass == std::min(loopcd_ref_pass, m.n_passes - 2)) {
+            loopcd_ref_cur = cur;
+            if (loopcd_mode == 2) {
+                loopcd_ref_blocks = blocks;
+            }
+        }
     }
+    const size_t n_blocks_after_core = blocks.size();
+    if (apply_loopcd && loopcd_mode == 1 && loopcd_ref_cur) {
+        cur = ggml_add(ctx0,
+                ggml_scale(ctx0, cur,            1.0f + loopcd_omega),
+                ggml_scale(ctx0, loopcd_ref_cur, -loopcd_omega));
+    }
 
     for (int il = end; il < m.n_phys; ++il) {
         res->t_layer_inp[visit++] = cur;
         cur = build_layer(il, il, cur, blocks);
     }
+    if (apply_loopcd && loopcd_mode == 2 && loopcd_ref_cur) {
+        if (loopcd_ref_blocks.size() == n_blocks_after_core) {
+            for (size_t bi = prelude_blocks.size(); bi < n_blocks_after_core; ++bi) {
+                blocks[bi] = ggml_add(ctx0,
+                        ggml_scale(ctx0, blocks[bi],            1.0f + loopcd_omega),
+                        ggml_scale(ctx0, loopcd_ref_blocks[bi], -loopcd_omega));
+            }
+        }
+        if (n_blocks_after_core < blocks.size()) {
+            blocks[n_blocks_after_core] = ggml_add(ctx0,
+                    ggml_scale(ctx0, blocks[n_blocks_after_core], 1.0f + loopcd_omega),
+                    ggml_scale(ctx0, loopcd_ref_cur,              -loopcd_omega));
+        }
+    }
     GGML_ASSERT(visit == n_layer);
     build_output(cur, blocks);
 }
```

---

## 10. Credits & Acknowledgements
- **Thinking Machines Lab** for releasing the open-weights **Inkling 2 Mini** looped Mixture-of-Experts checkpoint.
- **Unsloth (`unslothai/llama.cpp`)** & **ggml-org (`ggml-org/llama.cpp`)** for the `inkling2_loop` dual-layout support, PR `#386` deduplicated block stacks, PR `#399` CPU `q8_0` banded attention, PR `#447` AVX2+FMA 4-way vectorized 201K-vocab `expf4` sampler, PR `#459`, and PR `#32773`.
- **`vengeful180-dot`** (`llama.cpp-inkling`) for the 9 custom GLSL Vulkan compute shaders (`REL_MASK`, `DEPTH_MIX`, `LOOP_DOWN`, `LOOP_GATE`, `CONV_STEP`, `CLIP_NORM`, `SITU`, `pool1d_rows`, `mul_mat_vec_nvfp4`) and strided Vulkan `SCALE` / `MUL_MAT_ID_SCALED` fusion.
- **ISTA-DASLab** for the Hessian-calibrated `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`3.4375 bpw`) quantization.
- **`daimonionnn`** ([`amd-vega-rocm-vulkan-llm-toolkit`](https://github.com/daimonionnn/amd-vega-rocm-vulkan-llm-toolkit)) for the Ryzen 5000G / Vega `gfx90c` GTT UMA and Vulkan benchmarks.
- **Apple Machine Learning Research (`arXiv:2610.02185`)** and **`u/nokeepai`** ([r/LocalLLaMA thread](https://www.reddit.com/r/LocalLLaMA/comments/1y8afab/testing_inkling_lora_adapters_loopcd_and_thinking/)) for the `LoopCD` contrastive decoding motivation.
- **`taeholee1`** ([`Inkling_expert_prefetch`](https://github.com/taeholee1/Inkling_expert_prefetch)) for the `drop10`/`drop20` tail-expert KL-divergence analysis.
- **`Betelgeuse-AI`** ([`Betelgeuse`](https://github.com/Betelgeuse-AI/Betelgeuse)) for the asymmetric `K8/V4` 16K KV cache configuration and speculative-decoding hardware ceiling audit.
