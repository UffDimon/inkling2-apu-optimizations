# Engineering Notes & Empirical Benchmark Reference: Inkling 2 Mini / Neutrino-2 on AMD Vega (`gfx90c`) APUs

> **Audience:** Developers, Vulkan/LLM tinkerers, and AI coding agents looking for exact architecture metadata, KLD/perplexity Pareto sweeps, hardware receipts, C++ patch rationale, and negative results on a 35W AMD GCN5 Vega APU (`RADV RENOIR`).
>
> **Disclosure & Licensing:** All benchmarks, patches, and notes below were developed and measured iteratively on a 35W AMD Ryzen 5 PRO 5600GE (`RADV RENOIR` / Vega 7 `gfx90c`, 32 GB DDR4) with AI coding assistance. This repository contains **zero** personal data, model weights, or redistributed upstream patches. Our standalone delta patches are **MIT-licensed**; Neutrino-2 weights are fetched directly from Hugging Face under the **Fermion Community License 1.1** (converted `.gguf` files count as derivatives under FCL 1.1).

---

## 0. Machine-Readable Frozen Baseline Manifest (`2026-12-29`)

```yaml
snapshot_date: 2026-12-29
hardware:
  apu: "AMD Ryzen 5 PRO 5600GE (6C/12T Zen 3, 35W TDP)"
  igpu: "Radeon Vega 7 (RADV RENOIR / gfx90c, 7 CUs, GCN5, wave64, no coopmat2, no hardware v_dot4)"
  memory: "32 GB Dual-Channel, Dual-Rank (2x16 GB 2R DDR4-3200, ~42 GB/s sustained)"
  gtt_kernel_params: "amdgpu.gttsize=26624 ttm.pages_limit=6815744"
  os_driver: "Arch/CachyOS Linux, Mesa RADV 26.3.3"

pinned_upstreams:
  llama_cpp: "ggml-org/llama.cpp v1.1.1 (1579b02)"
  neutrino2_vulkan: "danslo/neutrino2-vulkan main (8269598, all 15 patches incl. PR #6 opt-11/12 & PR #7 emulated-dot-product)"
  neutrino2_weights: "FermionResearch/Neutrino-2 (neutrino-2-server.weights sha256:6829da9862772172, 4.80 GB)"
  neutrino2_draft: "FermionResearch/Neutrino-2-Draft (neutrino-2-draft-server.weights, 0.24 GB converted)"
  chat_template: "FermionResearch/Neutrino-2 commit 0a587556 (2026-12-26, HF #14 tool_call_id reverse-lookup fix)"
  vision_mmproj: "mmproj-Inkling-2-Mini-BF16.gguf (612 MiB)"

model_architecture:
  gguf_arch: "inkling2_loop"
  total_params: "26.4B (128 routed experts, native top-8 routing, 200,064 vocab)"
  physical_layers: 24          # 6 Prelude (0..5) + 12 Recurrent Core (6..17) + 6 Coda (18..23)
  loop_passes: 3               # 48 total layer visits (6 + 3*12 + 6)
  loop_varying: false          # Fixed 3-pass checkpoint; altering pass count collapses coherence
  attention_pattern: "5x SWA(1024) + 1x Global Full, repeating 4x"
  global_attention_ip: [5, 11, 17, 23]   # Only 11 and 17 sit inside the recurrent loop [6..17]
  rope_dimension_count: 0      # NoPE + relative position bias (relative_length=16, relative_extent=1024)
  recurrent_state: "shortconv (is_recr_impl)"

active_runtime_tunables:
  GGML_VK_MAX_NODES_PER_SUBMIT: 400
  INK_MOE_TOP_K: 6
  INK_MOE_RECURRENT_ONLY: 1
  INK_MOE_MAX_TOKENS: 4
  INK_MOE_EXEMPT_LAYERS: "9,11,17"
  kv_cache: "q8_0 / q8_0 (131,072 ctx on 32 GB; 32,768 ctx on 16 GB)"
  speculative: "--spec-type ngram-mod,draft-dspark --spec-draft-n-max 2 --spec-draft-n-ubatch 128"
  sampling: "--temp 0.6 --top-p 0.95 --top-k 0 --reasoning-effort low --reasoning-budget 256 --no-reasoning-preserve"

verified_metrics_frozen:
  llama_bench_pp128_tps: 67.23
  llama_bench_pp512_tps: 78.42
  llama_bench_tg64_d0_tps: 15.92
  llama_bench_tg64_d8192_tps: 13.58
  llama_bench_tg64_d16384_tps: 12.43
  live_draft_prose_tps: 16.03          # 46.7% acceptance
  live_draft_c89_tps: 17.46            # 63.7% acceptance
  live_draft_python_tps: 19.85         # 81.9% acceptance, ast.parse PASS
  live_draft_math_tps: 21.10           # 78.7% acceptance
  live_vision_mmproj_tps: 20.86
  niah_16k_recall: "4/4 (15.15 t/s decode, 63.3 t/s prefill, 69.7% draft)"
  niah_32k_recall: "8/8 (12.35 t/s decode, 56.0 t/s prefill, 77.4% draft)"
  kld_vs_k8_mean: 0.007128             # -36.0% vs uniform K=6 (0.011134)
  kld_vs_k8_max: 0.1438                # -52.1% vs uniform K=6 (0.3003)
  top1_vs_k8_pct: 97.24
  footprint_16gb_32k_text_gtt_delta_gib: 6.30
  footprint_16gb_32k_vision_gtt_delta_gib: 7.10
  footprint_32gb_131k_vision_gtt_delta_gib: 8.97
```

---

## 1. Complete Progression Table (Stage 1 Day-1 Baseline → Stage 12 Frozen Build)

| Stage | Milestone / Key Change | Quant (`Size`) | Context (`KV`) | `pp128` | `pp512` | Decode (`tg64` / Live) | Primary Bottleneck Eliminated |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | Day-1 `llama.cpp` (`b12588`/`b12631`), partial offload | `UD-Q4_K_M` (`15.47 GiB`) | `8K` (`K8/V8`) | `~18.4` | `22.48` | `~6.20` | Overflowed Linux default 50% RAM (`15.32 GiB`) `amdgpu` GTT limit |
| **2** | Unsloth `b12651` (`PR #386` + `#399`) at `-ngl 99` | `UD-Q3_K_XL` (`12.68 GiB`) | `8K` (`K8/V8`) | `24.95` | `30.80` | `7.52` | First 100% Vulkan offload (`-ngl 99`) |
| **3** | Forward-ported `vengeful180-dot`'s 9 GLSL Vulkan shaders into `inkling2_loop` | `UD-Q3_K_XL` (`12.68 GiB`) | `8K` (`K8/V8`) | `30.30` | `40.62` | `8.50–9.20` | Eliminated 96 CPU$\leftrightarrow$GPU strided expert bounces/token |
| **4** | ISTA-DASLab `GSQ-RCO-IQ3_S` + `26 GiB` GTT + `30-zram.rules` `swappiness=10` + `ngram-mod` (`n-match=16`) | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | `8K` (`K8/V8`) | `30.55` | `~50.4` | `10.98–11.60` (`15.5` code) | Reclaimed `6 GiB` swap; `95%` code acceptance, `0%` prose penalty |
| **5** | `unslothai#447` AVX2+FMA `expf4` 201K-vocab sampler + `#459` | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | `8K` (`K8/V8`) | `39.04` | `63.57` | `12.00` | Eliminated CPU softmax stall on 200,064-token vocab |
| **6** | `LoopCD-Hidden` (Pass 2 vs. Pass 1, $\omega=0.08$) | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | `8K` (`K8/V8`) | `37.88` | `62.06` | `11.62` | `-30.5%` reasoning tokens on AIME proofs (`226 → 157`) |
| **7** | Recurrent-only MoE pruning (`INK_MOE_TOP_K=6`) + `llama-graph.cpp` fix | `GSQ-RCO-IQ3_S` (`10.63 GiB`) | `8K` (`K8/V8`) | `38.01` | `61.98` | `12.30` | `+5.85%` decode bandwidth while preserving Pass 0 & Coda |
| **8** | Asymmetric `K8/V4` (`-ctk q8_0 -ctv q4_1`) | `Swift-IQ3_S` (`10.63 GiB`) | `16K–64K` (`K8/V4`) | `39.29` | `63.72` | `12.28` (`15.5` code) | `2×–8×` context without `q4_0` Value clipping |
| **9** | Fermion `Neutrino-2` Packed + `danslo/neutrino2-vulkan` `main` (`8269598`, incl. PR `#6` & `#7` Vega 7 upstreamed) | `Neutrino-2` (`4.86 GiB`) | `64K–131K` (`K8/V8`) | `67.55` | `78.97` | `15.25` (`15.08` `K8/V8`) | **-54% model size**, **+72% `pp128`**, **+24% plain `tg64`** vs. Stage 8; fixed `4.83 t/s` Vega CPU fallback |
| **10** | `Neutrino-2-Draft` (`n-max=2`) + `131K` `K8/V8` + Vision `mmproj` | `Neutrino-2` + Draft (`5.10 GiB`) | `131K` (`K8/V8`) | `~67.2` | `78.70` | `15.08` plain (`15.1–21+` draft) | Flipped DDR4 neural-drafter penalty into `+25–40%` speedup |
| **11** | Uniform recurrent `Top-K=6` (`MAX_TOKENS=4`) + `#447` `expf4` + `MAX_NODES=400` | `Neutrino-2` + Draft (`5.10 GiB`) | `131K` (`K8/V8`) | `67.15` | `78.72` | `16.05` plain (`15.5–22.5` draft) | Fast, but uniform loop pruning spiked Max KLD to `0.3003` |
| **12 (Frozen)** | **Physical-layer `INK_MOE_EXEMPT_LAYERS=9,11,17` + Dec 26 `chat_template.jinja` (`HF #14`) + 5 upstream `llama.cpp` stability/GCN backports (`#34469`/`#34494`/`#35202`/`#35902`/`#34721`)** | **`Neutrino-2` + Draft (`5.10 GiB`)** | **`131K` (`K8/V8`)** | **`67.23`** | **`78.42`** | **`15.92` plain (`16.0–21.1` draft, `20.9` Vision)** | **Cut Max KLD spikes `-52%` (`0.3003 → 0.1438`) & Mean KLD `-36%` for `-0.13 t/s`; `8/8` 32K NIAH recall; `tool_call_id` fix** |

---

## 2. Asymmetric Global vs. SWA MoE Pruning, the `il` vs. `ip` Trap & Fixed Loop Depth

### A. Exact Attention Topology of `neutrino-2-packed.gguf`
Inspecting GGUF metadata and `src/models/inkling2-loop.cpp`:
- **24 physical layers** (`block_count = 24`, `attn_res.block_size = 6`): Prelude `0..5`, Recurrent Core `6..17` (`loop.count = 3`, `loop.varying = false`), Coda `18..23` → **48 total layer visits**.
- **`sliding_window_pattern`:** `5` Sliding-Window Attention (`SWA=1024`) layers followed by `1` Global Full Attention layer, repeating 4× → **Global Full Attention layers are strictly physical `ip ∈ {5, 11, 17, 23}`**.
- Inside the recurrent loop (`6..17`), **10 layers are local SWA (`1024`)** and **only 2 layers (`11` and `17`) are Global Full Attention** (plus layer `9`, flagged independently by `numinousmuses/Inkling-2-Mini-8GB-GGUF` as a high-sensitivity routing hub).
- **`rope.dimension_count = 0`** (NoPE + relative position bias `relative_length=16, relative_extent=1024` + `log_scale_alpha=0.1, log_scale_floor=8192`).

### B. Critical Implementation Trap: Virtual KV Slot (`il`) vs. Physical Layer Index (`ip`)
In `src/models/inkling2-loop.cpp`:
```cpp
const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
cur = build_layer(il, ip, cur, blocks, ...);
```
During recurrent passes 1 and 2 (`messages != nullptr`), **`il` is the virtual KV-cache slot (`24..47`)**, NOT the physical layer index **`ip` (`6..17`)**. Any physical-layer hook (such as `INK_MOE_EXEMPT_LAYERS`) inside `build_layer(int il, int ip, ...)` **must check `ip`**. Checking `il` silently turns exemptions into a no-op during recurrent passes.

### C. Full 9-Config Speed + Decode KLD Pareto Sweep (`llama-bench` + `llama-perplexity -b 1 -ub 1 --kl-divergence`)
Measured on Vega 7 (`FA=1`, `Q8_0` KV, `t=6`) on a mixed C89 / Danish / Python decode corpus (`K=8` 3-pass reference `PPL = 3.0142`):

| Config | `pp128` (t/s) | `tg64` (t/s) | `tg64` vs `K=8` | `ΔPPL` | Mean KLD | Max KLD | Top-1 | RMS `Δp` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`K=8` ref (3-pass)** | `66.84` | `15.07` | baseline | `0.0000` | `0.000000` | `0.0000` | `100.00%` | `0.00%` |
| **`K=6` exempt `9,11,17` (frozen live)** | **`66.28`** | **`15.79`** | **`+4.78%`** | **`+0.0016`** | **`0.007128`** | **`0.1438`** | **`97.24%`** | **`2.69%`** |
| `K=6` exempt `11,17` (Global only) | `66.26` | `15.89` | `+5.44%` | `+0.0137` | `0.008141` | `0.1497` | `96.06%` | `3.03%` |
| `K=6` uniform (all `6..17`) | `66.82` | `16.05` | `+6.50%` | `+0.0025` | `0.011134` | `0.3003` | `96.85%` | `3.98%` |
| `K=5` exempt `9,11,17` | `66.28` | `16.17` | `+7.30%` | `+0.0162` | `0.014493` | `0.4829` | `96.06%` | `4.12%` |
| `K=5` exempt `11,17` | `66.26` | `16.30` | `+8.16%` | `+0.0537` | `0.016418` | `0.4257` | `95.67%` | `4.39%` |
| `K=4` exempt `9,11,17` | `66.29` | `16.56` | `+9.89%` | `+0.9986` | `0.026921` | `0.5624` | `93.70%` | `5.73%` |
| `LOOP=2` passes (`K=8`) | `87.78` | `19.93` | `+32.25%` | `+5.4231` | `1.064883` | `8.0983` | `61.02%` | `46.17%` |
| `LOOP=4` passes (`K=8`) | `53.19` | `12.12` | `-19.58%` | `+2.1062` | `0.514601` | `3.7344` | `76.38%` | `32.27%` |

**Key conclusions:**
1. **Global layers (`11, 17`) dominate pruning sensitivity:** Exempting just `11, 17` eliminates **~75%** of Mean KLD drift (`0.011134 → 0.008141`) and **~96%** of worst-case Max KLD spikes (`0.3003 → 0.1497`).
2. **`K=6` exempt `9,11,17` is the sharp Pareto optimum:** Adding layer `9` costs `-0.10 t/s` (`0.6%`) while achieving the best result on every quality metric (`Mean KLD 0.007128` [`-36.0%`], `Max KLD 0.1438` [`-52.1%`], `Top-1 97.24%`, `ΔPPL +0.0016`).
3. **Pushing SWA to `K=5`/`K=4` hits an immediate cliff:** `K=5` adds only `+0.38 t/s` (`+2.4%`) while doubling Mean KLD and tripling Max KLD (`0.1438 → 0.4829`); `K=4` blows up perplexity (`+33%`) for `+0.77 t/s`.
4. **Fixed-loop `neutrino-2` (`loop.varying = false`) cannot change loop passes at inference:** Although `inkling2-loop.cpp`'s loop control weights (`msg_query`, `ctrl_down/gain/forget`) are pass-agnostic (so `2` and `4` passes execute cleanly without missing tensors), both `LOOP=2` (`PPL 3.01 → 8.44`, `Mean KLD 1.065`, immediate repetition collapse) and `LOOP=4` (`PPL 3.01 → 5.12`, `Mean KLD 0.515`, wrong bit-shifts + loops) fall apart because the Coda expects the exact 3-pass latent distribution. Dynamic pass scaling requires a `loop.varying = true` checkpoint (such as Thinking Machines Lab's `TML-d24-varloop-research`).

---

## 3. Speculative Decoding Physics on 7-CU Vega 7 (`--spec-draft-n-max 2` Sweet Spot)

Unlike Part 1 (`IQ3_S`, where neural drafters slowed decode `-21%` to `-42%`), Neutrino-2's 1.34-bit trellis experts + `opt-10-small-batches` make `neutrino-2-draft.gguf` (`draft-dspark`) a consistent win — **specifically capped at `--spec-draft-n-max 2` on 7-CU Vega 7**:

- **Measured small-batch verification cost on Vega 7:**
  - `tg1` (1 token): `62.8 ms` (`15.92 t/s`)
  - `pp3` (`n-max=2` verification: 1 current + 2 draft tokens): `103.9 ms` (`28.88 t/s`, `1.65×` single-token latency) + ~`12 ms` draft head = ~`116 ms/step`.
  - `pp4` (`n-max=3` verification): `120.7 ms` (`33.13 t/s`) + ~`12 ms` = ~`133 ms/step`.
- **Predicted vs. measured live throughput (`n-max=2`):**
  - At **`80%` acceptance** (math/code): $(1 + 0.80 + 0.64) / 0.116\text{ s} = 21.0\text{ tok/s}$ → measured **`21.10 tok/s`** (math), **`19.85 tok/s`** (Python, `81.9%` acc).
  - At **`47%` acceptance** (prose): $(1 + 0.47 + 0.22) / 0.106\text{ s} = 15.94\text{ tok/s}$ → measured **`16.03 tok/s`**.
- Increasing to `n-max=3` gains `~1 tok/s` on Python/math (`~22 t/s`) at the expense of dragging prose *below* plain decode (`~13.6 t/s`), making **`n-max=2`** chained with `ngram-mod` the universal Vega 7 setting.

---

## 4. Official `fermion-research 0.3.46 --backend vulkan` Receipt & `RADV_PERFTEST=nogttspill` A/B

### A. Official `fermion-research 0.3.46 --backend vulkan` (Tested `2026-12-29` on Vega 7, Mesa `26.3.3`)
Fermion added `--backend vulkan` in `fermion-research 0.3.41+` (Dec 27, 2026). Testing `fermion serve neutrino-2 --backend vulkan` in an isolated Python 3.14 venv on Vega 7 (`RADV RENOIR`):
- Loads `7.8 GiB` GTT (`32K` FP16 ctx, **no draft head**, **no Vision `mmproj`**) in `28.39s`.
- **Hard-crashes the Vega 7 GPU on the very first token:**
  ```text
  [neutrino-2] Vulkan 1.4.363 · AMD Radeon Graphics (RADV RENOIR) (sg=64, dp4a/dense-q8) · FP16 (Vulkan) · loaded in 28.39s
  radv/amdgpu: The CS has been cancelled because the context is lost. This context is guilty of a hard recovery.
  [fermion] POST /v1/chat/completions 500 · 79 in · 1 out · generation failed: Vulkan decode step failed (-2) · 2.06s
  [fermion] POST /v1/chat/completions 500 · generation failed: n2vk_reset_cache failed (-3) · 0.00s
  ```
- Consequently, `danslo/neutrino2-vulkan` + `llama.cpp` remains the **only stable, Vision + draft-capable Vulkan runtime for AMD Vega / GCN5**.

### B. `RADV_PERFTEST=nogttspill` A/B Benchmark (Negative Result on Mesa `26.3.3`)
| Config (`K=6 exempt 9,11,17`, `Q8_0` KV) | `pp128` | `pp512` | `tg64@d0` | `tg64@d8192` | `tg64@d16384` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default RADV (`amdgpu.gttsize=26624`)** | **`67.22 ± 0.39`** | **`78.83 ± 0.17`** | **`15.91 ± 0.01`** | **`13.57 ± 0.04`** | **`12.43 ± 0.04`** |
| `RADV_PERFTEST=nogttspill` | `66.16 ± 0.39` | `78.57 ± 0.36` | `15.90 ± 0.02` | `13.53 ± 0.04` | `12.37 ± 0.03` |

`nogttspill` is `0.5%–1.6%` slower on modern Mesa `26.3.3` with a properly sized GTT pool — **omit it**.

---

## 5. Upstream `llama.cpp` Stability Backports & Dec 26 `chat_template.jinja` Fix

1. **Five upstream `ggml-org/llama.cpp` PRs backported cleanly to `v1.1.1` ([upstream-llama-cpp-backports.patch](../patches/upstream-llama-cpp-backports.patch)):**
   - **`PR #34469`**: `kv-cache`: keep all SWA cells with `--swa-full` for slot save/restore.
   - **`PR #34494`**: `vulkan`: enable `multi_add` fusion without `shaderRoundingModeRTEFloat16` (protects older Mesa/GCN drivers).
   - **`PR #35202`**: `vulkan`: add missing `ggml_vk_sync_buffers` before async buffer copy.
   - **`PR #35902`**: `vulkan`: fix multithreaded race re-assigning `device->matmul_tile_selector`.
   - **`PR #34721`**: `vulkan`: `2×` rows for `q8_0` dequant mat-vec on `AMD_GCN` when `n > 1` (helps dense/Q8_0 models and Q8_0 layers).
   - *(Note: `PR #35177` SWA `ggml_cont` removal was skipped because `danslo`'s `opt-7` already replaces it with zero-copy `ggml_view_2d`.)*
   - **Parity check vs. pre-backport binary:** Decode PPL (`b=1`, `K=6 exempt 9,11,17`) is **bit-for-bit identical** (`1.5630 ± 0.10919`), speed matches (`tg64@d0`: `15.92` vs `15.91`, `tg64@d8192`: `13.58` vs `13.57`).
2. **Dec 26 `chat_template.jinja` (`FermionResearch/Neutrino-2` commit `0a587556`, `HF #14`):**
   - Earlier GGUFs (converted before Dec 26) iterate *forward* over `messages` without stopping when resolving `tool_call_id`, concatenating previous tool names when IDs like `call_1` are reused across turns.
   - Pass `--chat-template-file chat_template.jinja` (or convert fresh from HF main) to get the reverse-lookup fix (`messages[:loop.index0]|reverse` + `found.done = true`).

---

## 6. Full Pre-Freeze Stress-Test Matrix & Operational Edge Cases

### A. Exact Measured Memory Footprints (`16 GB` Mini-PC vs. `32 GB` APU)
Measured via `/sys/class/drm/card*/device/mem_info_gtt_used` and `/proc/<pid>/status` (`VmRSS`) on `neutrino-2-packed.gguf` (`Q8_0` KV):

| Preset | Context | Loaded Components | `VmRSS` | GPU GTT Delta | Total GTT Used | 16 GB Mini-PC Fit |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`16GB-text`** | `32,768` | Packed + `draft-dspark` | `0.37 GiB` | **`+6.30 GiB`** | `8.04 GiB` | **Yes (`~8 GiB` free)** |
| **`16GB-vision`** | `32,768` | Packed + `draft` + `mmproj` BF16 | `0.38 GiB` | **`+7.10 GiB`** | `8.84 GiB` | **Yes (`~7 GiB` free)** |
| **`32GB-full`** | `131,072` | Packed + `draft` + `mmproj` BF16 | `0.37 GiB` | **`+8.97 GiB`** | `10.71 GiB` | 32 GB recommended |

### B. Multi-Domain, Tool-Use, Vision & Deep-Context NIAH Verification
| Test Case | Temp | Result | Decode (`tg`) | Draft Acc | Details |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Prose** (bicycle stability) | `0.6` | **PASS** | `16.03 t/s` | `46.7%` | Clean, zero leaked control tags |
| **Math / Reasoning** (train speed) | `0.0` | **PASS** | `21.10 t/s` | `78.7%` | Exact `205 - 14 = 191 min`, `287 / (191/60)` |
| **Python LRU Code** | `0.4` | **PASS** | `19.85 t/s` | `81.9%` | Valid runnable Python (`ast.parse` PASS) |
| **C89 `read/write_be32`** | `0.4` | **PASS** | `17.46 t/s` | `63.7%` | Zero-UB big-endian C89 |
| **Non-English Technical (Danish)** | `0.6` | **PASS** | `15.27 t/s` | `51.7%` | Clean, accurate phrasing |
| **Multi-turn Reused `tool_call_id` (`call_1` × 2)** | `0.0` | **PASS** | — | — | Resolved Turn 2 `get_disk_free` (`2640`) cleanly (`HF #14`) |
| **Multimodal Vision (`mmproj` BF16)** | `0.0` | **PASS** | `20.86 t/s` | — | Exact color/geometry description on synthetic PNG |
| **16K NIAH (`16,036` tok, 4 needles)** | `0.0` | **4/4 (100%)** | `15.15 t/s` (`63.3 pp`) | `69.7%` | Zero recall loss from SWA `K=6` pruning |
| **32K NIAH (`32,000` tok, 8 needles)** | `0.0` | **8/8 (100%)** | `12.35 t/s` (`56.0 pp`) | `77.4%` | 100% long-range global attention integrity |
| **131K `SCKP` Prefix Save/Restore** | `0.0` | **PASS** | — | — | `2,273 / 2,286` tokens reused (`99.5%` cache hit) |

### C. Five Operational Edge Cases for Developers & Agent Harnesses
1. **Always enforce `max_tokens > reasoning_budget`:** If a caller sends `max_tokens=32` with `reasoning_budget=64`, Neutrino-2 spends all 32 tokens inside `<|content_thinking|>` and returns an empty `content` string.
2. **Never force `reasoning_budget=0` / `--reasoning off` on structured multi-part or coding prompts:** At `budget=0` with `Thinking effort level: 0.2`, Neutrino-2 can fall into an empty control-tag loop (`<|message_model|><|content_thinking|><|end_message|>` repeated). Use `reasoning_budget >= 64` (`minimal`) and/or a client-side repetition/tag-loop circuit breaker (note: Fermion's own `0.3.46` server added `--stuck-detector` for the same behavior).
3. **Never pass `--swa-full` at `131K` context on `inkling2_loop`:** Expanding all 40 SWA slots to `131K` bloats KV memory `6×` (`~21 GiB` KV alone), and Neutrino-2's `shortconv` recurrent state still requires prefix-end checkpoints (`SCKP`) rather than arbitrary mid-message branching.
4. **Preserve `shortconv` + `SCKP` prefix stability:** Keep `--reasoning-effort low` constant (vary `reasoning_budget` instead of toggling `enable_thinking: false`, which changes `Thinking effort level: 0.2 → 0` at token ~15 and evicts `shortconv` cache). Include `"Neutrino-2"` in custom system prompts so the Jinja template does not prepend `default_identity`. In any custom proxy implementing keyed RAM `SCKP` caching, keep per-request cache keys in request-local stack variables (never shared globals that background `/slots` health polls can pop mid-generation).
5. **Automated benchmarking on non-English locales:** Pass `LC_ALL=C` and `llama-bench -o json` (European locales emit comma decimals like `15,92 ± 0,02` that break regex parsers on markdown tables).

### D. Cross-Architecture Verification: RDNA2 Radeon 680M on a 16 GB Laptop (`2026-12-30`)
Tested end-to-end using `./scripts/01-build-engine.sh` and `./scripts/03-run-server.sh` (`16gb` auto-detected preset, `32K` `Q8_0` KV) on a **Lenovo Yoga 7 16ARP8** (**Ryzen 7 7735U**, 8C/16T Zen 3+, **Radeon 680M** `RADV REMBRANDT` 12 RDNA2 CUs, native hardware `dp4a` [`integerDotProduct4x8BitPackedSignedAccelerated=true`], **16 GB soldered `LPDDR5-6400`**, CachyOS Linux, Mesa `26.3.3`, AC power, `vm.swappiness=10`, **zero bootloader / GTT edits**):

- **Real 16 GB Laptop Footprint (`32K` + Draft):** `VmRSS = 0.34 GiB`, `VRAM +1.69 GiB` (`1.97/2.00`), `GTT +4.78 GiB` (`4.90/6.66`) = **`+6.47 GiB` combined GPU** — fits cleanly inside stock `8.66 GiB` (`2.0 + 6.66`) with **`6.31 GiB` OS RAM still free**.
- **`llama-bench` (`-ngl 99 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -ub 512`, `MAX_NODES=400`):**
  - `K=8` ref: **`273.19 t/s`** (`pp128`), **`312.53 t/s`** (`pp512`), **`32.45 t/s`** (`tg64@d0`)
  - `K=6 exempt 9,11,17`: **`269.16 t/s`** (`pp128`), **`306.74 t/s`** (`pp512`), **`33.28 t/s`** (`tg64@d0`), **`24.93 t/s`** (`tg64@d8192`), **`26.04 t/s`** (`tg64@d16384`)
  - **`GGML_VK_MAX_NODES_PER_SUBMIT=400` vs. `800`:** `400` outperformed `800` on RDNA2 too (`306.74` vs `275.87 pp512` [`+11.2%`]; `33.28` vs `30.58 tg64` [`+8.8%`]).
- **Live Multi-Domain Decode & `draft-dspark` `n-max` Sweep (`21–25W` sustained STAPM `PPT`, `75–84°C`, `~1780 MHz`):**
  - **`n-max=2` (winner across all domains):** Prose **`25.49 t/s`** (`37.7%` acc), C89 **`28.95 t/s`** (`56.2%`), Python **`33.41 t/s`** (`73.9%`, `PY_AST_OK`), Math **`37.21 t/s`** (`80.7%`, exact).
  - **`n-max=3`:** Prose `24.32 t/s` (`33.3%`), Python `32.41 t/s` (`59.6%`), Math `37.19 t/s` (`70.8%`).
  - **`n-max=4`:** Prose `19.82 t/s` (`23.9%`), Python `27.38 t/s` (`44.8%`), Math `36.19 t/s` (`66.1%`).
  - **20.8K NIAH (`20,830` tok, 4 needles):** **`4/4` (100%)** — **`189.38 t/s` prompt prefill** (`110s` for `20.8K` tokens at `20.8W` avg `PPT` / `1614 MHz`), **`23.79 t/s` decode** (`66.5%` draft acc).
- **Packaging insight:** `llama.cpp v1.1.1`'s `ggml-vulkan/CMakeLists.txt` requires `SPIRV-Headers` (`spirv-headers` on Arch/CachyOS), now checked explicitly in `01-build-engine.sh`.

---

## 7. Historical Archive — Part 1 (Stages 1–8: Original `Inkling 2 Mini` `GSQ-RCO-IQ3_S`)

Preserved for developers/agents working on standard `IQ3_S` / dense `inkling2_loop` builds or Linux APU UMA tuning:

1. **Linux `amdgpu` GTT Pool & Arch/CachyOS `30-zram.rules` `swappiness=150` Trap:**
   - Default `amdgpu` caps GTT at 50% physical RAM (`15.32 GiB` on 32 GB). Passing `amdgpu.gttsize=26624 ttm.pages_limit=6815744` exposes `26 GiB` GTT (omit `--mlock`, which double-pins against TTM).
   - On Arch/CachyOS, `/usr/lib/udev/rules.d/30-zram.rules` silently overrides `/etc/sysctl.d/` and resets `vm.swappiness` to `150` when `zram0` initializes, pushing CPU-resident embeddings to swap. Override `/etc/udev/rules.d/30-zram.rules` to lock `vm.swappiness = 10`.
2. **Engine Comparisons on Vega 7 (`gfx90c`, `-ngl 99 -t 6 -fa 1 -ub 512`):**
   - `Swift-IQ3_S` (`10.63 GiB`) + `vengeful180-dot` 9 custom GLSL shaders (`b13171`): `39.29 pp128 / 63.72 pp512 / 12.28 tg64` (`15.5` code via `ngram-mod n-match=16`).
   - `Majorana-1` (`SyzygyResearch/llama.cpp-mach` Vulkan, `5.31 GiB`): `5.18 pp128 / 3.76 tg64` (`pp512` GPU TDR crash — compute-starved on 7-CU Vega).
   - `Neutrino-2` Packed (`4.86 GiB`, `danslo/neutrino2-vulkan`): `67.23 pp128 / 78.42 pp512 / 15.92 tg64` (`16.0–21.1` draft).
3. **`LoopCD-Hidden` (Pass 2 vs. Pass 1, `arXiv:2610.02185`):** On `inkling2_loop`, Pass 0 runs without `loop_layers` controllers (`messages == nullptr`), whereas Passes 1 and 2 run controlled. Contrasting Pass 2 vs. Pass 1 (`ref_pass=1`, $\omega=0.08$, `decode_only=1`) cut AIME proof tokens `-30.5%` (`226 → 157`), whereas Pass 2 vs. Pass 0 (`ref_pass=0`, $\omega \ge 0.15$) destabilized algebra (`226 → 512` tok). Standalone Part 1 patch remains archived at [inkling2-loopcd-recurrent-topk.patch](../patches/archive/inkling2-loopcd-recurrent-topk.patch).
4. **Asymmetric `K8/V4` KV Cache (`q4_1` vs. `q4_0` / `iq4_nl`):** When memory-constrained on `IQ3_S`, `-ctk q8_0 -ctv q4_1` preserves accuracy (per-block scale + min offset avoids Value clipping across 48 visits), whereas symmetric `q4_0` caused arithmetic slips and `iq4_nl` cost `-1.5%` decode via LUT lookups. On `Neutrino-2` (`4.86 GiB`), full symmetric **`-ctk q8_0 -ctv q8_0`** fits up to `131K` and outperforms `f16/f16` at `d=8192` (`13.58` vs `11.98 t/s`).
5. **Additional Negative Results:**
   - Dedicated `REL_MASK` shader beat mainline compact bias (`ggml-org#32898`) by `+14%` decode on scalar Vega 7 (`12.00` vs `10.51 t/s`).
   - External RL LoRAs (`Prime-LoRA` / `pi`) added `+0.00` accuracy over `LoopCD-Hidden` while increasing DDR4 bandwidth pressure.
   - `ngram-mod` with short `n-match=6` caused false-positive drafts on prose (`11.6 → 9.4 t/s`); `n-match=16` eliminates prose overhead completely.

---

## 8. Credits & Upstream Licenses

| Project / Author | Contribution | License |
| :--- | :--- | :--- |
| **Thinking Machines Lab** | Base **Inkling 2 Mini** & **`TML-d24-varloop-research`** looped MoE architectures | Apache 2.0 |
| **Fermion Research** | [**Neutrino-2**](https://huggingface.co/FermionResearch/Neutrino-2), [**Neutrino-2-Draft**](https://huggingface.co/FermionResearch/Neutrino-2-Draft), `chat_template.jinja` (`0a587556`), and [**Collider**](https://github.com/fermionresearch/collider) | Weights/Derivatives: **Fermion Community License 1.1**; Collider: Apache 2.0 |
| **Daniel Oliveira (`danslo`)** | [**`danslo/neutrino2-vulkan`**](https://github.com/danslo/neutrino2-vulkan) (15 Vulkan patches, `emulated-dot-product.patch` PR `#7`, `bench_draft.py`, GGUF converter) | MIT |
| **`mziada`** | RX 7900 XT split-tile & fewer-waits shader optimizations (`opt-11`, `opt-12` via `neutrino2-vulkan#4`) | MIT |
| **`ggml-org/llama.cpp`** & **Unsloth (`unslothai/llama.cpp`)** | `inkling2_loop`, `draft-dspark`, PRs `#34469`/`#34494`/`#35202`/`#35902`/`#34721`, `unslothai#447` AVX2 `expf4` softmax | MIT |
| **`numinousmuses`** | [**Inkling-2-Mini-8GB-GGUF**](https://huggingface.co/numinousmuses/Inkling-2-Mini-8GB-GGUF) per-layer Hessian sensitivity insight (`9, 11, 17`) that motivated our physical-layer `INK_MOE_EXEMPT_LAYERS` sweep | Apache 2.0 / Community |
| **`ashhart/HKV` (HorizonKV)** & **`ZelligeAI` (`BasinKV` / `SubQuad`)** | Architectural inspiration for gateway span-supersession & keyed `SCKP` caching | MIT / Research |
| **`vengeful180-dot`**, **ISTA-DASLab**, **`daimonionnn`**, **Apple (`LoopCD`)**, **`taeholee1`**, **`Betelgeuse-AI`** | Part 1 shaders, `GSQ-RCO-IQ3_S`, Vega `gfx90c` GTT UMA tuning, `LoopCD`, tail-expert KLD, and `K8/V4` insights | Various (see upstream repos) |
