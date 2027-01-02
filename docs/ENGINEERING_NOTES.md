# Engineering Notes & Empirical Benchmark Reference: Inkling 2 Mini / Neutrino-2 on AMD Vega (`gfx90c`) & RDNA2 (`680M`) APUs

> **Audience:** Developers, Vulkan/LLM tinkerers, and AI coding agents looking for exact architecture metadata, KLD/perplexity Pareto sweeps, hardware receipts, C++ patch rationale, Windows/Linux Vulkan nuances, and negative results on 15W–35W AMD Vega & RDNA APUs.
>
> **Disclosure & Licensing:** All benchmarks, patches, and notes below were developed and measured iteratively on a **35W AMD Ryzen 5 PRO 5600GE (`RADV RENOIR` / Vega 7 `gfx90c`, 32 GB DDR4)** and a **16 GB Lenovo Yoga 7 (`Ryzen 7 7735U` / `RADV REMBRANDT` Radeon 680M, LPDDR5-6400)** with AI coding assistance. This repository contains **zero** personal data, model weights, binaries, or redistributed `danslo` patch code. Our 3 modular delta patches are **MIT-licensed**; Neutrino-2 weights are fetched directly from Hugging Face under the **Fermion Community License 1.1** (converted `.gguf` files count as derivatives under FCL 1.1).

---

## 0. Machine-Readable v2.0 Manifest (`2027-01-02`, supersedes `2026-12-29` Stage 12 Freeze)

```yaml
snapshot_date: 2027-01-02
version: "v2.0 (Stage 13)"
verified_hardware:
  vega7_htpc:
    apu: "AMD Ryzen 5 PRO 5600GE (6C/12T Zen 3, 35W TDP, HP ProDesk 405 G8)"
    igpu: "Radeon Vega 7 (RADV RENOIR / gfx90c, 7 CUs, GCN5, wave64, emulated dp4a -> SINGLE_DOT=1)"
    memory: "32 GB Dual-Channel, Dual-Rank (2x16 GB 2R DDR4-3200, ~42 GB/s sustained)"
    gtt_kernel_params: "amdgpu.gttsize=26624 ttm.pages_limit=6815744"
    os_driver: "Arch/CachyOS Linux, Mesa RADV 26.3.3"
  rdna2_680m_laptop:
    apu: "AMD Ryzen 7 7735U (8C/16T Zen 3+, 25-31W AC STAPM, Lenovo Yoga 7 16ARP8)"
    igpu: "Radeon 680M (RADV REMBRANDT / gfx1035, 12 CUs, RDNA2, hardware dp4a -> SINGLE_DOT=0)"
    memory: "16 GB Soldered Dual-Channel LPDDR5-6400 (stock 2.0 GiB BIOS VRAM + 6.66 GiB GTT = 8.66 GiB pool)"
    gtt_kernel_params: "NONE (zero bootloader edits)"
    os_driver: "Arch/CachyOS Linux, Mesa RADV 26.3.3"

pinned_upstreams:
  llama_cpp: "ggml-org/llama.cpp v1.1.1 (1579b02545274244eb159d204218d8dfab37baf0)"
  neutrino2_vulkan: "danslo/neutrino2-vulkan main (82695989d15d, all 15 patches)"
  v2_patch_tree_sha: "88587cd75593d12d6a4e196b187cbfdc281b5ad1"
  neutrino2_weights: "FermionResearch/Neutrino-2 (sha256:6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be)"
  neutrino2_draft: "FermionResearch/Neutrino-2-Draft (sha256:944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718)"
  vision_mmproj_q8_0: "ggml-org/Inkling-2-Mini-GGUF mmproj-Inkling-2-Mini-Q8_0.gguf (346 MB, sha256:233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb)"

active_runtime_tunables_v2:
  GGML_VK_MAX_NODES_PER_SUBMIT: 400
  GGML_VK_ALLOW_GRAPHICS_QUEUE: 1
  INK_MOE_TOP_K: 6
  INK_MOE_RECURRENT_ONLY: 1
  INK_MOE_MAX_TOKENS: 8                # Matches 1 + spec-ngram-mod-n-max(7) = 8 <= GGML_VK_TB_GROUP_FEW(8)
  INK_MOE_EXEMPT_LAYERS: "9,11,17"
  kv_cache: "q8_0 / q8_0 (32K on 16gb; 131K w/ --basin-kv 4096 on 16gb-131k; 131K dense on 32gb)"
  speculative: "--spec-type ngram-mod,draft-dspark --spec-draft-n-max 2 --spec-draft-n-ubatch 128 --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 7"
  chat_template_kwargs: '{"add_generation_prompt":false}'

verified_metrics_v2:
  vega7_5600ge:
    llama_bench_pp128_tps: 66.19
    llama_bench_pp512_tps: 78.62
    llama_bench_tg64_d0_tps: 16.80     # +3.7% from SINGLE_DOT=1 vs 16.21 (and +5.5% vs Stage 12 15.92)
    llama_bench_tg64_d8192_tps: 14.18  # +3.1% from SINGLE_DOT=1 vs 13.75 (and +4.4% vs Stage 12 13.58)
    live_draft_prose_tps: 15.75        # 43.3% acceptance
    live_draft_c89_tps: 20.01          # 89.0% acceptance (+14.6% vs Stage 12 17.46)
    live_draft_yaml_tps: 23.67         # 83.5% acceptance (19.16 t/s w/ 10 tools @ 6,170 KV depth)
    live_draft_math_tps: 23.56         # 88.5% acceptance (+11.7% vs Stage 12 21.10)
    live_vision_mmproj_q8_0_tps: 21.16 # Exact OCR ('VEGA7-V2-2027')
  rdna2_680m_ac:
    llama_bench_pp128_tps: 309.3
    llama_bench_pp512_tps: 335.0
    llama_bench_tg64_d0_tps: 33.95
    mul_mat_id_tb_peak_tflops: 4.30
    warm_soak_73c_matched_v1_vs_v2:
      prose_t06_tps: "29.38 -> 30.10 (+2.4%, 38.7% acc)"
      c89_from_scratch_t04_tps: "36.15 -> 36.04 (-0.3%, 65.4% acc)"
      python_t04_tps: "37.72 -> 37.84 (+0.3%, 70.6% acc, PY_AST_OK)"
      math_t00_tps: "40.96 -> 41.56 (+1.5%, 80.7% acc, EXACT)"
    cool_burst_50c_refactor_t00:
      prose_tps: 32.48                 # 43.5% acceptance
      c89_refactor_tps: 50.76          # 87.9% acceptance
      yaml_migration_tps: 50.54        # 81.9% acceptance (46.83 t/s @ temp=0.6)
      math_tps: 48.30                  # 88.1% acceptance
    live_vision_mmproj_q8_0_tps: 39.90 # +6.45 GiB GPU delta (zero-reboot 16 GB fit)
    basin_kv_131k_niah: "4/4 @ 12,892 tok (W=4096, 6,765 MiB total GPU, 250.7 pp / 31.09 tg)"
  kld_gate_v2_vs_k8:
    mean_ppl: 3.211921                 # Identical to 6 decimals between SINGLE_DOT=0 and SINGLE_DOT=1
    mean_kld: 0.008094
    median_kld: 0.001304
    max_kld: 0.090850                  # Well below 0.15 ceiling
    top1_agreement_pct: 97.244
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
| **12 (Frozen v1)** | **Physical-layer `INK_MOE_EXEMPT_LAYERS=9,11,17` + Dec 26 `chat_template.jinja` (`HF #14`) + 5 upstream `llama.cpp` stability/GCN backports (`#34469`/`#34494`/`#35202`/`#35902`/`#34721`)** | **`Neutrino-2` + Draft (`5.10 GiB`)** | **`131K` (`K8/V8`)** | **`67.23`** | **`78.42`** | **`15.92` plain (`16.0–21.1` draft, `20.9` Vision)** | **Cut Max KLD spikes `-52%` (`0.3003 → 0.1438`) & Mean KLD `-36%` for `-0.13 t/s`; `8/8` 32K NIAH recall; `tool_call_id` fix** |
| **13 (`v2.0`)** | **Draft `h_nextn` fast-path (`-2.40 MB/round` `t_logits` skip) + $O(1)$ lazy tool grammar + Vega `SINGLE_DOT=1` SWAR + zero-split Vulkan `BasinKV` + `mmproj-Q8_0` + `ALLOW_GRAPHICS_QUEUE=1` + 12 upstream PRs (`#35074` Win FA, `#35717`, `#35992`, `#36316`) + AVX2 `nf`/`trellis`** | **`Neutrino-2` + Draft + `mmproj-Q8_0` (`5.43 GiB`)** | **`131K` (`K8/V8` dense or `BasinKV` `W=4096`)** | **`66.19` (`309` 680M)** | **`78.62` (`335` 680M)** | **`16.80` plain / `15.8–23.7` draft on Vega 7 (`33.95` plain / `32.5–50.8` draft on 680M)** | **Eliminated `-23.6%` 10-tool CPU cliff & dead 200K draft logits copy; `+3.7%` Vega 1-dot SWAR; `131K` context in `6.6 GiB` GPU via `BasinKV`; native Windows Vulkan kit** |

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

### C. Seven Operational Edge Cases for Developers & Agent Harnesses
1. **Always enforce `max_tokens > reasoning_budget`:** If a caller sends `max_tokens=32` with `reasoning_budget=64`, Neutrino-2 spends all 32 tokens inside `<|content_thinking|>` and returns an empty `content` string.
2. **Never force `reasoning_budget=0` / `--reasoning off` on structured multi-part or coding prompts:** At `budget=0` with `Thinking effort level: 0.2`, Neutrino-2 can fall into an empty control-tag loop (`<|message_model|><|content_thinking|><|end_message|>` repeated). Use `reasoning_budget >= 64` (`minimal`) and/or a client-side repetition/tag-loop circuit breaker (note: Fermion's own `0.3.46` server added `--stuck-detector` for the same behavior).
3. **Never pass `--swa-full` at `131K` context on `inkling2_loop`:** Expanding all 40 SWA slots to `131K` bloats KV memory `6×` (`~21 GiB` KV alone), and Neutrino-2's `shortconv` recurrent state still requires prefix-end checkpoints (`SCKP`) rather than arbitrary mid-message branching.
4. **Preserve `shortconv` + `SCKP` prefix stability:** Keep `--reasoning-effort low` constant (vary `reasoning_budget` instead of toggling `enable_thinking: false`, which changes `Thinking effort level: 0.2 → 0` at token ~15 and evicts `shortconv` cache). Include `"Neutrino-2"` in custom system prompts so the Jinja template does not prepend `default_identity`. In any custom proxy implementing keyed RAM `SCKP` caching, keep per-request cache keys in request-local stack variables (never shared globals that background `/slots` health polls can pop mid-generation).
5. **Automated benchmarking on non-English locales:** Pass `LC_ALL=C` and `llama-bench -o json` (European locales emit comma decimals like `15,92 ± 0,02` that break regex parsers on markdown tables).
6. **Give `role="tool"` synthesis turns `reasoning_budget >= 160` + an empty-content guard:** After ingesting `~1.5K–2K` tokens of parallel JSON tool outputs, a tight `reasoning_budget <= 64` can exhaust the budget inside `<|content_thinking|>` and hit EOS with blank visible `content`. Keep `reasoning_budget >= 160` on tool follow-ups (handled automatically by `extras/loop-guard-proxy.py`) and retry with `tool_choice="none"` if visible `content` is empty.
7. **Strip UI tool-status banners from `assistant` history:** If a custom chat UI or proxy prepends markdown status lines (e.g. `✅ Native Tool ...`) into `assistant.content` and sends them back on later turns, Neutrino-2 will mimic the banner as plain text instead of emitting `<|content_invoke_tool_json|>`. Keep tool calls in structured `tool_calls` messages or strip injected UI banners before forwarding history.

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
| **`paul-cch` (`which-gguf`)** & **`hirokidesuyo` (`neutrino2-cuda`)** | AVX2 CPU trellis/normal-float kernels (`nf.h`, `trellis.h`), 392-op `test-backend-ops` check, and `llama-basin-kv` core adapted to zero-split GGML/Vulkan | MIT |

---

## 9. v2.0 Runtime, Shader, Sparse-KV & Windows Vulkan Architecture (`2027-01-01`)

### A. Draft Head `h_nextn` Fast-Path (`src/models/neutrino2-draft.cpp` & `common/speculative.cpp`)
In `danslo`'s `draft-head.patch`, stochastic (`temp > 0`) drafting already drew tokens inside the GPU graph (`draw()`) and exported the selected token ID + top-64 softmax probabilities in `t_h_nextn` (`130` floats/row), while greedy (`temp == 0`) drafting fell back to `backend_sampling = true`, causing `neutrino2-draft.cpp` to allocate, fill (`-INFINITY`), scatter (`ggml_set_rows`), and copy a **`200,058 × 3 × 4B = 2.40 MB` `t_logits` tensor** on every single 2-token draft round!

- **v2 Fix:** For `has_markov_context` (`neutrino-2-draft.gguf`), greedy requests pass `[u = -1.0f, inv_temp = 1.0f]` into `draw()` (since `cdf >= u` is immediately true at `idx = 0`, it deterministically picks exact greedy argmax while still writing true `T=1.0` top-64 softmax probabilities into `row[2 + n_cand ..]`), set `backend_sampling = false` and `batch.add(..., false)`, and skip building `t_logits` altogether when `is_draft == true`.
- **Verified Equal-Thermal & Cool-Burst Receipts (Radeon 680M AC):**
  - **Matched warm-soak (`73–77°C` STAPM, identical Dec 30 prompts & fixed seed `42`):** Prose `t=0.6` `29.38 → 30.10 t/s` (`+2.4%`, exact `175/452` acc), Math `t=0.0` `40.96 → 41.56 t/s` (`+1.5%`, exact `242/300` acc), C89 `t=0.4` `36.15 → 36.04 t/s` (`-0.3%`), Python `t=0.4` `37.72 → 37.84 t/s` (`+0.3%`, `PY_AST_OK`). Consistent with eliminating `~0.5–1.0 ms/round` of `2.40 MB` `t_logits` copy overhead on `50 GB/s` LPDDR5 while exposing top-64 softmax probabilities for greedy gating.
  - **Cool AC burst (`~50°C`, `31W` PPT) 5-arm `p_min` sweep (`t=0.0` refactors & math):**
    - **`n_max=2, p_min=0` (default winner, `45.52 tok/s` 4-domain mean):** **C89 refactor `50.76 tok/s`** (`87.9%` acc), **YAML `50.54 tok/s`** (`81.9%`, `46.83 t/s` @ `t=0.6`), **Math `48.30 tok/s`** (`88.1%`), **Prose `32.48 tok/s`** (`43.5%`).
    - **`n_max=2, p0=0.45, pk=0.65`:** `41.53 tok/s` mean (`48.66` C89, `46.12` YAML, `41.53` Math, `29.80` Prose) — confidence gating hurts UMA APUs because `B=3` target verification reuses unpacked 1.34-bit weights for only `~1.18×` `B=1` cost (`INK_DRAFT_P0_MIN` / `INK_DRAFT_PK_MIN` / `--spec-draft-p-min` remain exposed for experiments).
    - **`n_max=3, p0=0.45, pk=0.65`:** `40.47 tok/s` mean (`25.81` Prose drag).
- **Chained `ngram-mod` Cliff Fix:** Default `--spec-ngram-mod-n-max 8` produced `1 + 8 = 9` verification tokens, overflowing `GGML_VK_TB_GROUP_FEW = 8` (into the slower `NV=32` grouped pipeline) and `INK_MOE_MAX_TOKENS = 4` (reverting `K=6 → K=8`). Setting `--spec-ngram-mod-n-max 7` + `INK_MOE_MAX_TOKENS=8` gave **`+15.0%`** on structured YAML (`42.68 → 49.06 → 50.54 t/s`).

### B. Eliminating the `-23.6%` 10-Tool CPU EBNF Cliff (`common/parsers/inkling.cpp`)
Attaching 10 OpenAI tool schemas in `v1.1.1` dropped 680M decode by **`-23.6%` (`45.75 → 34.95 tok/s`)** even when no tool was called.
- **Root Cause:** `common_chat_params_init_inkling` used the 2-argument `p.trigger_rule("tool-calls", tool_json, body + more)` with `data.grammar_lazy = false`, compiling an always-active Aho-Corasick GBNF scanner that evaluated all `200,058` vocabulary tokens on CPU at every token of `<|content_thinking|>` and normal prose.
- **v2 Fix:** When `inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO && !has_response_format` (override: `INK_EAGER_TOOL_GRAMMAR=1`), v2 switches to 1-argument `p.trigger_rule("tool-calls", tool_json + body + more)` with `data.grammar_lazy = true` and `COMMON_GRAMMAR_TRIGGER_TYPE_WORD` on `TOOL_JSON` (`<|content_invoke_tool_json|>`). Because `<|content_invoke_tool_json|>` tokenizes to a single special token ID, `common_sampler_init` automatically promotes it to an **$O(1)$ integer `trigger_tokens` check** (`0` GBNF work until the model actually emits `<|content_invoke_tool_json|>`)! Combined with skipping `common_sampler_clone` during speculative verification unless recurrent checkpoint restore is needed, tool-enabled chat runs at full unpenalized speed while passing **4/4 functional gates** (single tool, 2-way parallel, 3-way parallel, and `tool_choice="required"`) and verified live in production with **16 OpenAI tool schemas** attached simultaneously.

### C. Vega 7 Carry-Free 1-Dot SWAR Trellis Shader (`SINGLE_DOT`, `constant_id = 7`)
In `mul_mat_id_tb.comp`, `NV == 1` computed two `dotPacked4x8EXT` calls per step (`dot(inv, y) + dot(ones, y)`), whereas `NV > 1` already used carry-free SWAR `((inv & 0x7F7F7F7F) + ones) ^ (inv & 0x80808080)` (exact whenever the trellis codebook omits `-128`, which `neutrino-2-packed.gguf` does).
- On hardware-`dp4a` GPUs (RDNA2/3/4), `dotPacked4x8EXT` is a 1-cycle instruction so adding SWAR shifts saves nothing (`SINGLE_DOT=0`).
- On emulated-`dp4a` GCN5 Vega (`!device->integer_dot_product && !sign_table`), each `dotPacked4x8EXT` expands to ~10 integer VALU instructions. Auto-enabling `SINGLE_DOT=1` on Vega 7 jumped contention-free `llama-bench` **`tg64@d0` from `16.21 → 16.80 ± 0.02 tok/s` (`+3.7%`)** and **`tg64@d8192` from `13.75 → 14.18 ± 0.01 tok/s` (`+3.1%`)**, while `llama-perplexity --kl-divergence` matched `SINGLE_DOT=0` **bit-for-bit to all 6 decimal places** (`Mean PPL = 3.211921`, `Mean KLD = 0.008094`, `Max KLD = 0.090850`).

### D. Zero-Split Vulkan `BasinKV` Bounded-VRAM Sparse KV Cache (`--basin-kv W`)
Adapted `hirokidesuyo/neutrino2-cuda`'s backend-agnostic `llama-basin-kv.{h,cpp}` (`877` lines, zero CUDA APIs) to Vulkan/CPU without adding any custom shaders or CPU graph splits:
- **Layout (`W = 4096`, `ub = 512`):** Only Neutrino-2's 8 Global Full Attention visits (`il ∈ {5,11,17,23,29,35,41,47}`) use `BasinKV` (the 40 SWA slots already stay bounded at `1024`). Each Global layer holds `[0..64)` pinned sinks + `[64..2560)` `156` cold 16-token block slots + `[2560..4096)` `1536`-token lossless recent ring (`>= 1024 + ub`, preserving exact relative-position bias). Evicted recent blocks archive raw `Q8_0` bytes + FP32 `k_mean` centroids in dynamic host RAM chunks (`0 B` allocated when `pos < W`).
- **Zero-Split GGML `q_mean` Hook:** During graph build (`if (t_qm && t_qm->buffer)` so `no_alloc` memory-fit dry-runs succeed cleanly), standard GGML `VIEW` + binary-tree `ADD`/`SCALE` + `CPY` writes `4 KiB` of query means into `t_q_mean` on GPU; `refresh_decode_all()` stages top-scoring cold `Q8_0` blocks between ubatches and after speculative verification.
- **Verified Receipt (`-c 131072 --basin-kv 4096` + Draft on stock 16 GB 680M):** Booted in **`+5,868 MiB` GPU delta (`6,765 MiB` total — `>2 GiB` below stock 8.66 GiB cap)** and scored **`4/4` (100%) NIAH recall at `12,892` tokens (`3.15×` beyond `W=4096`) at `250.7 tok/s` prefill and `31.09 tok/s` decode (`52.7%` draft acc)**.

### E. `mmproj-Q8_0` Vision, Windows Adrenalin Vulkan & Verified v2 Negative Results
1. **`mmproj-Inkling-2-Mini-Q8_0.gguf` (`346 MB` / `330 MiB` vs `612 MiB` BF16):** Saves **`-282 MiB`** GPU memory, encodes images **`9.6–11.1%` faster**, and decodes **`4.7–8.2%` faster** (`39.9 t/s` on 680M, `21.2 t/s` on Vega 7) at 100% visual/OCR parity — enabling zero-reboot `32K` + Draft + Vision on stock 16 GB laptops.
2. **Chat-Template `<|end_message|>` & Tool-Call Guard (`HF #34` / `danslo#9`):** Fermion commit `c9134a6d` (`2027-01-02`, `HF #34`) updated `chat_template.jinja` so `suppress_thinking` with `tools` declared stops at `<|message_model|>` instead of `<|message_model|><|content_text|>`, while keeping `add_generation_prompt is not defined or add_generation_prompt` on line 186. Always fetch the latest `chat_template.jinja` (`HF #14` + `HF #34`) **and** pass `--chat-template-kwargs '{"add_generation_prompt":false}'` on `llama.cpp` so `common_chat_template_generation_prompt_impl()` never computes an empty generation prompt or leaks `<|end_message|>` when callers send `enable_thinking: false` / `reasoning_effort: "none"` (see [`danslo/neutrino2-vulkan#9`](https://github.com/danslo/neutrino2-vulkan/issues/9)).
3. **Windows 10/11 Native Vulkan Specifics (`windows/` & CI-verified `v2.0.0` zip):**
   - Backported `ggml-org/llama.cpp PR #35074` (`flip` + `q_in_regs` CoopMat1 FlashAttention layout fix for AMD Windows Adrenalin `26.12.1+`), `#35717` (16B FA shared-memory alignment), `#35992` (`ARGMAX` via `TOP_K`), and `#36316` (radix `TOP_K`).
   - **MSVC Portability & Clean `/EHsc`:** `cl.exe /arch:AVX2` enables FMA3 and CMake defines `GGML_FMA` (not GCC's `__FMA__`), so `ops.cpp` checks `defined(__AVX2__) && (defined(__FMA__) || defined(GGML_FMA))` — activating `paul-cch`'s AVX2 `nf.h`/`trellis.h` LUTs without overriding `CMAKE_CXX_FLAGS` (preserving MSVC `/DWIN32 /D_WINDOWS /EHsc` with `0` `C4530` warnings). Added `#include <map>` and `#include <numeric>` to `tests/test-backend-ops.cpp` for strict MSVC STL `14.44`.
   - **Standalone Zero-DLL Packaging (`dumpbin`-verified):** `01-build-windows.ps1` passes `-DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF -DGGML_OPENMP=OFF` (using `ggml`'s native Win32 threadpool) so CI builds never leak `libcrypto-3-x64.dll`, `libssl-3-x64.dll`, or `vcomp140.dll`. CI verifies `llama-server.exe` imports via `dumpbin /dependents` and passes `test-basin-kv.exe` before packaging.
   - **CRLF Hygiene:** `.gitattributes` pins `*.patch text eol=lf` and `01-build-windows.ps1` normalizes CRLF $\rightarrow$ LF before `git apply`.
   - **Upcoming Upstream `llama.cpp` PRs Being Tracked (not yet merged as of `2027-01-02`):** `#36551` (per-key relpos distances directly inside FlashAttention shaders, eliminating the host `[n_kv, n_tokens]` I32 bias matrix) and `#36587` (deterministic exclusive-scan tie ordering in `topk_radix_select.comp`; `neutrino2-draft.cpp` already sorts top-64 candidates via `ggml_argsort`).
4. **Verified v2 Negative Results (Tested & Rejected):**
   - **Quantizing draft KV (`-ctkd q8_0 -ctvd q8_0`):** Saved only `12 MiB` (`14 → 2 MiB`) while slowing 680M decode `-3.0%` to `-4.9%`. Keep draft KV in `f16`.
   - **`-ot 'token_embd\.weight=CPU'` on Unified-Memory APUs:** On UMA, `Vulkan_Host` pinned host memory still comes out of the Linux `GTT` / Windows WDDM shared pool (`0 MiB` GPU memory saved!) while slowing decode `-4.7%` and prefill `-9.9%`. Exposed only via opt-in `--dgpu-pin-embd` / `-Preset dgpu-8gb` for discrete 6–8 GB PCIe GPUs.
   - **iMac `tb_few` V10.1 (`NV=4, SPLIT=1, BLOCK=2`):** Regressed Linux Mesa RADV 680M by `-6.1%` to `-10.5%` (`43.04 → 40.42` C89, `44.91 → 40.21` YAML); kept disabled behind `INK_VK_TB_FEW_V101=1`.
