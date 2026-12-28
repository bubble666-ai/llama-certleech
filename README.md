# `llama-certleech` (`v1.0-rc1` — Release Candidate)

Native GGML & CUDA runtime for **CertLeech (`P1/E`)** — a **100% Data-Free (calibration-free)** 24-dimensional Leech lattice ($\Lambda_{24}$) vector quantization format (`2.258 bpw` for MoE experts), built as a minimal, reproducible patchset on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`b13702`, commit `9c6a37dab2ee86d34a054ec69a984fc26c108d56`).

> **Release Candidate Status (`v1.0-rc1`):**
> Locked `P1/E` weights (`V2`) and native CUDA v2 kernels are audited on single Tesla T4 (`sm_75`) and RTX PRO 6000 Blackwell (`sm_120`). Two pre-GA items are explicitly tracked below:
> 1. **Phase 37B (`MBPP+ 100` Independent Code Gate):** `V2 vs BASE` **PASSED** (`74/100 vs 69/100`, `+5.0 pp`, `CI95=[0.0, +11.0] pp`), while `V2 vs V1` was `74/100 vs 75/100` (`4W/5L`, `-1.0 pp`, `McNemar p=1.0000`, `CI95=[-7.0, +5.0] pp`) — missing the strict pre-registered `-6.00 pp` lower-CI95 bound by `1.0 pp` due to `N=100` sample width (`MBPP100_INDEPENDENT_CODE_GATE_HOLD`).
> 2. **Phase 38A (Distributable `sm_75` Eager `8K/32K/128K` Audit on Single T4):** Pending Kaggle T4 execution (`llama-completion --load-mode none --lazy-mode off`).

With `Qwen4-35B-A3B-CertLeech-P1E-V2-Q4PLE-Q8Dense.gguf` (`23.71 GB`), all **40 MoE layers (10,240 experts = 32.2B MoE params, `9.10 GB`)** plus all GPU non-expert weights (`Q8_0`) fit on a **single 15–16 GiB NVIDIA GPU** (`10.835 GiB` GPU weight buffer, `11.62 GiB` peak VRAM at `2K`, **`0/120` expert tensors on CPU**) while keeping `per_layer_token_embd` (`Q4_0`, `10.73 GiB`) and `token_embd` (`Q8_0`, `0.50 GiB`) in host RAM (`11.232 GiB` host model buffer).

---

## Key Technical Design

- **Algebraic 24D Vector Quantization (Data-Free):**
  1. **Randomized Hadamard Transform (`H64 RHT`, `seed=42`):** Orthogonal pre-rotation $w_{\text{rot}} = H_{64}\,\mathrm{diag}(s)\,w$ spreads outlier coordinates without any calibration dataset; at inference time, the orthogonal transform is applied once to the input activation vector $x$.
  2. **24D Leech Lattice ($\Lambda_{24}$) & Extended Golay Code ($\mathcal{G}_{24}$):** Shape-gain spherical coding on $S^{23}$ using even/odd shells of $\Lambda_{24}$ constructed from $\mathcal{G}_{24}$ (Quadratic Residues mod 11).
  3. **Logarithmic 4-bit Gain (`LogG4`) + Sign Symmetry (`SignSym`, `+1b/24D`):** Eliminates outlier clipping in early layers and resolves mixed-shell sign asymmetry, yielding **`2.258 bpw`** (`9.10 GB` for all 120 expert tensors of `Qwen4-35B-A3B`).
- **Native GGML Types & High-Throughput CUDA v2 Kernels (`patches/certleech_v2.cu`):**
  - `GGML_TYPE_CERTLEECH_512 = 141` and `GGML_TYPE_CERTLEECH_2048 = 142` (zero BF16 weight unpacking).
  - Linear decomposition of $\mathcal{G}_{24}$ over $\mathbb{F}_2^{12}$ into two 64-entry `__shared__` LUTs (`512 B` total + 1 `XOR`), pure register-ALU T3 decoding, coalesced 32-bit warp-staged loading, native fused `gate + up + SwiGLU`, and GPU-side zero-sync token-tiled prefill.
  - Verified **6/6 GGML-CUDA vs GGML-CPU numerical parity** (`max_abs <= 3.03e-7`, `rel_l2 <= 1.46e-7`) on both Turing (`sm_75`) and Blackwell (`sm_120`).

---

## Quick Start (Single 16 GiB NVIDIA GPU + >= 24–32 GiB RAM)

### 1. Build from Source (Linux CUDA)
```bash
git clone https://github.com/bubble666-ai/llama-certleech.git
cd llama-certleech
./scripts/build_cuda.sh
# Or target multiple architectures:
# CUDA_ARCHES="75;80;86;89;90;120" ./scripts/build_cuda.sh
```
*(Prebuilt multi-arch CUDA 12.8 binaries for `sm_75;80;86;89;90;120` are also built automatically by `.github/workflows/build-release.yml`.)*

### 2. Run OpenAI-Compatible Web Server on a 16 GiB GPU
```bash
./scripts/run_16gb_server.sh /path/to/Qwen4-35B-A3B-CertLeech-P1E-V2-Q4PLE-Q8Dense.gguf
```
Or directly with `llama-server`:
```bash
./llama-server \
  -m Qwen4-35B-A3B-CertLeech-P1E-V2-Q4PLE-Q8Dense.gguf \
  -ngl 999 -sm none -fa on \
  -ot per_layer_token_embd=CPU \
  --load-mode none --lazy-mode off \
  -c 8192 --port 8080
```
For long context (`128K` capacity test on 15–16 GiB VRAM):
```bash
CTX=131072 KV=q8_0 ./scripts/run_16gb_server.sh /path/to/Qwen4-35B-A3B-CertLeech-P1E-V2-Q4PLE-Q8Dense.gguf
```

> **Why `--load-mode none --lazy-mode off`?**
> `Qwen4-35B-A3B` stores `per_layer_token_embd` (`10.73 GiB` in `Q4_0`) on host memory. Default `mmap` + `lazy_mode=auto` triggers on-demand page faults for every unseen vocabulary token (catastrophic on slow/network storage). Eager loading reads the embedding table sequentially into `CUDA_Host` RAM once at startup (`~11.84 GiB` peak process RSS) and eliminates runtime major page faults (`0/0 majflt`) on fresh prompts.

---

## Audited Benchmarks (`Qwen4-35B-A3B-CertLeech-P1E-V2`)

### 1. Single-GPU Performance (Real Single Tesla T4 — `15,360 MiB`, `sm_75`, `GPU1 = 0.0 MiB`)
| Test Condition (`V2`, Single Tesla T4) | Load Mode | Decode `tok/s` | E2E `tok/s` (incl. prefill) | TTFT (after READY) | Peak `GPU0` VRAM | Peak Proc `VmHWM` | Major Faults |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 fresh unseen short prompts (`28–39t` input, `ctx=2K`, Phase 36E) | `--load-mode none --lazy-mode off` | **39.04** (`38.40–39.83`) | **35.97** | **410 ms** | **11.62 GiB** (`11,903 MiB`) | 11.84 GiB | **0 / 0** |
| 16 fresh unseen short prompts (local `/tmp` SSD control, Phase 36E) | `mmap` (default) | 34.70 | 31.02 | 568 ms | 11.60 GiB | 6.98 GiB | 77 / 152 |
| `128K` near-capacity (`125,715` real input tokens, `q8_0` KV, Phase 36D) | `mmap` (repeated text) | **35.00** (`pp=140.13`) | — | — | **13.25 GiB** (`1,343 MiB` free) | 11.20 GiB | 0 |
| `256K` allocation-only probe (`503` input tokens, `q4_0` KV, Phase 36D) | `mmap` (alloc only) | 40.78 | — | — | 13.48 GiB (`1,105 MiB` free) | 11.20 GiB | 3 |

*(Important notes: (1) All 16/16 fresh short prompts under eager mode measured `38.40–39.83 tok/s` — this does **not** claim "40 tok/s sustained". (2) `128K` / `256K` runs above used `mmap` with repeated text to verify memory capacity & throughput, not long-context retrieval accuracy; eager `8K/32K/128K` verification with the distributable `llama-completion` binary is tracked in Phase 38A. (3) On RTX PRO 6000 Blackwell `sm_120`, `V2` measured `~145–151 tok/s` decode.)*

### 2. Independent Unseen Code Gate (`MBPP+ 100`, Phase 37B — Real Linux Kernel Sandbox)
Evaluated on **100 strictly unseen `evalplus/mbppplus` tasks** (`rev=b2d74c91...`, `seed=3702`, **0% overlap with HumanEval and 0% overlap with Phases 1–37**) inside an isolated Linux kernel sandbox (`unshare -rn` + `prlimit`, 5/5 adversarial isolation checks + `100/100` canonical solutions verified before GPU execution, `temp=0`, 2x deterministic, EOS-only with `truncated = 0` strict scoring):

| Model (`llama.cpp b13702`, Blackwell) | `MBPP+ 100` Strict | Raw Content | Truncated | Mean Decode |
|---|---:|---:|---:|---:|
| `CertLeech_BASE` (P1/E experts, BF16 PLE & Dense) | 69 / 100 | 71 / 100 | 9 | 119.82 tok/s |
| `CertLeech_V1` (P1/E experts, Q4_0 PLE, BF16 Dense) | 75 / 100 | 75 / 100 | 7 | 119.72 tok/s |
| **`CertLeech_V2` (P1/E experts, Q4_0 PLE, Q8_0 Dense)** | **74 / 100** | **74 / 100** | **8** | **146.05 tok/s** |

- **`V2 vs BASE`:** `74 vs 69` (`7W / 2L`, `+5.0 pp`, `CI95 = [0.0, +11.0] pp`, `McNemar p = 0.1797`) → **PASSES** (`>= -6.00 pp`).
- **`V1 vs BASE`:** `75 vs 69` (`7W / 1L`, `+6.0 pp`, `CI95 = [+1.0, +12.0] pp`, `McNemar p = 0.0703`) → **PASSES**.
- **`V2 vs V1`:** `74 vs 75` (`4W / 5L`, `-1.0 pp`, `CI95 = [-7.0, +5.0] pp`, `McNemar p = 1.0000`) → **`HOLD` (`MBPP100_INDEPENDENT_CODE_GATE_HOLD`)** under the strict pre-registered `-6.00 pp` lower-CI95 rule (`-7.0 < -6.0` due to `N=100` bootstrap width). The Phase 37 HumanEval+ `0W/4L` drop did not recur on independent `MBPP+ 100`, though strict CI95 non-inferiority vs `V1` requires a larger independent sample (`Phase 37C`).

### 3. Same-Engine 16 GiB-Class Comparison & Text NLL Gate (Phase 37, Same `llama.cpp b13702` Binary)
All 5 models evaluated deterministically (`temp=0`, 2x verified). **Reference & overlap disclosure:** NLL gates compare `V2` against `CertLeech_BASE` (quantized `P1/E` experts with BF16 PLE/Dense, **not** original unquantized BF16). `C4_300` (`113,213` pred tokens), `WT2_120` (`61,320` pred tokens), and `MATH_64` are unseen; **`CODE_64` (`HumanEval+`) is a repeated subset** (all 64 task IDs appeared in prior Phase 30A generation and Phase 32E teacher forcing), so `CODE_64` and `Pooled 128` below are **not** independent unseen gates (see Phase 37B above for independent code evaluation):

| Model | Method | Total File | GPU Weight Buffer (`CUDA0`) | Host Buffer | `C4_300` wNLL (`PPL`) | `WT2_120` wNLL (`PPL`) | `MATH_64` (strict / raw / trunc) | `CODE_64` *repeated* (strict / raw / trunc) | Pooled 128 *non-independent* (strict / raw) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `CertLeech_BASE` | Data-Free `2.26b` | 55.77 GB | 12.834 GiB | 39.095 GiB | 2.5095 (12.30) | 1.9365 (6.93) | 45 / 49 / 17 | 55 / 56 / 1 | 100 / 105 |
| `CertLeech_V1` | Data-Free `2.26b` | 26.33 GB | 12.834 GiB | 11.676 GiB | 2.5099 (12.30) | 1.9371 (6.94) | 44 / 46 / 20 | 60 / 60 / 0 | 104 / 106 |
| **`CertLeech_V2`** | **Data-Free `2.26b`** | **23.71 GB** | **10.835 GiB** | **11.232 GiB** | **2.5089 (12.29)** | **1.9354 (6.93)** | **46 / 52 / 15** | **56 / 57 / 1** | **102 / 109** |
| `Unsloth_UD_IQ1_M` | `imatrix` Dynamic | 22.35 GB | **9.352 GiB** | 10.995 GiB | **2.4520 (11.61)** | **1.8156 (6.15)** | 45 / 49 / 16 | 55 / 55 / 0 | 100 / 104 |
| `AtomicChat_AD_IQ1` | `imatrix` NoMTP | **20.35 GB** | 13.316 GiB | **5.631 GiB** | 2.5120 (12.33) | 1.9442 (6.99) | 43 / 52 / 19 | 56 / 57 / 1 | 99 / 109 |

- **Text NLL Non-Inferiority vs `CertLeech_BASE` & `CertLeech_V1`:** **PASSED** (`C4` upper CI95 `+0.0008 <= +0.0050`, `WT2` upper CI95 `+0.0016 <= +0.0050` — no measurable NLL loss from `Q4_0` PLE + `Q8_0` dense quantization relative to `CertLeech_BASE`).
- **Disclosed `V2 vs V1` HumanEval+ Note:** On the repeated `CODE_64` subset, `V2` scored `56/64` vs `V1`'s `60/64` (`0W/4L`, `-6.25 pp`, `CI95 = [-12.50, -1.56] pp`, `McNemar p = 0.125`), which motivated the independent Phase 37B `MBPP+ 100` check above (`74 vs 75`, `4W/5L`, `p = 1.0`).
- **Honest Competitive Summary:**
  - vs `AtomicChat_AD_IQ1` (`imatrix`): `CertLeech_V2` uses **`2.48 GiB` less GPU weight buffer** (`10.835` vs `13.316 GiB`, leaving more headroom for KV cache on 16 GiB GPUs), though its total GGUF file is **`3.35 GB` larger** (`23.71` vs `20.35 GB`, due to `Q4_0` vs `Q2_0` PLE). Quality scores are close/slightly higher across the 4 suites without calibration data.
  - vs `Unsloth_UD_IQ1_M` (`imatrix` dynamic): `Unsloth_UD_IQ1_M` uses **`1.48 GiB` less GPU weight buffer** (`9.352` vs `10.835 GiB`), runs on stock `llama.cpp`, and clearly beats uniform Data-Free `CertLeech_V2` on text perplexity (`V2` is `+5.86%` higher C4 PPL, `+12.73%` higher WT2 PPL). On the 128 Math+Code items, point estimates are close (`102/128` vs `100/128` strict; `CI95 = [-4.69, +8.59] pp` — neither superiority nor equivalence is established).

---

## Current Limitations & Hardware Verification Scope
- **Hardware Tested:** Verified on **Linux x86_64** with **NVIDIA Tesla T4 (`sm_75`)** and **NVIDIA RTX PRO 6000 Blackwell (`sm_120`)** only. Other NVIDIA architectures (`sm_80/86/89/90`) and **Windows (`scripts/run_16gb_server.ps1`)** are provided for convenience and are **not yet hardware-verified**.
- **Backends:** Currently supports **NVIDIA CUDA (`sm_75+`)** and **x86_64 CPU** only. Apple Metal, AMD ROCm/Vulkan, and mobile backends are not yet implemented.
- **Custom Fork Required:** Requires `llama-certleech` binaries (not yet upstreamed into stock `llama.cpp`).
- **Host RAM Requirement:** Requires `>= 16–24 GiB` free host RAM for eager loading of `per_layer_token_embd` (`10.73 GiB`) + `token_embd` (`0.50 GiB`).

---

## License
Apache 2.0 (matching `Qwen/Qwen4-35B-A3B` base model; upstream `llama.cpp` components retain their MIT license).
