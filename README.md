# `llama-certleech` (`v1.0`)

[![Technical Report on alphaXiv](https://img.shields.io/badge/Paper-alphaXiv-b31b1b.svg)](https://www.alphaxiv.org/abs/2612.certleech-data-free-leech-lattice-quantization) [![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-certleech%2FQwen4--35B--A3B-ffd21e)](https://huggingface.co/certleech/Qwen4-35B-A3B-CertLeech-GGUF) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bubble666-ai/llama-certleech/blob/main/notebooks/CertLeech_T4_Colab_Kaggle.ipynb) [![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/bubble666-ai/llama-certleech/blob/main/notebooks/CertLeech_T4_Colab_Kaggle.ipynb)

Native GGML & CUDA runtime for **CertLeech** — a **100% Data-Free (calibration-free)** 24-dimensional Leech lattice ($\Lambda_{24}$) vector quantization format (`2.258 bpw` for MoE experts), built as a minimal, reproducible patchset on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`b13702`, commit `9c6a37dab2ee86d34a054ec69a984fc26c108d56`).

With [`Qwen4-35B-A3B-CertLeech-2.26bpw.gguf`](https://huggingface.co/certleech/Qwen4-35B-A3B-CertLeech-GGUF) (`23.71 GB`), all **40 MoE layers (10,240 experts = 32.2B MoE params, `2.258 bpw` expert weight bit-rate / `9.10 GB`)** plus all GPU non-expert weights (`Q8_0`) fit on a **single 15–16 GiB NVIDIA GPU** (`10.84 GiB` GPU weight buffer — **`5.9×` smaller GPU weight buffer** than Original BF16's `64.36 GiB`, excluding host RAM PLE & KV cache, `0/120` expert tensors on CPU) while keeping `per_layer_token_embd` (`Q4_0`, `10.73 GiB`) and `token_embd` (`Q8_0`, `0.50 GiB`) in host RAM (`11.23 GiB` host buffer).

> **Verified `v1.0` Release Summary:**
> - **Independent Unseen Coding (`MBPP+ 261`):** **PASSED** non-inferiority vs. quantized BF16-dense/PLE (`+1.53 pp [−1.15, +4.21]`) and Q4-PLE/BF16-dense (`−0.77 pp [−3.83, +2.30]`) baselines; a prior disjoint `N = 100` split remains separately recorded as `HOLD` due to CI width. Across all four models on the same 261 tasks (`Unsloth 200`, `CertLeech 197`, `AtomicChat 192`, `Original BF16 190`), scores were close with no statistically proven superiority or equivalence.
> - **Single 15 GiB Tesla T4 Server Verification (`sm_75`, clean unpacked `v1.0` release bundle + `./run_16gb_server.sh`):** **PASSED** (`GET /health 200` in `107.8 s`, `GET /` Web UI `200`, `/v1/chat/completions` **`43.15 tok/s`**, `/completion` **`42.78 tok/s`**, near-`8K` [`7,533t`] **`143.1 tok/s` prefill / `39.47 tok/s` decode**, peak **`GPU0 = 11.62 GiB`**, **`GPU1 = 0.0 MiB`**, **`Swap = 0.0 MiB`**, **`0/0` CUDA graph reallocs**).
> - **Single 15 GiB Tesla T4 Context Scaling CLI (`llama-completion`, `2K–128K`):** **6/6 PASSED** (`2K: 41.6/39.7 tok/s`, `8K: 38.0/37.9 tok/s`, `32K: 35.8 tok/s`, `128K [125.7K tokens]: 33.1 tok/s`, `GPU1 = 0.0 MiB`).

---

## Benchmarks

![Qwen4-35B-A3B Coding Benchmark and GPU Memory Efficiency](assets/benchmark_coding_vs_vram.png)

![CertLeech 2.26b Single 15 GiB Tesla T4 Eager Performance](assets/benchmark_single_t4_eager.png)

---

## Key Technical Design

- **Algebraic 24D Vector Quantization (Data-Free):**
  1. **Randomized Hadamard Transform (`H64 RHT`, `seed=42`):** Orthogonal pre-rotation $w_{\text{rot}} = H_{64}\,\mathrm{diag}(s)\,w$ spreads outlier coordinates without any calibration dataset; applied once to the input activation vector $x$ at inference time.
  2. **24D Leech Lattice ($\Lambda_{24}$) & Extended Golay Code ($\mathcal{G}_{24}$):** Shape-gain spherical coding on $S^{23}$ using $\mathcal{G}_{24}$ shells (Quadratic Residues mod 11).
  3. **Logarithmic 4-bit Gain (`LogG4`) + Sign Symmetry (`SignSym`, `+1b/24D`):** Prevents outlier clipping in early layers, yielding **`2.258 bpw`** (`9.10 GB` for all 120 expert tensors of `Qwen4-35B-A3B`).
- **Native GGML Types & High-Throughput CUDA v2 Kernels (`patches/certleech_v2.cu`):**
  - `GGML_TYPE_CERTLEECH_512 = 141` and `GGML_TYPE_CERTLEECH_2048 = 142` (zero BF16 weight unpacking).
  - Linear decomposition of $\mathcal{G}_{24}$ over $\mathbb{F}_2^{12}$ into two 64-entry `__shared__` LUTs (`512 B` total + 1 `XOR`), pure register-ALU decoding, coalesced 32-bit warp-staged loading, native fused `gate + up + SwiGLU`, and GPU-side zero-sync token-tiled prefill.
  - Verified **6/6 GGML-CUDA vs GGML-CPU numerical parity** (`max_abs <= 3.03e-7`, `rel_l2 <= 1.46e-7`) on both Turing (`sm_75`) and Blackwell (`sm_120`).

---

## Quick Start (Single 16 GiB NVIDIA GPU + >= 24 GiB Host RAM)

### 1. Option A — Download Verified Prebuilt Linux `sm_75` Binary (`v1.0`, `67.05 MB`)
Verified on Ubuntu 24.04 (`GLIBC >= 2.39`, CUDA 13.0, Tesla T4 `sm_75`):
```bash
curl -L -o llama-certleech-v1.0-bin-ubuntu-cuda-13.0-sm75-x64.tar.gz \
  https://github.com/bubble666-ai/llama-certleech/releases/download/v1.0/llama-certleech-v1.0-bin-ubuntu-cuda-13.0-sm75-x64.tar.gz
mkdir -p llama-certleech-bin && tar -xzf llama-certleech-v1.0-bin-ubuntu-cuda-13.0-sm75-x64.tar.gz -C llama-certleech-bin
cd llama-certleech-bin
```

### 1. Option B — Build from Source (Any NVIDIA GPU `sm_75+`)
```bash
git clone https://github.com/bubble666-ai/llama-certleech.git
cd llama-certleech
./scripts/build_cuda.sh
# Or target specific/multiple architectures:
# CUDA_ARCHES="75;80;86;89;90;120" ./scripts/build_cuda.sh
```

### 2. Run OpenAI-Compatible Server + Built-in Web Chat UI on a 16 GiB GPU
```bash
./run_16gb_server.sh /path/to/Qwen4-35B-A3B-CertLeech-2.26bpw.gguf
```
Or directly:
```bash
./llama-server \
  -m Qwen4-35B-A3B-CertLeech-2.26bpw.gguf \
  -ngl 999 -sm none -fa on \
  -ot per_layer_token_embd=CPU \
  --load-mode none --lazy-mode off \
  -c 8192 --port 8080
```
For long context (`128K` capacity mode on 15–16 GiB VRAM):
```bash
CTX=131072 KV=q8_0 ./run_16gb_server.sh /path/to/Qwen4-35B-A3B-CertLeech-2.26bpw.gguf
```

> **Why `--load-mode none --lazy-mode off`?**
> `per_layer_token_embd` (`10.73 GiB` in `Q4_0`) resides in host memory. Default `mmap` + `lazy_mode=auto` causes on-demand major page faults for unseen vocabulary tokens. Eager loading reads the table sequentially into host RAM once at startup (`~11.86–12.40 GiB` peak process `VmHWM`) and eliminates runtime major faults (`0/0 majflt` on 16 fresh unseen prompts on T4).

---

## Audited Summary Tables

### 1. Single 15 GiB Tesla T4 `llama-server` Verification (`sm_75`, Shipped `./run_16gb_server.sh`, `CTX=8192`)
| Endpoint / Workload (`GPU1 = 0.0 MiB`, `VmSwap = 0.0 MiB`) | HTTP | Input / Output | Measured Speed | Peak `GPU0` VRAM |
|---|---:|---:|---:|---:|
| `GET /health` (startup to ready) | `200` | — | `107.8 s` | `11.59 GiB` |
| `GET /` (built-in Web Chat UI, `gzip`) | `200` | `14,452 B` HTML | `7.08 ms` | `11.59 GiB` |
| `POST /v1/chat/completions` (coding) | `200` | `41t` → `512t` | **`43.15 tok/s`** | `11.61 GiB` |
| `POST /completion` (raw API) | `200` | `35t` → `128t` | **`42.78 tok/s`** | `11.61 GiB` |
| `POST /v1/chat/completions` (near-`8K`) | `200` | `7,533t` → `128t` | **`143.1` pp / `39.47` dec** | **`11.62 GiB`** (`2.95 GiB` free) |

### 2. Single 15 GiB Tesla T4 Context Scaling CLI (`llama-completion`, `2K–128K`)
| Test (`--load-mode none --lazy-mode off`, `GPU1 = 0.0 MiB`) | Exact Input Tokens | Startup-to-Prefill | Prefill Speed | Decode Speed (`127t`) | Peak `GPU0` VRAM | Free `GPU0` VRAM | Peak `VmHWM` | `rc / timeout` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2K` diverse (2 runs, `f16` KV) | `1,776` | `~110 s` | `136.9 / 133.7 tok/s` | **`41.60 / 39.70 tok/s`** | `11.78 GiB` | `2.78 GiB` | `11.86 GiB` | `0 / False` |
| `8K` diverse (2 runs, `f16` KV) | `7,676` | `~110–113 s` | `130.3 / 130.3 tok/s` | **`37.98 / 37.91 tok/s`** | `11.78 GiB` | `2.78 GiB` | `11.86 GiB` | `0 / False` |
| `32K` (`q8_0` KV) | `31,376` | `~113 s` | `132.6 tok/s` | **`35.76 tok/s`** | `12.00 GiB` | `2.57 GiB` | `11.86 GiB` | `0 / False` |
| **`128K` (`q8_0` KV)** | **`125,676`** | **`~463 s`** | **`131.3 tok/s`** (`~16 min`) | **`33.12 tok/s`** | **`13.27 GiB`** | **`1.29 GiB`** | **`11.92 GiB`** | **`0 / False`** |

*(Notes: (1) Sustained `40 tok/s` across all contexts is **not** established. (2) `0/0` post-READY major page faults apply specifically to the controlled 16-prompt unseen test at `ctx=2K` [`39.04 tok/s` aggregate decode, `35.97 tok/s` E2E, `410 ms` TTFT after READY]. (3) `32K/128K` runs repeat 16 technical paragraphs to test capacity & speed, not retrieval accuracy. On RTX PRO 6000 Blackwell `sm_120`, `CertLeech` decodes at `~147–153 tok/s`.)*

### 3. Quality Comparison on Identical `llama.cpp b13702` Engine
| Model (`Qwen4-35B-A3B`) | Method | GPU Weight Buffer | File Size | **`MBPP+ 261` Strict (Unseen)** ↑ | `C4_300` PPL ↓ | `WT2_120` PPL ↓ | `MATH-500` (64) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Original BF16` *(Ref)* | Full Precision | `64.36 GiB` | `112.81 GB` | 190 / 261 (`72.8%`) | — | — | — |
| **`CertLeech` (`2.258 bpw` experts)** | **Data-Free $\Lambda_{24}$** | **`10.84 GiB`** | **`23.71 GB`** | **197 / 261 (`75.5%`)** | `12.29` | `6.93` | **46 / 64** |
| `Unsloth UD-IQ1_M` | `imatrix` Dynamic | **`9.35 GiB`** | `22.35 GB` | **200 / 261 (`76.6%`)** | **`11.61`** | **`6.15`** | 45 / 64 |
| `AtomicChat AD-IQ1` | `imatrix` NoMTP | `13.32 GiB` | **`20.35 GB`** | 192 / 261 (`73.6%`) | `12.33` | `6.99` | 43 / 64 |

- **Paired 95% CI on `MBPP+ 261` (strict EOS-only, `max_new=1024`, Linux namespace runner with 7/7 isolation probes, `261/261` canonical pass, `0/20` false pass on wrong-code controls):**
  - `CertLeech − Original BF16`: `+2.68 pp [−1.15, +6.51]` (`p=0.26`) — scores close; neither superiority nor equivalence established (BF16 reference measured coding only, no fresh BF16 NLL).
  - `CertLeech − Unsloth UD-IQ1_M`: `−1.15 pp [−4.98, +2.30]` (`p=0.68`) — scores close; neither superiority nor equivalence established.
  - `CertLeech − AtomicChat AD-IQ1`: `+1.92 pp [−1.92, +5.75]` (`p=0.42`) with `2.48 GiB` less GPU weight buffer.
- **Transparent Trade-offs:** `Unsloth UD-IQ1_M` achieves lower text perplexity (`C4`/`WT2`) and smaller GPU weight buffer (`9.35` vs `10.84 GiB`) via `imatrix` dynamic per-layer bit allocation and runs on stock `llama.cpp`. `CertLeech` (`2.258 bpw` MoE experts) is 100% Data-Free and scored close to `Unsloth` and `Original BF16` on `MBPP+ 261` coding.

<details>
<summary><b>Ablation & Non-Inferiority Audit Summary (For Researchers)</b></summary>

- **Independent `MBPP+ 261` confirmatory check (disjoint from the 100-problem split & reserved dev IDs):** BF16-dense/PLE `193`, Q4-PLE/BF16-dense `199`, this release `197` → **PASSED** (`+1.53 pp [-1.15, +4.21]` and `-0.77 pp [-3.83, +2.30]`, both `>= -6.00 pp`).
- **Disjoint `MBPP+ 100` check:** BF16-dense/PLE `69`, Q4-PLE/BF16-dense `75`, this release `74` → kept separately as **`HOLD`** (vs BF16-dense/PLE PASSED `[0.0, +11.0] pp`; vs Q4-PLE/BF16-dense `4W/5L`, `CI95 = [-7.0, +5.0] pp`).
- **Text NLL vs. quantized BF16-dense/PLE baseline (not full BF16):** `C4_300` `Δ = -0.000519 [-0.00185, +0.00080]`, `WT2_120` `Δ = -0.001066 [-0.00379, +0.00162]` (PASSED `<= +0.0050`). Repeated `HumanEval+ 64` (overlapping earlier teacher-forcing runs): BF16-dense/PLE `55`, Q4-PLE/BF16-dense `60`, this release `56`, `Unsloth 55`, `AtomicChat 56`.

</details>

---

## Current Limitations & Hardware Verification Scope
- **Hardware Tested:** Verified on **Linux x86_64** with **NVIDIA Tesla T4 (`sm_75`)** (`llama-completion` & `llama-server` + `./run_16gb_server.sh`) and **NVIDIA RTX PRO 6000 Blackwell (`sm_120`)** only. Other NVIDIA architectures (`sm_80/86/89/90`) and **Windows (`scripts/run_16gb_server.ps1`)** are not yet hardware-verified.
- **Backends:** Currently supports **NVIDIA CUDA (`sm_75+`)** and **x86_64 CPU** only. Apple Metal, AMD ROCm/Vulkan, and mobile backends are not yet implemented.
- **Custom Fork Required:** Requires `llama-certleech` binaries (not yet upstreamed into stock `llama.cpp`).
- **Host RAM Requirement:** Requires `>= 16–24 GiB` free host RAM for eager loading of `per_layer_token_embd` (`10.73 GiB`) + `token_embd` (`0.50 GiB`).

---

## Related Work & Citation
Following lattice vector quantization advances including **QuIP#** ($E_8$, Tseng et al., 2024) and Qualcomm AI Research's **LLVQ** ($\Lambda_{24}$ + Spherical GPTQ with second-order Hessian calibration, [van der Ouderaa et al., arXiv:2603.11021](https://arxiv.org/abs/2603.11021)), **CertLeech** explores a **100% data-free, Hessian-free** $\Lambda_{24}/\mathcal{G}_{24}$ design paired with native GGML/CUDA v2 inference kernels inside `llama.cpp`. See the [Technical Report on alphaXiv](https://www.alphaxiv.org/abs/2612.certleech-data-free-leech-lattice-quantization) for full mathematical details and audits.

## License
Apache 2.0 (matching `Qwen/Qwen4-35B-A3B` base model; upstream `llama.cpp` components retain their MIT license).
