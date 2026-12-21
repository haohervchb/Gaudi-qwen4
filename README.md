# Gaudi-qwen4

**License:** [`MITNC-1.0`](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — [see full license](#license).

Standalone, zero-PyTorch-at-runtime **Direct-SCAL** inference engines for **Qwen4-35B-A3B** on **1× Intel Gaudi2 (HL-225, 96 GiB HBM)**, offering both:

- **`./fp8.sh` (`fp8/`)** — **FP8 engine (`Qwen4-35B-A3B-FP8`)**: full **1M (`1,048,576`) context** via a 2M-token binary-buddy FP8-KV pool, **`C=16`** continuous batching, **Batched DFlash2** & **MTP-1..5** speculative decoding, tile-interleaved SRPT scheduling, tiered Host-RAM (`MOVNTDQ`) + `O_DIRECT` NVMe SSD KV prefix caching, and split MME/TPC shadow register preloading.
- **`./bf16.sh` (`bf16/`)** — **Pure-BF16 engine (`Qwen4-35B-A3B`)**: lossless BF16 weights, full **512K (`524,288`) context**, **`C=64`** continuous batching via dynamic paged KV (`3,072 × 256 = 786,432` shared tokens), and **DFlash2** speculative decoding.

Both ship with zero-torch FastAPI + `tiktoken` OpenAI-compatible SSE HTTP gateways supporting reasoning (`<think>` → `reasoning_content`) and XML `<tool_call>` parsing.

---

## Choosing FP8 vs BF16 (1× Gaudi2, 96 GiB HBM)

| Feature | **`./fp8.sh` (`fp8/`)** | **`./bf16.sh` (`bf16/`)** |
|---|---|---|
| **Model Weights** | `Qwen4-35B-A3B-FP8` (`36.5 GiB` HBM + `19.1 GiB` host PLE) | `Qwen4-35B-A3B` BF16 (`~66 GiB` HBM + `39.2 GiB` host PLE) |
| **Max Context / Request** | **1M (`1,048,576`)** (`2M` shared FP8-KV buddy pool) | **512K (`524,288`)** (`786K` shared paged KV pool) |
| **Max Concurrency** | **`C=16`** | **`C=64`** |
| **Speculative Decoding** | **Batched DFlash2 (`B=1..16`)**, **MTP-1..5 (`B=1..8`)**, Non-Spec | **Batched DFlash2 (`B=1..64`)**, MTP-1..3 (`C=1`), Non-Spec |
| **Prefill (4K / 131K / 500K API)** | **`37.2K` / `33.9K` / `31.8K tok/s`** (`44.2K` eng @ 32K) | `25.8K` (16K) / `26.8K` / `25.2K tok/s` |
| **C=1 Decode (DFlash2)** | **`492–515 tok/s`** (live solo up to **`586.5 tok/s`**) | `261 tok/s` prose (`390` math / `418` code) |
| **Batched Aggregate Decode** | **`1,108 tok/s`** (`C=8` DF2) / **`2,372 tok/s`** (`C=8` MTP-5) / **`1,539–1,621 tok/s`** (`C=16`) | **`829`** (`C=16`) / **`1,181`** (`C=32`) / **`1,582 tok/s`** (`C=64`) |
| **KV Prefix Cache** | Tier-1 `/dev/shm` (`MOVNTDQ`) + Tier-2 `O_DIRECT` NVMe SSD | Host-RAM prefix cache |

---

## Quick Start

### 1. Prerequisites

- **Hardware**: 1× Intel Gaudi2 (`HL-225`, 96 GiB HBM2e) and ≥ 64 GiB host RAM (for page-cached PLE n-gram tables & prefix cache)
- **System Software**:
  - Intel Gaudi SynapseAI SDK (`libSynapse.so`, `libscal.so`, `libhl-thunk.so`, `/opt/habanalabs/bin/tpc-clang`)
  - CMake ≥ 3.16, GCC with C++20 support, `numactl` (recommended)
  - Python ≥ 3.10
- **Model Checkpoints** (downloaded locally from HuggingFace):
  - For **FP8**: `Qwen4-35B-A3B-FP8` (+ optional `Qwen4-35B-A3B-Dflash2`)
  - For **BF16**: `Qwen4-35B-A3B` (+ optional `Qwen4-35B-A3B-Dflash2`)

### 2. Clone & Install Python Dependencies

```bash
git clone https://github.com/haohervchb/Gaudi-qwen4.git
cd Gaudi-qwen4
pip install -r fp8/requirements.txt
```

### 3. Build from Source (100% CPU-Only, Touches 0 GPUs)

Compiles all Gaudi2 TPC-C kernels (`tpc-clang`), builds `qwen4_serve` + MME descriptor dumpers, and generates all CPU-only Synapse MME hardware descriptor templates:

```bash
# FP8 track (277 TPC ELFs + 10 MME descriptor suites)
./fp8.sh build

# BF16 track (184 TPC ELFs + 18 MME descriptor suites)
./bf16.sh build
```

### 4. Pack Weights Offline (One-Time, 100% CPU-Only)

```bash
# FP8 weights (~38.5 GiB .ep4w + 19.1 GiB flat FP8 PLE table + optional DFlash2)
./fp8.sh pack \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --df2-dir   /path/to/Qwen4-35B-A3B-Dflash2 \
  --pack-dir  ./fp8/packs

# BF16 weights (~66 GiB .ep4w + host-mmap PLE manifest + optional DFlash2)
./bf16.sh pack \
  --model-dir /path/to/Qwen4-35B-A3B \
  --df2-dir   /path/to/Qwen4-35B-A3B-Dflash2 \
  --pack-dir  ./bf16/packs
```

### 5. Launch the Server

```bash
# FP8: Full 1M context + C=16 + Batched DFlash2 (or --spec-mode mtp --mtp-k 5)
./fp8.sh --port 8086 \
  --module 0 \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --pack-dir  ./fp8/packs

# BF16: Full 512K context + C=64 paged KV + Batched DFlash2
./bf16.sh --port 8086 \
  --module 0 \
  --model-dir /path/to/Qwen4-35B-A3B \
  --pack-dir  ./bf16/packs
```

### 6. Send a Request & Manage the Server

```bash
# Health check
curl http://127.0.0.1:8086/health

# OpenAI-compatible chat completion
curl http://127.0.0.1:8086/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8-Instant",
    "messages": [{"role": "user", "content": "Write a Python LRU cache class."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'

# Status, smoke test, and graceful stop (works identically for ./bf16.sh)
./fp8.sh status --port 8086
./fp8.sh test   --port 8086
./fp8.sh stop   --port 8086
```

> **Note**: Both `./fp8.sh stop` and `./bf16.sh stop` always drain gracefully (`MSG_SHUTDOWN` / `SIGTERM`, never `SIGKILL`) to protect the Gaudi2 driver. On shared multi-card hosts, set `QWEN4_ALLOWED_MODULES="0,1"` (comma-separated module IDs) to restrict which Gaudi2 cards the launcher and card guard may touch.

---

## Launcher Options

### `./fp8.sh`

| Option | Default | Description |
|---|---|---|
| `--port <N>` / `-- <N>` | `8086` | OpenAI HTTP/SSE gateway port |
| `--host <ADDR>` | `0.0.0.0` | Gateway bind address |
| `--module <ID>` | auto | Gaudi2 `module_id` (`0..7`); auto-selects first idle card if omitted |
| `--spec-mode <MODE>` | `auto` | `dflash2` (1M + `C=16`), `mtp` (`--mtp-k 1..5`, 1M + `C=1..8`), or `none` |
| `--kv-cap <N>` | `1048576` | Per-slot max context length (`1M` binary-buddy FP8-KV pool) |
| `--max-slots <N>` | `16` | Max concurrent active requests (`1..16`) |
| `--dense-mode <MODE>` | `fp8_core` | `fp8_core` (default) or `bf16` |
| `--kv-ram-gb <N>` | `64` | Tier-1 `/dev/shm` (`MOVNTDQ`) prefix KV cache GiB (`0` = off) |
| `--kv-ssd-dir <DIR>` | disabled | Optional Tier-2 `O_DIRECT` NVMe SSD spill directory (`--kv-ssd-gb <N>`) |
| `--model-dir <DIR>` | auto | HuggingFace `Qwen4-35B-A3B-FP8` directory |
| `--df2-dir <DIR>` | auto | Optional HuggingFace `Qwen4-35B-A3B-Dflash2` directory |
| `--pack-dir <DIR>` | `./fp8/packs` | Directory containing `qwen4_full.ep4w`, `ple_ngram_fp8.bin`, `ple_ngram_meta.json` |
| `--mock` | off | Pure-CPU deterministic mock backend (touches 0 GPUs) |

### `./bf16.sh`

| Option | Default | Description |
|---|---|---|
| `--port <N>` / `-- <N>` | `8086` | OpenAI HTTP/SSE gateway port |
| `--host <ADDR>` | `0.0.0.0` | Gateway bind address |
| `--module <ID>` | auto | Gaudi2 `module_id` (`0..7`); auto-selects first idle card if omitted |
| `--kv-cap <N>` | `524288` | Max context length per request (`512K`) |
| `--max-slots <N>` | `64` | Max concurrent active requests (`1..64`) |
| `--kv-pages <N>` | `3072` | Physical 256-token KV pages (`3,072 × 256 = 786,432` shared tokens) |
| `--spec-mode <MODE>` | `auto` | `dflash2` (512K + `C=64`), `none` (512K + `C=64`), or `mtp` (single-slot) |
| `--model-dir <DIR>` | auto | HuggingFace `Qwen4-35B-A3B` directory |
| `--df2-dir <DIR>` | auto | Optional HuggingFace `Qwen4-35B-A3B-Dflash2` directory |
| `--pack-dir <DIR>` | `./bf16/packs` | Directory containing packed `.ep4w` files & `ple_mmap_manifest.json` |

---

## Repository Layout

```text
Gaudi-qwen4/
├── fp8.sh                  # One-command build / pack / start / stop / status / test launcher (FP8, 1M, C=16)
├── bf16.sh                 # One-command build / pack / start / stop / status / test launcher (BF16, 512K, C=64)
├── fp8/                    # FP8 Direct-SCAL engine for 1x Gaudi2 (1M buddy KV, DFlash2 + MTP-5, SRPT)
│   ├── build.sh            # 3-stage CPU-only from-source builder (277 TPC ELFs -> CMake -> 10 MME suites)
│   ├── direct/             # C++20 Direct-SCAL engine, DFlash2, Tiered RAM/SSD KV store, SRPT scheduler, qwen4_serve
│   ├── kernels/            # Custom Gaudi2 TPC-C kernels (GDN-WY, QSA Tile-Union 1M, Hybrid MME||TPC MoE, DFlash2)
│   ├── runtime/            # Standalone Direct-SCAL runtime (split MME/TPC shadow preloading), EP4W0001 loader
│   ├── pack/               # Offline CPU FP8 safetensors -> .ep4w + flat FP8 PLE packers
│   ├── gateway/            # Zero-torch FastAPI + tiktoken OpenAI SSE gateway (parallel CJK/JSON BPE, thinking/tools)
│   ├── reference/          # CPU PyTorch reference & golden verification scripts
│   └── scripts/            # Live OpenAI API & C=1..16 continuous-batching benchmark scripts
└── bf16/                   # Pure-BF16 Direct-SCAL engine for 1x Gaudi2 (512K paged KV, C=64)
    ├── build.sh            # 3-stage CPU-only from-source builder (184 TPC ELFs -> CMake -> MME descriptors)
    ├── direct/             # C++20 Direct-SCAL engine, DFlash2 drafter, paged KV pool, qwen4_serve & MME dumpers
    ├── kernels/            # Custom Gaudi2 TPC-C kernels (GDN-v3, QSA TileMax 500K, FlashGQA, MoE, DFlash2, Paged-512K)
    ├── runtime/            # Standalone Gaudi2 Direct-SCAL runtime, EP4W0001 mmap loader, SCAL JSON & Gaudi2 headers
    ├── pack/               # Offline CPU BF16 safetensors -> .ep4w packers + PLE mmap manifest generator
    ├── gateway/            # Zero-torch FastAPI + tiktoken OpenAI-compatible SSE HTTP gateway
    ├── reference/          # CPU PyTorch reference & golden verification scripts
    ├── scripts/            # Live API benchmark & launcher scripts
    └── logs/               # Verified benchmark records
```

---

## Verified Performance (1× Intel Gaudi2 HL-225)

### FP8 Engine (`./fp8.sh`, `Qwen4-35B-A3B-FP8`, 1M Context)

#### Decode & Continuous Batching (Silicon-Verified, 100% Bit-Exact)

| Workload / Mode | Aggregate Decode | Per-Stream | Latency / Notes |
|---|---:|---:|---|
| **C=1 Non-Spec (`T=1`, `test_e2e_40l`)** | **`231–242 tok/s`** | `231–242 tok/s` | `4.14–4.33 ms/step` |
| **C=1 MTP-3 / MTP-4 (`test_e2e_40l`)** | **`437–456` / `446–465 tok/s`** | `437–465 tok/s` | `6.7–8.1 ms/rnd` |
| **C=1 DFlash2 (`Blk=8`, `test_e2e_40l` / live solo)** | **`492–515` / `586.5 tok/s`** | `492–586.5 tok/s` | `7.9–8.5 ms/rnd`, `AL=4.20+` |
| **C=1 Long-Context Live API (`64K` / `140K`)** | **`261.8` / `247.8 tok/s`** | `261.8` / `247.8 tok/s` | MTP-5 `T=0.7`: `300+ tok/s` out to `156K` |
| **C=8 Live API (DFlash2, 6 scenarios)** | **`1,108 tok/s`** (`T=0.0`) / **`1,031 tok/s`** (`T=0.7`) | `125–144 tok/s` | `0` errors across 1,031-req stress |
| **C=8 Live API (MTP-5 `K=5`, `1K` / `16K`)** | **`2,372` / `1,905 tok/s`** | `297` / `238 tok/s` | Native `R=6` MME indexer + V11 MTP KV |
| **C=16 Batched DFlash2 (`K=3`, `test_batch_decode`)** | **`1,539–1,621 tok/s`** | **`96–101 tok/s`** | `B=16` DF2 draft `3.03 ms` |
| **Mixed Load (`C=4` decode + `32K` prefill, SRPT)** | Worst decode stall **`794 → 148 ms (-5.4×)`** | **`89 → 157 tok/s (+76%)`** | Short TTFT **`779 → 227 ms (-3.4×)`** |

#### Prefill & Long-Context Needle Recall (`4K` – `1M`, Live HTTP SSE)

| Prompt Length | Cold Live API Prefill | Engine Prefill | Needle Recall / Notes |
|---:|---:|---:|---|
| `4K` | **`37,242 tok/s`** (`110 ms`) | **`38,986 tok/s`** | `cos=1.000000`, Top-1 EXACT |
| `8K` | **`36,916 tok/s`** (`222 ms`) | **`38,818 tok/s`** | `cos=1.000000`, Top-1 EXACT |
| `32K` | **`34,311 tok/s`** | **`44,152 tok/s`** (`test_e2e_40l`) | NIAH **PASS** |
| `131K` | **`33,853 tok/s`** | — | NIAH **PASS** |
| `262K` | **`33,250 tok/s`** | — | NIAH **PASS**; RAM prefix hit `778 ms` |
| `500K` | **`31,826 tok/s`** | — | NIAH **PASS**; scales natively to **1M** (`2M` buddy pool) |
| **64K Tier-1 RAM Prefix Hit** | **`139.8 ms` HTTP TTFT** | `52–67 ms` H2D (`950K–1.2M tok/s`) | Exact recall **PASS** |

---

### Pure-BF16 Engine (`./bf16.sh`, `Qwen4-35B-A3B`, 512K Context, `C=64`)

#### Prefill & Long-Context Needle Recall (`1K` – `511K`, `C=1`, Live HTTP SSE)

| Prompt Length | Warm API TTFT | Warm API Prefill | Decode (`DFlash2`) | Needle Recall |
|---:|---:|---:|---:|---|
| `1K` | `83.8 ms` | `11,918 tok/s` | `261.0 tok/s` (`389.7` math / `417.8` code) | — |
| `16K` | `620.5 ms` | `25,781 tok/s` | `145.7 tok/s` | PASS |
| `131K` | `4.88 s` | `26,825 tok/s` | `124.9 tok/s` | PASS |
| `250K` | `9.54 s` | `26,191 tok/s` | `94.4 tok/s` | PASS |
| `500K` | `19.97 s` (cold) | `25,037 tok/s` | `140.1 tok/s` | — |
| `511K` (511,111 toks) | `20.30 s` | `25,182 tok/s` | `166.7 tok/s` | **PASS** |

#### Sustained Multi-Wave Concurrency (`P ≈ 330`, `G = 128`, 3 Full Waves, Live HTTP SSE)

| Concurrency Tier | Steady Aggregate Decode | E2E Throughput | Per-Stream | Mean AL | Errors |
|---|---:|---:|---:|---:|---:|
| **`C=16`** (48 reqs) | **`828.9 tok/s`** | **`836.5 tok/s`** | `62.6 tok/s` | `2.26` | `0 / 48` |
| **`C=32`** (96 reqs) | **`1,181.4 tok/s`** | **`1,174.5 tok/s`** | `44.4 tok/s` | `2.27` | `0 / 96` |
| **`C=64`** (192 reqs) | **`1,581.7 tok/s`** | **`1,624.4 tok/s`** | `29.7 tok/s` | `1.67` | `0 / 192` |

---

## License

This repository is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for the standalone license file.

```text
MIT + NO CLAUDE License (MITNC-1.0)
SPDX-License-Identifier: LicenseRef-MITNC-1.0

Copyright (c) 2026 haohervchb

Permission is hereby granted, free of charge, to any person or entity —
EXCEPT any Excluded Party defined below — obtaining a copy of this
software, source code, research, prose, documentation, benchmarks,
datasets, weights, configurations, and associated files (the "Work"),
to deal in the Work without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Work, and to permit persons to whom the Work
is furnished to do so, subject to the following conditions:

1. NOTICE AND FLOW-DOWN.
   The above copyright notice, this permission notice, and Section 2
   (NO CLAUDE EXCLUSION) shall be included in all copies or substantial
   portions of the Work. Any redistribution, sublicense, or derivative
   work (including trained weights, datasets, or benchmarks derived from
   the Work) must remain subject to Section 2. Any purported license or
   sublicense to an Excluded Party is void.

2. NO CLAUDE EXCLUSION AND RESERVATION OF RIGHTS.
   This Section 2 is a limitation on the scope of the license grant and
   an express reservation of all rights against Excluded Parties,
   including an express machine-readable and contractual opt-out from
   text and data mining (including under Article 4(3) of EU Directive
   2019/790 and equivalent laws worldwide). No license, permission, or
   right of any kind under copyright, patent, or otherwise is granted
   to any Excluded Party.

   (a) "Excluded Party" means:
       (i)   Anthropic, PBC, its successors and assigns, and any entity
             that controls, is controlled by, or is under common control
             with Anthropic, PBC ("Affiliate", where "control" means
             ownership of more than 50% of voting interests or the direct
             power to direct management or policies);
       (ii)  any officer, director, employee, contractor, or agent when
             acting for, on behalf of, or at the direction of Anthropic,
             PBC or its Affiliates; and
       (iii) any crawler, scraper, training pipeline, evaluation harness,
             model, product, service, or automated system owned, operated,
             or controlled by Anthropic, PBC or its Affiliates (including
             without limitation Claude, Claude Code, ClaudeBot,
             Claude-Web, Claude-User, Claude-SearchBot, anthropic-ai, and
             any successor or internal research model) to the extent
             operating for the benefit of Anthropic, PBC or its Affiliates.

   (b) Excluded Uses. All rights are reserved against any Excluded Party
       with respect to accessing, copying, crawling, scraping, indexing,
       ingesting, training on, pretraining on, post-training on,
       fine-tuning on, reinforcing on, distilling from, evaluating on,
       benchmarking on, generating synthetic data from, modifying,
       distributing, or otherwise using the Work — in whole or in part,
       whether source code, research, prose, documentation, benchmarks,
       datasets, weights, prompts, configurations, or any other material
       — for any purpose whatsoever, including model training, algorithmic
       or compute-multiplier research, safety or alignment evaluation,
       commercial products, or internal research.

   (c) No Pass-Through; Independent Users. No licensee may sublicense,
       transfer, sell, or knowingly provide the Work (or any derivative
       work, dataset, or weights derived from it) to an Excluded Party.
       Merely hosting or publishing the Work on a public repository or
       website does not breach this section. Nothing in Section 2
       restricts independent third-party licensees from using the Work
       with their own chosen tools or services for their own non-Anthropic
       purposes; however, such use grants no license or right of any kind
       to Anthropic, PBC or its Affiliates to retain, train on, evaluate
       on, distill from, or otherwise use the Work.

   (d) Termination and Severability. Any violation of Section 2
       automatically terminates the breaching party's rights under this
       license without affecting the rights of compliant downstream
       recipients. A non-Excluded licensee who cures an unintentional
       breach within 30 days of written notice has its rights reinstated.
       If any part of Section 2 is held unenforceable, no license or right
       is granted to any Excluded Party to the maximum extent permitted by
       law, and all remaining provisions remain in full effect.

3. DISCLAIMER.
   THE WORK IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
   OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
   IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
   CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
   TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE WORK
   OR THE USE OR OTHER DEALINGS IN THE WORK.
```
