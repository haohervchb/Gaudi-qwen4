# Gaudi-qwen4

Standalone, zero-PyTorch-at-runtime **Direct-SCAL** inference engine for **Qwen4-35B-A3B** on **1× Intel Gaudi2 (HL-225, 96 GiB HBM)** with full **512K (`524,288`) context**, full **`C=64` continuous batching**, **DFlash2 speculative decoding**, and an OpenAI-compatible SSE HTTP gateway.

---

## Quick Start

### 1. Prerequisites

- **Hardware**: 1× Intel Gaudi2 (`HL-225`, 96 GiB HBM2e) and ≥ 64 GiB host RAM (for page-cached PLE n-gram tables)
- **System Software**:
  - Intel Gaudi SynapseAI SDK (`libSynapse.so`, `libscal.so`, `libhl-thunk.so`, `/opt/habanalabs/bin/tpc-clang`)
  - CMake ≥ 3.16, GCC with C++20 support, `numactl` (recommended)
  - Python ≥ 3.10
- **Model Checkpoints** (downloaded locally from HuggingFace):
  - `Qwen4-35B-A3B` (BF16 backbone weights + tokenizer + 128 PLE n-gram shards)
  - `Qwen4-35B-A3B-Dflash2` *(optional — enables DFlash2 speculative decoding at full 512K context + `C=64`)*

### 2. Clone & Install Python Dependencies

```bash
git clone https://github.com/haohervchb/Gaudi-qwen4.git
cd Gaudi-qwen4
pip install -r bf16/requirements.txt
```

### 3. Build from Source (CPU-Only, Touches 0 GPUs)

Compiles all 184 Gaudi2 TPC-C kernels (`tpc-clang`), builds the C++20 `qwen4_serve` daemon + MME descriptor dumpers, and generates all Synapse MME hardware descriptor templates:

```bash
./bf16.sh build
```

### 4. Pack BF16 Weights Offline (One-Time, CPU-Only)

Converts HuggingFace safetensors into a 4096-byte-aligned `qwen4_bf16.ep4w` (~66 GiB GPU-resident + host-mmap `embed_tokens`) and generates the zero-copy `ple_mmap_manifest.json` (~39 GiB host page-cached PLE tables), plus optional `qwen4_dflash2_bf16.ep4w`:

```bash
./bf16.sh pack \
  --model-dir /path/to/Qwen4-35B-A3B \
  --df2-dir   /path/to/Qwen4-35B-A3B-Dflash2 \
  --pack-dir  ./bf16/packs
```

### 5. Launch the Server (Full 512K Context + `C=64` Concurrency)

```bash
# Minimal launch on port 8086 (auto-detects first idle Gaudi2 module; auto-builds/packs if needed)
./bf16.sh --port 8086
# Equivalent shorthand:
./bf16.sh -- 8086

# Explicit module and checkpoint paths:
./bf16.sh --port 8086 \
  --module 0 \
  --model-dir /path/to/Qwen4-35B-A3B \
  --pack-dir  ./bf16/packs
```

Default serving configuration:
- `--kv-cap 524288` (**full 512K** logical context per request)
- `--max-slots 64` (**full `C=64`** continuous batching)
- `--kv-pages 3072` (`3,072 × 256 = 786,432` shared dynamic paged KV tokens)
- `--spec-mode dflash2` when `qwen4_dflash2_bf16.ep4w` is present (automatically falls back to `--spec-mode none` otherwise; both support full 512K context + `C=64`)

### 6. Send a Request & Manage the Server

```bash
# Health check
curl http://127.0.0.1:8086/health

# OpenAI-compatible chat completion
curl http://127.0.0.1:8086/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a Python LRU cache class."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'

# Built-in status, smoke test, and graceful stop
./bf16.sh status --port 8086
./bf16.sh test   --port 8086
./bf16.sh stop   --port 8086
```

> **Note**: `./bf16.sh stop` always uses graceful `SIGTERM` and waits for clean Gaudi2 device release (never sends `SIGKILL`). On shared multi-card hosts, set `QWEN4_ALLOWED_MODULES="0,1"` (comma-separated module IDs) to restrict which Gaudi2 cards the launcher may use.

---

## Launcher Options (`./bf16.sh`)

| Option | Default | Description |
|---|---|---|
| `--port <N>` / `-- <N>` | `8086` | OpenAI HTTP/SSE gateway port |
| `--host <ADDR>` | `0.0.0.0` | Gateway bind address |
| `--module <ID>` | auto | Gaudi2 `module_id` (`0..7`); auto-selects first idle card if omitted |
| `--model-dir <DIR>` | auto | HuggingFace `Qwen4-35B-A3B` directory (tokenizer + safetensors) |
| `--df2-dir <DIR>` | auto | Optional HuggingFace `Qwen4-35B-A3B-Dflash2` directory |
| `--pack-dir <DIR>` | `./bf16/packs` | Directory containing packed `.ep4w` files & `ple_mmap_manifest.json` |
| `--kv-cap <N>` | `524288` | Max context length per request (`512K`) |
| `--max-slots <N>` | `64` | Max concurrent active requests (`1..64`) |
| `--kv-pages <N>` | `3072` | Physical 256-token KV pages (`3,072 × 256 = 786,432` shared tokens) |
| `--spec-mode <MODE>` | `auto` | `dflash2` (512K + `C=64`), `none` (512K + `C=64`), or `mtp` (single-slot) |
| `--python <BIN>` | auto | Python interpreter with `fastapi`, `uvicorn`, `tiktoken` |

---

## Repository Layout

```text
Gaudi-qwen4/
├── bf16.sh                 # One-command build / pack / start / stop / status / test launcher
└── bf16/                   # Pure-BF16 Direct-SCAL engine for 1x Gaudi2
    ├── build.sh            # 3-stage CPU-only from-source builder (TPC ELFs -> CMake -> MME descriptors)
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

## Verified Performance (1× Intel Gaudi2 HL-225, Pure-BF16)

### Prefill & Long-Context Needle Recall (`1K` – `511K`, `C=1`, Live HTTP SSE)

| Prompt Length | Warm API TTFT | Warm API Prefill | Decode (`DFlash2`) | Needle Recall |
|---:|---:|---:|---:|---|
| `1K` | `83.8 ms` | `11,918 tok/s` | `261.0 tok/s` (`389.7` math / `417.8` code) | — |
| `16K` | `620.5 ms` | `25,781 tok/s` | `145.7 tok/s` | PASS |
| `131K` | `4.88 s` | `26,825 tok/s` | `124.9 tok/s` | PASS |
| `250K` | `9.54 s` | `26,191 tok/s` | `94.4 tok/s` | PASS |
| `500K` | `19.97 s` (cold) | `25,037 tok/s` | `140.1 tok/s` | — |
| `511K` (511,111 toks) | `20.30 s` | `25,182 tok/s` | `166.7 tok/s` | **PASS** |

### Sustained Multi-Wave Concurrency (`P ≈ 330`, `G = 128`, 3 Full Waves, Live HTTP SSE)

| Concurrency Tier | Steady Aggregate Decode | E2E Throughput | Per-Stream | Mean AL | Errors |
|---|---:|---:|---:|---:|---:|
| **`C=16`** (48 reqs) | **`828.9 tok/s`** | **`836.5 tok/s`** | `62.6 tok/s` | `2.26` | `0 / 48` |
| **`C=32`** (96 reqs) | **`1,181.4 tok/s`** | **`1,174.5 tok/s`** | `44.4 tok/s` | `2.27` | `0 / 96` |
| **`C=64`** (192 reqs) | **`1,581.7 tok/s`** | **`1,624.4 tok/s`** | `29.7 tok/s` | `1.67` | `0 / 192` |

---

## Key Engine Architecture (`bf16/`)

- **Zero-Graph Direct-SCAL Execution**: Pre-dumped Gaudi2 MME hardware descriptors + 184 custom L1I-resident (`< 32 KiB`, `small_vlm = 0`) TPC-C kernels orchestrated via SCAL SOB monitors with zero Synapse graph compilation or PyTorch overhead at serving time.
- **`QsaTileMax500k` + `LAST_EXACT` Sparse Prefill**: Tile-max hierarchical block selection + 8-head causal online softmax for linear-time `512K` prefill at `25–27.5K tok/s`.
- **Chunkwise-256 On-Chip SRAM Gated DeltaNet (`GDN-v3`)**: Fused U/W (`luw_B32` + strided-256 `ws`) with zero-ELF-switch Phase 2 recurrence.
- **Dynamic 512K Paged-KV Pool (`C=64`)**: `3,072 × 256`-token physical KV pages (`786,432` shared pool tokens across up to 64 concurrent slots) with packed continuous-batching prefill and batched DFlash2 speculative decoding.
- **Zero-HBM PLE Host Table**: 128 n-gram embedding shards (`39.2 GiB`) served via mmap + host lookups overlapped with Gaudi2 compute, keeping total HBM footprint cleanly inside 96 GiB.
