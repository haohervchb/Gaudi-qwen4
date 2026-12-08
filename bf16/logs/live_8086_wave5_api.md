### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — Wave 5 Pure-BF16 Live HTTP SSE API Verification

- **Health**: `{"status": "ok", "model": "Qwen4-35B-A3B", "ready": true, "model_name": "Qwen4-35B-A3B", "precision": "bf16", "spec_mode": "dflash2", "max_ctx": 524288, "kv_slots": 64, "kv_pages": 3072, "kv_page_size": 256, "kv_pool_tokens": 786432}`

#### Test A — 1st-Ever COLD (ZERO Warmup) + WARM Real-Text Live API Prefill Curve (`1K .. 500K`, `max_tokens=32`)

| Target | Pass | Prompt Tokens | True API TTFT (ms) | True API Prefill (tok/s) | Daemon `pf` (ms) | Daemon `ver` (ms) | Live SSE Decode (tok/s) | AL | AIP / Watts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1,000** | cold | 999 | **131.0** | **7,628.7** | 109.5 | 14.13 | 239.6 | 3.88 | 33% / 199W |
| **1,000** | warm | 999 | **83.8** | **11,918.1** | 77.6 | 13.14 | 261.0 | 3.88 | 39% / 240W |
| **6,000** | cold | 5,999 | **268.0** | **22,383.1** | 255.6 | 14.66 | 184.6 | 3.20 | 50% / 291W |
| **6,000** | warm | 5,999 | **258.3** | **23,223.7** | 250.2 | 14.18 | 190.5 | 3.20 | 52% / 311W |
| **11,000** | cold | 10,998 | **454.2** | **24,212.0** | 442.3 | 14.40 | 144.6 | 2.46 | 50% / 310W |
| **11,000** | warm | 10,998 | **441.3** | **24,919.7** | 428.4 | 14.16 | 146.9 | 2.46 | 50% / 335W |
| **16,000** | cold | 15,997 | **623.0** | **25,677.0** | 603.8 | 14.21 | 146.5 | 2.46 | 51% / 332W |
| **16,000** | warm | 15,997 | **620.5** | **25,780.6** | 597.3 | 14.28 | 145.7 | 2.46 | 51% / 344W |
| **31,000** | cold | 30,992 | **1,212.2** | **25,567.5** | 1,159.2 | 14.92 | 121.7 | 2.07 | 54% / 343W |
| **31,000** | warm | 30,992 | **1,198.7** | **25,855.0** | 1,156.8 | 14.38 | 125.7 | 2.07 | 58% / 350W |
| **131,000** | cold | 130,978 | **4,983.6** | **26,281.9** | 4,816.7 | 15.21 | 120.2 | 2.13 | 62% / 384W |
| **131,000** | warm | 130,978 | **4,882.8** | **26,824.6** | 4,763.0 | 14.50 | 124.9 | 2.13 | 64% / 393W |
| **250,000** | cold | 249,958 | **9,723.2** | **25,707.3** | 9,543.8 | 15.28 | 94.2 | 1.63 | 64% / 394W |
| **250,000** | warm | 249,958 | **9,543.7** | **26,190.8** | 9,390.4 | 15.26 | 94.4 | 1.63 | 65% / 398W |
| **500,000** | cold | 499,915 | **19,967.3** | **25,036.7** | 19,633.6 | 18.02 | 140.1 | 2.82 | 66% / 406W |

#### Test B — TRUE Sustained Multi-Wave Continuous Benchmark (`P ~ 330, G = 128`, 3 Full Waves)

| Tier (Total Reqs) | Eff / Peak (Central 70%) | Steady Agg Decode (tok/s) | Old Sustained Log | E2E (tok/s) | Per-Stream (tok/s) | AL | API TTFT P50 (ms) | API ITL P50 (ms) | Daemon `drf`/`ver`/`cmt`/`ovh` (ms) | Errors | `pg_free` | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **C=16 (48 reqs)** | 14.36/16 (**14.76/16**) | **828.9** | 860–951 tok/s | **836.5** | **62.6** | 2.26 | 227.3 | 31.9 | `1.61` / `29.30` / `0.63` / `5.84` | 0 | `3072/3072` | **48/48** |
| **C=32 (96 reqs)** | 27.98/32 (**29.56/32**) | **1,181.4** | 1,110–1,261 tok/s | **1,174.5** | **44.4** | 2.27 | 309.6 | 45.1 | `2.31` / `40.88` / `1.23` / `7.21` | 0 | `3072/3072` | **96/96** |
| **C=64 (192 reqs)** | 55.87/64 (**59.15/64**) | **1,581.7** | 1,347–1,545 tok/s | **1,624.4** | **29.7** | 1.67 | 427.8 | 47.6 | `2.50` / `41.94` / `2.23` / `10.85` | 0 | `3072/3072` | **192/192** |

#### Test C — Quality Sanity Check + Live `511K` Needle Recall

| Case | Check | TTFT (ms) | Decode (tok/s) | AL | Output Preview |
|---|---|---:|---:|---:|---|
| **math** | **PASS** | 51.2 | 389.7 | 5.78 | `## Cluster Computation\n\n**Given:**\n- 8 accelerators\n- 450 W per accelerator\n- 120 tokens/sec per accelera` |
| **code** | **PASS** | 44.2 | 417.8 | 6.11 | ````python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not interva` |
| **qa** | **PASS** | 47.0 | 135.3 | 2.00 | `Paged KV caching stores key-value tensors in fixed-size, non-contiguous physical blocks, so each sequence's KV` |
| **511K Needle (511,111 toks)** | **PASS** | **20,296.6** (25,182.1 tok/s) | **166.7** (ver=16.52ms) | 3.20 | `Based on the archival specification provided, here are the requested details:\n\n**(1) Exact Audit Verificatio` |
