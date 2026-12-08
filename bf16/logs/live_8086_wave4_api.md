### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — Wave 4 Live HTTP SSE API Verification

- **Health**: `{"status": "ok", "model": "Qwen4-35B-A3B", "ready": true, "model_name": "Qwen4-35B-A3B", "precision": "bf16", "spec_mode": "dflash2", "max_ctx": 524288, "kv_slots": 64, "kv_pages": 3072, "kv_page_size": 256, "kv_pool_tokens": 786432}`

#### Test A — 1st-Ever COLD (ZERO Warmup) + WARM Real-Text Live API Prefill Curve (`1K .. 500K`, `max_tokens=32`)

| Target | Pass | Prompt Tokens | True API TTFT (ms) | True API Prefill (tok/s) | Daemon `pf` (ms) | Daemon `ver` (ms) | Live SSE Decode (tok/s) | AL | AIP / Watts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1,000** | cold | 999 | **186.5** | **5,356.4** | 138.3 | 14.42 | 233.1 | 3.88 | 26% / 197W |
| **1,000** | warm | 999 | **96.5** | **10,351.9** | 86.5 | 14.03 | 244.2 | 3.88 | 29% / 195W |
| **6,000** | cold | 5,999 | **298.5** | **20,099.1** | 283.8 | 14.75 | 166.6 | 2.91 | 46% / 286W |
| **6,000** | warm | 5,999 | **284.5** | **21,083.9** | 272.9 | 14.37 | 170.7 | 2.91 | 50% / 300W |
| **11,000** | cold | 10,998 | **526.3** | **20,895.7** | 507.5 | 15.07 | 138.4 | 2.46 | 47% / 299W |
| **11,000** | warm | 10,998 | **519.6** | **21,166.4** | 499.6 | 14.66 | 142.1 | 2.46 | 49% / 292W |
| **16,000** | cold | 15,997 | **783.1** | **20,428.4** | 755.8 | 14.68 | 131.8 | 2.29 | 40% / 299W |
| **16,000** | warm | 15,997 | **780.9** | **20,484.9** | 747.3 | 14.76 | 131.1 | 2.29 | 48% / 308W |
| **31,000** | cold | 30,992 | **1,676.6** | **18,484.8** | 1,618.4 | 15.66 | 115.9 | 2.07 | 51% / 317W |
| **31,000** | warm | 30,992 | **1,698.2** | **18,249.6** | 1,603.9 | 14.73 | 122.8 | 2.07 | 50% / 320W |
| **131,000** | cold | 130,978 | **8,909.4** | **14,701.0** | 8,787.6 | 15.21 | 119.5 | 2.13 | 50% / 317W |
| **131,000** | warm | 130,978 | **8,836.1** | **14,823.0** | 8,731.0 | 14.56 | 143.1 | 2.77 | 51% / 319W |
| **250,000** | cold | 249,958 | **19,188.3** | **13,026.6** | 19,022.2 | 15.23 | 99.8 | 1.83 | 50% / 310W |
| **250,000** | warm | 249,958 | **19,129.8** | **13,066.4** | 18,937.1 | 15.20 | 99.8 | 1.83 | 50% / 311W |
| **500,000** | cold | 499,915 | **42,138.3** | **11,863.7** | 41,873.7 | 17.79 | 119.9 | 2.38 | 50% / 306W |

#### Test B — TRUE Sustained Multi-Wave Continuous Benchmark (`P ~ 330, G = 128`, 3 Full Waves)

| Tier (Total Reqs) | Eff / Peak (Central 70%) | Steady Agg Decode (tok/s) | Old Sustained Log | E2E (tok/s) | Per-Stream (tok/s) | AL | API TTFT P50 (ms) | API ITL P50 (ms) | Daemon `drf`/`ver`/`cmt`/`ovh` (ms) | Errors | `pg_free` | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **C=16 (48 reqs)** | 13.69/16 (**14.66/16**) | **820.4** | 860–951 tok/s | **836.7** | **62.8** | 2.25 | 247.6 | 32.2 | `1.62` / `29.48` / `0.63` / `4.54` | 0 | `3072/3072` | **48/48** |
| **C=32 (96 reqs)** | 28.12/32 (**29.51/32**) | **1,133.8** | 1,110–1,261 tok/s | **1,173.1** | **43.4** | 2.25 | 317.2 | 45.0 | `2.33` / `41.05` / `1.23` / `7.50` | 0 | `3072/3072` | **96/96** |
| **C=64 (192 reqs)** | 55.61/64 (**58.87/64**) | **1,586.0** | 1,347–1,545 tok/s | **1,605.3** | **29.9** | 1.67 | 447.0 | 47.5 | `2.42` / `42.09` / `2.23` / `9.96` | 0 | `3072/3072` | **192/192** |

#### Test C — Quality Sanity Check + Live `511K` Needle Recall

| Case | Check | TTFT (ms) | Decode (tok/s) | AL | Output Preview |
|---|---|---:|---:|---:|---|
| **math** | **PASS** | 50.6 | 391.0 | 5.78 | `## Cluster Computation\n\n**Given:**\n- 8 accelerators\n- 450 W per accelerator\n- 120 tokens/sec per accelera` |
| **code** | **PASS** | 45.3 | 417.5 | 6.11 | ````python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not interva` |
| **qa** | **PASS** | 47.3 | 135.2 | 2.00 | `Paged KV caching stores key-value tensors in fixed-size, non-contiguous physical blocks, so each sequence's KV` |
| **511K Needle (511,111 toks)** | **PASS** | **49,438.9** (10,338.2 tok/s) | **163.1** (ver=16.94ms) | 3.07 | `Based on the archival specification provided:\n\n**(1) Exact Audit Verification Code:**\nALPHA-7492-OMEGA\n\n*` |
