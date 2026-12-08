### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — Wave 3 Live HTTP SSE API Verification

- **Health**: `{"status": "ok", "model": "Qwen4-35B-A3B", "ready": true, "model_name": "Qwen4-35B-A3B", "precision": "bf16", "spec_mode": "dflash2", "max_ctx": 524288, "kv_slots": 64, "kv_pages": 3072, "kv_page_size": 256, "kv_pool_tokens": 786432}`

#### Test A — Cold-Start (1st-Ever, ZERO Warmup) + Warm Real-Text Prefill Curve (`max_tokens=32`)

| Target | Pass | Prompt Tokens | True API TTFT (ms) | True API Prefill (tok/s) | Daemon `pf` (ms) | Daemon `ver` (ms) | Live SSE Decode (tok/s) | AL | AIP / Watts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1,000** | cold | 999 | **329.7** | **3,030.3** | 276.7 | 24.37 | 145.9 | 3.88 | 11% / 144W |
| **1,000** | warm | 999 | **91.6** | **10,903.5** | 82.2 | 13.56 | 253.7 | 3.88 | 39% / 237W |
| **6,000** | cold | 5,999 | **332.9** | **18,019.3** | 315.0 | 21.30 | 119.9 | 2.91 | 40% / 249W |
| **6,000** | warm | 5,999 | **289.9** | **20,694.2** | 275.9 | 14.47 | 169.4 | 2.91 | 48% / 291W |
| **11,000** | cold | 10,998 | **546.1** | **20,138.7** | 527.4 | 22.37 | 156.8 | 4.12 | 47% / 278W |
| **11,000** | warm | 10,998 | **510.5** | **21,545.1** | 487.7 | 19.91 | 61.6 | 1.33 | 40% / 294W |
| **16,000** | cold | 15,997 | **805.4** | **19,862.5** | 771.8 | 19.58 | 177.2 | 3.88 | 47% / 308W |
| **16,000** | warm | 15,997 | **762.0** | **20,994.5** | 730.5 | 19.94 | 93.6 | 2.33 | 42% / 296W |
| **21,000** | cold | 20,995 | **1,103.6** | **19,024.6** | 1,062.7 | 18.72 | 92.9 | 2.06 | 50% / 307W |
| **21,000** | warm | 20,995 | **1,079.8** | **19,443.6** | 1,039.6 | 17.17 | 100.5 | 2.00 | 50% / 305W |
| **31,000** | cold | 30,992 | **1,702.5** | **18,203.5** | 1,646.8 | 16.67 | 97.1 | 2.00 | 52% / 319W |
| **31,000** | warm | 30,992 | **1,689.9** | **18,340.1** | 1,635.8 | 20.27 | 138.0 | 3.20 | 51% / 315W |
| **131,000** | cold | 130,978 | **10,363.1** | **12,638.8** | 10,226.3 | 19.38 | 131.1 | 2.91 | 44% / 289W |
| **131,000** | warm | 130,978 | **9,187.1** | **14,256.7** | 9,082.7 | 18.84 | 134.2 | 3.27 | 52% / 315W |
| **500,000** | cold | 499,915 | **42,922.5** | **11,646.9** | 42,555.4 | 20.26 | 153.7 | 3.67 | 49% / 302W |

#### Test B — Sustained Continuous-Wave `C = 8` (`prompt ~ 326`, `max_tokens = 128`, 32 Reqs / 8 In-Flight)

| Metric | Wave 3 Measured | Previous `:8086` Baseline |
|---|---:|---:|
| Effective / Peak Concurrency | **7.34 / 8** (central 70%: **7.66 / 8**) | — |
| Aggregate Steady Decode | **318.6 tok/s** (E2E: **314.8 tok/s**) | — |
| Per-Stream Decode / AL | **44.8 tok/s** (AL=2.25) | — |
| API TTFT P50 / ITL P50 | **113.1 ms** / **46.2 ms** | — |
| Daemon `pf` P50 (max) | **65.8 ms** (417.6 ms) | `105–419 ms` |
| Daemon `ver` P50 (max) | **41.86 ms** (51.90 ms) | `29–46 ms` |
| Daemon `ovh` P50 (max) | **6.10 ms** (10.35 ms) | `18–30 ms` |
| Pass / `pg_free` | **32/32** / `3072/3072` | — |

#### Test C — High-Concurrency Smoke (`C = 16` @ 64 tok + `C = 64` @ 32 tok)

| Test | Eff / Peak | Agg Steady (tok/s) | E2E (tok/s) | Per-Stream (tok/s) | ITL P50 (ms) | Daemon `pf` / `ver` / `ovh` (ms) | Errors | `pg_free` | Pass |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **C=16 general (64)** | 12.55 / 16 | **457.5** | **290.0** | 25.8 | 85.8 | `463.5` / `83.59` / `0.09` | 0 | `3072/3072` | **16/16** |
| **C=64 general (32)** | 37.51 / 64 | **1715.6** | **742.1** | 22.7 | 42.8 | `949.9` / `36.60` / `5.91` | 0 | `3072/3072` | **64/64** |

#### Test D — Quality Sanity Check (Math / Python Code / Technical QA)

| Case | Check | TTFT (ms) | Decode (tok/s) | AL | Output Preview |
|---|---|---:|---:|---:|---|
| **math** | **FAIL** | 45.6 | 384.6 | 5.62 | `## Cluster Computation\n\n**Given:**\n- 8 accelerators\n- 450 W per accelerator\n- 120 tokens/sec per accelera` |
| **code** | **PASS** | 44.4 | 436.3 | 6.37 | ````python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not interva` |
| **qa** | **PASS** | 47.0 | 138.6 | 2.06 | `Paged KV caching stores key-value tensors in fixed-size, non-contiguous physical blocks, so each sequence's KV` |
