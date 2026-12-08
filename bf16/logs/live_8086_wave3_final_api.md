### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — Wave 3 Grand-Finale Live HTTP SSE API Verification

- **Health**: `{"status": "ok", "model": "Qwen4-35B-A3B", "ready": true, "model_name": "Qwen4-35B-A3B", "precision": "bf16", "spec_mode": "dflash2", "max_ctx": 524288, "kv_slots": 64, "kv_pages": 3072, "kv_page_size": 256, "kv_pool_tokens": 786432}`

#### Test A — Cold-Start (1st-Ever, ZERO Warmup) + Warm Real-Text Prefill Curve (`max_tokens=32`)

| Target | Pass | Prompt Tokens | True API TTFT (ms) | True API Prefill (tok/s) | Daemon `pf` (ms) | Daemon `ver` (ms) | Live SSE Decode (tok/s) | AL | AIP / Watts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1,000** | cold | 999 | **197.6** | **5,056.3** | 144.2 | 14.73 | 227.3 | 3.88 | 17% / 174W |
| **1,000** | warm | 999 | **96.4** | **10,360.8** | 86.4 | 14.04 | 243.2 | 3.88 | 30% / 197W |
| **6,000** | cold | 5,999 | **301.6** | **19,891.8** | 285.8 | 15.10 | 149.2 | 2.67 | 43% / 277W |
| **6,000** | warm | 5,999 | **292.6** | **20,502.6** | 277.3 | 14.64 | 153.6 | 2.67 | 43% / 272W |
| **11,000** | cold | 10,998 | **515.3** | **21,342.9** | 495.8 | 15.20 | 148.3 | 2.67 | 46% / 307W |
| **11,000** | warm | 10,998 | **543.3** | **20,241.9** | 490.6 | 14.66 | 153.5 | 2.67 | 50% / 316W |
| **16,000** | cold | 15,997 | **767.5** | **20,843.5** | 738.5 | 14.87 | 129.9 | 2.29 | 50% / 312W |
| **16,000** | warm | 15,997 | **762.3** | **20,986.1** | 733.2 | 14.82 | 130.1 | 2.29 | 47% / 309W |
| **21,000** | cold | 20,995 | **1,080.8** | **19,425.9** | 1,041.9 | 15.44 | 117.0 | 2.07 | 50% / 308W |
| **21,000** | warm | 20,995 | **1,070.2** | **19,618.4** | 1,032.9 | 14.88 | 121.2 | 2.07 | 52% / 320W |
| **31,000** | cold | 30,992 | **1,685.2** | **18,391.1** | 1,625.4 | 15.24 | 126.6 | 2.21 | 49% / 320W |
| **31,000** | warm | 30,992 | **1,657.5** | **18,697.5** | 1,609.5 | 14.93 | 129.3 | 2.21 | 50% / 324W |
| **131,000** | cold | 130,978 | **9,042.6** | **14,484.5** | 8,901.2 | 15.40 | 136.5 | 2.46 | 51% / 315W |
| **131,000** | warm | 130,978 | **8,934.0** | **14,660.6** | 8,825.9 | 14.75 | 131.4 | 2.29 | 51% / 315W |
| **250,000** | cold | 249,958 | **19,516.6** | **12,807.5** | 19,344.1 | 15.37 | 111.0 | 2.06 | 49% / 307W |
| **250,000** | warm | 249,958 | **19,482.6** | **12,829.8** | 19,286.4 | 15.43 | 118.2 | 2.13 | 50% / 306W |
| **500,000** | cold | 499,915 | **43,062.0** | **11,609.2** | 42,703.6 | 17.57 | 105.0 | 2.13 | 49% / 304W |

#### Test B — Sustained Continuous-Wave `C = 8` (`prompt ~ 360`, `max_tokens = 128`, 32 Reqs / 8 In-Flight)

| Metric | Grand-Finale Cold (1st) | Grand-Finale Warm (2nd) | Old `:8086` Baseline |
|---|---:|---:|---:|
| Eff / Peak Concurrency | 7.24 / 8 (70%: 7.56) | **7.31 / 8** (70%: **7.50**) | — |
| Agg Steady / E2E Decode | 520.6 / 524.0 tok/s | **518.0 / 546.6 tok/s** | — |
| Per-Stream Decode / AL | 76.6 tok/s (AL=2.22) | **77.1 tok/s** (AL=2.18) | — |
| API TTFT P50 / ITL P50 | 111.5 ms / 24.7 ms | **110.8 ms / 24.6 ms** | — |
| Daemon `pf` P50 (max) | 64.3 ms (243.3) | **94.5 ms** (240.8) | `105–419 ms` |
| Daemon `ver` P50 (max) | 22.82 ms (23.06) | **22.70 ms** (22.94) | `29–46 ms` |
| Daemon `ovh` P50 (max) | 5.00 ms (8.32) | **4.53 ms** (8.27) | `18–30 ms` |
| Pass / `pg_free` | **32/32** / `3072/3072` | **32/32** / `3072/3072` | — |

#### Test C — High-Concurrency Smoke (`C = 16`, `C = 32`, `C = 64`)

| Test | Eff / Peak | Agg Steady (tok/s) | E2E (tok/s) | Per-Stream (tok/s) | ITL P50 (ms) | Daemon `pf` / `ver` / `ovh` (ms) | Errors | `pg_free` | Pass |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **C=16 general (128)** | 12.95 / 16 | **1078.5** | **777.7** | 65.1 | 30.6 | `207.6` / `27.86` / `0.04` | 0 | `3072/3072` | **16/16** |
| **C=32 general (64)** | 22.28 / 32 | **1714.4** | **882.3** | 43.7 | 44.3 | `433.9` / `45.83` / `0.12` | 0 | `3072/3072` | **32/32** |
| **C=32 json (64)** | 19.52 / 32 | **3185.6** | **1123.9** | 71.2 | 39.0 | `343.4` / `33.94` / `18.37` | 0 | `3072/3072` | **32/32** |
| **C=64 general (32)** | 33.68 / 64 | **2494.7** | **862.8** | 33.1 | 27.0 | `859.5` / `24.99` / `1.60` | 0 | `3072/3072` | **64/64** |

#### Test D — Quality Sanity Check + Live `500K` Needle Recall

| Case | Check | TTFT (ms) | Decode (tok/s) | AL | Output Preview |
|---|---|---:|---:|---:|---|
| **math** | **PASS** | 51.4 | 394.3 | 5.87 | `## Cluster Computation\n\n**Given:**\n- 8 accelerators\n- 450 W per accelerator\n- 120 tokens/sec per accelera` |
| **code** | **PASS** | 44.8 | 394.6 | 5.79 | ````python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    """Merge overl` |
| **qa** | **FAIL** | 48.3 | 130.0 | 1.94 | `Paged KV caching stores key-value tensors in fixed-size, non-contiguous physical blocks, so the GPU allocator ` |
| **500K Needle (511,111 toks)** | **PASS** | **51,721.0** (9,882.1 tok/s) | **171.8** (ver=16.71ms) | 3.23 | `Based on the archival specification provided:\n\n**(1) Audit Verification Code:**\nALPHA-7492-OMEGA\n\n**(2) E` |
