### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — True `C = 64` Dynamic Paged-KV Live Verification

- **Health**: `{"status": "ok", "model": "Qwen4-35B-A3B", "ready": true, "model_name": "Qwen4-35B-A3B", "precision": "bf16", "spec_mode": "dflash2", "max_ctx": 262144, "kv_slots": 64, "kv_pages": 3072, "kv_page_size": 256, "kv_pool_tokens": 786432}`

#### `C = 16` Full 6-Scenario + Sustained Multi-Wave

| Test | Eff / Peak Active | Agg Steady Decode (tok/s) | E2E Throughput (tok/s) | Per-Stream (tok/s) | Mean AL | TTFT P50 (ms) | ITL P50 (ms) | AIP / Watts | `/health` P50 | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **C=16 general** | 14.24 / 16 | **972.5** | **813.7** | 60.6 | 1.92 | 496.6 | 31.6 | 33% / 218W | 30.78 ms | 16/16 |
| **C=16 code** | 13.63 / 16 | **1252.7** | **1027.2** | 78.8 | 3.24 | 495.9 | 42.2 | 27% / 203W | 40.22 ms | 15/16 |
| **C=16 json** | 12.62 / 16 | **2440.4** | **1676.0** | 139.5 | 4.00 | 560.6 | 26.1 | 33% / 220W | 39.36 ms | 16/16 |
| **C=16 prose_qa** | 13.90 / 16 | **972.0** | **825.2** | 61.0 | 1.93 | 449.2 | 31.7 | 36% / 224W | 29.53 ms | 16/16 |
| **C=16 doc_qa** | 11.29 / 16 | **1329.2** | **610.2** | 61.1 | 2.96 | 1417.4 | 36.8 | 35% / 233W | 37.25 ms | 16/16 |
| **C=16 math_logic** | 13.28 / 16 | **1764.1** | **1327.9** | 109.5 | 3.35 | 476.7 | 31.0 | 34% / 218W | 21.29 ms | 16/16 |
| **C=16 mw(32) json** | 12.38 / 16 | **1790.2** | **1683.7** | 140.2 | 4.00 | 555.9 | 26.0 | 34% / 222W | 32.27 ms | 32/32 |
| **C=16 mw(32) general** | 14.38 / 16 | **772.3** | **738.4** | 52.9 | 1.92 | 146.1 | 32.7 | 31% / 217W | 28.03 ms | 32/32 |

#### `C = 32` Concurrent (`K = 4` Batched DFlash2)

| Test | Eff / Peak Active | Agg Steady Decode (tok/s) | E2E Throughput (tok/s) | Per-Stream (tok/s) | Mean AL | TTFT P50 (ms) | ITL P50 (ms) | AIP / Watts | `/health` P50 | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **C=32 json** | 24.84 / 32 | **3244.5** | **1973.5** | 87.0 | 4.00 | 1027.1 | 39.4 | 30% / 220W | 43.49 ms | 32/32 |
| **C=32 general** | 27.69 / 32 | **1379.2** | **1128.0** | 41.6 | 1.92 | 502.7 | 44.8 | 37% / 229W | 49.94 ms | 32/32 |

#### `C = 64` Concurrent (Adaptive `K = 1` Paged Decode)

| Test | Eff / Peak Active | Agg Steady Decode (tok/s) | E2E Throughput (tok/s) | Per-Stream (tok/s) | Mean AL | TTFT P50 (ms) | ITL P50 (ms) | AIP / Watts | `/health` P50 | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **C=64 general** | 48.74 / 64 | **2189.3** | **1467.8** | 32.0 | 1.00 | 1673.0 | 30.0 | 34% / 223W | 43.10 ms | 64/64 |
| **C=64 json** | 46.22 / 64 | **2811.3** | **1412.6** | 32.7 | 1.00 | 1501.3 | 22.7 | 34% / 228W | 34.27 ms | 64/64 |

#### `C = 8` Zero-Regression Check

| Test | Eff / Peak Active | Agg Steady Decode (tok/s) | E2E Throughput (tok/s) | Per-Stream (tok/s) | Mean AL | TTFT P50 (ms) | ITL P50 (ms) | AIP / Watts | `/health` P50 | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **C=8 general** | 7.33 / 8 | **684.0** | **554.6** | 84.5 | 1.98 | 274.0 | 23.1 | 33% / 211W | 21.44 ms | 8/8 |
| **C=8 json** | 6.57 / 8 | **1589.3** | **1098.4** | 194.1 | 4.00 | 408.3 | 20.1 | 30% / 206W | 17.61 ms | 8/8 |
| **C=8 doc_qa** | 5.81 / 8 | **922.2** | **475.6** | 95.1 | 3.02 | 782.2 | 26.3 | 34% / 225W | 24.11 ms | 8/8 |

#### `C = 1` Zero-Regression & `200K` Needle Recall

| Test | Prompt | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | AL | Check |
|---|---:|---:|---:|---:|---:|---|
| **Structured JSON (C=1)** | 370 | 69.7 | **5,307.7** | **508.4** | 8.00 | **PASS** |
| **Python Code (C=1)** | 86 | 56.6 | **1,520.0** | **265.4** | 4.00 | **PASS** |
| **Math & Logic (C=1)** | 97 | 56.1 | **1,728.7** | **311.5** | 4.64 | **PASS** |
| **8K Prefill + Needle (C=1)** | 7,695 | 486.5 | **15,817.4** | **191.8** | 3.36 | **PASS** |
| **200K Needle Recall (C=1)** | 199,627 | 24,794.2 | **8,051.4** | **187.7** | 3.44 | **PASS** |
