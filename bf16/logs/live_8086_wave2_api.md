### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — Wave 2 `512K` (`BF16_PURE` Exact) True Live HTTP SSE API Verification

- **Health**: `{"status": "ok", "model": "Qwen4-35B-A3B", "ready": true, "model_name": "Qwen4-35B-A3B", "precision": "bf16", "spec_mode": "dflash2", "max_ctx": 524288, "kv_slots": 64, "kv_pages": 3072, "kv_page_size": 256, "kv_pool_tokens": 786432}`

#### 1. Diverse Real-Prose (`real_corpus_131k` UTF-8) Live HTTP SSE Prefill & Decode (`8K .. 500K`)

| Target | API Prompt Tokens | POST Body | True API TTFT (ms) | True API Prefill (tok/s) | Engine TTFT (ms) | HTTP+Tok Ovh (ms) | Live SSE Decode (tok/s) | Mean AL | AIP / Watts | Coherent |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **8,192** | 8,191 | 0.03 MB | **399.0** | **20,527.9** | 380.9 | 18.2 | **109.9** | 2.17 | 35% / 244W | **PASS** |
| **32,768** | 32,759 | 0.11 MB | **2,112.3** | **15,508.6** | 2,076.8 | 35.6 | **119.9** | 2.67 | 43% / 279W | **PASS** |
| **131,072** | 131,050 | 0.39 MB | **10,391.3** | **12,611.6** | 10,297.7 | 93.5 | **112.4** | 2.42 | 43% / 284W | **PASS** |
| **250,000** | 249,958 | 0.75 MB | **20,906.0** | **11,956.3** | 20,735.8 | 170.1 | **104.2** | 2.25 | 46% / 292W | **PASS** |
| **500,000** | 499,915 | 1.50 MB | **45,611.9** | **10,960.2** | 45,316.6 | 295.3 | **132.7** | 3.20 | 47% / 291W | **PASS** |

#### 2. `50%`-Depth Needle Recall (`ALPHA-7492-OMEGA`) Live HTTP SSE Sweep (`8K .. 500K`)

| Target | API Prompt Tokens | POST Body | True API TTFT (ms) | True API Prefill (tok/s) | Engine TTFT (ms) | HTTP+Tok Ovh (ms) | Live SSE Decode (tok/s) | Mean AL | AIP / Watts | Needle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **8,192** | 8,334 | 0.03 MB | **458.1** | **18,191.6** | 443.9 | 14.2 | **181.0** | 3.80 | 37% / 246W | **PASS** |
| **131,072** | 134,006 | 0.40 MB | **11,729.0** | **11,425.2** | 11,654.1 | 75.0 | **151.9** | 3.13 | 47% / 291W | **PASS** |
| **250,000** | 255,535 | 0.75 MB | **25,206.9** | **10,137.5** | 25,077.3 | 129.6 | **165.3** | 3.56 | 46% / 283W | **PASS** |
| **500,000** | 511,111 | 1.51 MB | **56,552.3** | **9,037.8** | 56,298.0 | 254.3 | **170.0** | 3.71 | 44% / 275W | **PASS** |

#### 3. Live `C = 1 / 16 / 32 / 64` Zero-Regression Sanity Check

| Test | Prompt / Eff-Peak | Agg Steady (tok/s) | E2E (tok/s) | Per-Stream (tok/s) | Mean AL | TTFT P50 (ms) | ITL P50 (ms) | AIP / Watts | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **C=1 JSON** | pt=370 (1/1) | **492.6** | — | 492.6 | 8.00 | 195.8 | — | 22% / 172W | **PASS** |
| **C=1 Math** | pt=97 (1/1) | **307.1** | — | 307.1 | 5.46 | 108.7 | — | 23% / 180W | **PASS** |
| **C=16 json** | 10.70 / 16 | **2435.7** | **1163.4** | 126.8 | 4.00 | 633.4 | 25.7 | 30% / 206W | **16/16** |
| **C=16 general** | 13.42 / 16 | **520.4** | **383.5** | 30.9 | 2.04 | 443.4 | 68.6 | 12% / 153W | **16/16** |
| **C=32 json** | 21.78 / 32 | **3209.6** | **1421.5** | 77.4 | 4.00 | 969.6 | 39.0 | 31% / 207W | **32/32** |
| **C=64 general** | 51.42 / 64 | **1373.5** | **980.0** | 20.3 | 1.00 | 1528.3 | 50.9 | 17% / 178W | **64/64** |
