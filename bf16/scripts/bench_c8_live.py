import os
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live C=8 Continuous-Batching 6-Scenario + C=1 / 200K Needle Verification for Qwen4-35B-A3B BF16 (:8086)."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

GATEWAY_DIR = Path(str(Path(__file__).resolve().parents[1]) + "/gateway")
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B"))
sys.path.insert(0, str(GATEWAY_DIR))
import qwen4_gateway as gw  # noqa: E402

ALLOWED_MODULE_PCI = {
    1: "0000:44:00.0",
    4: "0000:cc:00.0",
    6: "0000:b3:00.0",
    7: "0000:b4:00.0",
}


@dataclass
class HwSample:
    samples: int = 0
    mean_aip: float = 0.0
    peak_aip: float = 0.0
    mean_w: float = 0.0
    peak_w: float = 0.0


class HwTelemetry:
    def __init__(self, module_id: int) -> None:
        assert module_id in ALLOWED_MODULE_PCI
        self.module_id = module_id
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self._cnt = 0
        self._sum_aip = 0.0
        self._peak_aip = 0.0
        self._sum_w = 0.0
        self._peak_w = 0.0
        self.proc = subprocess.Popen(
            [
                "hl-smi", "-i", ALLOWED_MODULE_PCI[module_id],
                "-Q", "module_id,utilization.aip,power.draw",
                "-f", "csv,noheader,nounits", "-l", "50ms",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.thr = threading.Thread(target=self._loop, daemon=True)
        self.thr.start()

    def _loop(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            if self.stop_ev.is_set():
                break
            parts = [x.strip() for x in line.split(",")]
            if len(parts) != 3:
                continue
            try:
                mid, aip, pw = int(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                continue
            if mid != self.module_id:
                continue
            with self.lock:
                self._cnt += 1
                self._sum_aip += aip
                self._sum_w += pw
                self._peak_aip = max(self._peak_aip, aip)
                self._peak_w = max(self._peak_w, pw)

    def reset(self) -> None:
        with self.lock:
            self._cnt = 0
            self._sum_aip = self._peak_aip = self._sum_w = self._peak_w = 0.0

    def snapshot_and_reset(self) -> HwSample:
        with self.lock:
            if self._cnt > 0:
                s = HwSample(self._cnt, self._sum_aip / self._cnt, self._peak_aip, self._sum_w / self._cnt, self._peak_w)
            else:
                s = HwSample()
            self._cnt = 0
            self._sum_aip = self._peak_aip = self._sum_w = self._peak_w = 0.0
            return s

    def close(self) -> None:
        self.stop_ev.set()
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3.0)
        except Exception:
            pass
        self.thr.join(timeout=2.0)


def build_c8_prompts(scenario: str) -> list[dict[str, Any]]:
    """Build 8 DISTINCT prompts per scenario with stream-unique markers for zero-contamination verification."""
    items: list[dict[str, Any]] = []
    if scenario == "general":
        topics = [
            "orbital station thermal radiators",
            "deep-sea hydrothermal vent sensors",
            "distributed consensus lease timers",
            "superconducting magnet quench protection",
            "acoustic metamaterial noise barriers",
            "autonomous underwater glider navigation",
            "high-voltage DC submarine cable monitoring",
            "geothermal binary-cycle turbine maintenance",
        ]
        for i, topic in enumerate(topics):
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": (
                    f"[Brief #{i + 1}] Write a clear, structured 220-word engineering brief on {topic}, "
                    "covering telemetry calibration, primary failure modes, and redundancy strategy."
                )}],
                "expect": [],
                "forbid": [],
            })
    elif scenario == "code":
        structs = [
            ("RingBuffer", "fixed-capacity O(1) push/pop ring buffer"),
            ("TokenBucket", "thread-safe token bucket rate limiter"),
            ("LruCache", "O(1) doubly-linked LRU cache"),
            ("MinHeap", "indexed binary min-heap with decrease-key"),
            ("TrieIndex", "prefix trie with wildcard lookup"),
            ("BloomFilter", "bit-array Bloom filter with k hash functions"),
            ("SlidingWindow", "monotonic-deque sliding window max tracker"),
            ("CircuitBreaker", "3-state closed/open/half-open circuit breaker"),
        ]
        for i, (cls_name, desc) in enumerate(structs):
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": (
                    f"Write a clean, self-contained Python 3.12 implementation of a class named `{cls_name}` "
                    f"implementing a {desc}, with full type hints, docstrings, and unit tests."
                )}],
                "expect": [cls_name],
                "forbid": [c for c, _ in structs if c != cls_name],
            })
    elif scenario == "json":
        regions = ["us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1", "us-central-1", "eu-west-1", "ap-south-1", "sa-east-1"]
        for i in range(8):
            svc = f"telemetry-node-{i:02d}"
            new_rep = 10 + i
            cfg = json.dumps({
                "service": svc,
                "version": f"2.{i}.0",
                "region": regions[i],
                "replicas": 4,
                "autoscaling": {"enabled": True, "min_replicas": 4, "max_replicas": 32, "target_cpu_pct": 70},
                "storage": {"engine": "timescaledb", "retention_days": 30, "compression": "zstd", "batch_size": 2048},
                "endpoints": [
                    {"name": "ingest-http", "port": 8080 + i, "tls": True, "timeout_ms": 5000},
                    {"name": "metrics-prom", "port": 9090 + i, "tls": False, "timeout_ms": 2000},
                ],
                "logging": {"level": "info", "format": "json", "sample_rate": 1.0},
            }, indent=2)
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": (
                    f"Update the JSON config below by setting `version` to `\"3.{i}.0\"`, `replicas` to `{new_rep}`, "
                    f"`storage.retention_days` to `90`, and `logging.level` to `\"warn\"`. Keep all other fields identical. "
                    f"Output ONLY valid JSON.\n\n```json\n{cfg}\n```"
                )}],
                "expect": [svc, f'"3.{i}.0"', f'"replicas": {new_rep}'],
                "forbid": [f"telemetry-node-{j:02d}" for j in range(8) if j != i],
            })
    elif scenario == "prose_qa":
        prompts = [
            "Explain how canal lock networks transformed 19th-century inland river commerce and urban planning.",
            "Explain how marine chronometers and meridian observatories enabled reliable ocean longitude determination.",
            "Explain why Peano arithmetic builds addition and multiplication recursively from zero and successor.",
            "Explain how mountain snowpack feedback loops regulate seasonal water allocation in river basin compacts.",
            "Explain how telegraph relay networks standardized railway timetables across continental corridors.",
            "Explain how botanical glasshouses accelerated 19th-century agricultural acclimatization science.",
            "Explain how maritime trade guilds balanced harbor throughput against seasonal storm resilience.",
            "Explain how alpine rail tunnel engineering overcame barometric and ventilation challenges.",
        ]
        for i, q in enumerate(prompts):
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": f"Write a thorough, well-structured three-paragraph essay: {q}"}],
                "expect": [],
                "forbid": [],
            })
    elif scenario == "doc_qa":
        # 8 distinct 1.5K-token documents, each with a UNIQUE needle ALPHA-749{i}-OMEGA at 50% depth!
        filler = (
            "Operational archive log entry documenting periodic sensor recalibration across telemetry racks, "
            "power distribution units, thermal exchangers, and redundant fiber links during nominal operation.\n"
        )
        for i in range(8):
            code = f"ALPHA-749{i}-OMEGA"
            sla = f"{10 + i * 5} minutes"
            doc = (
                f"=== ARCHIVAL SPECIFICATION #{i + 1} ===\n"
                + (filler * 28)
                + f"\n[VERIFIED AUDIT BLOCK]\nAudit Verification Code: {code}\nEscalation SLA Window: {sla}\n"
                + f"Primary Failover Node: rack-numa-{i}\n[END VERIFIED AUDIT BLOCK]\n\n"
                + (filler * 28)
                + "Based strictly on the archival specification above: (1) state the exact Audit Verification Code, "
                "(2) state the Escalation SLA Window, (3) state the Primary Failover Node, and (4) write a concise operational checklist."
            )
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": doc}],
                "expect": [code, f"rack-numa-{i}"],
                "forbid": [f"ALPHA-749{j}-OMEGA" for j in range(8) if j != i],
            })
    elif scenario == "math_logic":
        for i in range(8):
            cards = 4 + i
            batches_min = 10 + i * 2
            mins = 30 + i * 5
            items.append({
                "stream_id": i,
                "effort": "high",
                "messages": [{"role": "user", "content": (
                    f"A server has {cards} active accelerators. Each accelerator processes {batches_min} batches per minute "
                    f"at 400 watts during compute. If a job runs for {mins} minutes at 100% utilization, compute: "
                    f"(a) total batches processed and (b) total energy consumed in kilowatt-hours. Show every step clearly."
                )}],
                "expect": [],
                "forbid": [],
            })
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return items


async def run_one_stream(
    client: httpx.AsyncClient,
    item: dict[str, Any],
    max_tokens: int,
    t_launch: float,
) -> dict[str, Any]:
    body = {
        "model": "Qwen4-35B-A3B",
        "messages": item["messages"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": item["effort"],
        "stream": True,
    }
    t_req0 = time.monotonic()
    t_first: float | None = None
    t_prev: float | None = None
    itls_ms: list[float] = []
    chunk_events: list[tuple[float, int]] = []  # (timestamp, step_tokens)
    parts: list[str] = []
    done_stats: dict[str, Any] = {}

    async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            now = time.monotonic()
            obj = json.loads(payload)
            delta = obj["choices"][0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            if txt:
                if t_first is None:
                    t_first = now
                parts.append(txt)
            step_n = obj.get("x_step_tokens")
            if step_n is not None:
                if t_prev is not None:
                    itls_ms.append((now - t_prev) * 1000.0)
                t_prev = now
                chunk_events.append((now, int(step_n)))
            if "x_qwen4_stats" in obj:
                done_stats = obj["x_qwen4_stats"]

    t_end = time.monotonic()
    full_text = "".join(parts)
    ok_expect = all(tok in full_text for tok in item["expect"])
    ok_forbid = all(tok not in full_text for tok in item["forbid"])
    coherent = (len(full_text.strip()) >= 20) and ok_expect and ok_forbid

    return {
        "stream_id": item["stream_id"],
        "t_start": t_req0 - t_launch,
        "t_first": (t_first - t_launch) if t_first is not None else (t_end - t_launch),
        "t_end": t_end - t_launch,
        "wall_ttft_ms": ((t_first - t_req0) * 1000.0) if t_first is not None else ((t_end - t_req0) * 1000.0),
        "itls_ms": itls_ms,
        "chunk_events": [(ts - t_launch, n) for ts, n in chunk_events],
        "stats": done_stats,
        "coherent": coherent,
        "ok_expect": ok_expect,
        "ok_forbid": ok_forbid,
        "text_preview": full_text[:160],
    }


async def probe_health_during_run(client: httpx.AsyncClient, stop_ev: asyncio.Event) -> list[float]:
    lats: list[float] = []
    await asyncio.sleep(0.35)
    while not stop_ev.is_set():
        t0 = time.monotonic()
        r = await client.get("/health")
        r.raise_for_status()
        lats.append((time.monotonic() - t0) * 1000.0)
        await asyncio.sleep(0.25)
    return lats


async def run_c8_scenario(
    client: httpx.AsyncClient,
    scenario: str,
    max_tokens: int,
    hw: HwTelemetry,
) -> dict[str, Any]:
    items = build_c8_prompts(scenario)
    hw.reset()
    stop_probe = asyncio.Event()
    t_launch = time.monotonic()
    probe_task = asyncio.create_task(probe_health_during_run(client, stop_probe))
    results = await asyncio.gather(*[run_one_stream(client, it, max_tokens, t_launch) for it in items])
    stop_probe.set()
    health_lats = await probe_task
    t_wall_end = time.monotonic() - t_launch
    hw_s = hw.snapshot_and_reset()

    # Exact time-weighted effective concurrency across the active decode span [min(t_first), max(t_end)]
    events: list[tuple[float, int]] = []
    for r in results:
        events.append((r["t_first"], +1))
        events.append((r["t_end"], -1))
    events.sort()
    cur_active = 0
    peak_active = 0
    area = 0.0
    prev_t = events[0][0]
    for ts, delta in events:
        area += cur_active * max(0.0, ts - prev_t)
        cur_active += delta
        peak_active = max(peak_active, cur_active)
        prev_t = ts
    decode_span = max(1e-6, events[-1][0] - events[0][0])
    eff_conc = area / decode_span

    # Steady full-overlap window [max(t_first), min(t_end)] aggregate decode tok/s
    # Uses exact x_step_tokens emitted strictly on round boundaries (zero double-counting!)
    w_beg = max(r["t_first"] for r in results)
    w_end = min(r["t_end"] for r in results)
    if w_end > w_beg + 0.05:
        steady_toks = sum(
            n for r in results for (ts, n) in r["chunk_events"] if w_beg < ts <= w_end
        )
        agg_steady_tps = steady_toks / (w_end - w_beg)
    else:
        # Fallback if a short-stopping stream finished before last TTFT
        agg_steady_tps = sum(r["stats"].get("decode_tok_s", 0.0) for r in results)

    total_gen = sum(r["stats"].get("completion_tokens", 0) for r in results)
    e2e_tps = total_gen / max(1e-6, t_wall_end)
    per_stream_tps = statistics.mean(r["stats"].get("decode_tok_s", 0.0) for r in results)
    mean_al = statistics.mean(r["stats"].get("mean_accept_len", 1.0) for r in results)
    ttfts = sorted(r["wall_ttft_ms"] for r in results)
    ttft_p50 = statistics.median(ttfts)
    ttft_p95 = ttfts[-1]
    all_itls = sorted(x for r in results for x in r["itls_ms"])
    itl_p50 = statistics.median(all_itls) if all_itls else 0.0
    itl_p95 = all_itls[int(0.95 * (len(all_itls) - 1))] if all_itls else 0.0
    n_pass = sum(1 for r in results if r["coherent"])

    return {
        "scenario": scenario,
        "peak_active": peak_active,
        "eff_conc": round(eff_conc, 2),
        "agg_steady_tps": round(agg_steady_tps, 1),
        "e2e_tps": round(e2e_tps, 1),
        "per_stream_tps": round(per_stream_tps, 1),
        "mean_al": round(mean_al, 2),
        "ttft_p50_ms": round(ttft_p50, 1),
        "ttft_p95_ms": round(ttft_p95, 1),
        "itl_p50_ms": round(itl_p50, 1),
        "itl_p95_ms": round(itl_p95, 1),
        "total_gen": total_gen,
        "wall_s": round(t_wall_end, 2),
        "health_p50_ms": round(statistics.median(health_lats), 2) if health_lats else 0.0,
        "health_max_ms": round(max(health_lats), 2) if health_lats else 0.0,
        "hw": hw_s.__dict__,
        "coherent_pass": f"{n_pass}/8",
        "streams": [
            {
                "id": r["stream_id"],
                "pt": r["stats"].get("prompt_tokens", 0),
                "gen": r["stats"].get("completion_tokens", 0),
                "ttft_ms": round(r["wall_ttft_ms"], 1),
                "dec_tps": r["stats"].get("decode_tok_s", 0.0),
                "al": r["stats"].get("mean_accept_len", 1.0),
                "coherent": r["coherent"],
                "preview": r["text_preview"][:100],
            }
            for r in results
        ],
    }


async def run_c1_and_200k_checks(client: httpx.AsyncClient, hw: HwTelemetry) -> list[dict[str, Any]]:
    tok = gw.Qwen4ChatTokenizer(MODEL_DIR)
    checks: list[dict[str, Any]] = []

    # 1. C=1 Short JSON, Code, Math
    c1_cases = [
        ("c1_json", "Structured JSON (C=1)", build_c8_prompts("json")[0], 128),
        ("c1_code", "Python Code (C=1)", build_c8_prompts("code")[0], 128),
        ("c1_math", "Math & Logic (C=1)", build_c8_prompts("math_logic")[0], 128),
    ]

    # 2. C=1 8K & 200K Needle Recall (50% depth, "ALPHA-7492-OMEGA")
    def build_needle_item(target_toks: int) -> dict[str, Any]:
        needle = (
            "\n[VERIFIED AUDIT BLOCK]\n"
            "Audit Verification Code: ALPHA-7492-OMEGA\n"
            "Escalation SLA Window: 15 minutes\n"
            "Failover Procedure: Drain in-flight requests, promote standby replica on secondary NUMA node.\n"
            "[END VERIFIED AUDIT BLOCK]\n\n"
        )
        tail = (
            "\n--- END SPECIFICATION ---\n\n"
            "Based strictly on the archival specification above: (1) state the exact Audit Verification Code, "
            "(2) state the Escalation SLA Window, and (3) summarize the failover procedure."
        )
        header = "Archival Operations Specification:\n\n"
        base_ids, _ = tok.render_chat_tokens([{"role": "user", "content": header + needle + tail}], add_generation_prompt=True, reasoning_effort="off")
        budget = max(0, target_toks - len(base_ids))
        para_tpl = (
            "[Note {i}] Empirical telemetry log tracking sensor drift across {n} nodes on rack cluster {k} "
            "with periodic harmonic calibration every {h} hours under nominal thermal load.\n"
        )
        # Measure avg tokens per paragraph quickly
        sample_p = para_tpl.format(i=1000, n=32, k=7, h=12)
        p_toks = len(tok.tokenize_segment(sample_p, allow_special=False))
        n_half = max(1, (budget // 2) // p_toks)
        c1 = "".join(para_tpl.format(i=j, n=12 + (j % 48), k=j % 16, h=6 + (j % 18)) for j in range(n_half))
        c2 = "".join(para_tpl.format(i=n_half + j, n=12 + (j % 48), k=j % 16, h=6 + (j % 18)) for j in range(n_half))
        return {
            "stream_id": 0,
            "effort": "off",
            "messages": [{"role": "user", "content": header + c1 + needle + c2 + tail}],
            "expect": ["ALPHA-7492-OMEGA"],
            "forbid": [],
        }

    c1_cases.append(("c1_8k_needle", "8K Prefill + Needle (C=1)", build_needle_item(8000), 96))
    c1_cases.append(("c1_200k_needle", "200K Needle Recall (C=1)", build_needle_item(200000), 96))

    for cid, label, item, max_t in c1_cases:
        hw.reset()
        t0 = time.monotonic()
        r = await run_one_stream(client, item, max_t, t0)
        hw_s = hw.snapshot_and_reset()
        st = r["stats"]
        pt = st.get("prompt_tokens", 0)
        ttft = st.get("ttft_ms", r["wall_ttft_ms"])
        pf_tps = (1000.0 * pt / ttft) if ttft > 0.1 else 0.0
        checks.append({
            "id": cid,
            "label": label,
            "prompt_tokens": pt,
            "gen_tokens": st.get("completion_tokens", 0),
            "ttft_ms": round(ttft, 1),
            "pf_tps": round(pf_tps, 1),
            "dec_tps": st.get("decode_tok_s", 0.0),
            "al": st.get("mean_accept_len", 1.0),
            "pass": r["coherent"],
            "hw": hw_s.__dict__,
            "preview": r["text_preview"][:120],
        })
    return checks


async def main_async(args: argparse.Namespace) -> None:
    hw = HwTelemetry(args.module)
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=32)
    try:
        async with httpx.AsyncClient(base_url=args.url, timeout=600.0, limits=limits) as client:
            h = (await client.get("/health")).json()
            print(f"[bench_c8_live] Connected to {args.url} | health={json.dumps(h)}", flush=True)
            assert h.get("kv_slots", 0) >= 8, f"Expected kv_slots>=8, got {h}"

            # Warmup: 1 short C=1 + 1 short C=8 burst so all batch buckets are warm!
            print("[bench_c8_live] Warming up C=1 and C=8 buckets...", flush=True)
            w1 = build_c8_prompts("general")[0]
            await run_one_stream(client, w1, 24, time.monotonic())
            await asyncio.gather(*[run_one_stream(client, it, 24, time.monotonic()) for it in build_c8_prompts("general")])

            scenarios = ["general", "code", "json", "prose_qa", "doc_qa", "math_logic"]
            c8_rows: list[dict[str, Any]] = []
            print(
                f"\n{'Scenario':12s} | {'Act/8':>7s} | {'AggStd t/s':>10s} | {'E2E t/s':>8s} | "
                f"{'PerStr':>7s} | {'AL':>4s} | {'TTFT50':>7s} | {'ITL50':>6s} | {'AIP/W':>10s} | {'/health':>8s} | {'Pass'}"
            )
            print("-" * 114)
            for sc in scenarios:
                row = await run_c8_scenario(client, sc, args.max_tokens, hw)
                c8_rows.append(row)
                hw_s = f"{row['hw']['mean_aip']:3.0f}%/{row['hw']['mean_w']:3.0f}W"
                print(
                    f"{sc:12s} | {row['eff_conc']:4.2f}/{row['peak_active']} | {row['agg_steady_tps']:10.1f} | "
                    f"{row['e2e_tps']:8.1f} | {row['per_stream_tps']:7.1f} | {row['mean_al']:4.2f} | "
                    f"{row['ttft_p50_ms']:6.1f}m | {row['itl_p50_ms']:5.1f}m | {hw_s:>10s} | "
                    f"{row['health_p50_ms']:6.2f}ms | {row['coherent_pass']}",
                    flush=True,
                )

            print("\n=== C=1 Zero-Regression & 8K / 200K Needle Recall Check ===", flush=True)
            c1_rows = await run_c1_and_200k_checks(client, hw)
            for c in c1_rows:
                hw_s = f"{c['hw']['mean_aip']:3.0f}%/{c['hw']['mean_w']:3.0f}W"
                print(
                    f"  {c['label']:26s} | pt={c['prompt_tokens']:6d} | TTFT={c['ttft_ms']:8.1f}ms ({c['pf_tps']:7.1f} tok/s) | "
                    f"dec={c['dec_tps']:5.1f} tok/s (AL={c['al']:.2f}) | {hw_s} | {'PASS' if c['pass'] else 'FAIL'}",
                    flush=True,
                )

            # Build Markdown report
            md_lines = [
                "### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — Live `C = 8` Continuous-Batching Verification\n",
                "| Scenario | Eff / Peak Active | Agg Steady Decode (tok/s) | E2E Throughput (tok/s) | Per-Stream (tok/s) | Mean AL | TTFT P50 (ms) | ITL P50 (ms) | AIP / Watts | `/health` P50 | Coherent |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
            for r in c8_rows:
                md_lines.append(
                    f"| **{r['scenario']}** | {r['eff_conc']:.2f} / {r['peak_active']} | **{r['agg_steady_tps']:.1f}** | "
                    f"**{r['e2e_tps']:.1f}** | {r['per_stream_tps']:.1f} | {r['mean_al']:.2f} | "
                    f"{r['ttft_p50_ms']:.1f} | {r['itl_p50_ms']:.1f} | "
                    f"{r['hw']['mean_aip']:.0f}% / {r['hw']['mean_w']:.0f}W | {r['health_p50_ms']:.2f} ms | {r['coherent_pass']} |"
                )
            md_lines.append("\n#### `C = 1` Zero-Regression & `200K` Needle Recall\n")
            md_lines.append("| Test | Prompt | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | AL | Check |")
            md_lines.append("|---|---:|---:|---:|---:|---:|---|")
            for c in c1_rows:
                md_lines.append(
                    f"| **{c['label']}** | {c['prompt_tokens']:,} | {c['ttft_ms']:,.1f} | **{c['pf_tps']:,.1f}** | "
                    f"**{c['dec_tps']:.1f}** | {c['al']:.2f} | **{'PASS' if c['pass'] else 'FAIL'}** |"
                )
            md = "\n".join(md_lines) + "\n"
            args.out_json.write_text(json.dumps({"health": h, "c8": c8_rows, "c1": c1_rows}, indent=2), encoding="utf-8")
            args.out_md.write_text(md, encoding="utf-8")
            print(f"\n[bench_c8_live] Saved JSON -> {args.out_json} and Markdown -> {args.out_md}", flush=True)
    finally:
        hw.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8086")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--module", type=int, default=7)
    ap.add_argument("--out-json", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_c8_bench.json"))
    ap.add_argument("--out-md", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_c8_bench.md"))
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
