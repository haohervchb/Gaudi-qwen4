import os
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live C=1..64 Dynamic Paged-KV Continuous-Batching + 200K Needle Verification for Qwen4-35B-A3B BF16 (:8086)."""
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


def build_prompts(scenario: str, count: int) -> list[dict[str, Any]]:
    """Build `count` DISTINCT prompts (up to 64+) per scenario with unique stream markers for zero-bleed checks."""
    items: list[dict[str, Any]] = []
    if scenario == "general":
        base_topics = [
            "orbital station thermal radiators",
            "deep-sea hydrothermal vent sensors",
            "distributed consensus lease timers",
            "superconducting magnet quench protection",
            "acoustic metamaterial noise barriers",
            "autonomous underwater glider navigation",
            "high-voltage DC submarine cable monitoring",
            "geothermal binary-cycle turbine maintenance",
            "cryogenic propellant boil-off recovery",
            "precision optical atomic clock synchronization",
            "solid-state transformer harmonic filtering",
            "stratospheric airship envelope pressure control",
            "subsurface seismic interferometry arrays",
            "flywheel kinetic energy storage bearings",
            "automated port gantry crane anti-sway control",
            "microgrid inverter black-start sequencing",
        ]
        for i in range(count):
            topic = base_topics[i % len(base_topics)]
            tag = f"ENG-UNIT-{i:03d}"
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": (
                    f"[Brief {tag}] Start your response with `{tag}:` and write a clear, structured 220-word "
                    f"engineering brief on {topic} (variant #{i + 1}), covering telemetry calibration, "
                    "primary failure modes, and redundancy strategy."
                )}],
                "expect": [tag],
                "forbid": [f"ENG-UNIT-{j:03d}" for j in range(count) if j != i and abs(j - i) <= 4],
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
            ("SkipList", "probabilistic skip list map"),
            ("UnionFind", "disjoint-set forest with path compression"),
            ("SegmentTree", "lazy-propagation range-sum segment tree"),
            ("ConsistentHash", "virtual-node consistent hash ring"),
            ("WorkStealDeque", "Chase-Lev work-stealing deque"),
            ("TimingWheel", "hierarchical hashed timing wheel scheduler"),
            ("CountMinSketch", "streaming frequency Count-Min Sketch"),
            ("BTreeNode", "order-m B-Tree search and split node"),
        ]
        for i in range(count):
            base_cls, desc = structs[i % len(structs)]
            cls_name = f"{base_cls}V{i + 1}" if count > len(structs) else base_cls
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": (
                    f"Write a clean, self-contained Python 3.12 implementation of a class named `{cls_name}` "
                    f"implementing a {desc}, with full type hints, concise docstrings, and unit tests. "
                    f"Start directly with the imports and `class {cls_name}:` (no preamble)."
                )}],
                "expect": [cls_name],
                "forbid": [],
            })
    elif scenario == "json":
        regions = [
            "us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1",
            "us-central-1", "eu-west-1", "ap-south-1", "sa-east-1",
        ]
        for i in range(count):
            svc = f"telemetry-node-{i:03d}"
            new_rep = 10 + (i % 50)
            cfg = json.dumps({
                "service": svc,
                "version": f"2.{i}.0",
                "region": regions[i % len(regions)],
                "replicas": 4,
                "autoscaling": {"enabled": True, "min_replicas": 4, "max_replicas": 64, "target_cpu_pct": 70},
                "storage": {"engine": "timescaledb", "retention_days": 30, "compression": "zstd", "batch_size": 2048},
                "endpoints": [
                    {"name": "ingest-http", "port": 8080 + (i % 100), "tls": True, "timeout_ms": 5000},
                    {"name": "metrics-prom", "port": 9090 + (i % 100), "tls": False, "timeout_ms": 2000},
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
                "expect": [svc, f'"3.{i}.0"'],
                "forbid": [f"telemetry-node-{j:03d}" for j in range(count) if j != i and abs(j - i) <= 4],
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
            "Explain how standardized shipping containers restructured coastal port logistics and intermodal rail.",
            "Explain how wind-tunnel Schlieren photography advanced transonic airfoil design.",
            "Explain how municipal aqueduct masonry controlled hydraulic grade lines across hilly terrain.",
            "Explain how precision dividing engines enabled accurate astronomical graduations.",
            "Explain how early meteorological telegraph networks enabled storm-warning forecasting.",
            "Explain how iron-hull shipbuilding shifted maritime insurance and classification rules.",
            "Explain how pneumatic grain elevators transformed bulk agricultural storage terminals.",
            "Explain how hydroelectric penstock surge tanks protect turbines during sudden load rejection.",
        ]
        for i in range(count):
            q = prompts[i % len(prompts)]
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": f"Write a thorough, well-structured three-paragraph essay (#{i + 1}): {q}"}],
                "expect": [],
                "forbid": [],
            })
    elif scenario == "doc_qa":
        filler = (
            "Operational archive log entry documenting periodic sensor recalibration across telemetry racks, "
            "power distribution units, thermal exchangers, and redundant fiber links during nominal operation.\n"
        )
        for i in range(count):
            code = f"ALPHA-{7400 + i:04d}-OMEGA"
            sla = f"{10 + (i % 12) * 5} minutes"
            doc = (
                f"=== ARCHIVAL SPECIFICATION #{i + 1} ===\n"
                + (filler * 24)
                + f"\n[VERIFIED AUDIT BLOCK]\nAudit Verification Code: {code}\nEscalation SLA Window: {sla}\n"
                + f"Primary Failover Node: rack-numa-{i:02d}\n[END VERIFIED AUDIT BLOCK]\n\n"
                + (filler * 24)
                + "Based strictly on the archival specification above: (1) state the exact Audit Verification Code, "
                "(2) state the Escalation SLA Window, (3) state the Primary Failover Node, and (4) write a concise operational checklist."
            )
            items.append({
                "stream_id": i,
                "effort": "off",
                "messages": [{"role": "user", "content": doc}],
                "expect": [code, f"rack-numa-{i:02d}"],
                "forbid": [f"ALPHA-{7400 + j:04d}-OMEGA" for j in range(count) if j != i and abs(j - i) <= 4],
            })
    elif scenario == "math_logic":
        for i in range(count):
            cards = 4 + (i % 16)
            batches_min = 10 + (i % 12) * 2
            mins = 30 + (i % 10) * 5
            items.append({
                "stream_id": i,
                "effort": "high",
                "messages": [{"role": "user", "content": (
                    f"[Problem #{i + 1}] A server has {cards} active accelerators. Each accelerator processes {batches_min} batches per minute "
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
    chunk_events: list[tuple[float, int]] = []  # (timestamp, step_tokens) strictly on round boundaries!
    parts: list[str] = []
    done_stats: dict[str, Any] = {}
    err_msg: str | None = None

    try:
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
    except Exception as exc:
        err_msg = repr(exc)

    t_end = time.monotonic()
    full_text = "".join(parts)
    ok_expect = all(tok in full_text for tok in item["expect"])
    ok_forbid = all(tok not in full_text for tok in item["forbid"])
    coherent = (err_msg is None) and (len(full_text.strip()) >= 20) and ok_expect and ok_forbid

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
        "error": err_msg,
        "text_preview": full_text[:140],
    }


async def probe_health_during_run(client: httpx.AsyncClient, stop_ev: asyncio.Event) -> list[float]:
    lats: list[float] = []
    await asyncio.sleep(0.35)
    while not stop_ev.is_set():
        t0 = time.monotonic()
        try:
            r = await client.get("/health")
            r.raise_for_status()
            lats.append((time.monotonic() - t0) * 1000.0)
        except Exception:
            lats.append(-1.0)
        await asyncio.sleep(0.35)
    return lats


def summarize_concurrent_run(
    label: str,
    scenario: str,
    target_c: int,
    results: list[dict[str, Any]],
    t_wall_end: float,
    health_lats: list[float],
    hw_s: HwSample,
    is_multiwave: bool = False,
) -> dict[str, Any]:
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

    # Steady full-overlap window:
    # - Single wave: [max(t_first), min(t_end)]
    # - Multi-wave: central 60% of decode span [t0 + 0.2*span, t0 + 0.8*span] where concurrency is sustained!
    if is_multiwave:
        w_beg = events[0][0] + 0.20 * decode_span
        w_end = events[0][0] + 0.80 * decode_span
    else:
        w_beg = max(r["t_first"] for r in results)
        w_end = min(r["t_end"] for r in results)

    if w_end > w_beg + 0.05:
        steady_toks = sum(
            n for r in results for (ts, n) in r["chunk_events"] if w_beg < ts <= w_end
        )
        agg_steady_tps = steady_toks / (w_end - w_beg)
    else:
        # Fallback if a short-stopping stream finished before last TTFT: use 25%..75% active decode span
        m_beg = events[0][0] + 0.25 * decode_span
        m_end = events[0][0] + 0.75 * decode_span
        steady_toks = sum(
            n for r in results for (ts, n) in r["chunk_events"] if m_beg < ts <= m_end
        )
        agg_steady_tps = steady_toks / max(1e-6, m_end - m_beg)

    total_gen = sum(r["stats"].get("completion_tokens", 0) for r in results)
    e2e_tps = total_gen / max(1e-6, t_wall_end)
    per_stream_tps = statistics.mean(r["stats"].get("decode_tok_s", 0.0) for r in results)
    mean_al = statistics.mean(r["stats"].get("mean_accept_len", 1.0) for r in results)
    ttfts = sorted(r["wall_ttft_ms"] for r in results)
    ttft_p50 = statistics.median(ttfts)
    ttft_p95 = ttfts[int(0.95 * (len(ttfts) - 1))]
    all_itls = sorted(x for r in results for x in r["itls_ms"])
    itl_p50 = statistics.median(all_itls) if all_itls else 0.0
    itl_p95 = all_itls[int(0.95 * (len(all_itls) - 1))] if all_itls else 0.0
    n_pass = sum(1 for r in results if r["coherent"])
    n_err = sum(1 for r in results if r["error"] is not None)
    good_health = [x for x in health_lats if x >= 0.0]

    return {
        "label": label,
        "scenario": scenario,
        "target_c": target_c,
        "total_reqs": len(results),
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
        "health_p50_ms": round(statistics.median(good_health), 2) if good_health else 0.0,
        "health_max_ms": round(max(good_health), 2) if good_health else 0.0,
        "hw": hw_s.__dict__,
        "coherent_pass": f"{n_pass}/{len(results)}",
        "errors": n_err,
    }


async def run_concurrent_wave(
    client: httpx.AsyncClient,
    label: str,
    scenario: str,
    concurrency: int,
    total_reqs: int,
    max_tokens: int,
    hw: HwTelemetry,
) -> dict[str, Any]:
    items = build_prompts(scenario, total_reqs)
    hw.reset()
    stop_probe = asyncio.Event()
    t_launch = time.monotonic()
    probe_task = asyncio.create_task(probe_health_during_run(client, stop_probe))

    if total_reqs == concurrency:
        results = await asyncio.gather(*[run_one_stream(client, it, max_tokens, t_launch) for it in items])
    else:
        sem = asyncio.Semaphore(concurrency)

        async def bounded(it: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                return await run_one_stream(client, it, max_tokens, t_launch)

        results = await asyncio.gather(*[bounded(it) for it in items])

    stop_probe.set()
    health_lats = await probe_task
    t_wall_end = time.monotonic() - t_launch
    hw_s = hw.snapshot_and_reset()
    return summarize_concurrent_run(
        label, scenario, concurrency, results, t_wall_end, health_lats, hw_s,
        is_multiwave=(total_reqs > concurrency),
    )


async def run_c1_and_200k_checks(client: httpx.AsyncClient, hw: HwTelemetry) -> list[dict[str, Any]]:
    tok = gw.Qwen4ChatTokenizer(MODEL_DIR)
    checks: list[dict[str, Any]] = []

    c1_cases = [
        ("c1_json", "Structured JSON (C=1)", build_prompts("json", 1)[0], 128),
        ("c1_code", "Python Code (C=1)", build_prompts("code", 1)[0], 128),
        ("c1_math", "Math & Logic (C=1)", build_prompts("math_logic", 1)[0], 128),
    ]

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
        base_ids, _ = tok.render_chat_tokens(
            [{"role": "user", "content": header + needle + tail}],
            add_generation_prompt=True, reasoning_effort="off",
        )
        budget = max(0, target_toks - len(base_ids))
        para_tpl = (
            "[Note {i}] Empirical telemetry log tracking sensor drift across {n} nodes on rack cluster {k} "
            "with periodic harmonic calibration every {h} hours under nominal thermal load.\n"
        )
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


def print_row(row: dict[str, Any]) -> None:
    hw_s = f"{row['hw']['mean_aip']:3.0f}%/{row['hw']['mean_w']:3.0f}W"
    print(
        f"{row['label']:22s} | {row['eff_conc']:5.2f}/{row['peak_active']:2d} | "
        f"{row['agg_steady_tps']:9.1f} | {row['e2e_tps']:8.1f} | {row['per_stream_tps']:6.1f} | "
        f"{row['mean_al']:4.2f} | {row['ttft_p50_ms']:7.1f}m | {row['itl_p50_ms']:5.1f}m | "
        f"{hw_s:>10s} | {row['health_p50_ms']:5.2f}ms | {row['coherent_pass']}",
        flush=True,
    )


async def main_async(args: argparse.Namespace) -> None:
    hw = HwTelemetry(args.module)
    limits = httpx.Limits(max_connections=160, max_keepalive_connections=160)
    try:
        async with httpx.AsyncClient(base_url=args.url, timeout=600.0, limits=limits) as client:
            h = (await client.get("/health")).json()
            print(f"[bench_c64_live] Connected to {args.url} | health={json.dumps(h)}", flush=True)
            assert h.get("kv_slots", 0) == 64, f"Expected kv_slots==64, got {h}"
            assert h.get("max_ctx", 0) == 262144, f"Expected max_ctx==262144, got {h}"
            assert h.get("kv_pages", 0) >= 3072, f"Expected kv_pages>=3072, got {h}"

            # Warmup C=1, C=16, C=32, C=64 buckets so lazy MoE SCAL plans are warm!
            print("[bench_c64_live] Warming up C=1, C=16, C=32, and C=64 buckets...", flush=True)
            await run_one_stream(client, build_prompts("general", 1)[0], 16, time.monotonic())
            await asyncio.gather(*[run_one_stream(client, it, 48, time.monotonic()) for it in build_prompts("general", 16)])
            await asyncio.gather(*[run_one_stream(client, it, 48, time.monotonic()) for it in build_prompts("general", 32)])
            await asyncio.gather(*[run_one_stream(client, it, 16, time.monotonic()) for it in build_prompts("general", 64)])

            hdr = (
                f"\n{'Test':22s} | {'Eff / Pk':>8s} | {'AggStd/s':>9s} | {'E2E t/s':>8s} | "
                f"{'PerStr':>6s} | {'AL':>4s} | {'TTFT50':>8s} | {'ITL50':>6s} | "
                f"{'AIP/W':>10s} | {'/health':>7s} | {'Pass'}"
            )
            sep = "-" * 124

            # 1. C = 16 6-Scenario + Sustained Multi-Wave (32 reqs @ C=16)
            print("\n=== 1. C = 16 Full 6-Scenario + Sustained Multi-Wave (32 reqs @ C=16) ===", flush=True)
            print(hdr)
            print(sep)
            c16_rows: list[dict[str, Any]] = []
            for sc in ["general", "code", "json", "prose_qa", "doc_qa", "math_logic"]:
                row = await run_concurrent_wave(client, f"C=16 {sc}", sc, 16, 16, args.max_tokens, hw)
                c16_rows.append(row)
                print_row(row)
            mw_row = await run_concurrent_wave(client, "C=16 mw(32) json", "json", 16, 32, args.max_tokens, hw)
            c16_rows.append(mw_row)
            print_row(mw_row)
            mw_gen = await run_concurrent_wave(client, "C=16 mw(32) general", "general", 16, 32, args.max_tokens, hw)
            c16_rows.append(mw_gen)
            print_row(mw_gen)

            # 2. C = 32 Concurrent (JSON + General)
            print("\n=== 2. C = 32 Concurrent Benchmark (K=4 DFlash2 Batched) ===", flush=True)
            print(hdr)
            print(sep)
            c32_rows: list[dict[str, Any]] = []
            for sc in ["json", "general"]:
                row = await run_concurrent_wave(client, f"C=32 {sc}", sc, 32, 32, args.max_tokens, hw)
                c32_rows.append(row)
                print_row(row)

            # 3. C = 64 Concurrent (General + JSON, adaptive K=1 decode_batch(64) -> clean drain)
            print("\n=== 3. C = 64 Concurrent Benchmark (Adaptive K=1 decode_batch(64)) ===", flush=True)
            print(hdr)
            print(sep)
            c64_rows: list[dict[str, Any]] = []
            for sc in ["general", "json"]:
                row = await run_concurrent_wave(client, f"C=64 {sc}", sc, 64, 64, args.c64_max_tokens, hw)
                c64_rows.append(row)
                print_row(row)

            # 4. C = 8 Zero-Regression Check (General, JSON, Doc QA)
            print("\n=== 4. C = 8 Zero-Regression Check ===", flush=True)
            print(hdr)
            print(sep)
            c8_rows: list[dict[str, Any]] = []
            for sc in ["general", "json", "doc_qa"]:
                row = await run_concurrent_wave(client, f"C=8 {sc}", sc, 8, 8, args.max_tokens, hw)
                c8_rows.append(row)
                print_row(row)

            # 5. C = 1 Zero-Regression & 8K / 200K Needle Recall
            print("\n=== 5. C = 1 Zero-Regression & 8K / 200K Needle Recall Check ===", flush=True)
            c1_rows = await run_c1_and_200k_checks(client, hw)
            for c in c1_rows:
                hw_s = f"{c['hw']['mean_aip']:3.0f}%/{c['hw']['mean_w']:3.0f}W"
                print(
                    f"  {c['label']:26s} | pt={c['prompt_tokens']:6d} | TTFT={c['ttft_ms']:8.1f}ms ({c['pf_tps']:7.1f} tok/s) | "
                    f"dec={c['dec_tps']:5.1f} tok/s (AL={c['al']:.2f}) | {hw_s} | {'PASS' if c['pass'] else 'FAIL'}",
                    flush=True,
                )

            # Build Markdown Report
            def add_table(title: str, rows: list[dict[str, Any]], out: list[str]) -> None:
                out.append(f"\n#### {title}\n")
                out.append("| Test | Eff / Peak Active | Agg Steady Decode (tok/s) | E2E Throughput (tok/s) | Per-Stream (tok/s) | Mean AL | TTFT P50 (ms) | ITL P50 (ms) | AIP / Watts | `/health` P50 | Pass |")
                out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
                for r in rows:
                    out.append(
                        f"| **{r['label']}** | {r['eff_conc']:.2f} / {r['peak_active']} | **{r['agg_steady_tps']:.1f}** | "
                        f"**{r['e2e_tps']:.1f}** | {r['per_stream_tps']:.1f} | {r['mean_al']:.2f} | "
                        f"{r['ttft_p50_ms']:.1f} | {r['itl_p50_ms']:.1f} | "
                        f"{r['hw']['mean_aip']:.0f}% / {r['hw']['mean_w']:.0f}W | {r['health_p50_ms']:.2f} ms | {r['coherent_pass']} |"
                    )

            md_lines = [
                "### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — True `C = 64` Dynamic Paged-KV Live Verification\n",
                f"- **Health**: `{json.dumps(h)}`",
            ]
            add_table("`C = 16` Full 6-Scenario + Sustained Multi-Wave", c16_rows, md_lines)
            add_table("`C = 32` Concurrent (`K = 4` Batched DFlash2)", c32_rows, md_lines)
            add_table("`C = 64` Concurrent (Adaptive `K = 1` Paged Decode)", c64_rows, md_lines)
            add_table("`C = 8` Zero-Regression Check", c8_rows, md_lines)

            md_lines.append("\n#### `C = 1` Zero-Regression & `200K` Needle Recall\n")
            md_lines.append("| Test | Prompt | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | AL | Check |")
            md_lines.append("|---|---:|---:|---:|---:|---:|---|")
            for c in c1_rows:
                md_lines.append(
                    f"| **{c['label']}** | {c['prompt_tokens']:,} | {c['ttft_ms']:,.1f} | **{c['pf_tps']:,.1f}** | "
                    f"**{c['dec_tps']:.1f}** | {c['al']:.2f} | **{'PASS' if c['pass'] else 'FAIL'}** |"
                )

            md = "\n".join(md_lines) + "\n"
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(
                    {"health": h, "c16": c16_rows, "c32": c32_rows, "c64": c64_rows, "c8": c8_rows, "c1": c1_rows},
                    indent=2,
                ),
                encoding="utf-8",
            )
            args.out_md.write_text(md, encoding="utf-8")
            print(f"\n[bench_c64_live] Saved JSON -> {args.out_json} and Markdown -> {args.out_md}", flush=True)
    finally:
        hw.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8086")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--c64-max-tokens", type=int, default=128)
    ap.add_argument("--module", type=int, default=7)
    ap.add_argument("--out-json", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_c64_bench.json"))
    ap.add_argument("--out-md", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_c64_bench.md"))
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
