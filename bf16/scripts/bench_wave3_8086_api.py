import os
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wave 3 Grand-Finale Live HTTP SSE API Verification Suite on :8086 (Tests A, B, C, D + 500K Needle + daemon telemetry)."""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx

SCRIPT_DIR = Path(__file__).resolve().parent
GATEWAY_DIR = SCRIPT_DIR.parent / "gateway"
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B"))
SERVE_LOG = Path("/tmp/qwen4_bf16_serve_m7.log")

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(GATEWAY_DIR))

import bench_c64_live as c64  # noqa: E402
import bench_warroom_500k_api as w2  # noqa: E402
import qwen4_gateway as gw  # noqa: E402

REQ_RE = re.compile(
    r"req #(\d+) \(slot=(\d+) B_avg=([0-9.]+)\) \| mode=(\w+) \| prompt=(\d+) \(cached=(\d+)\) \| gen=(\d+) \| "
    r"ttft=([0-9.]+)ms \(pf=([0-9.]+) ing=([0-9.]+)\) \| dec=([0-9.]+) tok/s \| AL=([0-9.]+) \| "
    r"rnd=([0-9.]+)ms \(drf=([0-9.]+) ver=([0-9.]+) cmt=([0-9.]+) ovh=([0-9.]+)\) \| fr=(\w+) \| pg_free=(\d+)/(\d+)"
)


def parse_serve_log_since(start_line_idx: int) -> tuple[int, list[dict[str, Any]]]:
    if not SERVE_LOG.is_file():
        return start_line_idx, []
    lines = SERVE_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    new_lines = lines[start_line_idx:]
    recs: list[dict[str, Any]] = []
    for l in new_lines:
        m = REQ_RE.search(l)
        if not m:
            continue
        recs.append({
            "req_id": int(m.group(1)),
            "slot": int(m.group(2)),
            "b_avg": float(m.group(3)),
            "mode": m.group(4),
            "prompt": int(m.group(5)),
            "cached": int(m.group(6)),
            "gen": int(m.group(7)),
            "ttft_ms": float(m.group(8)),
            "pf_ms": float(m.group(9)),
            "ing_ms": float(m.group(10)),
            "dec_tps": float(m.group(11)),
            "al": float(m.group(12)),
            "rnd_ms": float(m.group(13)),
            "drf_ms": float(m.group(14)),
            "ver_ms": float(m.group(15)),
            "cmt_ms": float(m.group(16)),
            "ovh_ms": float(m.group(17)),
            "fr": m.group(18),
            "pg_free": int(m.group(19)),
            "pg_total": int(m.group(20)),
        })
    return len(lines), recs


def cur_log_line_count() -> int:
    if not SERVE_LOG.is_file():
        return 0
    return len(SERVE_LOG.read_text(encoding="utf-8", errors="replace").splitlines())


def build_c8_sustained_326_prompts(tok: gw.Qwen4ChatTokenizer, count: int = 32) -> list[dict[str, Any]]:
    """Build `count` distinct ~360-token technical/engineering prompts with unique stream tags."""
    domains = [
        "optical interconnect laser bias thermal drift",
        "distributed raft log compaction backpressure",
        "liquid-cooled accelerator cold-plate cavitation",
        "high-frequency trading kernel-bypass ring buffer",
        "autonomous drone visual-inertial odometry calibration",
        "submarine fiber-optic repeater shunt fault isolation",
        "cryogenic superconducting RF cavity microphonics",
        "industrial robotics harmonic drive backlash compensation",
    ]
    filler_tpl = (
        "Subsystem specification clause {k}: nominal operating window requires bounded jitter under {j} microseconds, "
        "redundant telemetry polling every {p} milliseconds across dual power rails, and deterministic watchdog failover "
        "whenever sensor variance exceeds {v:.2f} percent during peak cluster utilization.\n"
    )
    items: list[dict[str, Any]] = []
    for i in range(count):
        tag = f"WAVE3-C8-{i:02d}"
        dom = domains[i % len(domains)]
        clauses = "".join(
            filler_tpl.format(k=k + 1, j=15 + ((i + k) % 20), p=50 + ((i * 7 + k * 13) % 100), v=1.25 + ((i + k) % 9) * 0.15)
            for k in range(5)
        )
        content = (
            f"[WorkOrder {tag}] Architecture review brief for {dom} (instance #{i + 1}):\n"
            f"{clauses}\n"
            f"Start your response with `{tag}:` and write a concise, structured technical action plan covering "
            f"(1) root-cause telemetry checks, (2) immediate mitigation thresholds, and (3) verification criteria."
        )
        items.append({
            "stream_id": i,
            "effort": "off",
            "messages": [{"role": "user", "content": content}],
            "expect": [tag],
            "forbid": [f"WAVE3-C8-{j:02d}" for j in range(count) if j != i and abs(j - i) <= 4],
        })
    ids0, _ = tok.render_chat_tokens(items[0]["messages"], add_generation_prompt=True, reasoning_effort="off")
    print(f"[Test B] Built {count} distinct prompts (~{len(ids0)} tokens each)", flush=True)
    return items


async def main_async(args: argparse.Namespace) -> None:
    tok = gw.Qwen4ChatTokenizer(MODEL_DIR)
    corpus_ids = w2.load_real_corpus_ids()
    hw = c64.HwTelemetry(args.module)
    limits = httpx.Limits(max_connections=160, max_keepalive_connections=160)

    try:
        async with httpx.AsyncClient(base_url=args.url, timeout=900.0, limits=limits) as client:
            h = (await client.get("/health")).json()
            print(f"[bench_wave3_8086_api] Connected to {args.url} | health={json.dumps(h)}", flush=True)
            assert h.get("max_ctx") == 524288, f"Expected max_ctx==524288, got {h}"
            assert h.get("kv_slots") == 64, f"Expected kv_slots==64, got {h}"

            # =====================================================================
            # TEST A: Cold-Start (ZERO prior warmup!) + Warm Real-Text Prefill Curve
            # =====================================================================
            print("\n=== TEST A: COLD (1ST-EVER!) + WARM (2ND) REAL-TEXT PREFILL CURVE (max_tokens=32, NO WARMUP) ===", flush=True)
            print(
                f"{'Length':>9s} | {'Pass':4s} | {'PromptTok':>9s} | {'API TTFT':>10s} | {'API PF t/s':>10s} | "
                f"{'Eng pf':>9s} | {'Eng ver':>7s} | {'SSE Dec':>8s} | {'AL':>4s} | {'AIP / W':>10s}"
            )
            print("-" * 108)

            test_a_specs: list[tuple[int, str]] = []
            for L in [1000, 6000, 11000, 16000, 21000, 31000, 131000, 250000]:
                test_a_specs.append((L, "cold"))
                test_a_specs.append((L, "warm"))
            test_a_specs.append((500000, "cold"))

            test_a_rows: list[dict[str, Any]] = []
            prompt_cache: dict[int, dict[str, Any]] = {}
            for L, tag in test_a_specs:
                if L not in prompt_cache:
                    prompt_cache[L] = w2.build_real_corpus_prompt(tok, corpus_ids, L)
                item = prompt_cache[L]
                log_idx = cur_log_line_count()
                hw.reset()
                r = await w2.run_true_api_sse(client, item, max_tokens=32)
                hw_s = hw.snapshot_and_reset()
                await asyncio.sleep(0.05)
                _, d_recs = parse_serve_log_since(log_idx)
                d = d_recs[-1] if d_recs else {}
                row = {
                    "target": L,
                    "pass_type": tag,
                    "prompt_tokens": r["prompt_tokens"],
                    "api_ttft_ms": r["api_ttft_ms"],
                    "api_prefill_tps": r["api_prefill_tps"],
                    "http_tok_ovh_ms": r["http_tok_ovh_ms"],
                    "eng_pf_ms": d.get("pf_ms", r["eng_ttft_ms"]),
                    "eng_ver_ms": d.get("ver_ms", 0.0),
                    "eng_rnd_ms": d.get("rnd_ms", 0.0),
                    "eng_ovh_ms": d.get("ovh_ms", 0.0),
                    "api_decode_tps": r["api_decode_tps"],
                    "mean_al": r["mean_al"],
                    "pg_free": d.get("pg_free", -1),
                    "hw": hw_s.__dict__,
                    "pass": r["pass"],
                }
                test_a_rows.append(row)
                hw_str = f"{hw_s.mean_aip:3.0f}%/{hw_s.mean_w:3.0f}W"
                print(
                    f"{L:9d} | {tag:4s} | {row['prompt_tokens']:9d} | {row['api_ttft_ms']:8.1f}ms | "
                    f"{row['api_prefill_tps']:10.1f} | {row['eng_pf_ms']:7.1f}ms | {row['eng_ver_ms']:5.2f}ms | "
                    f"{row['api_decode_tps']:6.1f}/s | {row['mean_al']:4.2f} | {hw_str:>10s}",
                    flush=True,
                )

            # =====================================================================
            # TEST B: Sustained Continuous-Wave C=8 (prompt ~360, max_tokens=128, 32 reqs / 8 in flight, COLD + WARM!)
            # =====================================================================
            print("\n=== TEST B: SUSTAINED CONTINUOUS-WAVE C=8 (prompt~360, max_tokens=128, 32 reqs / 8 in flight, COLD + WARM) ===", flush=True)
            b_items = build_c8_sustained_326_prompts(tok, 32)
            test_b_runs: list[dict[str, Any]] = []
            for b_tag in ["cold", "warm"]:
                log_idx_b = cur_log_line_count()
                hw.reset()
                stop_probe = asyncio.Event()
                t_b0 = time.monotonic()
                probe_task = asyncio.create_task(c64.probe_health_during_run(client, stop_probe))
                sem = asyncio.Semaphore(8)

                async def run_b_one(it: dict[str, Any]) -> dict[str, Any]:
                    async with sem:
                        return await c64.run_one_stream(client, it, 128, t_b0)

                b_results = await asyncio.gather(*[run_b_one(it) for it in b_items])
                stop_probe.set()
                b_health = await probe_task
                t_b_wall = time.monotonic() - t_b0
                hw_b = hw.snapshot_and_reset()
                await asyncio.sleep(0.1)
                _, b_drecs = parse_serve_log_since(log_idx_b)

                b_sum = c64.summarize_concurrent_run(
                    f"C=8 sustained(32) {b_tag}", "c8_326", 8, b_results, t_b_wall, b_health, hw_b, is_multiwave=True
                )
                b_sum["pass_type"] = b_tag
                b_evs = sorted([(r["t_first"], +1) for r in b_results] + [(r["t_end"], -1) for r in b_results])
                b_span = max(1e-6, b_evs[-1][0] - b_evs[0][0])
                cw0, cw1 = b_evs[0][0] + 0.15 * b_span, b_evs[0][0] + 0.85 * b_span
                cur_a, area_cw, prev_t = 0, 0.0, b_evs[0][0]
                for ts, dlt in b_evs:
                    seg0, seg1 = max(prev_t, cw0), min(ts, cw1)
                    if seg1 > seg0:
                        area_cw += cur_a * (seg1 - seg0)
                    cur_a += dlt
                    prev_t = ts
                b_sum["central_eff_conc"] = round(area_cw / max(1e-6, cw1 - cw0), 2)
                b_sum["daemon_stats"] = {
                    "n_logged": len(b_drecs),
                    "prompt_med": int(statistics.median(x["prompt"] for x in b_drecs)) if b_drecs else 0,
                    "b_avg_med": round(statistics.median(x["b_avg"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "pf_p50_ms": round(statistics.median(x["pf_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "pf_max_ms": round(max(x["pf_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "drf_p50_ms": round(statistics.median(x["drf_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "ver_p50_ms": round(statistics.median(x["ver_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "ver_max_ms": round(max(x["ver_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "cmt_p50_ms": round(statistics.median(x["cmt_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "ovh_p50_ms": round(statistics.median(x["ovh_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "ovh_max_ms": round(max(x["ovh_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "rnd_p50_ms": round(statistics.median(x["rnd_ms"] for x in b_drecs), 2) if b_drecs else 0.0,
                    "pg_free_end": b_drecs[-1]["pg_free"] if b_drecs else -1,
                }
                test_b_runs.append(b_sum)
                ds = b_sum["daemon_stats"]
                print(
                    f"  [{b_tag.upper()}] Eff/Peak={b_sum['eff_conc']:.2f}/{b_sum['peak_active']} (central 70%={b_sum['central_eff_conc']:.2f}/8) | "
                    f"AggStd={b_sum['agg_steady_tps']:.1f} tok/s | E2E={b_sum['e2e_tps']:.1f} tok/s | "
                    f"PerStr={b_sum['per_stream_tps']:.1f} tok/s | AL={b_sum['mean_al']:.2f} | "
                    f"TTFT50={b_sum['ttft_p50_ms']:.1f}ms | ITL50={b_sum['itl_p50_ms']:.1f}ms | "
                    f"AIP={hw_b.mean_aip:.0f}%/{hw_b.mean_w:.0f}W | Pass={b_sum['coherent_pass']}",
                    flush=True,
                )
                print(
                    f"    Daemon(N={ds['n_logged']}, pt={ds['prompt_med']}, B_avg={ds['b_avg_med']}): "
                    f"pf P50={ds['pf_p50_ms']:.1f}ms (max {ds['pf_max_ms']:.1f}) | "
                    f"ver P50={ds['ver_p50_ms']:.2f}ms (max {ds['ver_max_ms']:.2f}) | "
                    f"drf={ds['drf_p50_ms']:.2f}ms | cmt={ds['cmt_p50_ms']:.2f}ms | "
                    f"ovh P50={ds['ovh_p50_ms']:.2f}ms (max {ds['ovh_max_ms']:.2f}) | "
                    f"rnd P50={ds['rnd_p50_ms']:.2f}ms | pg_free={ds['pg_free_end']}/3072",
                    flush=True,
                )

            # =====================================================================
            # TEST C: High-Concurrency Smoke (C=16 general @ 128 + C=32 general/json @ 64 + C=64 general @ 32)
            # =====================================================================
            print("\n=== TEST C: HIGH-CONCURRENCY SMOKE (C=16 general @ 128 + C=32 @ 64 + C=64 @ 32) ===", flush=True)
            test_c_rows: list[dict[str, Any]] = []
            for label, sc, conc, mt in [
                ("C=16 general (128)", "general", 16, 128),
                ("C=32 general (64)", "general", 32, 64),
                ("C=32 json (64)", "json", 32, 64),
                ("C=64 general (32)", "general", 64, 32),
            ]:
                log_idx_c = cur_log_line_count()
                row = await c64.run_concurrent_wave(client, label, sc, conc, conc, mt, hw)
                await asyncio.sleep(0.1)
                _, c_drecs = parse_serve_log_since(log_idx_c)
                row["daemon_stats"] = {
                    "n_logged": len(c_drecs),
                    "pf_p50_ms": round(statistics.median(x["pf_ms"] for x in c_drecs), 2) if c_drecs else 0.0,
                    "ver_p50_ms": round(statistics.median(x["ver_ms"] for x in c_drecs), 2) if c_drecs else 0.0,
                    "drf_p50_ms": round(statistics.median(x["drf_ms"] for x in c_drecs), 2) if c_drecs else 0.0,
                    "ovh_p50_ms": round(statistics.median(x["ovh_ms"] for x in c_drecs), 2) if c_drecs else 0.0,
                    "rnd_p50_ms": round(statistics.median(x["rnd_ms"] for x in c_drecs), 2) if c_drecs else 0.0,
                    "pg_free_end": c_drecs[-1]["pg_free"] if c_drecs else -1,
                }
                test_c_rows.append(row)
                c64.print_row(row)
                cds = row["daemon_stats"]
                print(
                    f"    Daemon: pf={cds['pf_p50_ms']:.1f}ms | ver={cds['ver_p50_ms']:.2f}ms | "
                    f"drf={cds['drf_p50_ms']:.2f}ms | ovh={cds['ovh_p50_ms']:.2f}ms | "
                    f"rnd={cds['rnd_p50_ms']:.2f}ms | pg_free={cds['pg_free_end']}/3072 | errors={row['errors']}",
                    flush=True,
                )

            # =====================================================================
            # TEST D: Quality Sanity Check (Math, Python Code, Tech QA) + LIVE 500K NEEDLE RECALL!
            # =====================================================================
            print("\n=== TEST D: QUALITY SANITY CHECK + LIVE 500K NEEDLE RECALL ===", flush=True)
            qa_cases = [
                {
                    "id": "math",
                    "effort": "off",
                    "max_tokens": 320,
                    "messages": [{"role": "user", "content": (
                        "Compute carefully and show brief steps: A cluster has 8 accelerators, each drawing 450 W "
                        "and processing 120 tokens/sec. Over 2.5 hours, what is (a) total energy in kWh and "
                        "(b) total tokens generated? State exact final numbers."
                    )}],
                    "expect": ["9"],
                },
                {
                    "id": "code",
                    "effort": "off",
                    "max_tokens": 220,
                    "messages": [{"role": "user", "content": (
                        "Write a concise Python 3 function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                        "that merges overlapping closed intervals, with one quick assert example."
                    )}],
                    "expect": ["def merge_intervals", "sort"],
                },
                {
                    "id": "qa",
                    "effort": "off",
                    "max_tokens": 192,
                    "messages": [{"role": "user", "content": (
                        "In 3 concise sentences, explain why paged KV caching reduces GPU memory fragmentation during "
                        "continuous batching compared to static contiguous per-slot KV allocation."
                    )}],
                    "expect": ["page", "memory"],
                },
            ]
            test_d_rows: list[dict[str, Any]] = []
            for qc in qa_cases:
                body = {
                    "model": "Qwen4-35B-A3B",
                    "messages": qc["messages"],
                    "max_tokens": qc["max_tokens"],
                    "temperature": 0.0,
                    "reasoning_effort": qc["effort"],
                    "stream": False,
                }
                resp = await client.post("/v1/chat/completions", json=body)
                resp.raise_for_status()
                j = resp.json()
                full_out = j["choices"][0]["message"].get("content", "")
                low = full_out.lower()
                if qc["id"] == "math":
                    ok = ("9" in full_out) and (
                        "8,640,000" in full_out or "8640000" in full_out or "8{,}640{,}000" in full_out
                    )
                else:
                    ok = all(tok.lower() in low for tok in qc["expect"]) and len(full_out.strip()) >= 40
                row = {
                    "id": qc["id"],
                    "pass": ok,
                    "ttft_ms": j.get("x_qwen4_stats", {}).get("ttft_ms", 0.0),
                    "dec_tps": j.get("x_qwen4_stats", {}).get("decode_tok_s", 0.0),
                    "al": j.get("x_qwen4_stats", {}).get("mean_accept_len", 1.0),
                    "output_preview": full_out[:240].replace("\n", "\\n"),
                }
                test_d_rows.append(row)
                print(
                    f"  [{qc['id']:6s}] {'PASS' if ok else 'FAIL'} | ttft={row['ttft_ms']:.1f}ms | "
                    f"dec={row['dec_tps']:.1f} tok/s (AL={row['al']:.2f}) | {row['output_preview'][:130]}",
                    flush=True,
                )

            # Live 500K Needle Recall over real HTTP SSE!
            needle_500k_item = w2.build_prose_needle_prompt(tok, 500000)
            log_idx_n = cur_log_line_count()
            hw.reset()
            n500 = await w2.run_true_api_sse(client, needle_500k_item, max_tokens=96)
            hw_n500 = hw.snapshot_and_reset()
            await asyncio.sleep(0.1)
            _, n_recs = parse_serve_log_since(log_idx_n)
            nd = n_recs[-1] if n_recs else {}
            needle_500k = {
                "prompt_tokens": n500["prompt_tokens"],
                "payload_mb": n500["payload_mb"],
                "api_ttft_ms": n500["api_ttft_ms"],
                "api_prefill_tps": n500["api_prefill_tps"],
                "http_tok_ovh_ms": n500["http_tok_ovh_ms"],
                "eng_pf_ms": nd.get("pf_ms", n500["eng_ttft_ms"]),
                "eng_ver_ms": nd.get("ver_ms", 0.0),
                "eng_rnd_ms": nd.get("rnd_ms", 0.0),
                "api_decode_tps": n500["api_decode_tps"],
                "mean_al": n500["mean_al"],
                "pg_free": nd.get("pg_free", -1),
                "hw": hw_n500.__dict__,
                "pass": n500["pass"],
                "preview": n500["preview"].replace("\n", "\\n"),
            }
            print(
                f"  [500K-N] {'PASS' if needle_500k['pass'] else 'FAIL'} | pt={needle_500k['prompt_tokens']:,} ({needle_500k['payload_mb']:.2f}MB) | "
                f"API TTFT={needle_500k['api_ttft_ms']:,.1f}ms ({needle_500k['api_prefill_tps']:,.1f} tok/s) | "
                f"eng_pf={needle_500k['eng_pf_ms']:,.1f}ms ver={needle_500k['eng_ver_ms']:.2f}ms | "
                f"SSE Dec={needle_500k['api_decode_tps']:.1f} tok/s (AL={needle_500k['mean_al']:.2f}) | "
                f"AIP={hw_n500.mean_aip:.0f}%/{hw_n500.mean_w:.0f}W | pg_free={needle_500k['pg_free']}/3072",
                flush=True,
            )
            print(f"    preview={needle_500k['preview'][:180]}", flush=True)

            # Build Markdown Report
            md: list[str] = [
                "### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — Wave 3 Grand-Finale Live HTTP SSE API Verification\n",
                f"- **Health**: `{json.dumps(h)}`",
                "\n#### Test A — Cold-Start (1st-Ever, ZERO Warmup) + Warm Real-Text Prefill Curve (`max_tokens=32`)\n",
                "| Target | Pass | Prompt Tokens | True API TTFT (ms) | True API Prefill (tok/s) | Daemon `pf` (ms) | Daemon `ver` (ms) | Live SSE Decode (tok/s) | AL | AIP / Watts |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in test_a_rows:
                md.append(
                    f"| **{r['target']:,}** | {r['pass_type']} | {r['prompt_tokens']:,} | **{r['api_ttft_ms']:,.1f}** | "
                    f"**{r['api_prefill_tps']:,.1f}** | {r['eng_pf_ms']:,.1f} | {r['eng_ver_ms']:.2f} | "
                    f"{r['api_decode_tps']:.1f} | {r['mean_al']:.2f} | {r['hw']['mean_aip']:.0f}% / {r['hw']['mean_w']:.0f}W |"
                )

            b_cold, b_warm = test_b_runs[0], test_b_runs[1]
            dc, dw = b_cold["daemon_stats"], b_warm["daemon_stats"]
            md.extend([
                "\n#### Test B — Sustained Continuous-Wave `C = 8` (`prompt ~ 360`, `max_tokens = 128`, 32 Reqs / 8 In-Flight)\n",
                "| Metric | Grand-Finale Cold (1st) | Grand-Finale Warm (2nd) | Old `:8086` Baseline |",
                "|---|---:|---:|---:|",
                f"| Eff / Peak Concurrency | {b_cold['eff_conc']:.2f} / {b_cold['peak_active']} (70%: {b_cold['central_eff_conc']:.2f}) | **{b_warm['eff_conc']:.2f} / {b_warm['peak_active']}** (70%: **{b_warm['central_eff_conc']:.2f}**) | — |",
                f"| Agg Steady / E2E Decode | {b_cold['agg_steady_tps']:.1f} / {b_cold['e2e_tps']:.1f} tok/s | **{b_warm['agg_steady_tps']:.1f} / {b_warm['e2e_tps']:.1f} tok/s** | — |",
                f"| Per-Stream Decode / AL | {b_cold['per_stream_tps']:.1f} tok/s (AL={b_cold['mean_al']:.2f}) | **{b_warm['per_stream_tps']:.1f} tok/s** (AL={b_warm['mean_al']:.2f}) | — |",
                f"| API TTFT P50 / ITL P50 | {b_cold['ttft_p50_ms']:.1f} ms / {b_cold['itl_p50_ms']:.1f} ms | **{b_warm['ttft_p50_ms']:.1f} ms / {b_warm['itl_p50_ms']:.1f} ms** | — |",
                f"| Daemon `pf` P50 (max) | {dc['pf_p50_ms']:.1f} ms ({dc['pf_max_ms']:.1f}) | **{dw['pf_p50_ms']:.1f} ms** ({dw['pf_max_ms']:.1f}) | `105–419 ms` |",
                f"| Daemon `ver` P50 (max) | {dc['ver_p50_ms']:.2f} ms ({dc['ver_max_ms']:.2f}) | **{dw['ver_p50_ms']:.2f} ms** ({dw['ver_max_ms']:.2f}) | `29–46 ms` |",
                f"| Daemon `ovh` P50 (max) | {dc['ovh_p50_ms']:.2f} ms ({dc['ovh_max_ms']:.2f}) | **{dw['ovh_p50_ms']:.2f} ms** ({dw['ovh_max_ms']:.2f}) | `18–30 ms` |",
                f"| Pass / `pg_free` | **{b_cold['coherent_pass']}** / `{dc['pg_free_end']}/3072` | **{b_warm['coherent_pass']}** / `{dw['pg_free_end']}/3072` | — |",
                "\n#### Test C — High-Concurrency Smoke (`C = 16`, `C = 32`, `C = 64`)\n",
                "| Test | Eff / Peak | Agg Steady (tok/s) | E2E (tok/s) | Per-Stream (tok/s) | ITL P50 (ms) | Daemon `pf` / `ver` / `ovh` (ms) | Errors | `pg_free` | Pass |",
                "|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
            ])
            for r in test_c_rows:
                cds = r["daemon_stats"]
                md.append(
                    f"| **{r['label']}** | {r['eff_conc']:.2f} / {r['peak_active']} | **{r['agg_steady_tps']:.1f}** | "
                    f"**{r['e2e_tps']:.1f}** | {r['per_stream_tps']:.1f} | {r['itl_p50_ms']:.1f} | "
                    f"`{cds['pf_p50_ms']:.1f}` / `{cds['ver_p50_ms']:.2f}` / `{cds['ovh_p50_ms']:.2f}` | "
                    f"{r['errors']} | `{cds['pg_free_end']}/3072` | **{r['coherent_pass']}** |"
                )

            md.extend([
                "\n#### Test D — Quality Sanity Check + Live `500K` Needle Recall\n",
                "| Case | Check | TTFT (ms) | Decode (tok/s) | AL | Output Preview |",
                "|---|---|---:|---:|---:|---|",
            ])
            for r in test_d_rows:
                md.append(
                    f"| **{r['id']}** | **{'PASS' if r['pass'] else 'FAIL'}** | {r['ttft_ms']:.1f} | "
                    f"{r['dec_tps']:.1f} | {r['al']:.2f} | `{r['output_preview'][:110]}` |"
                )
            md.append(
                f"| **500K Needle ({needle_500k['prompt_tokens']:,} toks)** | **{'PASS' if needle_500k['pass'] else 'FAIL'}** | "
                f"**{needle_500k['api_ttft_ms']:,.1f}** ({needle_500k['api_prefill_tps']:,.1f} tok/s) | "
                f"**{needle_500k['api_decode_tps']:.1f}** (ver={needle_500k['eng_ver_ms']:.2f}ms) | {needle_500k['mean_al']:.2f} | "
                f"`{needle_500k['preview'][:110]}` |"
            )

            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(
                    {"health": h, "test_a": test_a_rows, "test_b": test_b_runs, "test_c": test_c_rows, "test_d": test_d_rows, "needle_500k": needle_500k},
                    indent=2,
                ),
                encoding="utf-8",
            )
            args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
            print(f"\n[bench_wave3_8086_api] Saved JSON -> {args.out_json} and Markdown -> {args.out_md}", flush=True)
    finally:
        hw.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8086")
    ap.add_argument("--module", type=int, default=7)
    ap.add_argument("--out-json", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_wave3_final_api.json"))
    ap.add_argument("--out-md", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_wave3_final_api.md"))
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
