import os
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wave 4 Live HTTP SSE API Verification Suite on :8086 (Test A Cold+Warm 1K..500K, Test B Sustained Multi-Wave C=16/32/64, Test C Quality+500K Needle)."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx

SCRIPT_DIR = Path(__file__).resolve().parent
GATEWAY_DIR = SCRIPT_DIR.parent / "gateway"
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B"))

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(GATEWAY_DIR))

import bench_c64_live as c64  # noqa: E402
import bench_warroom_500k_api as w2  # noqa: E402
import bench_wave3_8086_api as w3  # noqa: E402
import qwen4_gateway as gw  # noqa: E402


def build_sustained_330_prompts(tok: gw.Qwen4ChatTokenizer, count: int) -> list[dict[str, Any]]:
    """Build `count` distinct ~330-token engineering/technical prompts with unique zero-bleed tags."""
    domains = [
        "optical interconnect laser bias thermal drift",
        "distributed raft log compaction backpressure",
        "liquid-cooled accelerator cold-plate cavitation",
        "high-frequency trading kernel-bypass ring buffer",
        "autonomous drone visual-inertial odometry calibration",
        "submarine fiber-optic repeater shunt fault isolation",
        "cryogenic superconducting RF cavity microphonics",
        "industrial robotics harmonic drive backlash compensation",
        "solid-state transformer harmonic active damping",
        "stratospheric airship envelope pressure telemetry",
        "subsurface seismic interferometry array phase lock",
        "flywheel kinetic energy magnetic bearing levitation",
        "automated port gantry crane anti-sway control loop",
        "microgrid grid-forming inverter black-start sequencing",
        "orbital station two-phase pumped thermal radiator loop",
        "geothermal binary-cycle organic Rankine turbine seal",
    ]
    clause_tpl = (
        "Subsystem clause {k}: nominal operation requires bounded jitter under {j} us, "
        "redundant telemetry polling every {p} ms across dual power rails, and deterministic watchdog failover "
        "whenever sensor variance exceeds {v:.2f} percent under peak cluster load.\n"
    )
    items: list[dict[str, Any]] = []
    for i in range(count):
        tag = f"W4-REQ-{i:03d}"
        dom = domains[i % len(domains)]
        clauses = "".join(
            clause_tpl.format(
                k=k + 1,
                j=12 + ((i + k) % 25),
                p=40 + ((i * 7 + k * 13) % 120),
                v=1.15 + ((i + k) % 11) * 0.14,
            )
            for k in range(5)
        )
        content = (
            f"[WorkOrder {tag}] Architecture brief for {dom} (unit #{i + 1}):\n"
            f"{clauses}\n"
            f"Begin with `{tag}:` and provide a structured engineering action plan covering "
            f"(1) root-cause telemetry checks, (2) mitigation thresholds, and (3) verification criteria."
        )
        items.append({
            "stream_id": i,
            "effort": "off",
            "messages": [{"role": "user", "content": content}],
            "expect": [tag],
            "forbid": [f"W4-REQ-{j:03d}" for j in range(max(0, i - 3), min(count, i + 4)) if j != i],
        })
    ids0, _ = tok.render_chat_tokens(items[0]["messages"], add_generation_prompt=True, reasoning_effort="off")
    print(f"[Test B] Built {count} distinct prompts (~{len(ids0)} tokens each)", flush=True)
    return items


async def run_sustained_multiwave(
    client: httpx.AsyncClient,
    tok: gw.Qwen4ChatTokenizer,
    concurrency: int,
    total_reqs: int,
    max_tokens: int,
    hw: c64.HwTelemetry,
) -> dict[str, Any]:
    items = build_sustained_330_prompts(tok, total_reqs)
    log_idx = w3.cur_log_line_count()
    hw.reset()
    stop_probe = asyncio.Event()
    t0 = time.monotonic()
    probe_task = asyncio.create_task(c64.probe_health_during_run(client, stop_probe))
    sem = asyncio.Semaphore(concurrency)

    async def one(it: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await c64.run_one_stream(client, it, max_tokens, t0)

    results = await asyncio.gather(*[one(it) for it in items])
    stop_probe.set()
    health_lats = await probe_task
    wall_s = time.monotonic() - t0
    hw_s = hw.snapshot_and_reset()
    await asyncio.sleep(0.15)
    _, drecs = w3.parse_serve_log_since(log_idx)

    s = c64.summarize_concurrent_run(
        f"C={concurrency} sustained({total_reqs})",
        f"c{concurrency}_mw",
        concurrency,
        results,
        wall_s,
        health_lats,
        hw_s,
        is_multiwave=True,
    )
    # Central 70% sustained-wave effective concurrency & aggregate steady decode tok/s
    evs = sorted([(r["t_first"], +1) for r in results] + [(r["t_end"], -1) for r in results])
    span = max(1e-6, evs[-1][0] - evs[0][0])
    cw0, cw1 = evs[0][0] + 0.15 * span, evs[0][0] + 0.85 * span
    cur_a, area_cw, prev_t = 0, 0.0, evs[0][0]
    for ts, dlt in evs:
        seg0, seg1 = max(prev_t, cw0), min(ts, cw1)
        if seg1 > seg0:
            area_cw += cur_a * (seg1 - seg0)
        cur_a += dlt
        prev_t = ts
    s["central_eff_conc"] = round(area_cw / max(1e-6, cw1 - cw0), 2)
    s["daemon_stats"] = {
        "n_logged": len(drecs),
        "prompt_med": int(statistics.median(x["prompt"] for x in drecs)) if drecs else 0,
        "b_avg_med": round(statistics.median(x["b_avg"] for x in drecs), 2) if drecs else 0.0,
        "pf_p50_ms": round(statistics.median(x["pf_ms"] for x in drecs), 2) if drecs else 0.0,
        "pf_max_ms": round(max(x["pf_ms"] for x in drecs), 2) if drecs else 0.0,
        "drf_p50_ms": round(statistics.median(x["drf_ms"] for x in drecs), 2) if drecs else 0.0,
        "ver_p50_ms": round(statistics.median(x["ver_ms"] for x in drecs), 2) if drecs else 0.0,
        "ver_max_ms": round(max(x["ver_ms"] for x in drecs), 2) if drecs else 0.0,
        "cmt_p50_ms": round(statistics.median(x["cmt_ms"] for x in drecs), 2) if drecs else 0.0,
        "ovh_p50_ms": round(statistics.median(x["ovh_ms"] for x in drecs), 2) if drecs else 0.0,
        "ovh_max_ms": round(max(x["ovh_ms"] for x in drecs), 2) if drecs else 0.0,
        "rnd_p50_ms": round(statistics.median(x["rnd_ms"] for x in drecs), 2) if drecs else 0.0,
        "al_med": round(statistics.median(x["al"] for x in drecs), 2) if drecs else 1.0,
        "pg_free_end": drecs[-1]["pg_free"] if drecs else -1,
    }
    return s


async def main_async(args: argparse.Namespace) -> None:
    tok = gw.Qwen4ChatTokenizer(MODEL_DIR)
    corpus_ids = w2.load_real_corpus_ids()
    hw = c64.HwTelemetry(args.module)
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)

    try:
        async with httpx.AsyncClient(base_url=args.url, timeout=900.0, limits=limits) as client:
            h = (await client.get("/health")).json()
            print(f"[bench_wave4_8086_api] Connected to {args.url} | health={json.dumps(h)}", flush=True)
            assert h.get("max_ctx") == 524288, f"Expected max_ctx==524288, got {h}"
            assert h.get("kv_slots") == 64, f"Expected kv_slots==64, got {h}"

            # =====================================================================
            # TEST A: 1st-Ever COLD (ZERO Warmup!) + WARM Real-Text Live API Prefill Curve
            # =====================================================================
            print("\n=== TEST A: COLD (1ST-EVER!) + WARM (2ND) REAL-TEXT PREFILL CURVE (1K .. 500K, max_tokens=32) ===", flush=True)
            print(
                f"{'Length':>9s} | {'Pass':4s} | {'PromptTok':>9s} | {'API TTFT':>10s} | {'API PF t/s':>10s} | "
                f"{'Eng pf':>9s} | {'Eng ver':>7s} | {'SSE Dec':>8s} | {'AL':>4s} | {'AIP / W':>10s}"
            )
            print("-" * 108)

            test_a_specs: list[tuple[int, str]] = []
            for L in [1000, 6000, 11000, 16000, 31000, 131000, 250000]:
                test_a_specs.append((L, "cold"))
                test_a_specs.append((L, "warm"))
            test_a_specs.append((500000, "cold"))

            test_a_rows: list[dict[str, Any]] = []
            prompt_cache: dict[int, dict[str, Any]] = {}
            for L, tag in test_a_specs:
                if L not in prompt_cache:
                    prompt_cache[L] = w2.build_real_corpus_prompt(tok, corpus_ids, L)
                item = prompt_cache[L]
                log_idx = w3.cur_log_line_count()
                hw.reset()
                r = await w2.run_true_api_sse(client, item, max_tokens=32)
                hw_s = hw.snapshot_and_reset()
                await asyncio.sleep(0.05)
                _, d_recs = w3.parse_serve_log_since(log_idx)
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
            # TEST B: TRUE SUSTAINED MULTI-WAVE CONTINUOUS BENCHMARK (P ~ 330, G = 128, 3 FULL WAVES!)
            #   C=16 (48 reqs), C=32 (96 reqs), C=64 (192 reqs, live K=2 native 1-plan DF2!)
            # =====================================================================
            print("\n=== TEST B: TRUE SUSTAINED MULTI-WAVE CONTINUOUS BENCHMARK (P~330, G=128, 3 FULL WAVES) ===", flush=True)
            test_b_rows: list[dict[str, Any]] = []
            for conc, total_reqs in [(16, 48), (32, 96), (64, 192)]:
                s = await run_sustained_multiwave(client, tok, conc, total_reqs, 128, hw)
                test_b_rows.append(s)
                ds = s["daemon_stats"]
                print(
                    f"  [C={conc:2d}, N={total_reqs:3d}] Eff/Pk={s['eff_conc']:5.2f}/{s['peak_active']:2d} (70%={s['central_eff_conc']:5.2f}/{conc}) | "
                    f"AggStd={s['agg_steady_tps']:6.1f} tok/s | E2E={s['e2e_tps']:6.1f} tok/s | PerStr={s['per_stream_tps']:5.1f} tok/s | "
                    f"AL={s['mean_al']:.2f} | TTFT50={s['ttft_p50_ms']:6.1f}ms | ITL50={s['itl_p50_ms']:4.1f}ms | "
                    f"AIP={s['hw']['mean_aip']:2.0f}%/{s['hw']['mean_w']:3.0f}W | /health={s['health_p50_ms']:.1f}ms | "
                    f"Pass={s['coherent_pass']} err={s['errors']}",
                    flush=True,
                )
                print(
                    f"    Daemon(N={ds['n_logged']}, pt={ds['prompt_med']}, B_avg={ds['b_avg_med']}): "
                    f"pf P50={ds['pf_p50_ms']:.1f}ms (max {ds['pf_max_ms']:.1f}) | "
                    f"drf={ds['drf_p50_ms']:.2f}ms | ver P50={ds['ver_p50_ms']:.2f}ms | "
                    f"cmt={ds['cmt_p50_ms']:.2f}ms | ovh P50={ds['ovh_p50_ms']:.2f}ms | "
                    f"rnd={ds['rnd_p50_ms']:.2f}ms | pg_free={ds['pg_free_end']}/3072",
                    flush=True,
                )

            # =====================================================================
            # TEST C: QUALITY SANITY CHECK + LIVE 511K NEEDLE RECALL OVER HTTP SSE
            # =====================================================================
            print("\n=== TEST C: QUALITY SANITY CHECK + LIVE 511K NEEDLE RECALL ===", flush=True)
            qa_cases = [
                {
                    "id": "math",
                    "max_tokens": 320,
                    "messages": [{"role": "user", "content": (
                        "Compute carefully and show brief steps: A cluster has 8 accelerators, each drawing 450 W "
                        "and processing 120 tokens/sec. Over 2.5 hours, what is (a) total energy in kWh and "
                        "(b) total tokens generated? State exact final numbers."
                    )}],
                },
                {
                    "id": "code",
                    "max_tokens": 220,
                    "messages": [{"role": "user", "content": (
                        "Write a concise Python 3 function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                        "that merges overlapping closed intervals, with one quick assert example."
                    )}],
                },
                {
                    "id": "qa",
                    "max_tokens": 192,
                    "messages": [{"role": "user", "content": (
                        "In 3 concise sentences, explain why paged KV caching reduces GPU memory fragmentation during "
                        "continuous batching compared to static contiguous per-slot KV allocation."
                    )}],
                },
            ]
            test_c_qa: list[dict[str, Any]] = []
            for qc in qa_cases:
                resp = await client.post("/v1/chat/completions", json={
                    "model": "Qwen4-35B-A3B",
                    "messages": qc["messages"],
                    "max_tokens": qc["max_tokens"],
                    "temperature": 0.0,
                    "reasoning_effort": "off",
                    "stream": False,
                })
                resp.raise_for_status()
                j = resp.json()
                full_out = j["choices"][0]["message"].get("content", "")
                low = full_out.lower()
                if qc["id"] == "math":
                    ok = ("9" in full_out) and (
                        "8,640,000" in full_out or "8640000" in full_out or "8{,}640{,}000" in full_out
                    )
                elif qc["id"] == "code":
                    ok = ("def merge_intervals" in low) and ("sort" in low)
                else:
                    ok = ("paged" in low or "block" in low) and ("contiguous" in low or "fragmentation" in low) and len(full_out.strip()) >= 60
                row = {
                    "id": qc["id"],
                    "pass": ok,
                    "ttft_ms": j.get("x_qwen4_stats", {}).get("ttft_ms", 0.0),
                    "dec_tps": j.get("x_qwen4_stats", {}).get("decode_tok_s", 0.0),
                    "al": j.get("x_qwen4_stats", {}).get("mean_accept_len", 1.0),
                    "output_preview": full_out[:240].replace("\n", "\\n"),
                }
                test_c_qa.append(row)
                print(
                    f"  [{qc['id']:6s}] {'PASS' if ok else 'FAIL'} | ttft={row['ttft_ms']:.1f}ms | "
                    f"dec={row['dec_tps']:.1f} tok/s (AL={row['al']:.2f}) | {row['output_preview'][:130]}",
                    flush=True,
                )

            # Live 511K Needle Recall over real HTTP SSE!
            needle_500k_item = w2.build_prose_needle_prompt(tok, 500000)
            log_idx_n = w3.cur_log_line_count()
            hw.reset()
            n500 = await w2.run_true_api_sse(client, needle_500k_item, max_tokens=96)
            hw_n500 = hw.snapshot_and_reset()
            await asyncio.sleep(0.1)
            _, n_recs = w3.parse_serve_log_since(log_idx_n)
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
                f"  [511K-N] {'PASS' if needle_500k['pass'] else 'FAIL'} | pt={needle_500k['prompt_tokens']:,} ({needle_500k['payload_mb']:.2f}MB) | "
                f"API TTFT={needle_500k['api_ttft_ms']:,.1f}ms ({needle_500k['api_prefill_tps']:,.1f} tok/s) | "
                f"eng_pf={needle_500k['eng_pf_ms']:,.1f}ms ver={needle_500k['eng_ver_ms']:.2f}ms | "
                f"SSE Dec={needle_500k['api_decode_tps']:.1f} tok/s (AL={needle_500k['mean_al']:.2f}) | "
                f"AIP={hw_n500.mean_aip:.0f}%/{hw_n500.mean_w:.0f}W | pg_free={needle_500k['pg_free']}/3072",
                flush=True,
            )
            print(f"    preview={needle_500k['preview'][:180]}", flush=True)

            # Build Markdown Report
            md: list[str] = [
                f"### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — {args.title}\n",
                f"- **Health**: `{json.dumps(h)}`",
                "\n#### Test A — 1st-Ever COLD (ZERO Warmup) + WARM Real-Text Live API Prefill Curve (`1K .. 500K`, `max_tokens=32`)\n",
                "| Target | Pass | Prompt Tokens | True API TTFT (ms) | True API Prefill (tok/s) | Daemon `pf` (ms) | Daemon `ver` (ms) | Live SSE Decode (tok/s) | AL | AIP / Watts |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in test_a_rows:
                md.append(
                    f"| **{r['target']:,}** | {r['pass_type']} | {r['prompt_tokens']:,} | **{r['api_ttft_ms']:,.1f}** | "
                    f"**{r['api_prefill_tps']:,.1f}** | {r['eng_pf_ms']:,.1f} | {r['eng_ver_ms']:.2f} | "
                    f"{r['api_decode_tps']:.1f} | {r['mean_al']:.2f} | {r['hw']['mean_aip']:.0f}% / {r['hw']['mean_w']:.0f}W |"
                )

            old_ref = {16: "860–951 tok/s", 32: "1,110–1,261 tok/s", 64: "1,347–1,545 tok/s"}
            md.extend([
                "\n#### Test B — TRUE Sustained Multi-Wave Continuous Benchmark (`P ~ 330, G = 128`, 3 Full Waves)\n",
                "| Tier (Total Reqs) | Eff / Peak (Central 70%) | Steady Agg Decode (tok/s) | Old Sustained Log | E2E (tok/s) | Per-Stream (tok/s) | AL | API TTFT P50 (ms) | API ITL P50 (ms) | Daemon `drf`/`ver`/`cmt`/`ovh` (ms) | Errors | `pg_free` | Pass |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
            ])
            for s in test_b_rows:
                ds = s["daemon_stats"]
                c = s["target_c"]
                md.append(
                    f"| **C={c} ({s['total_reqs']} reqs)** | {s['eff_conc']:.2f}/{s['peak_active']} (**{s['central_eff_conc']:.2f}/{c}**) | "
                    f"**{s['agg_steady_tps']:,.1f}** | {old_ref.get(c, '—')} | **{s['e2e_tps']:,.1f}** | "
                    f"**{s['per_stream_tps']:.1f}** | {s['mean_al']:.2f} | {s['ttft_p50_ms']:.1f} | {s['itl_p50_ms']:.1f} | "
                    f"`{ds['drf_p50_ms']:.2f}` / `{ds['ver_p50_ms']:.2f}` / `{ds['cmt_p50_ms']:.2f}` / `{ds['ovh_p50_ms']:.2f}` | "
                    f"{s['errors']} | `{ds['pg_free_end']}/3072` | **{s['coherent_pass']}** |"
                )

            md.extend([
                "\n#### Test C — Quality Sanity Check + Live `511K` Needle Recall\n",
                "| Case | Check | TTFT (ms) | Decode (tok/s) | AL | Output Preview |",
                "|---|---|---:|---:|---:|---|",
            ])
            for r in test_c_qa:
                md.append(
                    f"| **{r['id']}** | **{'PASS' if r['pass'] else 'FAIL'}** | {r['ttft_ms']:.1f} | "
                    f"{r['dec_tps']:.1f} | {r['al']:.2f} | `{r['output_preview'][:110]}` |"
                )
            md.append(
                f"| **511K Needle ({needle_500k['prompt_tokens']:,} toks)** | **{'PASS' if needle_500k['pass'] else 'FAIL'}** | "
                f"**{needle_500k['api_ttft_ms']:,.1f}** ({needle_500k['api_prefill_tps']:,.1f} tok/s) | "
                f"**{needle_500k['api_decode_tps']:.1f}** (ver={needle_500k['eng_ver_ms']:.2f}ms) | {needle_500k['mean_al']:.2f} | "
                f"`{needle_500k['preview'][:110]}` |"
            )

            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(
                    {"health": h, "test_a": test_a_rows, "test_b": test_b_rows, "test_c_qa": test_c_qa, "needle_500k": needle_500k},
                    indent=2,
                ),
                encoding="utf-8",
            )
            args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
            print(f"\n[bench_wave4_8086_api] Saved JSON -> {args.out_json} and Markdown -> {args.out_md}", flush=True)
    finally:
        hw.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8086")
    ap.add_argument("--module", type=int, default=7)
    ap.add_argument("--title", default="Wave 4 Live HTTP SSE API Verification")
    ap.add_argument("--out-json", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_wave4_api.json"))
    ap.add_argument("--out-md", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_wave4_api.md"))
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
