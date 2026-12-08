import os
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TRUE End-to-End Live HTTP SSE API Wave 2 (Diverse Real-Prose 8K..500K + Needle 8K..500K + C=1..64) Suite (:8086)."""
from __future__ import annotations

import argparse
import array
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

SCRIPT_DIR = Path(__file__).resolve().parent
GATEWAY_DIR = SCRIPT_DIR.parent / "gateway"
DIRECT_DIR = SCRIPT_DIR.parent / "direct"
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B"))
CORPUS_BIN = DIRECT_DIR / "real_corpus_131k.i32.bin"

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(GATEWAY_DIR))

import bench_c64_live as c64  # noqa: E402
import qwen4_gateway as gw  # noqa: E402


def load_real_corpus_ids(path: Path = CORPUS_BIN) -> list[int]:
    raw = path.read_bytes()
    arr = array.array("i")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def build_real_corpus_prompt(
    tok: gw.Qwen4ChatTokenizer,
    corpus_ids: list[int],
    target_toks: int,
) -> dict[str, Any]:
    """Decode real diverse English+Code prose from real_corpus_131k.i32.bin looped cleanly to ~`target_toks` tokens."""
    header = "Below is a real technical document and source code excerpt:\n\n"
    tail = (
        "\n\n--- END EXCERPT ---\n"
        "Provide a concise 3-bullet technical summary of the main topics and code structures present in the excerpt above."
    )
    base_ids, _ = tok.render_chat_tokens(
        [{"role": "user", "content": header + tail}],
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    budget = max(256, target_toks - len(base_ids))
    # Tile corpus_ids cleanly to `budget` tokens, decode without special tokens so HTTP POST is pure UTF-8 prose!
    n_corp = len(corpus_ids)
    if budget <= n_corp:
        chosen = corpus_ids[:budget]
    else:
        reps, rem = divmod(budget, n_corp)
        chosen = corpus_ids * reps + corpus_ids[:rem]
    # Filter any special token IDs before decoding cleanly
    specials = tok.special_token_ids
    clean_ids = [t for t in chosen if t not in specials]
    body_text = tok.decode(clean_ids, skip_special_tokens=True)
    # Strip any stray literal control tags that could affect chat framing
    body_text = body_text.replace("<|im_start|>", "[im_start]").replace("<|im_end|>", "[im_end]")
    text = header + body_text + tail
    return {
        "stream_id": 0,
        "kind": "real_corpus",
        "target_toks": target_toks,
        "effort": "off",
        "messages": [{"role": "user", "content": text}],
        "payload_bytes": len(text.encode("utf-8")),
        "expect": [],
        "forbid": [],
    }


def build_prose_needle_prompt(tok: gw.Qwen4ChatTokenizer, target_toks: int) -> dict[str, Any]:
    """Build real technical prose prompt of ~`target_toks` tokens with needle ALPHA-7492-OMEGA at exact 50% depth."""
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
        "(2) state the Escalation SLA Window, and (3) summarize the failover procedure in two sentences."
    )
    header = "Archival Operations & Telemetry Specification:\n\n"
    base_ids, _ = tok.render_chat_tokens(
        [{"role": "user", "content": header + needle + tail}],
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    budget = max(0, target_toks - len(base_ids))

    templates = [
        "[Log {i:06d}] Telemetry node rack-{r:02d} reported coolant manifold delta {d:.1f} C across {n} optical transceivers after harmonic recalibration cycle {c}.\n",
        "[Log {i:06d}] Power distribution bus B-{r:02d} maintained phase margin {d:.1f} deg under {n} kW nominal rack load with zero CRC frame drops in window {c}.\n",
        "[Log {i:06d}] Storage controller array-{r:02d} verified {n} parity stripes at {d:.1f} GB/s sustained scrub throughput during maintenance epoch {c}.\n",
        "[Log {i:06d}] Cryogenic pressure transducer S-{r:02d} logged steady-state drift {d:.1f} mPa across {n} sensor channels in verification batch {c}.\n",
    ]
    sample_block = "".join(
        templates[k % 4].format(i=10000 + k, r=k % 16, d=12.4 + (k % 9) * 0.3, n=16 + (k % 48), c=100 + k)
        for k in range(16)
    )
    toks_per_line = len(tok.tokenize_segment(sample_block, allow_special=False)) / 16.0
    n_half = max(1, int(round((budget / 2.0) / toks_per_line)))

    def make_half(start_i: int, count: int) -> str:
        return "".join(
            templates[(start_i + k) & 3].format(
                i=start_i + k,
                r=(start_i + k) % 32,
                d=11.0 + ((start_i + k) % 37) * 0.2,
                n=12 + ((start_i + k) % 64),
                c=1000 + ((start_i + k) % 8999),
            )
            for k in range(count)
        )

    c1 = make_half(0, n_half)
    c2 = make_half(n_half, n_half)
    text = header + c1 + needle + c2 + tail
    return {
        "stream_id": 0,
        "kind": "needle",
        "target_toks": target_toks,
        "effort": "off",
        "messages": [{"role": "user", "content": text}],
        "payload_bytes": len(text.encode("utf-8")),
        "expect": ["ALPHA-7492-OMEGA"],
        "forbid": [],
    }


async def run_true_api_sse(
    client: httpx.AsyncClient,
    item: dict[str, Any],
    max_tokens: int,
) -> dict[str, Any]:
    """Measure TRUE client-side HTTP POST byte-0 -> first SSE token TTFT & live SSE decode throughput."""
    body = {
        "model": "Qwen4-35B-A3B",
        "messages": item["messages"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": item["effort"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_post0 = time.monotonic()
    t_first: float | None = None
    t_last: float | None = None
    parts: list[str] = []
    done_stats: dict[str, Any] = {}
    usage: dict[str, Any] = {}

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
                t_last = now
                parts.append(txt)
            if "x_qwen4_stats" in obj:
                done_stats = obj["x_qwen4_stats"]
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]

    t_end = time.monotonic()
    full_text = "".join(parts)
    pt = int(usage.get("prompt_tokens") or done_stats.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or done_stats.get("completion_tokens") or 0)
    api_ttft_ms = ((t_first - t_post0) * 1000.0) if t_first is not None else ((t_end - t_post0) * 1000.0)
    api_prefill_tps = (1000.0 * pt / api_ttft_ms) if api_ttft_ms > 0.1 else 0.0
    sse_dec_s = ((t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else 0.0)
    api_dec_tps = ((ct - 1) / sse_dec_s) if (ct > 1 and sse_dec_s > 1e-4) else done_stats.get("decode_tok_s", 0.0)
    eng_ttft_ms = float(done_stats.get("ttft_ms", api_ttft_ms))
    check_ok = (len(full_text.strip()) >= 15) and all(tok in full_text for tok in item["expect"])

    return {
        "kind": item.get("kind", "needle"),
        "target_toks": item["target_toks"],
        "payload_mb": round(item["payload_bytes"] / (1024.0 * 1024.0), 3),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "api_ttft_ms": round(api_ttft_ms, 1),
        "eng_ttft_ms": round(eng_ttft_ms, 1),
        "http_tok_ovh_ms": round(max(0.0, api_ttft_ms - eng_ttft_ms), 1),
        "api_prefill_tps": round(api_prefill_tps, 1),
        "eng_prefill_tps": round((1000.0 * pt / eng_ttft_ms) if eng_ttft_ms > 0.1 else 0.0, 1),
        "api_decode_tps": round(api_dec_tps, 1),
        "eng_decode_tps": round(float(done_stats.get("decode_tok_s", 0.0)), 1),
        "mean_al": round(float(done_stats.get("mean_accept_len", 1.0)), 2),
        "pass": check_ok,
        "preview": full_text[:180],
    }


def print_sweep_row(r: dict[str, Any]) -> None:
    hw_str = f"{r['hw']['mean_aip']:3.0f}%/{r['hw']['mean_w']:3.0f}W"
    print(
        f"{r['target_toks']:8d} | {r['prompt_tokens']:9d} | {r['payload_mb']:6.2f}M | "
        f"{r['api_ttft_ms']:8.1f}ms | {r['api_prefill_tps']:10.1f} | "
        f"{r['http_tok_ovh_ms']:6.1f}ms | {r['api_decode_tps']:6.1f}/s | "
        f"{r['mean_al']:4.2f} | {hw_str:>10s} | {'PASS' if r['pass'] else 'FAIL'}",
        flush=True,
    )


async def main_async(args: argparse.Namespace) -> None:
    tok = gw.Qwen4ChatTokenizer(MODEL_DIR)
    corpus_ids = load_real_corpus_ids()
    hw = c64.HwTelemetry(args.module)
    limits = httpx.Limits(max_connections=160, max_keepalive_connections=160)
    try:
        async with httpx.AsyncClient(base_url=args.url, timeout=900.0, limits=limits) as client:
            h = (await client.get("/health")).json()
            print(f"[bench_warroom_500k_api] Connected to {args.url} | health={json.dumps(h)}", flush=True)
            assert h.get("max_ctx") == 524288, f"Expected max_ctx==524288, got {h}"
            assert h.get("kv_slots") == 64, f"Expected kv_slots==64, got {h}"
            assert h.get("kv_pages") >= 3072, f"Expected kv_pages>=3072, got {h}"
            assert h.get("kv_pool_tokens") >= 786432, f"Expected kv_pool_tokens>=786432, got {h}"

            # 1. Warmup: 1x 8K real-corpus prefill + short C=16/32/64 bursts so all lazy SCAL plans are warm!
            print("[bench_warroom_500k_api] Warming up 8K prefill + C=16/32/64 buckets...", flush=True)
            await run_true_api_sse(client, build_real_corpus_prompt(tok, corpus_ids, 8192), max_tokens=16)
            await asyncio.gather(*[c64.run_one_stream(client, it, 32, time.monotonic()) for it in c64.build_prompts("general", 16)])
            await asyncio.gather(*[c64.run_one_stream(client, it, 32, time.monotonic()) for it in c64.build_prompts("general", 32)])
            await asyncio.gather(*[c64.run_one_stream(client, it, 16, time.monotonic()) for it in c64.build_prompts("general", 64)])

            hdr = (
                f"{'Target':>8s} | {'PromptTok':>9s} | {'POST MB':>7s} | {'API TTFT':>10s} | {'API PF t/s':>10s} | "
                f"{'HTTP+Tok':>8s} | {'SSE Dec':>8s} | {'AL':>4s} | {'AIP / W':>10s} | {'Check'}"
            )
            sep = "-" * 114

            # 2. TRUE End-to-End Live HTTP SSE Diverse Real-Prose Sweep (real_corpus_131k.i32.bin -> UTF-8!)
            real_lengths = [8192, 32768, 131072, 250000, 500000]
            print("\n=== 1. TRUE LIVE HTTP SSE DIVERSE REAL-PROSE SWEEP (real_corpus_131k -> UTF-8, 8K .. 500K) ===", flush=True)
            print(hdr)
            print(sep)
            real_rows: list[dict[str, Any]] = []
            for target in real_lengths:
                item = build_real_corpus_prompt(tok, corpus_ids, target)
                hw.reset()
                row = await run_true_api_sse(client, item, max_tokens=args.real_max_tokens)
                row["hw"] = hw.snapshot_and_reset().__dict__
                real_rows.append(row)
                print_sweep_row(row)

            # 3. TRUE End-to-End Live HTTP SSE 50%-Depth Needle Recall Sweep (8K, 131K, 250K, 500K)
            needle_lengths = [8192, 131072, 250000, 500000]
            print("\n=== 2. TRUE LIVE HTTP SSE NEEDLE RECALL SWEEP (ALPHA-7492-OMEGA @ 50% DEPTH, 8K .. 500K) ===", flush=True)
            print(hdr)
            print(sep)
            needle_rows: list[dict[str, Any]] = []
            for target in needle_lengths:
                item = build_prose_needle_prompt(tok, target)
                hw.reset()
                row = await run_true_api_sse(client, item, max_tokens=args.needle_max_tokens)
                row["hw"] = hw.snapshot_and_reset().__dict__
                needle_rows.append(row)
                print_sweep_row(row)

            r500 = needle_rows[-1]
            print(f"\n[500K Needle Preview] prompt={r500['prompt_tokens']:,} toks | pass={r500['pass']} | preview={r500['preview']!r}\n", flush=True)

            # 4. Quick Live C = 1 / 16 / 32 / 64 Zero-Regression Sanity Check
            print("=== 3. LIVE C = 1 / 16 / 32 / 64 ZERO-REGRESSION SANITY CHECK ===", flush=True)
            c1_rows: list[dict[str, Any]] = []
            for cid, label, item in [
                ("c1_json", "C=1 JSON", c64.build_prompts("json", 1)[0]),
                ("c1_math", "C=1 Math", c64.build_prompts("math_logic", 1)[0]),
            ]:
                hw.reset()
                r = await c64.run_one_stream(client, item, 128, time.monotonic())
                hw_s = hw.snapshot_and_reset()
                st = r["stats"]
                row = {
                    "id": cid,
                    "label": label,
                    "prompt_tokens": st.get("prompt_tokens", 0),
                    "gen_tokens": st.get("completion_tokens", 0),
                    "ttft_ms": round(r["wall_ttft_ms"], 1),
                    "dec_tps": st.get("decode_tok_s", 0.0),
                    "al": st.get("mean_accept_len", 1.0),
                    "pass": r["coherent"],
                    "hw": hw_s.__dict__,
                }
                c1_rows.append(row)
                print(
                    f"  {label:12s} | pt={row['prompt_tokens']:4d} | gen={row['gen_tokens']:3d} | "
                    f"TTFT={row['ttft_ms']:6.1f}ms | dec={row['dec_tps']:5.1f} tok/s (AL={row['al']:.2f}) | "
                    f"{hw_s.mean_aip:3.0f}%/{hw_s.mean_w:3.0f}W | {'PASS' if row['pass'] else 'FAIL'}",
                    flush=True,
                )

            print(
                f"\n{'Test':22s} | {'Eff / Pk':>8s} | {'AggStd/s':>9s} | {'E2E t/s':>8s} | "
                f"{'PerStr':>6s} | {'AL':>4s} | {'TTFT50':>8s} | {'ITL50':>6s} | "
                f"{'AIP/W':>10s} | {'/health':>7s} | {'Pass'}"
            )
            print("-" * 124)
            conc_rows: list[dict[str, Any]] = []
            for label, sc, conc, mt in [
                ("C=16 json", "json", 16, 128),
                ("C=16 general", "general", 16, 128),
                ("C=32 json", "json", 32, 128),
                ("C=64 general", "general", 64, 96),
            ]:
                row = await c64.run_concurrent_wave(client, label, sc, conc, conc, mt, hw)
                conc_rows.append(row)
                c64.print_row(row)

            # Build Markdown Report
            def add_sweep_md(title: str, rows: list[dict[str, Any]], check_hdr: str, out: list[str]) -> None:
                out.append(f"\n#### {title}\n")
                out.append(f"| Target | API Prompt Tokens | POST Body | True API TTFT (ms) | True API Prefill (tok/s) | Engine TTFT (ms) | HTTP+Tok Ovh (ms) | Live SSE Decode (tok/s) | Mean AL | AIP / Watts | {check_hdr} |")
                out.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
                for r in rows:
                    out.append(
                        f"| **{r['target_toks']:,}** | {r['prompt_tokens']:,} | {r['payload_mb']:.2f} MB | "
                        f"**{r['api_ttft_ms']:,.1f}** | **{r['api_prefill_tps']:,.1f}** | "
                        f"{r['eng_ttft_ms']:,.1f} | {r['http_tok_ovh_ms']:.1f} | "
                        f"**{r['api_decode_tps']:.1f}** | {r['mean_al']:.2f} | "
                        f"{r['hw']['mean_aip']:.0f}% / {r['hw']['mean_w']:.0f}W | **{'PASS' if r['pass'] else 'FAIL'}** |"
                    )

            md_lines = [
                "### Qwen4-35B-A3B (BF16, 1× Gaudi2 :8086) — Wave 2 `512K` (`BF16_PURE` Exact) True Live HTTP SSE API Verification\n",
                f"- **Health**: `{json.dumps(h)}`",
            ]
            add_sweep_md("1. Diverse Real-Prose (`real_corpus_131k` UTF-8) Live HTTP SSE Prefill & Decode (`8K .. 500K`)", real_rows, "Coherent", md_lines)
            add_sweep_md("2. `50%`-Depth Needle Recall (`ALPHA-7492-OMEGA`) Live HTTP SSE Sweep (`8K .. 500K`)", needle_rows, "Needle", md_lines)

            md_lines.append("\n#### 3. Live `C = 1 / 16 / 32 / 64` Zero-Regression Sanity Check\n")
            md_lines.append("| Test | Prompt / Eff-Peak | Agg Steady (tok/s) | E2E (tok/s) | Per-Stream (tok/s) | Mean AL | TTFT P50 (ms) | ITL P50 (ms) | AIP / Watts | Pass |")
            md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for c in c1_rows:
                md_lines.append(
                    f"| **{c['label']}** | pt={c['prompt_tokens']} (1/1) | **{c['dec_tps']:.1f}** | — | "
                    f"{c['dec_tps']:.1f} | {c['al']:.2f} | {c['ttft_ms']:.1f} | — | "
                    f"{c['hw']['mean_aip']:.0f}% / {c['hw']['mean_w']:.0f}W | **{'PASS' if c['pass'] else 'FAIL'}** |"
                )
            for r in conc_rows:
                md_lines.append(
                    f"| **{r['label']}** | {r['eff_conc']:.2f} / {r['peak_active']} | **{r['agg_steady_tps']:.1f}** | "
                    f"**{r['e2e_tps']:.1f}** | {r['per_stream_tps']:.1f} | {r['mean_al']:.2f} | "
                    f"{r['ttft_p50_ms']:.1f} | {r['itl_p50_ms']:.1f} | "
                    f"{r['hw']['mean_aip']:.0f}% / {r['hw']['mean_w']:.0f}W | **{r['coherent_pass']}** |"
                )

            md = "\n".join(md_lines) + "\n"
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps({"health": h, "real_corpus": real_rows, "needle": needle_rows, "c1": c1_rows, "conc": conc_rows}, indent=2),
                encoding="utf-8",
            )
            args.out_md.write_text(md, encoding="utf-8")
            print(f"\n[bench_warroom_500k_api] Saved JSON -> {args.out_json} and Markdown -> {args.out_md}", flush=True)
    finally:
        hw.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8086")
    ap.add_argument("--module", type=int, default=7)
    ap.add_argument("--real-max-tokens", type=int, default=64)
    ap.add_argument("--needle-max-tokens", type=int, default=96)
    ap.add_argument("--out-json", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_wave2_api.json"))
    ap.add_argument("--out-md", type=Path, default=Path(str(Path(__file__).resolve().parents[1]) + "/logs/live_8086_wave2_api.md"))
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
