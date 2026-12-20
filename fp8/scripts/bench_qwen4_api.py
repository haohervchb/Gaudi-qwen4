#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live OpenAI HTTP/SSE Verification & Benchmark Suite for Qwen4-35B-A3B-FP8.

Verifies and benchmarks the full serving stack (`qwen4_serve` + `qwen4_gateway.py`):
  1. GET /health, GET /v1/models (incl. -Instant alias), GET /stats
  2. POST /v1/completions (non-streaming + SSE streaming)
  3. POST /v1/chat/completions Instant / thinking OFF (alias + reasoning_effort="off")
  4. POST /v1/chat/completions Thinking ON (reasoning_effort="high", clean reasoning_content/content split)
  5. POST /v1/chat/completions XML <tool_call> -> OpenAI tool_calls (non-streaming + SSE streaming)
  6. Multi-turn chat warm HBM prefix cache hit check (Turn 1 -> Turn 2 extension)
  7. Concurrent SSE streaming throughput sweep (C = 1, 2, 4; per-stream & aggregate tok/s + TTFT + mean AL)
  8. Mid-stream client-abort cancellation test (MSG_CANCEL preemption + clean slot recovery)

Usage:
  python3 fp8/scripts/bench_qwen4_api.py \
      --base-url http://127.0.0.1:8084 --max-tokens 128 --concurrency 1,2,4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name, e.g. Paris",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["location"],
            },
        },
    }
]


@dataclass
class StreamResult:
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    chunks: int = 0
    reasoning: str = ""
    content: str = ""
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    x_stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)


async def run_sse_request(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
) -> StreamResult:
    t0 = time.perf_counter()
    res = StreamResult()
    first_tok_ts: float | None = None

    async with client.stream("POST", url, json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.aiter_lines():
            line = raw_line.strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            res.chunks += 1
            if "usage" in obj and obj["usage"]:
                res.usage = obj["usage"]
            if "x_qwen4_stats" in obj and obj["x_qwen4_stats"]:
                res.x_stats = obj["x_qwen4_stats"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason") is not None:
                res.finish_reason = ch["finish_reason"]

            if "delta" in ch and isinstance(ch["delta"], dict):
                d = ch["delta"]
                if d.get("reasoning_content"):
                    if first_tok_ts is None:
                        first_tok_ts = time.perf_counter()
                    res.reasoning += d["reasoning_content"]
                if d.get("content"):
                    if first_tok_ts is None:
                        first_tok_ts = time.perf_counter()
                    res.content += d["content"]
                if d.get("tool_calls"):
                    if first_tok_ts is None:
                        first_tok_ts = time.perf_counter()
                    res.tool_calls.extend(d["tool_calls"])
            elif "text" in ch and ch["text"]:
                if first_tok_ts is None:
                    first_tok_ts = time.perf_counter()
                res.text += ch["text"]

    t1 = time.perf_counter()
    res.total_ms = (t1 - t0) * 1e3
    res.ttft_ms = ((first_tok_ts - t0) * 1e3) if first_tok_ts is not None else res.total_ms
    return res


def extract_decode_tps(x_stats: dict[str, Any], total_ms: float, ttft_ms: float) -> tuple[int, float, float]:
    ct = int(x_stats.get("completion_tokens", 0))
    dec_ms = float(x_stats.get("decode_ms", 0.0))
    mean_al = float(x_stats.get("mean_al", 1.0))
    if ct > 0 and dec_ms > 0.0:
        tps = ct / (dec_ms * 1e-3)
    elif ct > 0 and total_ms > ttft_ms:
        tps = ct / ((total_ms - ttft_ms) * 1e-3)
    elif ct > 0 and total_ms > 0.0:
        tps = ct / (total_ms * 1e-3)
    else:
        tps = 0.0
    return ct, tps, mean_al


async def test_health_models_stats(client: httpx.AsyncClient, base_url: str) -> CheckResult:
    rh = await client.get(f"{base_url}/health")
    rh.raise_for_status()
    health = rh.json()
    assert health.get("status") == "ok", f"Unexpected /health: {health}"
    assert health.get("ready") is True, f"Engine not ready: {health}"

    rm = await client.get(f"{base_url}/v1/models")
    rm.raise_for_status()
    models_data = rm.json()
    model_ids = [m["id"] for m in models_data.get("data", [])]
    assert "Qwen4-35B-A3B-FP8" in model_ids, f"Missing base model in {model_ids}"
    assert any("instant" in m.lower() for m in model_ids), f"Missing -Instant alias in {model_ids}"

    rs = await client.get(f"{base_url}/stats")
    rs.raise_for_status()
    stats = rs.json()
    assert stats.get("status") == "ok", f"Unexpected /stats: {stats}"
    assert isinstance(stats.get("engine"), dict) and isinstance(stats.get("gateway"), dict)

    eng = stats["engine"]
    hbm_gib = float(eng.get("hbm_used_mb", 0.0)) / 1024.0
    summary = (
        f"ready=True spec={eng.get('spec_mode')} mod={eng.get('module_id')} "
        f"slots={eng.get('max_slots')} ctx_cap={eng.get('ctx_cap')} "
        f"hbm={hbm_gib:.2f}GiB models={len(model_ids)}"
    )
    return CheckResult("health_models_stats", True, summary, {"health": health, "models": model_ids})


async def test_completions_raw(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    max_tokens: int,
) -> CheckResult:
    prompt = "The capital of France is"
    # Non-streaming
    r = await client.post(
        f"{base_url}/v1/completions",
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": min(max_tokens, 48),
            "temperature": 0.0,
            "presence_penalty": 0.0,
        },
    )
    r.raise_for_status()
    j = r.json()
    assert j.get("object") == "text_completion"
    non_stream_text = j["choices"][0]["text"]
    assert len(non_stream_text.strip()) > 0, f"Empty /v1/completions text: {j}"
    assert j["usage"]["completion_tokens"] > 0

    # Streaming
    sr = await run_sse_request(
        client,
        f"{base_url}/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": min(max_tokens, 64),
            "temperature": 0.0,
            "presence_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert len(sr.text.strip()) > 0, "Empty streaming /v1/completions text"
    assert sr.finish_reason in ("stop", "length"), f"Bad finish_reason: {sr.finish_reason}"
    ct, tps, al = extract_decode_tps(sr.x_stats, sr.total_ms, sr.ttft_ms)
    assert ct > 0 and sr.usage.get("completion_tokens", 0) > 0
    return CheckResult(
        "completions_raw",
        True,
        f"non-stream+SSE OK | tok={ct} TTFT={sr.ttft_ms:.1f}ms dec={tps:.1f} tok/s AL={al:.2f}",
        {"tokens": ct, "ttft_ms": sr.ttft_ms, "decode_tps": tps, "mean_al": al},
    )


async def test_chat_instant(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    max_tokens: int,
) -> CheckResult:
    # 1. Non-streaming via -Instant alias
    instant_model = f"{model}-Instant" if "instant" not in model.lower() else model
    r = await client.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": instant_model,
            "messages": [{"role": "user", "content": "Name the capital of France in one short sentence."}],
            "max_tokens": min(max_tokens, 64),
            "temperature": 0.0,
            "presence_penalty": 0.0,
        },
    )
    r.raise_for_status()
    j = r.json()
    msg = j["choices"][0]["message"]
    assert msg.get("content", "").strip(), f"Empty instant content: {j}"
    assert not msg.get("reasoning_content"), f"Unexpected reasoning_content in Instant mode: {msg}"
    assert j.get("x_qwen4_stats", {}).get("reasoning_effort") == "off"

    # 2. Streaming via explicit reasoning_effort="off"
    sr = await run_sse_request(
        client,
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "reasoning_effort": "off",
            "messages": [{"role": "user", "content": "Give a concise one-sentence answer: what is the capital of France?"}],
            "max_tokens": min(max_tokens, 64),
            "temperature": 0.0,
            "presence_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert sr.content.strip(), "Empty streaming instant content"
    assert not sr.reasoning, f"Unexpected reasoning stream in off mode: {sr.reasoning!r}"
    assert sr.finish_reason in ("stop", "length")
    ct, tps, al = extract_decode_tps(sr.x_stats, sr.total_ms, sr.ttft_ms)
    return CheckResult(
        "chat_instant",
        True,
        f"Instant alias + off SSE OK | tok={ct} TTFT={sr.ttft_ms:.1f}ms dec={tps:.1f} tok/s AL={al:.2f}",
        {"tokens": ct, "ttft_ms": sr.ttft_ms, "decode_tps": tps, "mean_al": al, "sample": sr.content[:60]},
    )


async def test_chat_thinking(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    max_tokens: int,
) -> CheckResult:
    # 1. Non-streaming with reasoning_effort="low" (fast thinking budget on live model)
    r = await client.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model,
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "What is 17 * 23? Think briefly, then give the answer."}],
            "max_tokens": max(max_tokens, 128),
            "temperature": 0.0,
        },
    )
    r.raise_for_status()
    j = r.json()
    msg = j["choices"][0]["message"]
    assert msg.get("reasoning_content", "").strip(), f"Expected non-empty reasoning_content: {msg}"
    assert "<think>" not in msg.get("content", "") and "</think>" not in msg.get("content", "")

    # 2. Streaming with reasoning_effort="low"
    sr = await run_sse_request(
        client,
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "What is the capital of France? Think very briefly then answer."}],
            "max_tokens": max(max_tokens, 128),
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert sr.reasoning.strip(), "Expected reasoning_content in streaming thinking mode"
    assert "<think>" not in sr.content and "</think>" not in sr.content
    ct, tps, al = extract_decode_tps(sr.x_stats, sr.total_ms, sr.ttft_ms)
    return CheckResult(
        "chat_thinking",
        True,
        f"reasoning={len(sr.reasoning)}c content={len(sr.content)}c | tok={ct} TTFT={sr.ttft_ms:.1f}ms dec={tps:.1f} tok/s AL={al:.2f}",
        {
            "tokens": ct,
            "ttft_ms": sr.ttft_ms,
            "decode_tps": tps,
            "mean_al": al,
            "reasoning_chars": len(sr.reasoning),
            "content_chars": len(sr.content),
        },
    )


async def test_chat_xml_tool_call(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    max_tokens: int,
) -> CheckResult:
    req_base = {
        "model": model,
        "reasoning_effort": "off",
        "messages": [
            {
                "role": "user",
                "content": "Call the get_weather tool right now to check the weather in Paris in celsius.",
            }
        ],
        "tools": WEATHER_TOOLS,
        "max_tokens": max(max_tokens, 128),
        "temperature": 0.0,
        "presence_penalty": 0.0,
    }
    # 1. Non-streaming
    r = await client.post(f"{base_url}/v1/chat/completions", json=req_base)
    r.raise_for_status()
    j = r.json()
    ch = j["choices"][0]
    tcs = ch["message"].get("tool_calls") or []
    assert len(tcs) >= 1, f"Expected tool_calls in non-streaming response: {j}"
    assert ch["finish_reason"] == "tool_calls", f"Expected finish_reason='tool_calls', got {ch['finish_reason']}"
    fn = tcs[0]["function"]
    assert fn["name"] == "get_weather", f"Unexpected tool name: {fn}"
    parsed_args = json.loads(fn["arguments"])
    assert isinstance(parsed_args, dict) and "location" in parsed_args, f"Unexpected tool args: {parsed_args}"

    # 2. Streaming
    sr = await run_sse_request(
        client,
        f"{base_url}/v1/chat/completions",
        {**req_base, "stream": True, "stream_options": {"include_usage": True}},
    )
    assert len(sr.tool_calls) >= 1, f"Expected tool_calls in SSE stream, got content={sr.content!r}"
    assert sr.finish_reason == "tool_calls", f"Expected SSE finish_reason='tool_calls', got {sr.finish_reason}"
    sfn = sr.tool_calls[0]["function"]
    sargs = json.loads(sfn["arguments"])
    assert sfn["name"] == "get_weather" and "location" in sargs

    return CheckResult(
        "chat_xml_tool_call",
        True,
        f"non-stream+SSE XML->tool_calls OK | fn={sfn['name']} args={sargs}",
        {"tool_name": sfn["name"], "arguments": sargs, "ttft_ms": sr.ttft_ms},
    )


async def test_multiturn_prefix_cache(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
) -> CheckResult:
    st0 = (await client.get(f"{base_url}/stats")).json()
    hits_before = int(st0["engine"].get("prefix_cache_hits", 0))

    long_sys = (
        "You are a precise technical assistant. "
        + "Always answer concisely and accurately. " * 20
    )
    msgs_t1 = [
        {"role": "system", "content": long_sys},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    r1 = await client.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model,
            "reasoning_effort": "off",
            "messages": msgs_t1,
            "max_tokens": 48,
            "temperature": 0.0,
            "presence_penalty": 0.0,
        },
    )
    r1.raise_for_status()
    j1 = r1.json()
    reply1 = j1["choices"][0]["message"]["content"]
    ttft1 = float(j1.get("x_qwen4_stats", {}).get("ttft_ms", 0.0))

    msgs_t2 = msgs_t1 + [
        {"role": "assistant", "content": reply1},
        {"role": "user", "content": "And what country is that city in?"},
    ]
    r2 = await client.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model,
            "reasoning_effort": "off",
            "messages": msgs_t2,
            "max_tokens": 48,
            "temperature": 0.0,
            "presence_penalty": 0.0,
        },
    )
    r2.raise_for_status()
    j2 = r2.json()
    assert j2["choices"][0]["message"]["content"].strip()
    ttft2 = float(j2.get("x_qwen4_stats", {}).get("ttft_ms", 0.0))

    st1 = (await client.get(f"{base_url}/stats")).json()
    hits_after = int(st1["engine"].get("prefix_cache_hits", 0))
    assert hits_after >= hits_before + 1, (
        f"Expected warm prefix cache hit on Turn 2! before={hits_before} after={hits_after}"
    )

    return CheckResult(
        "multiturn_prefix_cache",
        True,
        f"prefix_cache_hits {hits_before}->{hits_after} | TTFT T1={ttft1:.2f}ms -> T2={ttft2:.2f}ms",
        {"hits_before": hits_before, "hits_after": hits_after, "turn1_ttft_ms": ttft1, "turn2_ttft_ms": ttft2},
    )


async def test_concurrency_level(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    conc: int,
    max_tokens: int,
) -> CheckResult:
    prompts = [
        f"[Request #{i} / C={conc}] Explain in a clear, structured paragraph how modern compilers optimize loops and memory access."
        for i in range(conc)
    ]

    async def one_req(p: str) -> StreamResult:
        return await run_sse_request(
            client,
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "reasoning_effort": "off",
                "messages": [{"role": "user", "content": p}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "presence_penalty": 0.0,
                "ignore_eos": True,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )

    t0 = time.perf_counter()
    results = await asyncio.gather(*(one_req(p) for p in prompts))
    wall_s = time.perf_counter() - t0

    tot_toks = 0
    ttfts: list[float] = []
    stream_tps: list[float] = []
    als: list[float] = []
    for r in results:
        ct, tps, al = extract_decode_tps(r.x_stats, r.total_ms, r.ttft_ms)
        assert ct > 0, f"Concurrent stream produced 0 tokens: {r}"
        assert r.finish_reason in ("stop", "length"), f"Unexpected finish_reason: {r.finish_reason}"
        tot_toks += ct
        ttfts.append(r.ttft_ms)
        stream_tps.append(tps)
        als.append(al)

    agg_tps = tot_toks / max(wall_s, 1e-6)
    avg_ttft = sum(ttfts) / len(ttfts)
    max_ttft = max(ttfts)
    avg_tps = sum(stream_tps) / len(stream_tps)
    avg_al = sum(als) / len(als)

    summary = (
        f"C={conc} OK | tot_tok={tot_toks} wall={wall_s:.2f}s "
        f"agg={agg_tps:.1f} tok/s per_stream={avg_tps:.1f} tok/s "
        f"TTFT(avg/max)={avg_ttft:.1f}/{max_ttft:.1f}ms AL={avg_al:.2f}"
    )
    return CheckResult(
        f"concurrency_C{conc}",
        True,
        summary,
        {
            "concurrency": conc,
            "total_tokens": tot_toks,
            "wall_s": round(wall_s, 3),
            "agg_tps": round(agg_tps, 2),
            "avg_stream_tps": round(avg_tps, 2),
            "avg_ttft_ms": round(avg_ttft, 2),
            "max_ttft_ms": round(max_ttft, 2),
            "mean_al": round(avg_al, 3),
        },
    )


async def test_midstream_cancel(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
) -> CheckResult:
    st0 = (await client.get(f"{base_url}/stats")).json()
    eng_c0 = int(st0["engine"].get("requests_cancelled", 0))
    gw_c0 = int(st0["gateway"].get("requests_cancelled", 0))

    # Open a dedicated HTTP client so closing it immediately drops the TCP socket mid-stream!
    chunks_seen = 0
    async with httpx.AsyncClient(timeout=30.0) as abort_client:
        async with abort_client.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "reasoning_effort": "off",
                "messages": [{"role": "user", "content": "Count sequentially from 1 to 500 with explanations."}],
                "max_tokens": 512,
                "ignore_eos": True,
                "temperature": 0.0,
                "presence_penalty": 0.0,
                "stream": True,
            },
        ) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                if raw_line.startswith("data:") and "[DONE]" not in raw_line:
                    chunks_seen += 1
                    if chunks_seen >= 3:
                        break
        # Exiting `async with` aborts the HTTP stream immediately!

    assert chunks_seen >= 1, "Did not receive any SSE chunks before abort"

    # Wait up to 3.0s for MSG_CANCEL to propagate and active_slots to return to 0
    deadline = time.monotonic() + 3.0
    eng_c1 = eng_c0
    gw_c1 = gw_c0
    active_slots = -1
    while time.monotonic() < deadline:
        st1 = (await client.get(f"{base_url}/stats")).json()
        eng_c1 = int(st1["engine"].get("requests_cancelled", 0))
        gw_c1 = int(st1["gateway"].get("requests_cancelled", 0))
        active_slots = int(st1["engine"].get("active_slots", -1))
        if active_slots == 0 and (eng_c1 > eng_c0 or gw_c1 > gw_c0):
            break
        await asyncio.sleep(0.05)

    assert active_slots == 0, f"Leaked active_slots={active_slots} after mid-stream cancel!"
    assert eng_c1 > eng_c0 or gw_c1 > gw_c0, (
        f"Cancel counter did not increment! engine {eng_c0}->{eng_c1}, gateway {gw_c0}->{gw_c1}"
    )

    # Verify a fresh request succeeds cleanly right after cancel
    r_after = await client.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model,
            "reasoning_effort": "off",
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "presence_penalty": 0.0,
        },
    )
    r_after.raise_for_status()
    assert r_after.json()["choices"][0]["message"]["content"].strip()

    return CheckResult(
        "midstream_cancel",
        True,
        f"aborted after {chunks_seen} chunks | eng_cancel {eng_c0}->{eng_c1} gw_cancel {gw_c0}->{gw_c1} active_slots=0 recovery=OK",
        {
            "chunks_before_abort": chunks_seen,
            "engine_cancelled_before": eng_c0,
            "engine_cancelled_after": eng_c1,
            "gateway_cancelled_before": gw_c0,
            "gateway_cancelled_after": gw_c1,
        },
    )


async def run_suite(args: argparse.Namespace) -> int:
    base_url = args.base_url.rstrip("/")
    concs = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    results: list[CheckResult] = []

    timeout = httpx.Timeout(connect=10.0, read=args.timeout, write=30.0, pool=10.0)
    limits = httpx.Limits(max_connections=max(16, max(concs, default=4) * 4))
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        tests: list[tuple[str, Any]] = [
            ("health_models_stats", lambda: test_health_models_stats(client, base_url)),
            ("completions_raw", lambda: test_completions_raw(client, base_url, args.model, args.max_tokens)),
            ("chat_instant", lambda: test_chat_instant(client, base_url, args.model, args.max_tokens)),
            ("chat_thinking", lambda: test_chat_thinking(client, base_url, args.model, args.max_tokens)),
            ("chat_xml_tool_call", lambda: test_chat_xml_tool_call(client, base_url, args.model, args.max_tokens)),
            ("multiturn_prefix_cache", lambda: test_multiturn_prefix_cache(client, base_url, args.model)),
        ]
        for c in concs:
            tests.append((f"concurrency_C{c}", lambda c=c: test_concurrency_level(client, base_url, args.model, c, args.max_tokens)))
        if not args.skip_cancel:
            tests.append(("midstream_cancel", lambda: test_midstream_cancel(client, base_url, args.model)))

        for name, fn in tests:
            try:
                res = await fn()
            except Exception as e:
                res = CheckResult(name, False, f"EXCEPTION: {type(e).__name__}: {e}")
            results.append(res)
            tag = "PASS" if res.passed else "FAIL"
            print(f"[{tag}] {res.name:24s} | {res.summary}", flush=True)

        # Fetch final telemetry snapshot
        final_stats: dict[str, Any] = {}
        try:
            rs = await client.get(f"{base_url}/stats")
            if rs.status_code == 200:
                final_stats = rs.json()
        except Exception:
            pass

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print("=" * 96)
    print(f"SUMMARY: {passed}/{total} checks passed against {base_url}")
    if final_stats:
        eng = final_stats.get("engine", {})
        print(
            f"FINAL ENGINE STATS: completed={eng.get('requests_completed')} "
            f"cancelled={eng.get('requests_cancelled')} errors={eng.get('requests_errors')} "
            f"prefix_hits={eng.get('prefix_cache_hits')} active_slots={eng.get('active_slots')} "
            f"warm_slots={eng.get('warm_slots')} mean_al={eng.get('mean_al')}"
        )
    print("=" * 96)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base_url": base_url,
                    "passed": passed,
                    "total": total,
                    "results": [
                        {"name": r.name, "passed": r.passed, "summary": r.summary, "metrics": r.metrics}
                        for r in results
                    ],
                    "final_stats": final_stats,
                },
                f,
                indent=2,
            )

    return 0 if passed == total else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B-FP8 Live OpenAI HTTP/SSE Benchmark & Verification Suite")
    ap.add_argument("--base-url", default="http://127.0.0.1:8084")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--concurrency", default="1,2,4", help="Comma-separated concurrency levels (default: 1,2,4)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--skip-cancel", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    sys.exit(asyncio.run(run_suite(args)))


if __name__ == "__main__":
    main()
