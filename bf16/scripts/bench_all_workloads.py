#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Apples-to-Apples 6-Workload x 9-Length Live Benchmark Matrix for Qwen4-35B-A3B (BF16).

Modeled on GaudiInfer / llm_speedtest full-matrix evaluation:
  - 6 Workloads : General, Code, Structured JSON, Prose & QA, Doc QA, Math & Logic
  - 9 Lengths   : 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072
  - Backends    :
      * gateway : Live OpenAI SSE HTTP (`POST /v1/chat/completions`, stream=True)
      * ipc     : Direct QWN4 binary Unix-socket IPC to `qwen4_serve`
  - Zero-torch  : Uses `Qwen4ChatTokenizer` (`tiktoken` + `encoding_qwen4.py`) for exact token counts.
  - Telemetry   : Optional 50ms `hl-smi` AIP Util (%) & Power (W) sampler strictly for modules {1,4,6,7}.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

GATEWAY_DIR = Path(str(Path(__file__).resolve().parents[1]) + "/gateway")
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B"))
sys.path.insert(0, str(GATEWAY_DIR))

import qwen4_gateway as gw  # noqa: E402

ALLOWED_MODULE_PCI: dict[int, str] = {
    1: "0000:44:00.0",
    4: "0000:cc:00.0",
    6: "0000:b3:00.0",
    7: "0000:b4:00.0",
}

DEFAULT_LENGTHS = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]

WORKLOAD_SPECS: list[dict[str, Any]] = [
    {
        "id": "general",
        "name": "General",
        "effort": "off",
        "question": (
            "Synthesize the key cross-domain operational principles from the notes above into a structured "
            "engineering brief covering measurement stability, failure modes, and calibration discipline."
        ),
    },
    {
        "id": "code",
        "name": "Code",
        "effort": "off",
        "question": (
            "Write a clean, self-contained Python 3.12 module implementing a typed `@dataclass` record parser, "
            "a ring-buffer aggregator with O(1) percentile tracking, and unit assertions for the telemetry schema above."
        ),
    },
    {
        "id": "json",
        "name": "Structured JSON",
        "effort": "off",
        "question": (
            "Transform the final service configuration block above into updated JSON by setting `version` to "
            "`\"3.0.0\"`, `replicas` to `12`, `storage.retention_days` to `90`, and `logging.level` to `\"warn\"`. "
            "Keep all other fields, keys, and ordering identical. Output ONLY valid JSON."
        ),
    },
    {
        "id": "prose_qa",
        "name": "Prose & QA",
        "effort": "off",
        "question": (
            "Write a clear three-paragraph analytical essay explaining how the historical, environmental, and "
            "institutional patterns described in the anthology above illustrate feedback loops in complex systems."
        ),
    },
    {
        "id": "doc_qa",
        "name": "Doc QA",
        "effort": "off",
        "question": (
            "Based strictly on the archival specification above: (1) state the exact Audit Verification Code, "
            "(2) state the Escalation SLA Window, and (3) briefly summarize the failover procedure."
        ),
    },
    {
        "id": "math_logic",
        "name": "Math & Logic",
        "effort": "high",
        "question": (
            "A cluster has 8 accelerators. Each accelerator processes 12 batches per minute at 450 watts during peak "
            "compute and 90 watts idle. If a job runs 40 minutes at 75% duty cycle across 6 active cards while 2 cards "
            "stay idle, compute (a) total batches processed and (b) total energy consumed in kilowatt-hours. Show every step."
        ),
    },
]


# ---- Diverse Domain Filler Generators (Zero Trivial Repetition!) ----
def _general_para(i: int) -> str:
    domains = [
        ("orbital mechanics", "Keplerian elements", "apogee drift", "perturbative harmonics"),
        ("marine biology", "abyssal vents", "chemosynthetic mats", "thermal plumes"),
        ("compiler design", "SSA dominance frontiers", "register coalescing", "loop-invariant hoisting"),
        ("distributed consensus", "vector clocks", "quorum intersection", "leader leases"),
        ("signal processing", "polyphase filterbanks", "Nyquist aliasing", "windowed FFTs"),
        ("glaciology", "basal meltwater", "calving fronts", "ice-core isotopes"),
        ("metallurgy", "martensitic quenching", "grain-boundary slip", "annealing twins"),
        ("acoustic engineering", "Helmholtz resonators", "reverberation decay", "modal damping"),
    ]
    d, a, b, c = domains[i % len(domains)]
    return (
        f"[Note {i + 1}, Rev {1 + i // len(domains)}.{i % 7}] Empirical logs in {d} ({1972 + (i * 13) % 52}) "
        f"track coupling between {a} and {b} across {12 + (i * 7) % 64} sensors. Median readings held at "
        f"{110 + (i * 37) % 780}.{i % 10} units whenever {c} compensation ran every {6 + (i % 18)} hours.\n"
    )


def _code_para(i: int) -> str:
    mods = ["ingestor", "router", "compactor", "scheduler", "validator", "exporter"]
    m = mods[i % len(mods)]
    return (
        f"# Module {i + 1}: {m}_stage_{i}\n"
        f"def process_{m}_{i}(records: list[dict[str, float]], threshold: float = {0.5 + (i % 9) * 0.05:.2f}) -> int:\n"
        f"    \"\"\"Filter batch {i + 1} for {m} metrics exceeding nominal latency budget.\"\"\"\n"
        f"    accepted = 0\n"
        f"    for idx, rec in enumerate(records):\n"
        f"        if rec.get('latency_ms', 0.0) <= threshold * {10 + (i % 20)} and rec.get('status', 200) < 500:\n"
        f"            accepted += 1\n"
        f"    return accepted\n\n"
    )


def _json_filler_obj(i: int) -> str:
    regions = ["us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1"]
    return json.dumps(
        {
            "cluster_id": f"shard-{i:04d}",
            "region": regions[i % len(regions)],
            "nodes": 4 + (i % 12),
            "memory_gib": 96 * (1 + (i % 4)),
            "queue_depth": 64 + (i * 17) % 256,
            "checksum": f"sha256:{(i * 2654435761) & 0xFFFFFFFF:08x}",
        }
    ) + "\n"


FINAL_JSON_BLOCK = json.dumps(
    {
        "service": "telemetry-ingestor",
        "version": "2.4.1",
        "region": "us-west-2",
        "replicas": 4,
        "autoscaling": {"enabled": True, "min_replicas": 4, "max_replicas": 16, "target_cpu_pct": 70},
        "storage": {"engine": "timescaledb", "retention_days": 30, "compression": "zstd", "batch_size": 2048},
        "endpoints": [
            {"name": "ingest-http", "port": 8080, "tls": True, "timeout_ms": 5000},
            {"name": "metrics-prom", "port": 9090, "tls": False, "timeout_ms": 2000},
        ],
        "logging": {"level": "info", "format": "json", "sample_rate": 1.0},
    },
    indent=2,
)


def _prose_para(i: int) -> str:
    eras = [
        ("maritime trade guilds", "canal locks", "grain tariffs", "municipal charters"),
        ("alpine rail tunnels", "barometric surveys", "masonry vaults", "timetable synchronization"),
        ("observatory networks", "meridian transits", "chronometer drift", "telegraph relays"),
        ("river basin compacts", "alluvial levees", "irrigation rights", "seasonal snowpack"),
        ("botanical gardens", "glasshouse glazing", "seed catalogs", "acclimatization trials"),
    ]
    subj, a, b, c = eras[i % len(eras)]
    return (
        f"Chapter {i + 1}: Chronicles of {subj} in the {18 + (i % 3)}th century highlight how {a} reshaped "
        f"local expectations around {b}. Archival correspondence from {1810 + (i * 11) % 190} records that "
        f"committee reforms surrounding {c} repeatedly traded short-term throughput for long-term resilience.\n"
    )


def _math_para(i: int) -> str:
    n = 5 + (i % 19)
    k = 2 + (i % 7)
    return (
        f"[Worked Lemma {i + 1}] Consider a discrete workload partitioned into {n} equal stages where each "
        f"stage executes {k * 10} operations at efficiency {70 + (i % 25)}%. The amortized cost per stage scales "
        f"as O({n} log {k + 1}) with variance bounded by {(i % 11) + 1}.{i % 10} milliseconds under steady load.\n"
    )


def build_workload_prompt(
    tok: gw.Qwen4ChatTokenizer,
    spec: dict[str, Any],
    target_tokens: int,
    max_new_tokens: int,
    kv_cap: int = 131072,
) -> tuple[list[dict[str, str]], list[int], str]:
    """Construct an exact-length prompt for (workload, target_tokens) respecting kv_cap."""
    eff_target = min(target_tokens, kv_cap - max_new_tokens - 16)
    wid = spec["id"]
    effort = spec["effort"]
    question = spec["question"]

    if wid == "json":
        tail = f"\n--- TARGET SERVICE CONFIG ---\n{FINAL_JSON_BLOCK}\n--- END CONFIG ---\n\n{question}"
        gen_fn = _json_filler_obj
        header = "Below is an inventory of shard metadata followed by a target service configuration.\n\n"
    elif wid == "code":
        tail = f"\n# --- END REPOSITORY CONTEXT ---\n\n{question}"
        gen_fn = _code_para
        header = "# Telemetry Pipeline Codebase Reference\n\n"
    elif wid == "prose_qa":
        tail = f"\n--- END ANTHOLOGY ---\n\n{question}"
        gen_fn = _prose_para
        header = "Historical & Systems Anthology:\n\n"
    elif wid == "doc_qa":
        tail = f"\n--- END SPECIFICATION ---\n\n{question}"
        gen_fn = _general_para
        header = "Archival Operations Specification:\n\n"
    elif wid == "math_logic":
        tail = f"\n--- PROBLEM TO SOLVE ---\n{question}"
        gen_fn = _math_para
        header = "Reference Performance Modeling Lemmas:\n\n"
    else:
        tail = f"\n--- END NOTES ---\n\n{question}"
        gen_fn = _general_para
        header = "Multi-Domain Systems Field Notes:\n\n"

    needle_block = (
        "\n[VERIFIED AUDIT BLOCK]\n"
        "Audit Verification Code: ALPHA-7492-OMEGA\n"
        "Escalation SLA Window: 15 minutes\n"
        "Failover Procedure: Drain in-flight requests, promote standby replica on secondary NUMA node, verify health checksum.\n"
        "[END VERIFIED AUDIT BLOCK]\n\n"
        if wid == "doc_qa"
        else ""
    )

    base_text = header + needle_block + tail
    base_ids, _ = tok.render_chat_tokens(
        [{"role": "user", "content": base_text}],
        add_generation_prompt=True,
        reasoning_effort=effort,
    )
    budget = max(0, eff_target - len(base_ids))

    # Build filler chunks; for Doc QA plant the verified audit block at ~50% depth!
    first_chunks: list[str] = []
    second_chunks: list[str] = []
    used = 0
    idx = 0
    half_budget = budget // 2 if needle_block else budget

    while used < half_budget:
        p = gen_fn(idx)
        n = len(tok.tokenize_segment(p, allow_special=False))
        if used + n > half_budget:
            break
        first_chunks.append(p)
        used += n
        idx += 1

    if needle_block:
        rem_budget = budget - used
        used2 = 0
        while used2 < rem_budget:
            p = gen_fn(idx)
            n = len(tok.tokenize_segment(p, allow_special=False))
            if used2 + n > rem_budget:
                break
            second_chunks.append(p)
            used2 += n
            idx += 1

    content = header + "".join(first_chunks) + needle_block + "".join(second_chunks) + tail
    msgs = [{"role": "user", "content": content}]
    ids, eff_str = tok.render_chat_tokens(msgs, add_generation_prompt=True, reasoning_effort=effort)
    return msgs, ids, eff_str


# ---- Optional 50ms hl-smi Hardware Telemetry Sampler ----
@dataclass
class HwSample:
    samples: int = 0
    mean_aip: float = 0.0
    peak_aip: float = 0.0
    mean_w: float = 0.0
    peak_w: float = 0.0


class HwTelemetry:
    def __init__(self, module_id: int | None) -> None:
        self.enabled = module_id is not None
        self.module_id = module_id
        self.proc: subprocess.Popen[str] | None = None
        self.thr: threading.Thread | None = None
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self._cnt = 0
        self._sum_aip = 0.0
        self._peak_aip = 0.0
        self._sum_w = 0.0
        self._peak_w = 0.0
        self._last_aip = 0.0
        self._last_w = 0.0
        self._have_last = False

        if not self.enabled:
            return
        assert module_id in ALLOWED_MODULE_PCI, (
            f"BLOCKED forbidden module_id={module_id}! ONLY {sorted(ALLOWED_MODULE_PCI)} allowed."
        )
        pci = ALLOWED_MODULE_PCI[module_id]
        self.proc = subprocess.Popen(
            [
                "hl-smi",
                "-i",
                pci,
                "-Q",
                "module_id,utilization.aip,power.draw",
                "-f",
                "csv,noheader,nounits",
                "-l",
                "50ms",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.thr = threading.Thread(target=self._loop, daemon=True)
        self.thr.start()

    def _loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            if self.stop_ev.is_set():
                break
            parts = [x.strip() for x in line.split(",")]
            if len(parts) != 3:
                continue
            try:
                mid = int(parts[0])
                aip = float(parts[1])
                pw = float(parts[2])
            except ValueError:
                continue
            if mid != self.module_id:
                continue
            with self.lock:
                self._cnt += 1
                self._sum_aip += aip
                self._sum_w += pw
                if aip > self._peak_aip:
                    self._peak_aip = aip
                if pw > self._peak_w:
                    self._peak_w = pw
                self._last_aip = aip
                self._last_w = pw
                self._have_last = True

    def reset(self) -> None:
        if not self.enabled:
            return
        with self.lock:
            self._cnt = 0
            self._sum_aip = 0.0
            self._peak_aip = 0.0
            self._sum_w = 0.0
            self._peak_w = 0.0

    def snapshot_and_reset(self) -> HwSample:
        if not self.enabled:
            return HwSample()
        with self.lock:
            if self._cnt > 0:
                s = HwSample(
                    samples=self._cnt,
                    mean_aip=self._sum_aip / self._cnt,
                    peak_aip=self._peak_aip,
                    mean_w=self._sum_w / self._cnt,
                    peak_w=self._peak_w,
                )
            elif self._have_last:
                s = HwSample(
                    samples=1,
                    mean_aip=self._last_aip,
                    peak_aip=self._last_aip,
                    mean_w=self._last_w,
                    peak_w=self._last_w,
                )
            else:
                s = HwSample()
            self._cnt = 0
            self._sum_aip = 0.0
            self._peak_aip = 0.0
            self._sum_w = 0.0
            self._peak_w = 0.0
            return s

    def close(self) -> None:
        self.stop_ev.set()
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3.0)
            except Exception:
                pass
            self.proc = None
        if self.thr is not None:
            self.thr.join(timeout=2.0)
            self.thr = None


# ---- Backends: OpenAI SSE Gateway OR Direct Unix-Socket QWN4 IPC ----
def run_via_gateway(
    client: httpx.Client,
    msgs: list[dict[str, str]],
    effort: str,
    max_tokens: int,
    temperature: float,
    hw: HwTelemetry,
) -> dict[str, Any]:
    hw.reset()
    t0 = time.monotonic()
    first_tok_t: float | None = None
    pf_hw = HwSample()
    done_stats: dict[str, Any] = {}
    out_parts: list[str] = []

    body: dict[str, Any] = {
        "model": "Qwen4-35B-A3B",
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": effort,
        "stream": True,
    }
    if temperature > 1e-6:
        body["top_p"] = 0.95
        body["top_k"] = 20
        body["presence_penalty"] = 0.0
    else:
        body["presence_penalty"] = 0.0

    with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            delta = obj["choices"][0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            if txt:
                if first_tok_t is None:
                    first_tok_t = time.monotonic()
                    pf_hw = hw.snapshot_and_reset()
                out_parts.append(txt)
            if "x_qwen4_stats" in obj:
                done_stats = obj["x_qwen4_stats"]

    t1 = time.monotonic()
    dec_hw = hw.snapshot_and_reset()
    wall_ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else ((t1 - t0) * 1000.0)
    return {
        "stats": done_stats,
        "wall_ttft_ms": round(wall_ttft_ms, 2),
        "wall_total_ms": round((t1 - t0) * 1000.0, 2),
        "text_preview": "".join(out_parts)[:180],
        "full_text": "".join(out_parts),
        "pf_hw": pf_hw.__dict__,
        "dec_hw": dec_hw.__dict__,
    }


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise RuntimeError("Unexpected EOF on QWN4 Unix socket")
        buf.extend(chunk)
    return bytes(buf)


def run_via_ipc(
    sock_path: str,
    tok: gw.Qwen4ChatTokenizer,
    prompt_ids: list[int],
    max_tokens: int,
    temperature: float,
    hw: HwTelemetry,
) -> dict[str, Any]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(600.0)
    s.connect(sock_path)
    try:
        stop_ids = gw.DEFAULT_STOP_IDS
        flags = gw.GEN_FLAG_GREEDY if temperature <= 1e-6 else gw.GEN_FLAG_NONE
        hdr = struct.pack(
            "<4I5fQ",
            len(prompt_ids),
            max(1, max_tokens),
            len(stop_ids),
            flags,
            float(temperature),
            0.95,
            20.0,
            0.0,
            1.0,
            42,
        )
        ids_bytes = struct.pack(f"<{len(prompt_ids)}i{len(stop_ids)}i", *prompt_ids, *stop_ids)
        hw.reset()
        t0 = time.monotonic()
        s.sendall(gw.pack_frame(gw.MSG_GENERATE, hdr + ids_bytes))

        first_tok_t: float | None = None
        pf_hw = HwSample()
        out_ids: list[int] = []
        done_stats: dict[str, Any] = {}

        while True:
            fhdr = _recv_exact(s, 12)
            magic, mtype, plen = struct.unpack("<3I", fhdr)
            assert magic == gw.PROTO_MAGIC
            data = _recv_exact(s, plen) if plen > 0 else b""
            if mtype == gw.MSG_TOKENS:
                if first_tok_t is None:
                    first_tok_t = time.monotonic()
                    pf_hw = hw.snapshot_and_reset()
                n_toks, _, _ = struct.unpack("<2If", data[:12])
                out_ids.extend(struct.unpack(f"<{n_toks}i", data[12 : 12 + 4 * n_toks]))
            elif mtype == gw.MSG_DONE:
                vals = struct.unpack("<8I4d", data[:64])
                n_gen = vals[3]
                dec_ms = vals[9]
                tps = (1000.0 * max(0, n_gen - 1) / dec_ms) if (n_gen > 1 and dec_ms > 0.5) else 0.0
                done_stats = {
                    "finish_reason": gw.FINISH_REASON_MAP.get(vals[0], "stop"),
                    "prompt_tokens": vals[1],
                    "cached_tokens": vals[2],
                    "completion_tokens": n_gen,
                    "spec_steps": vals[4],
                    "spec_accepted": vals[5],
                    "spec_proposed": vals[6],
                    "ttft_ms": round(vals[8], 2),
                    "decode_ms": round(dec_ms, 2),
                    "total_ms": round(vals[10], 2),
                    "mean_accept_len": round(vals[11], 3),
                    "decode_tok_s": round(tps, 1),
                }
                break
        t1 = time.monotonic()
        dec_hw = hw.snapshot_and_reset()
        txt = tok.decode(out_ids, skip_special_tokens=True)
        return {
            "stats": done_stats,
            "wall_ttft_ms": round(((first_tok_t - t0) * 1000.0) if first_tok_t else ((t1 - t0) * 1000.0), 2),
            "wall_total_ms": round((t1 - t0) * 1000.0, 2),
            "text_preview": txt[:180],
            "full_text": txt,
            "pf_hw": pf_hw.__dict__,
            "dec_hw": dec_hw.__dict__,
        }
    finally:
        s.close()


def format_markdown_matrix(
    lengths: list[int],
    specs: list[dict[str, Any]],
    grid: dict[tuple[str, int], dict[str, Any]],
    hw_enabled: bool,
) -> str:
    lines: list[str] = []
    lines.append("### Qwen4-35B-A3B (BF16, 1× Gaudi2) — 6-Workload × 9-Length Live Matrix\n")

    # Table 1: Prefill Speed & TTFT by Context Length (mean across workloads)
    hdr1 = "| Context | Mean Prompt | Mean TTFT (ms) | Mean Prefill (tok/s) | Mean Decode (tok/s) | Mean AL |"
    sep1 = "|---|---:|---:|---:|---:|---:|"
    if hw_enabled:
        hdr1 += " PF AIP/W | Dec AIP/W |"
        sep1 += "---|---|"
    lines.extend([hdr1, sep1])

    for L in lengths:
        cells = [grid[(sp["id"], L)] for sp in specs if (sp["id"], L) in grid]
        if not cells:
            continue
        m_pt = sum(c["stats"]["prompt_tokens"] for c in cells) / len(cells)
        m_ttft = sum(c["stats"]["ttft_ms"] for c in cells) / len(cells)
        m_pf = sum(
            (1000.0 * c["stats"]["prompt_tokens"] / max(0.1, c["stats"]["ttft_ms"])) for c in cells
        ) / len(cells)
        m_dec = sum(c["stats"]["decode_tok_s"] for c in cells) / len(cells)
        m_al = sum(c["stats"]["mean_accept_len"] for c in cells) / len(cells)
        row = f"| **{L:,}** | {m_pt:,.0f} | {m_ttft:,.1f} | **{m_pf:,.1f}** | **{m_dec:.1f}** | {m_al:.2f} |"
        if hw_enabled:
            pf_a = sum(c["pf_hw"]["mean_aip"] for c in cells) / len(cells)
            pf_w = sum(c["pf_hw"]["mean_w"] for c in cells) / len(cells)
            dc_a = sum(c["dec_hw"]["mean_aip"] for c in cells) / len(cells)
            dc_w = sum(c["dec_hw"]["mean_w"] for c in cells) / len(cells)
            row += f" {pf_a:.0f}% / {pf_w:.0f}W | {dc_a:.0f}% / {dc_w:.0f}W |"
        lines.append(row)

    # Table 2: Decode tok/s (AL) per Workload × Context Length
    lines.append("\n#### Decode Throughput `tok/s (AL)` by Workload × Context Length\n")
    hdr2 = "| Workload | " + " | ".join(f"{L:,}" for L in lengths) + " | Mean |"
    sep2 = "|---|" + "|".join("---:" for _ in lengths) + "|---:|"
    lines.extend([hdr2, sep2])
    for sp in specs:
        vals: list[float] = []
        cols: list[str] = []
        for L in lengths:
            c = grid.get((sp["id"], L))
            if not c:
                cols.append("-")
            else:
                tps = c["stats"]["decode_tok_s"]
                al = c["stats"]["mean_accept_len"]
                vals.append(tps)
                cols.append(f"{tps:.1f} ({al:.2f})")
        mean_v = (sum(vals) / len(vals)) if vals else 0.0
        lines.append(f"| **{sp['name']}** | " + " | ".join(cols) + f" | **{mean_v:.1f}** |")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B 6-Workload x 9-Length Full Matrix Benchmark")
    ap.add_argument("--backend", choices=["gateway", "ipc"], default="gateway")
    ap.add_argument("--url", default="http://127.0.0.1:8086", help="Gateway base URL (--backend gateway)")
    ap.add_argument("--sock", default="/tmp/qwen4_bf16.sock", help="qwen4_serve Unix socket (--backend ipc)")
    ap.add_argument("--lengths", default=",".join(str(x) for x in DEFAULT_LENGTHS), help="Comma-separated context lengths")
    ap.add_argument("--workloads", default="all", help="Comma-separated workload IDs or 'all'")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--kv-cap", type=int, default=131072)
    ap.add_argument("--hw-stats", action="store_true", help="Sample 50ms AIP Util (%) & Power (W) via hl-smi")
    ap.add_argument("--module", type=int, default=7, help="Gaudi2 module_id in {1,4,6,7} for --hw-stats")
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/qwen4_matrix_results.json"))
    ap.add_argument("--out-md", type=Path, default=Path("/tmp/qwen4_matrix_results.md"))
    ap.add_argument("--dry-run", action="store_true", help="Build all prompts & verify exact token lengths (0 GPU)")
    args = ap.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    if args.workloads == "all":
        specs = list(WORKLOAD_SPECS)
    else:
        wanted = {x.strip() for x in args.workloads.split(",") if x.strip()}
        specs = [s for s in WORKLOAD_SPECS if s["id"] in wanted]
        if not specs:
            raise SystemExit(f"No matching workloads in {wanted}")

    tok = gw.Qwen4ChatTokenizer(MODEL_DIR)

    if args.dry_run:
        print(f"=== DRY RUN: {len(specs)} Workloads x {len(lengths)} Lengths (0 GPU touched) ===")
        for L in lengths:
            row_s = []
            for sp in specs:
                _, ids, eff = build_workload_prompt(tok, sp, L, args.max_tokens, args.kv_cap)
                row_s.append(f"{sp['id']}={len(ids)}({eff})")
            print(f"  target={L:6d} | " + "  ".join(row_s))
        print("DRY RUN OK!")
        return

    hw = HwTelemetry(args.module if args.hw_stats else None)
    grid: dict[tuple[str, int], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    try:
        client = httpx.Client(base_url=args.url, timeout=600.0) if args.backend == "gateway" else None
        if client is not None:
            h = client.get("/health").json()
            print(f"[bench_all_workloads] Connected to {args.url} | health={json.dumps(h)}")

        print(
            f"{'Len':>7s} | {'Workload':15s} | {'Prompt':>6s} | {'TTFT ms':>8s} | {'PF tok/s':>8s} | "
            f"{'Dec t/s':>7s} | {'AL':>5s} | {'Gen':>4s} | {'Check'}"
        )
        print("-" * 92)

        for L in lengths:
            for sp in specs:
                msgs, ids, eff = build_workload_prompt(tok, sp, L, args.max_tokens, args.kv_cap)
                if args.backend == "gateway":
                    assert client is not None
                    res = run_via_gateway(client, msgs, eff, args.max_tokens, args.temperature, hw)
                else:
                    res = run_via_ipc(args.sock, tok, ids, args.max_tokens, args.temperature, hw)

                st = res["stats"]
                pt = st.get("prompt_tokens", len(ids))
                ttft = st.get("ttft_ms", res["wall_ttft_ms"])
                pf_tps = (1000.0 * pt / ttft) if ttft > 0.1 else 0.0
                dec_tps = st.get("decode_tok_s", 0.0)
                al = st.get("mean_accept_len", 1.0)
                n_gen = st.get("completion_tokens", 0)

                chk = "OK"
                if sp["id"] == "doc_qa":
                    chk = "NEEDLE=PASS" if "ALPHA-7492-OMEGA" in res["full_text"] else "NEEDLE=FAIL"
                elif sp["id"] == "json":
                    chk = "JSON=OK" if ('"3.0.0"' in res["full_text"] and '"replicas": 12' in res["full_text"]) else "JSON=PARTIAL"

                print(
                    f"{L:7d} | {sp['name']:15s} | {pt:6d} | {ttft:8.1f} | {pf_tps:8.1f} | "
                    f"{dec_tps:7.1f} | {al:5.2f} | {n_gen:4d} | {chk}",
                    flush=True,
                )

                rec = {
                    "target_len": L,
                    "workload_id": sp["id"],
                    "workload_name": sp["name"],
                    "effort": eff,
                    "check": chk,
                    **{k: v for k, v in res.items() if k != "full_text"},
                }
                grid[(sp["id"], L)] = rec
                records.append(rec)

        if client is not None:
            client.close()
    finally:
        hw.close()

    md = format_markdown_matrix(lengths, specs, grid, args.hw_stats)
    print("\n" + md)
    args.out_json.write_text(json.dumps({"lengths": lengths, "records": records}, indent=2), encoding="utf-8")
    args.out_md.write_text(md, encoding="utf-8")
    print(f"[bench_all_workloads] Saved JSON -> {args.out_json} and Markdown -> {args.out_md}")


if __name__ == "__main__":
    main()
