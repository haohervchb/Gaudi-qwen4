#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PyTorch-Free OpenAI-Compatible FastAPI/SSE Gateway for Qwen4-35B-A3B (BF16).

- Strictly ZERO `import torch` and ZERO `import transformers`.
- Uses `tiktoken` + Qwen4's native pure-Python anti-injection segmented chat encoder
  (`encoding_qwen4.py`) for bit-exact Qwen4 token IDs.
- Speaks the packed little-endian binary Unix-socket protocol defined in `direct/qwen4_ipc.hpp`.
"""
from __future__ import annotations

import argparse
import array
import asyncio
import codecs
import importlib.util
import json
import os
import re
import secrets
import struct
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator

import tiktoken
from tiktoken.load import load_tiktoken_bpe
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

# ---- Binary IPC Protocol Constants (exact match to direct/qwen4_ipc.hpp) ----
PROTO_MAGIC = 0x51574E34  # "QWN4"
MAX_PAYLOAD_BYTES = 64 << 20  # 64 MiB

MSG_PING = 1
MSG_PONG = 2
MSG_GENERATE = 3
MSG_CANCEL = 4
MSG_SHUTDOWN = 5
MSG_TOKENS = 10
MSG_DONE = 11

GEN_FLAG_NONE = 0
GEN_FLAG_GREEDY = 1 << 0
GEN_FLAG_DISABLE_SPEC = 1 << 1

FINISH_REASON_MAP = {
    0: "stop",
    1: "length",
    2: "cancelled",
    3: "error",
}

# ---- Exact Qwen4-35B-A3B Control Token IDs (from tokenizer_config.json / generation_config.json) ----
TOK_ENDOFTEXT = 248044
TOK_IM_START = 248045
TOK_IM_END = 248046
TOK_TOOL_CALL_OPEN = 248058
TOK_TOOL_CALL_CLOSE = 248059
TOK_TOOL_RESP_OPEN = 248066
TOK_TOOL_RESP_CLOSE = 248067
TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069

DEFAULT_STOP_IDS = [TOK_IM_END, TOK_ENDOFTEXT]
NUM_RESERVED_SPECIAL_TOKENS = 276
EXPECTED_VOCAB_SIZE = 248320

DEFAULT_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

MODEL_ID = "Qwen4-35B-A3B"
MODEL_ALIASES = [
    "Qwen4-35B-A3B",
    "Qwen/Qwen4-35B-A3B",
    "qwen4-35b-a3b",
]


# ---- Binary Framing Helpers ----
def pack_frame(msg_type: int, payload: bytes = b"") -> bytes:
    return struct.pack("<3I", PROTO_MAGIC, msg_type, len(payload)) + payload


async def recv_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    hdr = await reader.readexactly(12)
    magic, mtype, plen = struct.unpack("<3I", hdr)
    if magic != PROTO_MAGIC:
        raise RuntimeError(f"Bad QWN4 IPC magic: 0x{magic:08x}")
    if plen > MAX_PAYLOAD_BYTES:
        raise RuntimeError(f"IPC payload too large: {plen}")
    payload = await reader.readexactly(plen) if plen > 0 else b""
    return mtype, payload


# ---- Zero-Torch Qwen4 Tokenizer + Anti-Injection Chat Encoder ----
def _load_encoding_qwen4_module(model_dir: Path) -> Any:
    enc_path = model_dir / "encoding_qwen4.py"
    if not enc_path.is_file():
        raise FileNotFoundError(f"Missing Qwen4 chat encoder: {enc_path}")
    mod_name = f"_qwen4_encoding_{abs(hash(str(enc_path.resolve())))}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(enc_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {enc_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class Qwen4ChatTokenizer:
    """100% zero-torch Qwen4 tokenizer using tiktoken + native encoding_qwen4.py."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "tokenizer_config.json"
        vocab_path = self.model_dir / "tiktoken.model"
        if not vocab_path.is_file():
            raise FileNotFoundError(f"Missing tiktoken vocabulary: {vocab_path}")

        cfg: dict[str, Any] = {}
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        known_specials: dict[int, str] = {}
        self.special_token_ids: set[int] = set()
        for tid_str, meta in (cfg.get("added_tokens_decoder") or {}).items():
            tid = int(tid_str)
            content = meta.get("content", str(meta)) if isinstance(meta, dict) else str(meta)
            known_specials[tid] = content
            if isinstance(meta, dict) and meta.get("special", True):
                self.special_token_ids.add(tid)

        mergeable_ranks = load_tiktoken_bpe(str(vocab_path))
        self.num_base_tokens = len(mergeable_ranks)
        final_vocab_size = self.num_base_tokens + NUM_RESERVED_SPECIAL_TOKENS
        self.special_tokens: dict[str, int] = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(self.num_base_tokens, final_vocab_size)
        }
        # Reserved slots beyond tokenizer_config entries are also special tokens.
        for tid in range(self.num_base_tokens, final_vocab_size):
            if tid not in known_specials:
                self.special_token_ids.add(tid)

        pat_str = cfg.get("pretokenize_regex") or DEFAULT_PAT_STR
        self.encoding = tiktoken.Encoding(
            name=vocab_path.name,
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.vocab_size = self.encoding.n_vocab
        if self.vocab_size != EXPECTED_VOCAB_SIZE:
            raise ValueError(f"Unexpected Qwen4 vocab size: {self.vocab_size} != {EXPECTED_VOCAB_SIZE}")

        self.encoding_mod = _load_encoding_qwen4_module(self.model_dir)
        self.chat_encoder = self.encoding_mod.Qwen4ChatEncoder(self)

    # TokenizerProtocol required by encoding_qwen4.Qwen4ChatEncoder
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode(text, disallowed_special=())

    def encode(self, text: str, allow_special_tokens: bool = True) -> list[int]:
        return self.tokenize_segment(text, allow_special=allow_special_tokens)

    def decode(self, token_ids: int | list[int], skip_special_tokens: bool = False) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        if skip_special_tokens:
            ids = [t for t in ids if t not in self.special_token_ids]
        if not ids:
            return ""
        return self.encoding.decode(ids, errors="replace")

    def decode_token_bytes(self, token_id: int) -> bytes:
        return self.encoding.decode_single_token_bytes(token_id)

    def _preprocess_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize OpenAI content-part aliases (input_text/output_text) while preserving Qwen4 semantics."""
        out: list[dict[str, Any]] = []
        for m in messages:
            nm = dict(m)
            content = nm.get("content")
            if isinstance(content, list):
                norm_parts: list[Any] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("input_text", "output_text"):
                        norm_parts.append({"type": "text", "text": str(part.get("text", ""))})
                    else:
                        norm_parts.append(part)
                nm["content"] = norm_parts
            out.append(nm)
        return out

    def render_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
    ) -> tuple[list[int], str]:
        eff_effort = self.chat_encoder.normalize_thinking_controls(
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        norm_msgs = self._preprocess_messages(messages)
        ids = self.chat_encoder.render_tokens(
            norm_msgs,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        return ids, str(eff_effort)


# ---- Thinking Controls & Sampling Parameter Resolution ----
def _normalize_reasoning_effort_value(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("off", "none", "disabled", "false", "0"):
        return "off"
    if s == "medium":
        return "high"
    if s == "max":
        return "xhigh"
    return s


def resolve_chat_template_controls(body: dict[str, Any]) -> tuple[bool | None, str | None, bool]:
    """Extract (enable_thinking, reasoning_effort, preserve_thinking) from OpenAI / vLLM / Anthropic fields."""
    ctk = body.get("chat_template_kwargs")
    if ctk is None:
        ctk = {}
    elif not isinstance(ctk, dict):
        raise ValueError("chat_template_kwargs must be a dict")

    enable_thinking: bool | None = None
    if "enable_thinking" in body and body["enable_thinking"] is not None:
        enable_thinking = bool(body["enable_thinking"])
    elif "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
        enable_thinking = bool(ctk["enable_thinking"])
    elif "thinking" in body and body["thinking"] is not None:
        th = body["thinking"]
        if isinstance(th, bool):
            enable_thinking = th
        elif isinstance(th, dict):
            tt = str(th.get("type", "")).strip().lower()
            if tt in ("disabled", "none", "off", "false"):
                enable_thinking = False
            elif tt in ("enabled", "adaptive", "on", "true"):
                enable_thinking = True
        elif isinstance(th, str):
            tt = th.strip().lower()
            if tt in ("disabled", "none", "off", "false"):
                enable_thinking = False
            elif tt in ("enabled", "on", "true"):
                enable_thinking = True

    reasoning_effort: str | None = None
    if "reasoning_effort" in body and body["reasoning_effort"] is not None:
        reasoning_effort = _normalize_reasoning_effort_value(body["reasoning_effort"])
    elif "reasoning_effort" in ctk and ctk["reasoning_effort"] is not None:
        reasoning_effort = _normalize_reasoning_effort_value(ctk["reasoning_effort"])

    preserve_thinking = True
    if "preserve_thinking" in body and body["preserve_thinking"] is not None:
        preserve_thinking = bool(body["preserve_thinking"])
    elif "preserve_thinking" in ctk and ctk["preserve_thinking"] is not None:
        preserve_thinking = bool(ctk["preserve_thinking"])

    return enable_thinking, reasoning_effort, preserve_thinking


def resolve_sampling_params(
    body: dict[str, Any], is_thinking: bool, force_greedy: bool = False
) -> dict[str, Any]:
    """Resolve sampling parameters using Qwen4 README recommended defaults when omitted."""
    # Recommended Qwen4-35B-A3B defaults:
    #   Thinking mode:     T=1.0, top_p=0.95, top_k=20, presence_penalty=0.0, repetition_penalty=1.0
    #   Non-thinking mode: T=0.7, top_p=0.80, top_k=20, presence_penalty=1.5, repetition_penalty=1.0
    if force_greedy:
        flags = GEN_FLAG_GREEDY
        if body.get("use_spec") is False:
            flags |= GEN_FLAG_DISABLE_SPEC
        return {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "seed": int(body["seed"]) & 0xFFFFFFFFFFFFFFFF if body.get("seed") is not None else 42,
            "flags": flags,
        }
    temperature = (
        float(body["temperature"])
        if body.get("temperature") is not None
        else (1.0 if is_thinking else 0.7)
    )
    top_p = (
        float(body["top_p"])
        if body.get("top_p") is not None
        else (0.95 if is_thinking else 0.80)
    )
    top_k = int(body["top_k"]) if body.get("top_k") is not None else 20
    presence_penalty = (
        float(body["presence_penalty"])
        if body.get("presence_penalty") is not None
        else (0.0 if is_thinking else 1.5)
    )
    repetition_penalty = (
        float(body["repetition_penalty"])
        if body.get("repetition_penalty") is not None
        else 1.0
    )
    seed = (
        int(body["seed"]) & 0xFFFFFFFFFFFFFFFF
        if body.get("seed") is not None
        else secrets.randbits(64)
    )
    flags = GEN_FLAG_NONE
    if temperature <= 1e-6:
        flags |= GEN_FLAG_GREEDY
    if body.get("use_spec") is False:
        flags |= GEN_FLAG_DISABLE_SPEC

    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "presence_penalty": presence_penalty,
        "repetition_penalty": repetition_penalty,
        "seed": seed,
        "flags": flags,
    }


def collect_stop_strings(body: dict[str, Any]) -> list[str]:
    s = body.get("stop")
    if not s:
        return []
    if isinstance(s, str):
        return [s]
    if isinstance(s, list):
        return [str(x) for x in s if isinstance(x, str) and x]
    return []


# ---- Qwen4 Tool-Call Parser (XML + Schema-Aware Types + Compact Form) ----
_FUNC_STRICT_RE = re.compile(
    r"^\r?\n?<function=(?P<name>[^>\r\n]+)>\r?\n(?P<body>.*?)</function>\r?\n?$",
    re.DOTALL,
)
_FUNC_COMPACT_RE = re.compile(
    r"^\s*<function=(?P<name>[^>\r\n]+)>(?P<body>.*?)</function>\s*$",
    re.DOTALL,
)
_PARAM_STRICT_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>[^>\r\n]+)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)
_PARAM_COMPACT_RE = re.compile(
    r"<parameter=(?P<key>[^>\r\n]+)>\r?\n?(?P<value>.*?)\r?\n?</parameter>",
    re.DOTALL,
)


def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    return None


def _decode_param_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value


def _tool_param_schemas(function_name: str, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(fn, dict) or fn.get("name") != function_name:
            continue
        params = fn.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else {}
        return props if isinstance(props, dict) else {}
    return {}


def parse_qwen4_tool_call_body(
    raw_body: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Parse inner text of <tool_call>...</tool_call> into (function_name, arguments_dict)."""
    m = _FUNC_STRICT_RE.fullmatch(raw_body)
    strict_match = m is not None
    if m is None:
        m = _FUNC_COMPACT_RE.fullmatch(raw_body)
    if m is not None:
        name = m.group("name").strip()
        body = m.group("body")
        if not name:
            return None
        schemas = _tool_param_schemas(name, tools)
        param_re = _PARAM_STRICT_RE if (strict_match and _PARAM_STRICT_RE.search(body)) else _PARAM_COMPACT_RE
        args: dict[str, Any] = {}
        for pm in param_re.finditer(body):
            key = pm.group("key").strip()
            val = pm.group("value")
            args[key] = _decode_param_value(val, schemas.get(key))
        return name, args

    # Defensive JSON fallback if model emits {"name": ..., "arguments": ...}
    stripped = raw_body.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                raw_args = obj.get("arguments", {})
                if isinstance(raw_args, str):
                    raw_args = json.loads(raw_args) if raw_args.strip() else {}
                if isinstance(raw_args, dict):
                    return obj["name"], raw_args
        except Exception:
            pass
    return None


# ---- UTF-8 Safe Incremental Segment Streamer ----
class Qwen4SegmentStreamer:
    """O(1) UTF-8-safe incremental detokenizer splitting <think>, content, and <tool_call> by token ID."""

    def __init__(
        self,
        tok: Qwen4ChatTokenizer,
        *,
        start_in_reasoning: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> None:
        self.tok = tok
        self.tools = tools
        self.mode = "reasoning" if start_in_reasoning else "content"
        self.utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.tool_ids: list[int] = []
        self.tool_call_index: int = 0

    def _reset_decoder(self) -> None:
        self.utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def _flush_active(self, out: list[tuple[str, Any]]) -> None:
        if self.mode in ("reasoning", "content"):
            rem = self.utf8_dec.decode(b"", final=True)
            if rem:
                out.append((self.mode, rem))
            self._reset_decoder()

    def feed(self, new_ids: list[int]) -> list[tuple[str, Any]]:
        """Feed generated token IDs -> list of (kind, payload) where kind in {'reasoning', 'content', 'tool_call'}."""
        out: list[tuple[str, Any]] = []
        for tid in new_ids:
            if tid == TOK_THINK_OPEN:
                self._flush_active(out)
                self.mode = "reasoning"
                self._reset_decoder()
            elif tid == TOK_THINK_CLOSE:
                self._flush_active(out)
                self.mode = "content"
                self._reset_decoder()
            elif tid == TOK_TOOL_CALL_OPEN:
                self._flush_active(out)
                self.mode = "tool"
                self.tool_ids = []
            elif tid == TOK_TOOL_CALL_CLOSE:
                if self.mode == "tool":
                    raw = self.tok.decode(self.tool_ids, skip_special_tokens=False)
                    parsed = parse_qwen4_tool_call_body(raw, self.tools)
                    if parsed is not None:
                        name, args = parsed
                        out.append((
                            "tool_call",
                            {
                                "index": self.tool_call_index,
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args, ensure_ascii=False),
                                },
                            },
                        ))
                        self.tool_call_index += 1
                    elif raw:
                        out.append(("content", raw))
                self.mode = "content"
                self.tool_ids = []
                self._reset_decoder()
            elif tid in (TOK_IM_END, TOK_ENDOFTEXT, TOK_IM_START):
                continue
            else:
                if self.mode == "tool":
                    self.tool_ids.append(tid)
                else:
                    if tid in self.tok.special_token_ids:
                        continue
                    raw_bytes = self.tok.decode_token_bytes(tid)
                    delta = self.utf8_dec.decode(raw_bytes, final=False)
                    if delta:
                        out.append((self.mode, delta))
        return out

    def finish(self) -> list[tuple[str, Any]]:
        """Flush any trailing buffered UTF-8 bytes or incomplete tool call at end of stream."""
        out: list[tuple[str, Any]] = []
        if self.mode in ("reasoning", "content"):
            self._flush_active(out)
        elif self.mode == "tool" and self.tool_ids:
            raw = self.tok.decode(self.tool_ids, skip_special_tokens=False)
            if raw:
                out.append(("content", raw))
            self.tool_ids = []
        return out


class StopStringFilter:
    """Streaming stop-string detector with minimal trailing holdback (zero holdback when stop list is empty)."""

    def __init__(self, stop_strs: list[str]) -> None:
        self.stop_strs = [s for s in stop_strs if s]
        self.max_hold = max((len(s) - 1 for s in self.stop_strs), default=0)
        self.buf = ""
        self.stopped = False

    def feed(self, text: str) -> tuple[str, bool]:
        if not self.stop_strs:
            return text, False
        if self.stopped:
            return "", True
        self.buf += text
        earliest: int | None = None
        for ss in self.stop_strs:
            idx = self.buf.find(ss)
            if idx >= 0 and (earliest is None or idx < earliest):
                earliest = idx
        if earliest is not None:
            emit = self.buf[:earliest]
            self.buf = ""
            self.stopped = True
            return emit, True
        if self.max_hold == 0:
            emit = self.buf
            self.buf = ""
            return emit, False
        if len(self.buf) > self.max_hold:
            cut = len(self.buf) - self.max_hold
            emit = self.buf[:cut]
            self.buf = self.buf[cut:]
            return emit, False
        return "", False

    def flush(self) -> str:
        if self.stopped or not self.buf:
            return ""
        rem = self.buf
        self.buf = ""
        return rem


# ---- Async Unix-Socket IPC Client ----
class EngineClient:
    """Async Unix-socket client speaking QWN4 binary IPC (`direct/qwen4_ipc.hpp`)."""

    def __init__(self, sock_path: str) -> None:
        self.sock_path = sock_path

    async def ping(self) -> dict[str, Any]:
        reader, writer = await asyncio.open_unix_connection(self.sock_path, limit=16 * 1024 * 1024)
        try:
            writer.write(pack_frame(MSG_PING))
            await writer.drain()
            mtype, payload = await recv_frame(reader)
            if mtype != MSG_PONG:
                raise RuntimeError(f"Unexpected PING response type: {mtype}")
            meta = json.loads(payload.decode("utf-8")) if payload else {}
            if not isinstance(meta, dict):
                raise RuntimeError("MSG_PONG payload must be a JSON object")
            return meta
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def stream_generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        *,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: int = 42,
        flags: int = GEN_FLAG_NONE,
        request: Request | None = None,
    ) -> AsyncGenerator[tuple[str, Any], None]:
        reader, writer = await asyncio.open_unix_connection(self.sock_path, limit=16 * 1024 * 1024)
        sent_generate = False
        got_done = False
        recv_task: asyncio.Task[tuple[int, bytes]] | None = None

        async def _cancel_and_drain(pending_recv: asyncio.Task[tuple[int, bytes]] | None) -> None:
            try:
                writer.write(pack_frame(MSG_CANCEL))
                await writer.drain()
                while True:
                    if pending_recv is not None:
                        mt, _ = await pending_recv
                        pending_recv = None
                    else:
                        mt, _ = await recv_frame(reader)
                    if mt == MSG_DONE:
                        break
            except Exception:
                if pending_recv is not None and not pending_recv.done():
                    pending_recv.cancel()
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass

        try:
            hdr = struct.pack(
                "<4I5fQ",
                len(prompt_ids),
                max(1, int(max_tokens)),
                len(stop_ids),
                int(flags) & 0xFFFFFFFF,
                float(temperature),
                float(top_p),
                float(top_k),
                float(presence_penalty),
                float(repetition_penalty),
                int(seed) & 0xFFFFFFFFFFFFFFFF,
            )
            arr = array.array("i", prompt_ids)
            if stop_ids:
                arr.extend(stop_ids)
            if sys.byteorder != "little":
                arr.byteswap()
            ids_bytes = arr.tobytes()
            writer.write(pack_frame(MSG_GENERATE, hdr + ids_bytes))
            await writer.drain()
            sent_generate = True

            while True:
                if recv_task is None:
                    recv_task = asyncio.create_task(recv_frame(reader))

                if request is not None:
                    while not recv_task.done():
                        if await request.is_disconnected():
                            return
                        await asyncio.wait({recv_task}, timeout=0.05)

                mtype, data = await recv_task
                recv_task = None

                if mtype == MSG_TOKENS:
                    if len(data) < 12:
                        raise RuntimeError(f"Short MSG_TOKENS payload: {len(data)}")
                    n_toks, ver_r, step_ms = struct.unpack("<2If", data[:12])
                    toks = list(struct.unpack(f"<{n_toks}i", data[12 : 12 + 4 * n_toks]))
                    yield ("tokens", {"ids": toks, "ver_r": ver_r, "step_ms": step_ms})
                elif mtype == MSG_DONE:
                    got_done = True
                    if len(data) < 64:
                        raise RuntimeError(f"Short MSG_DONE payload: {len(data)}")
                    vals = struct.unpack("<8I4d", data[:64])
                    n_gen = vals[3]
                    dec_ms = vals[9]
                    tps = (1000.0 * max(0, n_gen - 1) / dec_ms) if (n_gen > 1 and dec_ms > 0.5) else 0.0
                    yield ("done", {
                        "finish_reason": FINISH_REASON_MAP.get(vals[0], "stop"),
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
                    })
                    return
                else:
                    raise RuntimeError(f"Unexpected frame type during generation: {mtype}")
        finally:
            if sent_generate and not got_done:
                # Spawn an independent drain task so MSG_CANCEL + MSG_DONE drain finishes
                # even when Starlette/anyio cancels our current task on client disconnect!
                drain_task = asyncio.create_task(_cancel_and_drain(recv_task))
                try:
                    await asyncio.wait_for(asyncio.shield(drain_task), timeout=5.0)
                except BaseException:
                    # drain_task continues running on the event loop to cleanly finish MSG_DONE sync.
                    pass
            else:
                if recv_task is not None and not recv_task.done():
                    recv_task.cancel()
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass


# ---- FastAPI Application Factory ----
def build_app(model_dir: str, sock_path: str, force_greedy: bool = False) -> FastAPI:
    app = FastAPI(title="Qwen4-35B-A3B BF16 Direct-SCAL Gateway")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    tok = Qwen4ChatTokenizer(model_dir)
    engine = EngineClient(sock_path)
    app.state.tokenizer = tok
    app.state.engine = engine

    @app.get("/health")
    async def health() -> JSONResponse:
        try:
            meta = await engine.ping()
            return JSONResponse({"status": "ok", "model": meta.get("model_name", MODEL_ID), **meta})
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Engine not ready: {exc}")

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {"id": mid, "object": "model", "created": now, "owned_by": "Qwen"}
                for mid in MODEL_ALIASES
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")

        model_name = str(body.get("model") or MODEL_ID)
        max_tokens_raw = body.get("max_completion_tokens")
        if max_tokens_raw is None:
            max_tokens_raw = body.get("max_tokens")
        max_tokens = int(max_tokens_raw) if max_tokens_raw is not None else 4096
        if max_tokens < 1:
            raise HTTPException(status_code=400, detail="max_tokens must be >= 1")

        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        tools = body.get("tools")
        stop_strs = collect_stop_strings(body)

        try:
            enable_thinking, reasoning_effort, preserve_thinking = resolve_chat_template_controls(body)
            total_chars = sum(len(m.get("content", "")) for m in messages if isinstance(m.get("content"), str))
            if total_chars > 8192:
                prompt_ids, eff_effort = await asyncio.to_thread(
                    tok.render_chat_tokens,
                    messages,
                    tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                )
            else:
                prompt_ids, eff_effort = tok.render_chat_tokens(
                    messages=messages,
                    tools=tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        is_thinking = eff_effort != "off"
        sp = resolve_sampling_params(body, is_thinking=is_thinking, force_greedy=force_greedy)
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            streamer = Qwen4SegmentStreamer(tok, start_in_reasoning=is_thinking, tools=tools)
            stop_filter = StopStringFilter(stop_strs)
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            done_info: dict[str, Any] = {}

            async for kind, ev in engine.stream_generate(
                prompt_ids,
                max_tokens,
                DEFAULT_STOP_IDS,
                request=request,
                **sp,
            ):
                if kind == "tokens":
                    hit_stop = False
                    for skind, sval in streamer.feed(ev["ids"]):
                        if skind == "reasoning":
                            reasoning_parts.append(sval)
                        elif skind == "content":
                            emit, hit_stop = stop_filter.feed(sval)
                            if emit:
                                content_parts.append(emit)
                            if hit_stop:
                                break
                        elif skind == "tool_call":
                            tool_calls.append(sval)
                    if hit_stop:
                        break
                elif kind == "done":
                    done_info = ev

            if not stop_filter.stopped:
                for skind, sval in streamer.finish():
                    if skind == "reasoning":
                        reasoning_parts.append(sval)
                    elif skind == "content":
                        emit, _ = stop_filter.feed(sval)
                        if emit:
                            content_parts.append(emit)
                tail = stop_filter.flush()
                if tail:
                    content_parts.append(tail)

            content_str = "".join(content_parts)
            reasoning_str = "".join(reasoning_parts)
            if stop_filter.stopped:
                finish_reason = "stop"
            elif tool_calls:
                finish_reason = "tool_calls"
            else:
                finish_reason = done_info.get("finish_reason", "stop")

            msg: dict[str, Any] = {"role": "assistant", "content": content_str}
            if reasoning_str:
                msg["reasoning_content"] = reasoning_str
            if tool_calls:
                msg["tool_calls"] = tool_calls

            pt = done_info.get("prompt_tokens", len(prompt_ids))
            ct = done_info.get("completion_tokens", 0)
            usage: dict[str, Any] = {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
            }
            if "cached_tokens" in done_info:
                usage["prompt_tokens_details"] = {"cached_tokens": done_info["cached_tokens"]}

            return JSONResponse({
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": usage,
                "x_qwen4_stats": done_info,
            })

        async def sse_gen() -> AsyncGenerator[str, None]:
            streamer = Qwen4SegmentStreamer(tok, start_in_reasoning=is_thinking, tools=tools)
            stop_filter = StopStringFilter(stop_strs)
            first_chunk = True
            seen_tool = False
            done_info: dict[str, Any] = {}

            def _make_delta_chunk(delta: dict[str, Any], step_n: int | None = None) -> str:
                nonlocal first_chunk
                if first_chunk:
                    delta = {"role": "assistant", **delta}
                    first_chunk = False
                chunk: dict[str, Any] = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                if step_n is not None:
                    chunk["x_step_tokens"] = step_n
                return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            async for kind, ev in engine.stream_generate(
                prompt_ids,
                max_tokens,
                DEFAULT_STOP_IDS,
                request=request,
                **sp,
            ):
                if kind == "tokens":
                    items = streamer.feed(ev["ids"])
                    step_n = len(ev["ids"])
                    hit_stop = False
                    emitted_items: list[tuple[str, Any]] = []
                    for skind, sval in items:
                        if skind == "content":
                            emit, hit_stop = stop_filter.feed(sval)
                            if emit:
                                emitted_items.append(("content", emit))
                            if hit_stop:
                                break
                        else:
                            emitted_items.append((skind, sval))
                    for idx_i, (skind, sval) in enumerate(emitted_items):
                        delta: dict[str, Any] = {}
                        if skind == "reasoning":
                            delta["reasoning_content"] = sval
                        elif skind == "content":
                            delta["content"] = sval
                        elif skind == "tool_call":
                            delta["tool_calls"] = [sval]
                            seen_tool = True
                        yield _make_delta_chunk(
                            delta,
                            step_n=step_n if idx_i == len(emitted_items) - 1 else None,
                        )
                    if hit_stop:
                        break
                elif kind == "done":
                    done_info = ev

            if not stop_filter.stopped:
                for skind, sval in streamer.finish():
                    if skind == "reasoning":
                        yield _make_delta_chunk({"reasoning_content": sval})
                    elif skind == "content":
                        emit, _ = stop_filter.feed(sval)
                        if emit:
                            yield _make_delta_chunk({"content": emit})
                tail = stop_filter.flush()
                if tail:
                    yield _make_delta_chunk({"content": tail})

            if stop_filter.stopped:
                fr = "stop"
            elif seen_tool:
                fr = "tool_calls"
            else:
                fr = done_info.get("finish_reason", "stop")

            end_chunk: dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
                "x_qwen4_stats": done_info,
            }
            if include_usage:
                pt = done_info.get("prompt_tokens", len(prompt_ids))
                ct = done_info.get("completion_tokens", 0)
                end_chunk["usage"] = {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                }
            yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            if not prompt:
                raise HTTPException(status_code=400, detail="prompt must not be empty")
            if all(isinstance(x, int) for x in prompt):
                prompt_ids = [int(x) for x in prompt]
                prompt_str = ""
            else:
                prompt_str = str(prompt[0])
                prompt_ids = tok.encode(prompt_str, allow_special_tokens=True)
        elif isinstance(prompt, str) and prompt:
            prompt_str = prompt
            prompt_ids = tok.encode(prompt_str, allow_special_tokens=True)
        else:
            raise HTTPException(status_code=400, detail="prompt must be a non-empty string or token list")

        model_name = str(body.get("model") or MODEL_ID)
        max_tokens = int(body.get("max_tokens") if body.get("max_tokens") is not None else 256)
        if max_tokens < 1:
            raise HTTPException(status_code=400, detail="max_tokens must be >= 1")
        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        echo = bool(body.get("echo", False))
        stop_strs = collect_stop_strings(body)
        sp = resolve_sampling_params(body, is_thinking=False, force_greedy=force_greedy)
        cmpl_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
            stop_filter = StopStringFilter(stop_strs)
            parts: list[str] = [prompt_str] if (echo and prompt_str) else []
            done_info: dict[str, Any] = {}
            async for kind, ev in engine.stream_generate(
                prompt_ids,
                max_tokens,
                DEFAULT_STOP_IDS,
                request=request,
                **sp,
            ):
                if kind == "tokens":
                    hit_stop = False
                    for tid in ev["ids"]:
                        if tid in tok.special_token_ids:
                            continue
                        delta = utf8_dec.decode(tok.decode_token_bytes(tid), final=False)
                        if delta:
                            emit, hit_stop = stop_filter.feed(delta)
                            if emit:
                                parts.append(emit)
                            if hit_stop:
                                break
                    if hit_stop:
                        break
                elif kind == "done":
                    done_info = ev

            if not stop_filter.stopped:
                rem = utf8_dec.decode(b"", final=True)
                if rem:
                    emit, _ = stop_filter.feed(rem)
                    if emit:
                        parts.append(emit)
                tail = stop_filter.flush()
                if tail:
                    parts.append(tail)

            fr = "stop" if stop_filter.stopped else done_info.get("finish_reason", "stop")
            pt = done_info.get("prompt_tokens", len(prompt_ids))
            ct = done_info.get("completion_tokens", 0)
            return JSONResponse({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": "".join(parts), "finish_reason": fr}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                "x_qwen4_stats": done_info,
            })

        async def sse_gen() -> AsyncGenerator[str, None]:
            utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
            stop_filter = StopStringFilter(stop_strs)
            done_info: dict[str, Any] = {}

            def _chunk(text: str, finish_reason: str | None = None, extra: dict[str, Any] | None = None) -> str:
                obj: dict[str, Any] = {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                }
                if extra:
                    obj.update(extra)
                return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

            if echo and prompt_str:
                yield _chunk(prompt_str)

            async for kind, ev in engine.stream_generate(
                prompt_ids,
                max_tokens,
                DEFAULT_STOP_IDS,
                request=request,
                **sp,
            ):
                if kind == "tokens":
                    hit_stop = False
                    for tid in ev["ids"]:
                        if tid in tok.special_token_ids:
                            continue
                        delta = utf8_dec.decode(tok.decode_token_bytes(tid), final=False)
                        if delta:
                            emit, hit_stop = stop_filter.feed(delta)
                            if emit:
                                yield _chunk(emit)
                            if hit_stop:
                                break
                    if hit_stop:
                        break
                elif kind == "done":
                    done_info = ev

            if not stop_filter.stopped:
                rem = utf8_dec.decode(b"", final=True)
                if rem:
                    emit, _ = stop_filter.feed(rem)
                    if emit:
                        yield _chunk(emit)
                tail = stop_filter.flush()
                if tail:
                    yield _chunk(tail)

            fr = "stop" if stop_filter.stopped else done_info.get("finish_reason", "stop")
            extra: dict[str, Any] = {"x_qwen4_stats": done_info}
            if include_usage:
                pt = done_info.get("prompt_tokens", len(prompt_ids))
                ct = done_info.get("completion_tokens", 0)
                extra["usage"] = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            yield _chunk("", finish_reason=fr, extra=extra)
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B BF16 OpenAI FastAPI/SSE Gateway")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8084)
    ap.add_argument("--sock", default="/tmp/qwen4_bf16.sock")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B")))
    ap.add_argument("--force-greedy", action="store_true", help="Force greedy (temperature=0, no penalties) on all requests")
    args = ap.parse_args()

    app = build_app(args.model_dir, args.sock, force_greedy=args.force_greedy)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_keep_alive=30)


if __name__ == "__main__":
    main()
