#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PyTorch-Free OpenAI-Compatible HTTP/SSE Gateway for 1-GPU Direct-SCAL Qwen4-35B-A3B-FP8.

Features:
  - 100% PyTorch-free (pure tiktoken + native Qwen4ChatEncoder from model dir; zero torch/transformers/sglang).
  - Binary Unix-domain socket framing protocol matching `qwen4/direct/qwen4_proto.hpp` (magic "QW41").
  - Exact Qwen4 control-token IDs (248044..248069): anti-injection user encoding + token-ID-driven streaming/non-streaming
    splitting of `reasoning_content` (<think>/</think>) and schema-aware XML `<tool_call>` parsing into OpenAI `tool_calls`.
  - Full support for `reasoning_effort` (xhigh/high/low/off), `enable_thinking`, `preserve_thinking`, `-Instant` aliases,
    and recommended Qwen4 default sampling parameters.
  - Endpoints: GET /health, GET /v1/models, GET /stats, POST /v1/chat/completions, POST /v1/completions.
"""
from __future__ import annotations

import argparse
import array
import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import itertools
import json
import os
import re
import socket
import struct
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Iterable

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _fast_json_loads(raw: bytes | str) -> Any:
    if _orjson is not None:
        return _orjson.loads(raw)
    return json.loads(raw)


def _fast_json_dumps(obj: Any) -> bytes:
    if _orjson is not None:
        return _orjson.dumps(obj)
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _fast_sse_bytes(obj: Any) -> bytes:
    if _orjson is not None:
        return b"data: " + _orjson.dumps(obj) + b"\n\n"
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

import tiktoken
from tiktoken.load import load_tiktoken_bpe
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

# ---- Shared Binary Protocol Constants (must match qwen4/direct/qwen4_proto.hpp byte-for-byte!) ----
PROTO_MAGIC = 0x51573431  # "QW41"
HEADER_FMT = "<3I"        # (magic, msg_type, payload_len) = 12 bytes
HEADER_SIZE = struct.calcsize(HEADER_FMT)

MSG_PING = 1
MSG_PONG = 2
MSG_GENERATE = 3
MSG_CANCEL = 4
MSG_SHUTDOWN = 5
MSG_TOKENS = 10
MSG_DONE = 11

FINISH_STOP = 0
FINISH_LENGTH = 1
FINISH_CANCEL = 2
FINISH_ERROR = 3
FINISH_REASON_MAP = {
    FINISH_STOP: "stop",
    FINISH_LENGTH: "length",
    FINISH_CANCEL: "cancelled",
    FINISH_ERROR: "error",
}

GEN_FLAG_IGNORE_EOS = 1 << 0

# GenerateHeader (56 bytes): req_id(Q), max_tokens(I), n_prompt(I), n_stop(I), flags(I),
#   temperature(f), top_p(f), top_k(i), min_p(f), presence_penalty(f), repetition_penalty(f), seed(Q)
GENERATE_HDR_FMT = "<Q4I2fi3fQ"
GENERATE_HDR_SIZE = struct.calcsize(GENERATE_HDR_FMT)  # 56

# CancelPayload (8 bytes): req_id(Q)
CANCEL_FMT = "<Q"
CANCEL_SIZE = struct.calcsize(CANCEL_FMT)  # 8

# TokensHeader (20 bytes): req_id(Q), n_tokens(I), step_drafted(I), step_ms(f)
TOKENS_HDR_FMT = "<Q2If"
TOKENS_HDR_SIZE = struct.calcsize(TOKENS_HDR_FMT)  # 20

# DoneHeader (36 bytes): req_id(Q), finish_reason(I), prompt_tokens(I), completion_tokens(I),
#   ttft_ms(f), decode_ms(f), mean_al(f), err_len(I)
DONE_HDR_FMT = "<Q3I3fI"
DONE_HDR_SIZE = struct.calcsize(DONE_HDR_FMT)  # 36

# ---- Exact Qwen4-35B-A3B-FP8 Control Token IDs (verified from tokenizer_config.json) ----
TOK_ENDOFTEXT = 248044   # <|endoftext|>
TOK_IM_START = 248045    # <|im_start|>
TOK_IM_END = 248046      # <|im_end|>
TOK_TOOL_OPEN = 248058   # <tool_call>
TOK_TOOL_CLOSE = 248059  # </tool_call>
TOK_THINK_OPEN = 248068  # <think>
TOK_THINK_CLOSE = 248069 # </think>

DEFAULT_STOP_IDS = [TOK_IM_END, TOK_ENDOFTEXT]
QWEN4_VOCAB_SIZE = 248320
QWEN4_NUM_RESERVED_SPECIAL = 276
QWEN4_DEFAULT_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# ---- Model IDs & Aliases ----
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_INSTANT_ID = "Qwen/Qwen4-35B-A3B-FP8-Instant"
MODEL_LIST = [
    "Qwen/Qwen4-35B-A3B-FP8",
    "Qwen4-35B-A3B-FP8",
    "Qwen4-35B-A3B",
    "qwen4",
    "qwen4-35b",
    "Qwen/Qwen4-35B-A3B-FP8-Instant",
    "Qwen4-35B-A3B-FP8-Instant",
    "Qwen4-35B-A3B-Instant",
    "qwen4-instant",
    "qwen4-35b-instant",
]
MODEL_ALIASES_LOWER = {m.lower() for m in MODEL_LIST}

SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")


# ---- Binary Framing Helpers ----

def pack_frame(msg_type: int, payload: bytes = b"") -> bytes:
    return struct.pack(HEADER_FMT, PROTO_MAGIC, msg_type, len(payload)) + payload


async def recv_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    hdr = await reader.readexactly(HEADER_SIZE)
    magic, mtype, plen = struct.unpack(HEADER_FMT, hdr)
    if magic != PROTO_MAGIC:
        raise RuntimeError(f"Bad Qwen4 protocol magic: 0x{magic:08x} (expected 0x{PROTO_MAGIC:08x})")
    payload = await reader.readexactly(plen) if plen > 0 else b""
    return mtype, payload


def encode_generate_payload(
    req_id: int,
    prompt_ids: list[int],
    stop_ids: list[int],
    *,
    max_tokens: int,
    flags: int = 0,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    seed: int = 0,
) -> bytes:
    hdr = struct.pack(
        GENERATE_HDR_FMT,
        int(req_id) & 0xFFFFFFFFFFFFFFFF,
        max(1, int(max_tokens)),
        len(prompt_ids),
        len(stop_ids),
        int(flags) & 0xFFFFFFFF,
        float(temperature),
        float(top_p),
        int(top_k),
        float(min_p),
        float(presence_penalty),
        float(repetition_penalty),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
    )
    parts = [hdr]
    if prompt_ids:
        parts.append(array.array("i", prompt_ids).tobytes())
    if stop_ids:
        parts.append(array.array("i", stop_ids).tobytes())
    return b"".join(parts)


def decode_generate_payload(payload: bytes) -> dict[str, Any]:
    if len(payload) < GENERATE_HDR_SIZE:
        raise ValueError(f"Truncated MSG_GENERATE payload: {len(payload)} < {GENERATE_HDR_SIZE}")
    (
        req_id,
        max_tokens,
        n_prompt,
        n_stop,
        flags,
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        repetition_penalty,
        seed,
    ) = struct.unpack(GENERATE_HDR_FMT, payload[:GENERATE_HDR_SIZE])
    expected_len = GENERATE_HDR_SIZE + 4 * (n_prompt + n_stop)
    if len(payload) != expected_len:
        raise ValueError(f"MSG_GENERATE payload length mismatch: {len(payload)} != {expected_len}")
    off = GENERATE_HDR_SIZE
    prompt_ids = list(struct.unpack(f"<{n_prompt}i", payload[off : off + 4 * n_prompt])) if n_prompt else []
    off += 4 * n_prompt
    stop_ids = list(struct.unpack(f"<{n_stop}i", payload[off : off + 4 * n_stop])) if n_stop else []
    return {
        "req_id": req_id,
        "max_tokens": max_tokens,
        "flags": flags,
        "ignore_eos": bool(flags & GEN_FLAG_IGNORE_EOS),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "repetition_penalty": repetition_penalty,
        "seed": seed,
        "prompt_ids": prompt_ids,
        "stop_ids": stop_ids,
    }


def encode_cancel_payload(req_id: int) -> bytes:
    return struct.pack(CANCEL_FMT, int(req_id) & 0xFFFFFFFFFFFFFFFF)


def decode_cancel_payload(payload: bytes) -> int:
    if len(payload) != CANCEL_SIZE:
        raise ValueError(f"Bad MSG_CANCEL payload size: {len(payload)}")
    return struct.unpack(CANCEL_FMT, payload)[0]


def encode_tokens_payload(
    req_id: int,
    token_ids: list[int],
    step_drafted: int = 0,
    step_ms: float = 0.0,
) -> bytes:
    hdr = struct.pack(
        TOKENS_HDR_FMT,
        int(req_id) & 0xFFFFFFFFFFFFFFFF,
        len(token_ids),
        int(step_drafted),
        float(step_ms),
    )
    if token_ids:
        return hdr + struct.pack(f"<{len(token_ids)}i", *token_ids)
    return hdr


def decode_tokens_payload(payload: bytes) -> dict[str, Any]:
    if len(payload) < TOKENS_HDR_SIZE:
        raise ValueError(f"Truncated MSG_TOKENS payload: {len(payload)}")
    req_id, n_tokens, step_drafted, step_ms = struct.unpack(TOKENS_HDR_FMT, payload[:TOKENS_HDR_SIZE])
    expected_len = TOKENS_HDR_SIZE + 4 * n_tokens
    if len(payload) != expected_len:
        raise ValueError(f"MSG_TOKENS length mismatch: {len(payload)} != {expected_len}")
    toks = (
        list(struct.unpack(f"<{n_tokens}i", payload[TOKENS_HDR_SIZE:expected_len]))
        if n_tokens > 0
        else []
    )
    return {
        "req_id": req_id,
        "token_ids": toks,
        "step_drafted": step_drafted,
        "step_ms": step_ms,
    }


def encode_done_payload(
    req_id: int,
    finish_reason: int,
    prompt_tokens: int,
    completion_tokens: int,
    ttft_ms: float = 0.0,
    decode_ms: float = 0.0,
    mean_al: float = 1.0,
    err_msg: str = "",
) -> bytes:
    err_bytes = err_msg.encode("utf-8") if err_msg else b""
    hdr = struct.pack(
        DONE_HDR_FMT,
        int(req_id) & 0xFFFFFFFFFFFFFFFF,
        int(finish_reason),
        int(prompt_tokens),
        int(completion_tokens),
        float(ttft_ms),
        float(decode_ms),
        float(mean_al),
        len(err_bytes),
    )
    return hdr + err_bytes


def decode_done_payload(payload: bytes) -> dict[str, Any]:
    if len(payload) < DONE_HDR_SIZE:
        raise ValueError(f"Truncated MSG_DONE payload: {len(payload)}")
    (
        req_id,
        finish_reason,
        prompt_tokens,
        completion_tokens,
        ttft_ms,
        decode_ms,
        mean_al,
        err_len,
    ) = struct.unpack(DONE_HDR_FMT, payload[:DONE_HDR_SIZE])
    expected_len = DONE_HDR_SIZE + err_len
    if len(payload) != expected_len:
        raise ValueError(f"MSG_DONE length mismatch: {len(payload)} != {expected_len}")
    err_msg = payload[DONE_HDR_SIZE:expected_len].decode("utf-8", errors="replace") if err_len else ""
    dec_tps = (
        (1000.0 * max(0, completion_tokens - 1) / decode_ms)
        if (completion_tokens > 1 and decode_ms > 0.5)
        else 0.0
    )
    return {
        "req_id": req_id,
        "finish_reason_code": finish_reason,
        "finish_reason": FINISH_REASON_MAP.get(finish_reason, "stop"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "mean_al": round(mean_al, 3),
        "decode_tok_s": round(dec_tps, 1),
        "err_msg": err_msg,
    }


# ---- Zero-Torch Native Qwen4 Tokenizer & Qwen4ChatEncoder Loader ----

def _load_encoding_module(model_dir: Path) -> Any | None:
    enc_path = model_dir / "encoding_qwen4.py"
    if not enc_path.is_file():
        return None
    mod_name = "_qwen4_native_encoding"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(enc_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Mathematically exact Qwen4 pretokenize-regex split boundaries (0 BPE divergence):
#   1) Immediately after an ASCII digit (`\p{N}` is strictly 1-char & disjoint from all other branches).
#   2) Between a Unicode-1.1 invariant pure letter (`\p{L}`: ASCII, CJK Han/ExtA, Kana, Hangul, Cyrillic)
#      and a guaranteed non-letter/non-mark char (whitespace, digit, ASCII/CJK punctuation).
_SAFE_BPE_BOUNDARY_RE = re.compile(
    r"[0-9]"
    r"|[A-Za-z\u4e00-\u9fff\u3400-\u4dbf\u3041-\u3096\u30a1-\u30fa\uac00-\ud7a3\u0410-\u044f]"
    r"(?=[ \t\r\n0-9.,!?;:()\[\]{}<>/\-_=+*&^%$#@~`|\\\"'"
    r"，。！？；：、（）《》【】「」『』“”‘’—…·～｜])"
)

_BPE_POOL: ThreadPoolExecutor | None = None
_BPE_POOL_WARMED = False


def _get_bpe_pool(max_workers: int = 32) -> ThreadPoolExecutor:
    global _BPE_POOL
    if _BPE_POOL is None:
        pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qwen4_bpe")
        atexit.register(pool.shutdown, False)
        _BPE_POOL = pool
    return _BPE_POOL


def _is_safe_nl_follower(c: str) -> bool:
    o = ord(c)
    return (
        (48 <= o <= 57)
        or (65 <= o <= 90)
        or (97 <= o <= 122)
        or (0x4E00 <= o <= 0x9FFF)
        or (0x3400 <= o <= 0x4DBF)
        or (0x3041 <= o <= 0x3096)
        or (0x30A1 <= o <= 0x30FA)
        or (0xAC00 <= o <= 0xD7A3)
        or (0x0410 <= o <= 0x044F)
    )


class Qwen4FastTokenizer:
    """Zero-PyTorch Qwen4 tiktoken tokenizer + native Qwen4ChatEncoder.

    Matches `tokenization_qwen4.Qwen4Tokenizer` + `encoding_qwen4.Qwen4ChatEncoder` bit-for-bit without importing
    PyTorch or Hugging Face Transformers.
    """

    def __init__(self, model_dir: str) -> None:
        self.model_dir = Path(model_dir)
        vocab_file = self.model_dir / "tiktoken.model"
        cfg_file = self.model_dir / "tokenizer_config.json"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"Missing Qwen4 tiktoken.model in {self.model_dir}")

        cfg: dict[str, Any] = {}
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

        known_specials: dict[int, str] = {}
        special_flag_ids: set[int] = set()
        for tid_str, meta in (cfg.get("added_tokens_decoder") or {}).items():
            tid = int(tid_str)
            content = meta.get("content", "") if isinstance(meta, dict) else str(meta)
            known_specials[tid] = content
            if isinstance(meta, dict) and meta.get("special", False):
                special_flag_ids.add(tid)

        mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
        self.num_base_tokens = len(mergeable_ranks)
        first_special = self.num_base_tokens
        final_vocab = first_special + QWEN4_NUM_RESERVED_SPECIAL
        self.special_tokens: dict[str, int] = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, final_vocab)
        }
        self.special_id_set: set[int] = set(self.special_tokens.values()) | special_flag_ids

        pat_str = cfg.get("pretokenize_regex") or QWEN4_DEFAULT_PAT_STR
        self.model = tiktoken.Encoding(
            name=vocab_file.name,
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.n_words = self.model.n_vocab
        if self.n_words != QWEN4_VOCAB_SIZE:
            raise ValueError(f"Unexpected Qwen4 vocab size: {self.n_words} != {QWEN4_VOCAB_SIZE}")

        # Verify critical control token IDs match Qwen4 spec
        expected_ctrl = {
            "<|endoftext|>": TOK_ENDOFTEXT,
            "<|im_start|>": TOK_IM_START,
            "<|im_end|>": TOK_IM_END,
            "<tool_call>": TOK_TOOL_OPEN,
            "</tool_call>": TOK_TOOL_CLOSE,
            "<think>": TOK_THINK_OPEN,
            "</think>": TOK_THINK_CLOSE,
        }
        for tok_str, expected_id in expected_ctrl.items():
            got = self.special_tokens.get(tok_str)
            if got != expected_id:
                raise ValueError(f"Control token mismatch for {tok_str}: got {got}, expected {expected_id}")

        enc_mod = _load_encoding_module(self.model_dir)
        self._enc_mod = enc_mod
        self.chat_encoder = enc_mod.Qwen4ChatEncoder(self) if enc_mod is not None else None
        self._single_user_tmpl_cache: dict[tuple[str, bool], tuple[list[int], list[int]] | None] = {}
        # Pre-warm common single-user chat templates so request #1 avoids sentinel rendering
        for _eff in ("high", "off", "low", "xhigh"):
            try:
                self._get_single_user_template(_eff, True)
            except Exception:
                pass
        # Pre-warm shared persistent BPE thread pool once per process (zero per-request OS thread spawn!)
        global _BPE_POOL_WARMED
        if not _BPE_POOL_WARMED:
            pool = _get_bpe_pool()
            try:
                list(pool.map(self.model.encode_ordinary, ("warmup",) * 32))
            except Exception:
                pass
            _BPE_POOL_WARMED = True

    @staticmethod
    def _split_safe_bpe_chunks(text: str, n_chunks: int) -> list[str]:
        """Split large text at mathematically exact Qwen4 regex boundaries (0 BPE divergence).

        Under Qwen4's pretokenize regex:
          1) After a `[\\r\\n]+` run followed by a safe Unicode letter or ASCII digit (`\\p{L}` / `\\p{N}`),
             no regex branch can bridge across the newline into that letter/digit.
          2) Immediately after an ASCII digit (`0-9`), because `\\p{N}` is strictly length-1 and disjoint
             from every other regex branch.
          3) Between a safe pure letter (`\\p{L}`: ASCII, CJK Han, Kana, Hangul, Cyrillic) and a guaranteed
             non-letter/non-mark character (space, CJK/ASCII punctuation, digit, newline), because any
             match containing the letter (`Branch 1/2`) must terminate before the non-letter/non-mark char.
        """
        n = len(text)
        if n < 8192 or n_chunks <= 1:
            return [text]
        step = n // n_chunks
        chunks: list[str] = []
        pos = 0
        win = max(512, min(4096, step // 2))
        for k in range(1, n_chunks):
            target = k * step
            if target <= pos + 1:
                continue
            cut = -1
            lo = max(pos + 1, target - win)
            hi = min(n - 1, target + win)

            # Priority 1: SIMD newline scan -> cut after full [\r\n]+ run before safe letter/digit
            idx = text.find("\n", target, hi)
            if idx < 0:
                idx = text.rfind("\n", lo, target)
            if idx >= 0:
                j = idx + 1
                while j < n and (text[j] == "\r" or text[j] == "\n"):
                    j += 1
                if pos < j < n and _is_safe_nl_follower(text[j]):
                    cut = j

            # Priority 2: Compiled C regex scan for digit or letter->non-LM boundary (CJK/JSON/prose)
            if cut < 0:
                m = _SAFE_BPE_BOUNDARY_RE.search(text, target, hi)
                if m is not None and pos < m.end() < n:
                    cut = m.end()
                else:
                    m2 = _SAFE_BPE_BOUNDARY_RE.search(text, lo, target)
                    if m2 is not None and pos < m2.end() < n:
                        cut = m2.end()

            if cut > pos:
                chunks.append(text[pos:cut])
                pos = cut
        chunks.append(text[pos:])
        return chunks

    def _encode_ordinary_parts(self, text: str) -> list[list[int]]:
        if not text:
            return []
        n = len(text)
        if n >= 8192:
            nt = 32 if n >= 131072 else (16 if n >= 32768 else 8)
            chunks = self._split_safe_bpe_chunks(text, nt)
            if len(chunks) > 1:
                return list(_get_bpe_pool().map(self.model.encode_ordinary, chunks))
        return [self.model.encode_ordinary(text)]

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if not text:
            return []
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        parts = self._encode_ordinary_parts(text)
        if len(parts) == 1:
            return parts[0]
        out: list[int] = []
        for p in parts:
            out.extend(p)
        return out

    def _get_single_user_template(
        self, reasoning_effort: str, preserve_thinking: bool
    ) -> tuple[list[int], list[int]] | None:
        key = (reasoning_effort, preserve_thinking)
        if key in self._single_user_tmpl_cache:
            return self._single_user_tmpl_cache[key]
        sentinel = "QWEN4SENTINELBOUNDARY918273645"
        s_ids = self.model.encode_ordinary(sentinel)
        full = self._render_chat_tokens_uncached(
            [{"role": "user", "content": sentinel}],
            tools=None,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        m = len(s_ids)
        pos = -1
        for i in range(len(full) - m + 1):
            if full[i : i + m] == s_ids:
                pos = i
                break
        res = (full[:pos], full[pos + m :]) if pos >= 0 else None
        self._single_user_tmpl_cache[key] = res
        return res

    def render_chat_token_parts(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "high",
        preserve_thinking: bool = True,
    ) -> tuple[int, list[list[int]]]:
        """Fast zero-concat tokenization returning `(total_tokens, list_of_id_chunks)`."""
        if (
            add_generation_prompt
            and not tools
            and len(messages) == 1
            and isinstance(messages[0], dict)
            and messages[0].get("role") == "user"
            and len(messages[0]) == 2
        ):
            content = messages[0].get("content")
            if isinstance(content, str):
                tmpl = self._get_single_user_template(reasoning_effort, preserve_thinking)
                if tmpl is not None:
                    pre, suf = tmpl
                    parts = self._encode_ordinary_parts(content)
                    all_parts: list[list[int]] = [pre, *parts, suf]
                    tot = sum(len(p) for p in all_parts)
                    return tot, all_parts
        ids = self._render_chat_tokens_uncached(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        return len(ids), ([ids] if ids else [])

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        return self.tokenize_segment(text, allow_special=allow_special)

    def decode(self, token_ids: int | Iterable[int], *, skip_special_tokens: bool = False) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        if not ids:
            return ""
        if skip_special_tokens:
            ids = [t for t in ids if t not in self.special_id_set]
            if not ids:
                return ""
        return self.model.decode(ids, errors="replace")

    def _render_chat_tokens_uncached(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "high",
        preserve_thinking: bool = True,
    ) -> list[int]:
        if self.chat_encoder is not None:
            return self.chat_encoder.render_tokens(
                messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
            )
        # Graceful fallback if encoding_qwen4.py was not shipped alongside tiktoken.model
        return self._fallback_render_chat_tokens(
            messages,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
        )

    def render_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "high",
        preserve_thinking: bool = True,
    ) -> list[int]:
        _, parts = self.render_chat_token_parts(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        if not parts:
            return []
        if len(parts) == 1:
            return parts[0]
        out: list[int] = []
        for p in parts:
            out.extend(p)
        return out

    def _fallback_render_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        reasoning_effort: str,
    ) -> list[int]:
        ids: list[int] = []
        # System reasoning effort instruction
        ids.extend(self.tokenize_segment("<|im_start|>system\n", allow_special=True))
        ids.extend(self.tokenize_segment(f"Reasoning effort is set to {reasoning_effort}.", allow_special=False))
        ids.extend(self.tokenize_segment("<|im_end|>\n", allow_special=True))
        for m in messages:
            role = m.get("role", "user")
            if role == "developer":
                role = "system"
            ids.extend(self.tokenize_segment(f"<|im_start|>{role}\n", allow_special=True))
            content = m.get("content")
            if isinstance(content, str) and content:
                ids.extend(self.tokenize_segment(content, allow_special=False))
            ids.extend(self.tokenize_segment("<|im_end|>\n", allow_special=True))
        if add_generation_prompt:
            ids.extend(self.tokenize_segment("<|im_start|>assistant\n<think>", allow_special=True))
            if reasoning_effort == "off":
                ids.extend(self.tokenize_segment("</think>", allow_special=True))
        return ids


# ---- Schema-Aware Qwen4 XML Tool-Call Parser (zero-sglang port of qwen4_detector.py + encoding_qwen4.py) ----

_XML_FUNC_RE = re.compile(
    r"^\s*<function=(?P<name>[^>\r\n]+)>\r?\n(?P<body>.*?)</function>\s*$",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>[^>\r\n]+)>\r?\n(?P<value>.*?)\r?\n</parameter>",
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
            types = [_schema_type(c) for c in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list):
        vals = [v for v in enum_vals if v is not None]
        if not vals:
            return "null"
        if all(isinstance(v, str) for v in vals):
            return "string"
        if all(isinstance(v, bool) for v in vals):
            return "boolean"
        if all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            return "integer"
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            return "number"
    return None


def _decode_param_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        val = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return raw
    if kind == "number":
        return val if isinstance(val, (int, float)) and not isinstance(val, bool) else raw
    if kind == "boolean":
        return val if isinstance(val, bool) else raw
    if kind == "object":
        return val if isinstance(val, dict) else raw
    if kind == "array":
        return val if isinstance(val, list) else raw
    if kind == "null":
        return None if val is None else raw
    return val


def _tool_properties(func_name: str, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if t.get("type") == "function" else t
        if not isinstance(fn, dict) or fn.get("name") != func_name:
            continue
        params = fn.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else {}
        return props if isinstance(props, dict) else {}
    return {}


def parse_qwen4_tool_call_body(raw_body: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """Parse inner text between `<tool_call>` (248058) and `</tool_call>` (248059).

    Supports Qwen4's native `<function=NAME>\\n<parameter=KEY>\\nVAL\\n</parameter>\\n</function>` XML syntax,
    with JSON fallback if a raw JSON object `{"name": ..., "arguments": ...}` is emitted.
    """
    norm = raw_body.replace("\r\n", "\n")
    m = _XML_FUNC_RE.match(norm)
    if m is not None:
        name = m.group("name").strip()
        if not name:
            return None
        body = m.group("body")
        schemas = _tool_properties(name, tools)
        args: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(body):
            key = pm.group("key")
            args[key] = _decode_param_value(pm.group("value"), schemas.get(key))
        return {"name": name, "arguments": args}

    # Graceful JSON fallback (in case a fine-tune or test emits JSON inside <tool_call>)
    stripped = norm.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and obj.get("name"):
                raw_args = obj.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except Exception:
                        pass
                return {"name": str(obj["name"]), "arguments": raw_args}
        except Exception:
            pass
    return None


# ---- Control-Token-Driven Streaming / Non-Streaming Response Splitter ----

class Qwen4SegmentStreamer:
    """UTF-8 safe incremental detokenizer separating `reasoning_content`, `content`, and XML `tool_calls`.

    Strictly driven by Qwen4 integer control token IDs (248068/248069 for `<think>`/`</think>`,
    248058/248059 for `<tool_call>`/`</tool_call>`), never fragile string matching on ordinary BPE text!
    """

    def __init__(
        self,
        tok: Qwen4FastTokenizer,
        *,
        start_in_reasoning: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> None:
        self.tok = tok
        self.tools = tools
        self.mode: str = "reasoning" if start_in_reasoning else "content"
        self.seg_ids: list[int] = []
        self.seg_emitted: str = ""
        self.tool_ids: list[int] = []
        self.tool_call_index: int = 0

    def _flush_text(self, *, final: bool = False) -> str:
        if not self.seg_ids:
            return ""
        full = self.tok.decode(self.seg_ids, skip_special_tokens=True)
        has_incomplete = False
        if not final:
            # Hold back trailing replacement chars from incomplete multi-byte UTF-8 sequences
            while full.endswith("\ufffd"):
                full = full[:-1]
                has_incomplete = True
        delta = ""
        if len(full) > len(self.seg_emitted):
            delta = full[len(self.seg_emitted) :]
            self.seg_emitted = full
        # O(1) streaming detokenization: once all buffered tokens form valid complete UTF-8,
        # clear seg_ids/seg_emitted so long responses never incur O(N^2) re-decoding!
        if final or not has_incomplete:
            self.seg_ids.clear()
            self.seg_emitted = ""
        return delta

    def feed(self, new_ids: list[int]) -> list[tuple[str, Any]]:
        """Consume generated token IDs and emit [(kind, payload), ...] with kind in {'reasoning', 'content', 'tool_call'}."""
        out: list[tuple[str, Any]] = []
        for tid in new_ids:
            if tid == TOK_THINK_OPEN:
                if self.mode in ("reasoning", "content"):
                    d = self._flush_text(final=True)
                    if d:
                        out.append((self.mode, d))
                self.mode = "reasoning"
                self.seg_ids = []
                self.seg_emitted = ""
            elif tid == TOK_THINK_CLOSE:
                if self.mode == "reasoning":
                    d = self._flush_text(final=True)
                    if d:
                        out.append(("reasoning", d))
                self.mode = "content"
                self.seg_ids = []
                self.seg_emitted = ""
            elif tid == TOK_TOOL_OPEN:
                if self.tools:
                    if self.mode in ("reasoning", "content"):
                        d = self._flush_text(final=True)
                        if d:
                            out.append((self.mode, d))
                    self.mode = "tool"
                    self.tool_ids = []
                else:
                    # No tool schema supplied: never swallow tokens into hidden tool buffer!
                    self.seg_ids.append(tid)
                    d = self._flush_text(final=False)
                    if d:
                        out.append((self.mode, d))
            elif tid == TOK_TOOL_CLOSE:
                if self.mode == "tool":
                    raw = self.tok.decode(self.tool_ids, skip_special_tokens=True)
                    parsed = parse_qwen4_tool_call_body(raw, self.tools)
                    if parsed is not None:
                        args_val = parsed["arguments"]
                        args_str = (
                            args_val
                            if isinstance(args_val, str)
                            else json.dumps(args_val, ensure_ascii=False)
                        )
                        out.append((
                            "tool_call",
                            {
                                "index": self.tool_call_index,
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": parsed["name"], "arguments": args_str},
                            },
                        ))
                        self.tool_call_index += 1
                    elif raw:
                        out.append(("content", raw))
                    self.mode = "content"
                    self.seg_ids = []
                    self.seg_emitted = ""
                    self.tool_ids = []
            elif tid in (TOK_ENDOFTEXT, TOK_IM_START, TOK_IM_END):
                if self.mode in ("reasoning", "content"):
                    d = self._flush_text(final=True)
                    if d:
                        out.append((self.mode, d))
                    self.seg_ids = []
                    self.seg_emitted = ""
                elif self.mode == "tool" and self.tool_ids:
                    raw = self.tok.decode(self.tool_ids, skip_special_tokens=True)
                    if raw:
                        out.append(("content", raw))
                    self.tool_ids = []
                    self.mode = "content"
            else:
                if self.mode == "tool":
                    self.tool_ids.append(tid)
                else:
                    self.seg_ids.append(tid)
                    d = self._flush_text(final=False)
                    if d:
                        out.append((self.mode, d))
        return out

    def finish(self) -> list[tuple[str, Any]]:
        """Flush any remaining buffered UTF-8 characters (or unclosed tool call text) at end-of-generation."""
        out: list[tuple[str, Any]] = []
        if self.mode in ("reasoning", "content") and self.seg_ids:
            d = self._flush_text(final=True)
            if d:
                out.append((self.mode, d))
            self.seg_ids = []
            self.seg_emitted = ""
        elif self.mode == "tool" and self.tool_ids:
            raw = self.tok.decode(self.tool_ids, skip_special_tokens=True)
            if raw:
                out.append(("content", raw))
            self.tool_ids = []
            self.mode = "content"
        return out


# ---- Thinking Controls & Sampling Parameter Resolution ----

def resolve_thinking_controls(body: dict[str, Any], model_name: str) -> tuple[str, bool]:
    """Resolve `(reasoning_effort, preserve_thinking)` from OpenAI / Qwen4 / vLLM / Anthropic fields + Instant alias."""
    ctk = body.get("chat_template_kwargs")
    if not isinstance(ctk, dict):
        ctk = {}

    # 1. preserve_thinking (default True)
    pt_raw = body.get("preserve_thinking")
    if pt_raw is None and "preserve_thinking" in ctk:
        pt_raw = ctk.get("preserve_thinking")
    preserve_thinking = True if pt_raw is None else bool(pt_raw)

    # 2. reasoning_effort
    re_raw = body.get("reasoning_effort")
    if re_raw is None and "reasoning_effort" in ctk:
        re_raw = ctk.get("reasoning_effort")
    effort: str | None = None
    if re_raw is not None:
        val = str(re_raw).strip().lower()
        if val in ("off", "none", "disabled", "0", "false"):
            effort = "off"
        elif val in ("xhigh", "high", "low"):
            effort = val
        else:
            raise ValueError(
                f"Unsupported reasoning_effort: {re_raw!r}; expected one of {SUPPORTED_REASONING_EFFORTS}"
            )

    # 3. enable_thinking / thinking
    et_raw: Any = None
    if "enable_thinking" in body and body["enable_thinking"] is not None:
        et_raw = body["enable_thinking"]
    elif "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
        et_raw = ctk["enable_thinking"]
    elif "thinking" in body and body["thinking"] is not None:
        th = body["thinking"]
        if isinstance(th, bool):
            et_raw = th
        elif isinstance(th, dict):
            tt = str(th.get("type", "")).strip().lower()
            if tt in ("disabled", "none", "off", "false"):
                et_raw = False
            elif tt in ("enabled", "adaptive", "on", "true"):
                et_raw = True
        elif isinstance(th, str):
            tt = th.strip().lower()
            if tt in ("disabled", "none", "off", "false"):
                et_raw = False
            elif tt in ("enabled", "on", "true"):
                et_raw = True

    enable_thinking: bool | None = None if et_raw is None else bool(et_raw)

    # 4. Combine & validate
    if enable_thinking is False:
        if effort is not None and effort != "off":
            raise ValueError(f"Conflicting thinking settings: enable_thinking=False with reasoning_effort={effort!r}")
        return "off", preserve_thinking
    if enable_thinking is True:
        if effort == "off":
            raise ValueError("Conflicting thinking settings: enable_thinking=True with reasoning_effort='off'")
        return (effort or "high"), preserve_thinking
    if effort is not None:
        return effort, preserve_thinking

    # Neither explicitly specified -> check `-Instant` model alias, otherwise default "high"
    if "instant" in str(model_name or "").lower():
        return "off", preserve_thinking
    return "high", preserve_thinking


def resolve_sampling_params(body: dict[str, Any], reasoning_effort: str) -> dict[str, Any]:
    """Apply Qwen4 recommended sampling defaults unless explicitly overridden by the caller."""
    thinking_on = reasoning_effort != "off"
    defaults = (
        {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        }
        if thinking_on
        else {
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        }
    )

    def _f(key: str) -> float:
        v = body.get(key)
        return float(defaults[key] if v is None else v)

    def _i(key: str) -> int:
        v = body.get(key)
        return int(defaults[key] if v is None else v)

    seed_raw = body.get("seed")
    seed = (int(seed_raw) & 0xFFFFFFFFFFFFFFFF) if seed_raw is not None else 0
    ignore_eos = bool(body.get("ignore_eos", False))
    flags = GEN_FLAG_IGNORE_EOS if ignore_eos else 0

    temperature = _f("temperature")
    # When caller explicitly requests greedy (temperature == 0.0) without specifying presence_penalty,
    # default presence_penalty to 0.0 so the engine stays on the pure GPU argmax fast path.
    if body.get("presence_penalty") is None and temperature == 0.0:
        presence_penalty = 0.0
    else:
        presence_penalty = _f("presence_penalty")

    return {
        "temperature": temperature,
        "top_p": _f("top_p"),
        "top_k": _i("top_k"),
        "min_p": _f("min_p"),
        "presence_penalty": presence_penalty,
        "repetition_penalty": _f("repetition_penalty"),
        "seed": seed,
        "ignore_eos": ignore_eos,
        "flags": flags,
    }


def _collect_stop_strings(body: dict[str, Any]) -> list[str]:
    s = body.get("stop")
    if not s:
        return []
    if isinstance(s, str):
        return [s]
    if isinstance(s, list):
        return [str(x) for x in s if x]
    return []


def _collect_stop_ids(body: dict[str, Any], ignore_eos: bool) -> list[int]:
    if ignore_eos:
        return []
    stop_ids = list(DEFAULT_STOP_IDS)
    extra = body.get("stop_token_ids")
    if isinstance(extra, list):
        for tid in extra:
            itid = int(tid)
            if itid not in stop_ids:
                stop_ids.append(itid)
    return stop_ids


# ---- Async Unix-Socket Client for `qwen4_serve` ----

class GatewayMetrics:
    def __init__(self) -> None:
        self.start_time = time.monotonic()
        self.requests_total = 0
        self.requests_active = 0
        self.requests_cancelled = 0
        self.requests_errors = 0
        self.tokens_generated_total = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "uptime_s": round(time.monotonic() - self.start_time, 2),
            "requests_total": self.requests_total,
            "requests_active": self.requests_active,
            "requests_cancelled": self.requests_cancelled,
            "requests_errors": self.requests_errors,
            "tokens_generated_total": self.tokens_generated_total,
        }


class EngineClient:
    """Async Unix-domain socket client talking QW41 binary framing to `qwen4_serve`."""

    def __init__(self, sock_path: str, metrics: GatewayMetrics | None = None) -> None:
        self.sock_path = sock_path
        self._req_counter = itertools.count(1)
        self.metrics = metrics or GatewayMetrics()

    def next_req_id(self) -> int:
        return next(self._req_counter)

    async def ping(self, timeout_s: float = 5.0) -> dict[str, Any]:
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(self.sock_path), timeout=timeout_s)
        try:
            writer.write(pack_frame(MSG_PING))
            await writer.drain()
            mtype, payload = await asyncio.wait_for(recv_frame(reader), timeout=timeout_s)
            if mtype != MSG_PONG:
                raise RuntimeError(f"Expected MSG_PONG ({MSG_PONG}), got {mtype}")
            if not payload:
                return {"ready": True}
            data = json.loads(payload.decode("utf-8"))
            if not isinstance(data, dict):
                raise RuntimeError("MSG_PONG payload must be a JSON object")
            return data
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
        sampling: dict[str, Any],
        request: Request | None = None,
    ) -> AsyncGenerator[tuple[str, Any], None]:
        req_id = self.next_req_id()
        reader, writer = await asyncio.open_unix_connection(self.sock_path)
        self.metrics.requests_total += 1
        self.metrics.requests_active += 1
        completed = False
        cancel_sent = False

        async def _send_cancel_and_drain() -> None:
            nonlocal cancel_sent
            if cancel_sent:
                return
            cancel_sent = True
            self.metrics.requests_cancelled += 1
            try:
                writer.write(pack_frame(MSG_CANCEL, encode_cancel_payload(req_id)))
                await writer.drain()
                # Briefly drain until MSG_DONE so engine cleans up cleanly
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    rem = max(0.05, deadline - time.monotonic())
                    mt, _ = await asyncio.wait_for(recv_frame(reader), timeout=rem)
                    if mt == MSG_DONE:
                        break
            except Exception:
                pass

        try:
            gen_hdr = struct.pack(
                GENERATE_HDR_FMT,
                int(req_id) & 0xFFFFFFFFFFFFFFFF,
                max(1, int(max_tokens)),
                len(prompt_ids),
                len(stop_ids),
                int(sampling["flags"]) & 0xFFFFFFFF,
                float(sampling["temperature"]),
                float(sampling["top_p"]),
                int(sampling["top_k"]),
                float(sampling["min_p"]),
                float(sampling["presence_penalty"]),
                float(sampling["repetition_penalty"]),
                int(sampling["seed"]) & 0xFFFFFFFFFFFFFFFF,
            )
            prompt_arr = array.array("i", prompt_ids) if prompt_ids else None
            stop_arr = array.array("i", stop_ids) if stop_ids else None
            pay_len = GENERATE_HDR_SIZE + (len(prompt_ids) + len(stop_ids)) * 4
            bufs: list[Any] = [struct.pack(HEADER_FMT, PROTO_MAGIC, MSG_GENERATE, pay_len), gen_hdr]
            if prompt_arr is not None:
                bufs.append(memoryview(prompt_arr).cast("B"))
            if stop_arr is not None:
                bufs.append(memoryview(stop_arr).cast("B"))
            writer.writelines(bufs)
            await writer.drain()

            recv_task: asyncio.Task[tuple[int, bytes]] | None = None
            try:
                while True:
                    if request is not None and await request.is_disconnected():
                        if recv_task is not None and not recv_task.done():
                            recv_task.cancel()
                            try:
                                await recv_task
                            except (asyncio.CancelledError, Exception):
                                pass
                            recv_task = None
                        await _send_cancel_and_drain()
                        completed = True
                        return

                    if recv_task is None:
                        recv_task = asyncio.create_task(recv_frame(reader))

                    if request is not None:
                        done_set, _ = await asyncio.wait({recv_task}, timeout=0.05)
                        if not done_set:
                            continue
                        mtype, data = recv_task.result()
                        recv_task = None
                    else:
                        mtype, data = await recv_task
                        recv_task = None

                    if mtype == MSG_TOKENS:
                        ev = decode_tokens_payload(data)
                        self.metrics.tokens_generated_total += len(ev["token_ids"])
                        yield ("tokens", ev)
                    elif mtype == MSG_DONE:
                        ev = decode_done_payload(data)
                        if ev["finish_reason_code"] == FINISH_ERROR:
                            self.metrics.requests_errors += 1
                        completed = True
                        yield ("done", ev)
                        return
                    else:
                        raise RuntimeError(f"Unexpected protocol frame msg_type={mtype}")
            finally:
                if recv_task is not None and not recv_task.done():
                    recv_task.cancel()
                    try:
                        await recv_task
                    except (asyncio.CancelledError, Exception):
                        pass
        finally:
            if not completed and not cancel_sent:
                # Generator was closed/cancelled by client disconnect mid-stream -> send MSG_CANCEL!
                try:
                    writer.write(pack_frame(MSG_CANCEL, encode_cancel_payload(req_id)))
                    await writer.drain()
                    self.metrics.requests_cancelled += 1
                except Exception:
                    pass
            self.metrics.requests_active = max(0, self.metrics.requests_active - 1)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


# ---- FastAPI OpenAI-Compatible Application ----

def build_app(model_dir: str, sock_path: str) -> FastAPI:
    app = FastAPI(title="Qwen4-35B-A3B-FP8 1-GPU Direct-SCAL Gateway")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    tok = Qwen4FastTokenizer(model_dir)
    metrics = GatewayMetrics()
    engine = EngineClient(sock_path, metrics=metrics)

    # Expose handles for programmatic inspection & testing
    app.state.tokenizer = tok
    app.state.engine = engine
    app.state.metrics = metrics

    @app.get("/health")
    async def health() -> JSONResponse:
        try:
            pong = await engine.ping()
            return JSONResponse({"status": "ok", "model": pong.get("model", MODEL_ID), **pong})
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Engine not ready: {e}")

    @app.get("/stats")
    async def stats() -> JSONResponse:
        gw = metrics.snapshot()
        try:
            eng = await engine.ping()
            return JSONResponse({"status": "ok", "engine": eng, "gateway": gw})
        except Exception as e:
            return JSONResponse({"status": "degraded", "engine_error": str(e), "gateway": gw}, status_code=503)

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {"id": mid, "object": "model", "created": now, "owned_by": "Qwen"}
                for mid in MODEL_LIST
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        raw_body = await request.body()
        body = _fast_json_loads(raw_body)
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")

        model_name = str(body.get("model") or MODEL_ID)
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 2048)
        stream = bool(body.get("stream", False))
        stream_opts = body.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", False)) if isinstance(stream_opts, dict) else False
        tools = body.get("tools")
        stop_strs = _collect_stop_strings(body)

        try:
            reasoning_effort, preserve_thinking = resolve_thinking_controls(body, model_name)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        sampling = resolve_sampling_params(body, reasoning_effort)
        stop_ids = _collect_stop_ids(body, sampling["ignore_eos"])

        try:
            if len(raw_body) >= 32768:
                prompt_ids = await asyncio.to_thread(
                    tok.render_chat_tokens,
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                )
            else:
                prompt_ids = tok.render_chat_tokens(
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        start_in_reasoning = reasoning_effort != "off"
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            streamer = Qwen4SegmentStreamer(tok, start_in_reasoning=start_in_reasoning, tools=tools)
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            done_info: dict[str, Any] = {}

            try:
                async for kind, ev in engine.stream_generate(
                    prompt_ids, max_tokens, stop_ids, sampling, request=request
                ):
                    if kind == "tokens":
                        for skind, sval in streamer.feed(ev["token_ids"]):
                            if skind == "reasoning":
                                reasoning_parts.append(sval)
                            elif skind == "content":
                                content_parts.append(sval)
                            elif skind == "tool_call":
                                tool_calls.append(sval)
                    elif kind == "done":
                        done_info = ev
            except Exception as e:
                raise HTTPException(status_code=502, detail=f"Engine stream error: {e}")

            for skind, sval in streamer.finish():
                if skind == "reasoning":
                    reasoning_parts.append(sval)
                elif skind == "content":
                    content_parts.append(sval)

            if done_info.get("finish_reason_code") == FINISH_ERROR:
                raise HTTPException(status_code=500, detail=done_info.get("err_msg") or "Engine error")

            content_str = "".join(content_parts)
            reasoning_str = "".join(reasoning_parts)
            hit_stop_str = False
            for ss in stop_strs:
                idx = content_str.find(ss)
                if idx >= 0:
                    content_str = content_str[:idx]
                    hit_stop_str = True

            raw_fr = "stop" if hit_stop_str else done_info.get("finish_reason", "stop")
            finish_reason = "tool_calls" if (tool_calls and raw_fr == "stop") else raw_fr

            msg: dict[str, Any] = {"role": "assistant", "content": content_str}
            if reasoning_str:
                msg["reasoning_content"] = reasoning_str
            if tool_calls:
                msg["tool_calls"] = tool_calls

            pt = int(done_info.get("prompt_tokens", len(prompt_ids)))
            ct = int(done_info.get("completion_tokens", 0))
            return JSONResponse({
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                },
                "x_qwen4_stats": {
                    **done_info,
                    "reasoning_effort": reasoning_effort,
                },
            })

        async def sse_gen() -> AsyncGenerator[bytes, None]:
            streamer = Qwen4SegmentStreamer(tok, start_in_reasoning=start_in_reasoning, tools=tools)
            first_chunk = True
            seen_tool = False
            done_info: dict[str, Any] = {}

            async for kind, ev in engine.stream_generate(
                prompt_ids, max_tokens, stop_ids, sampling, request=request
            ):
                if kind == "tokens":
                    items = streamer.feed(ev["token_ids"])
                    step_n = len(ev["token_ids"])
                    if not items:
                        continue
                    for idx_i, (skind, sval) in enumerate(items):
                        delta: dict[str, Any] = {}
                        if first_chunk:
                            delta["role"] = "assistant"
                            first_chunk = False
                        if skind == "reasoning":
                            delta["reasoning_content"] = sval
                        elif skind == "content":
                            delta["content"] = sval
                        elif skind == "tool_call":
                            delta["tool_calls"] = [sval]
                            seen_tool = True
                        chunk: dict[str, Any] = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        if idx_i == len(items) - 1:
                            chunk["x_step_tokens"] = step_n
                            chunk["x_step_drafted"] = ev["step_drafted"]
                        yield _fast_sse_bytes(chunk)
                elif kind == "done":
                    done_info = ev

            for skind, sval in streamer.finish():
                delta = {}
                if first_chunk:
                    delta["role"] = "assistant"
                    first_chunk = False
                if skind == "reasoning":
                    delta["reasoning_content"] = sval
                elif skind == "content":
                    delta["content"] = sval
                if delta:
                    chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield _fast_sse_bytes(chunk)

            if done_info.get("finish_reason_code") == FINISH_ERROR:
                err_msg = done_info.get("err_msg") or "Engine error"
                yield _fast_sse_bytes({
                    "error": {"message": err_msg, "type": "server_error", "code": "engine_error"},
                })
                return
            raw_fr = done_info.get("finish_reason", "stop")
            fr = "tool_calls" if (seen_tool and raw_fr == "stop") else raw_fr
            end_chunk: dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
                "x_qwen4_stats": {
                    **done_info,
                    "reasoning_effort": reasoning_effort,
                },
            }
            if include_usage:
                pt = int(done_info.get("prompt_tokens", len(prompt_ids)))
                ct = int(done_info.get("completion_tokens", 0))
                end_chunk["usage"] = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            yield _fast_sse_bytes(end_chunk)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = _fast_json_loads(await request.body())
        raw_prompt = body.get("prompt")
        prompt_text: str | None = None
        prompt_ids: list[int]
        echo = bool(body.get("echo", False))
        if isinstance(raw_prompt, str):
            if not raw_prompt:
                raise HTTPException(status_code=400, detail="prompt must be non-empty")
            prompt_text = raw_prompt
            allow_sp = bool(body.get("allow_special_tokens", False))
            if len(raw_prompt) >= 32768:
                prompt_ids = await asyncio.to_thread(tok.encode, raw_prompt, allow_special=allow_sp)
            else:
                prompt_ids = tok.encode(raw_prompt, allow_special=allow_sp)
        elif isinstance(raw_prompt, list) and raw_prompt:
            if all(isinstance(x, int) for x in raw_prompt):
                prompt_ids = [int(x) for x in raw_prompt]
                if echo:
                    prompt_text = tok.decode(prompt_ids, skip_special_tokens=False)
            elif isinstance(raw_prompt[0], str) and raw_prompt[0]:
                prompt_text = raw_prompt[0]
                allow_sp = bool(body.get("allow_special_tokens", False))
                if len(prompt_text) >= 32768:
                    prompt_ids = await asyncio.to_thread(tok.encode, prompt_text, allow_special=allow_sp)
                else:
                    prompt_ids = tok.encode(prompt_text, allow_special=allow_sp)
            else:
                raise HTTPException(status_code=400, detail="prompt must be a non-empty string or token ID list")
        else:
            raise HTTPException(status_code=400, detail="prompt must be a non-empty string or token ID list")

        model_name = str(body.get("model") or MODEL_ID)
        max_tokens = int(body.get("max_tokens") or 256)
        stream = bool(body.get("stream", False))
        stream_opts = body.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", False)) if isinstance(stream_opts, dict) else False
        stop_strs = _collect_stop_strings(body)

        # For raw /v1/completions, default to Instant/non-thinking sampling if Instant alias, else standard thinking defaults
        effort = "off" if "instant" in model_name.lower() else "high"
        sampling = resolve_sampling_params(body, effort)
        stop_ids = _collect_stop_ids(body, sampling["ignore_eos"])

        cmpl_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            all_ids: list[int] = []
            done_info: dict[str, Any] = {}
            try:
                async for kind, ev in engine.stream_generate(
                    prompt_ids, max_tokens, stop_ids, sampling, request=request
                ):
                    if kind == "tokens":
                        all_ids.extend(ev["token_ids"])
                    elif kind == "done":
                        done_info = ev
            except Exception as e:
                raise HTTPException(status_code=502, detail=f"Engine stream error: {e}")

            if done_info.get("finish_reason_code") == FINISH_ERROR:
                raise HTTPException(status_code=500, detail=done_info.get("err_msg") or "Engine error")

            text = tok.decode(all_ids, skip_special_tokens=True)
            for ss in stop_strs:
                idx = text.find(ss)
                if idx >= 0:
                    text = text[:idx]
            if echo and prompt_text is not None:
                text = prompt_text + text
            pt = int(done_info.get("prompt_tokens", len(prompt_ids)))
            ct = int(done_info.get("completion_tokens", len(all_ids)))
            return JSONResponse({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": text, "finish_reason": done_info.get("finish_reason", "stop")}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                "x_qwen4_stats": done_info,
            })

        async def sse_gen() -> AsyncGenerator[bytes, None]:
            if echo and prompt_text:
                echo_chunk = {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": prompt_text, "finish_reason": None}],
                }
                yield _fast_sse_bytes(echo_chunk)

            buf_ids: list[int] = []
            total_gen = 0
            emitted = ""
            done_info: dict[str, Any] = {}
            async for kind, ev in engine.stream_generate(
                prompt_ids, max_tokens, stop_ids, sampling, request=request
            ):
                if kind == "tokens":
                    tids = ev["token_ids"]
                    total_gen += len(tids)
                    buf_ids.extend(tids)
                    full = tok.decode(buf_ids, skip_special_tokens=True)
                    has_incomplete = False
                    while full.endswith("\ufffd"):
                        full = full[:-1]
                        has_incomplete = True
                    if len(full) > len(emitted):
                        delta = full[len(emitted) :]
                        emitted = full
                        chunk = {
                            "id": cmpl_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                        }
                        yield _fast_sse_bytes(chunk)
                    if not has_incomplete:
                        buf_ids.clear()
                        emitted = ""
                elif kind == "done":
                    done_info = ev

            if done_info.get("finish_reason_code") == FINISH_ERROR:
                err_msg = done_info.get("err_msg") or "Engine error"
                yield _fast_sse_bytes({
                    "error": {"message": err_msg, "type": "server_error", "code": "engine_error"},
                })
                return
            end_chunk: dict[str, Any] = {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": "", "finish_reason": done_info.get("finish_reason", "stop")}],
                "x_qwen4_stats": done_info,
            }
            if include_usage:
                pt = int(done_info.get("prompt_tokens", len(prompt_ids)))
                ct = int(done_info.get("completion_tokens", total_gen))
                end_chunk["usage"] = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            yield _fast_sse_bytes(end_chunk)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    return app


class FastChatAsgiWrapper:
    """Zero-overhead raw ASGI fast-path for streaming POST /v1/chat/completions.

    Bypasses FastAPI/Starlette routing, CORSMiddleware, Request wrapper, and StreamingResponse
    anyio task-group overhead (~5-8 ms saved on 4K/8K live API TTFT!) while delegating all other
    routes, non-streaming requests, and validation errors directly to the underlying FastAPI app.
    """

    _SSE_HEADERS = [
        (b"content-type", b"text/event-stream; charset=utf-8"),
        (b"cache-control", b"no-cache"),
        (b"x-accel-buffering", b"no"),
        (b"access-control-allow-origin", b"*"),
    ]
    _JSON_HEADERS = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"access-control-allow-origin", b"*"),
    ]

    def __init__(self, inner: FastAPI) -> None:
        self.inner = inner
        self.tok: Qwen4FastTokenizer = inner.state.tokenizer
        self.engine: EngineClient = inner.state.engine

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/v1/chat/completions"
        ):
            await self.inner(scope, receive, send)
            return

        # Read raw request body with zero copy on single-chunk bodies
        first_msg = await receive()
        body_bytes = first_msg.get("body", b"")
        if first_msg.get("more_body", False):
            parts = [body_bytes]
            while True:
                msg = await receive()
                b = msg.get("body", b"")
                if b:
                    parts.append(b)
                if not msg.get("more_body", False):
                    break
            body_bytes = b"".join(parts)

        async def _replay_to_inner() -> None:
            sent_body = False

            async def _replay_receive() -> dict[str, Any]:
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                return await receive()

            await self.inner(scope, _replay_receive, send)

        try:
            body = _fast_json_loads(body_bytes)
        except Exception:
            await _replay_to_inner()
            return

        if not isinstance(body, dict) or not body.get("stream", False):
            await _replay_to_inner()
            return
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            await _replay_to_inner()
            return

        model_name = str(body.get("model") or MODEL_ID)
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 2048)
        stream_opts = body.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", False)) if isinstance(stream_opts, dict) else False
        tools = body.get("tools")
        try:
            reasoning_effort, preserve_thinking = resolve_thinking_controls(body, model_name)
            sampling = resolve_sampling_params(body, reasoning_effort)
            stop_ids = _collect_stop_ids(body, sampling["ignore_eos"])
            if len(body_bytes) >= 32768:
                n_prompt_tokens, prompt_parts = await asyncio.to_thread(
                    self.tok.render_chat_token_parts,
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                )
            else:
                n_prompt_tokens, prompt_parts = self.tok.render_chat_token_parts(
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                )
        except Exception:
            await _replay_to_inner()
            return

        start_in_reasoning = reasoning_effort != "off"
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        req_id = self.engine.next_req_id()

        # Dispatch MSG_GENERATE to engine BEFORE sending HTTP response headers so GPU prefill
        # overlaps 100% with the SSE header flush & streamer setup!
        reader, writer = await asyncio.open_unix_connection(self.engine.sock_path)
        self.engine.metrics.requests_total += 1
        self.engine.metrics.requests_active += 1
        completed = False
        cancel_sent = False
        disc_task: asyncio.Task[None] | None = None

        try:
            gen_hdr = struct.pack(
                GENERATE_HDR_FMT,
                int(req_id) & 0xFFFFFFFFFFFFFFFF,
                max(1, int(max_tokens)),
                n_prompt_tokens,
                len(stop_ids),
                int(sampling["flags"]) & 0xFFFFFFFF,
                float(sampling["temperature"]),
                float(sampling["top_p"]),
                int(sampling["top_k"]),
                float(sampling["min_p"]),
                float(sampling["presence_penalty"]),
                float(sampling["repetition_penalty"]),
                int(sampling["seed"]) & 0xFFFFFFFFFFFFFFFF,
            )
            pay_len = GENERATE_HDR_SIZE + (n_prompt_tokens + len(stop_ids)) * 4
            bufs: list[bytes] = [struct.pack(HEADER_FMT, PROTO_MAGIC, MSG_GENERATE, pay_len), gen_hdr]
            for part in prompt_parts:
                lp = len(part)
                if lp > 0:
                    if lp <= 65536:
                        bufs.append(struct.pack(f"<{lp}i", *part))
                    else:
                        bufs.append(array.array("i", part).tobytes())
            if stop_ids:
                bufs.append(struct.pack(f"<{len(stop_ids)}i", *stop_ids))
            if pay_len >= 131072:
                sock = writer.get_extra_info("socket")
                if sock is not None:
                    try:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
                    except OSError:
                        pass
            writer.write(b"".join(bufs))
            await writer.drain()

            # Defer http.response.start until the first token chunk (or non-error completion) so prefill
            # errors return HTTP 500 JSON instead of silently ending an empty HTTP 200 SSE stream.
            headers_sent = False

            async def _ensure_sse_started() -> None:
                nonlocal headers_sent
                if not headers_sent:
                    await send({"type": "http.response.start", "status": 200, "headers": self._SSE_HEADERS})
                    headers_sent = True

            async def _wait_disconnect() -> None:
                while True:
                    ev = await receive()
                    if ev.get("type") == "http.disconnect":
                        return

            disc_task = asyncio.create_task(_wait_disconnect())
            streamer = Qwen4SegmentStreamer(self.tok, start_in_reasoning=start_in_reasoning, tools=tools)
            first_chunk = True
            seen_tool = False
            done_info: dict[str, Any] = {}

            while True:
                recv_task = asyncio.create_task(recv_frame(reader))
                done_set, _ = await asyncio.wait((recv_task, disc_task), return_when=asyncio.FIRST_COMPLETED)
                if disc_task in done_set and recv_task not in done_set:
                    recv_task.cancel()
                    try:
                        await recv_task
                    except (asyncio.CancelledError, Exception):
                        pass
                    cancel_sent = True
                    self.engine.metrics.requests_cancelled += 1
                    try:
                        writer.write(pack_frame(MSG_CANCEL, encode_cancel_payload(req_id)))
                        await writer.drain()
                    except Exception:
                        pass
                    completed = True
                    return

                mtype, data = recv_task.result()
                if mtype == MSG_TOKENS:
                    ev = decode_tokens_payload(data)
                    tids = ev["token_ids"]
                    self.engine.metrics.tokens_generated_total += len(tids)
                    items = streamer.feed(tids)
                    if not items:
                        continue
                    await _ensure_sse_started()
                    step_n = len(tids)
                    step_d = ev["step_drafted"]
                    out_bytes: list[bytes] = []
                    for idx_i, (skind, sval) in enumerate(items):
                        delta: dict[str, Any] = {}
                        if first_chunk:
                            delta["role"] = "assistant"
                            first_chunk = False
                        if skind == "reasoning":
                            delta["reasoning_content"] = sval
                        elif skind == "content":
                            delta["content"] = sval
                        elif skind == "tool_call":
                            delta["tool_calls"] = [sval]
                            seen_tool = True
                        chunk: dict[str, Any] = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        if idx_i == len(items) - 1:
                            chunk["x_step_tokens"] = step_n
                            chunk["x_step_drafted"] = step_d
                        out_bytes.append(_fast_sse_bytes(chunk))
                    await send({
                        "type": "http.response.body",
                        "body": out_bytes[0] if len(out_bytes) == 1 else b"".join(out_bytes),
                        "more_body": True,
                    })
                elif mtype == MSG_DONE:
                    done_info = decode_done_payload(data)
                    if done_info["finish_reason_code"] == FINISH_ERROR:
                        self.engine.metrics.requests_errors += 1
                    completed = True
                    break
                else:
                    raise RuntimeError(f"Unexpected protocol frame msg_type={mtype}")

            if done_info.get("finish_reason_code") == FINISH_ERROR and not headers_sent:
                err_msg = done_info.get("err_msg") or "Engine error"
                err_body = _fast_json_dumps({
                    "error": {"message": err_msg, "type": "server_error", "code": "engine_error"},
                    "detail": err_msg,
                })
                await send({"type": "http.response.start", "status": 500, "headers": self._JSON_HEADERS})
                await send({"type": "http.response.body", "body": err_body, "more_body": False})
                return

            await _ensure_sse_started()
            tail_parts: list[bytes] = []
            for skind, sval in streamer.finish():
                delta = {}
                if first_chunk:
                    delta["role"] = "assistant"
                    first_chunk = False
                if skind == "reasoning":
                    delta["reasoning_content"] = sval
                elif skind == "content":
                    delta["content"] = sval
                if delta:
                    tail_parts.append(_fast_sse_bytes({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }))
            if done_info.get("finish_reason_code") == FINISH_ERROR:
                err_msg = done_info.get("err_msg") or "Engine error"
                tail_parts.append(_fast_sse_bytes({
                    "error": {"message": err_msg, "type": "server_error", "code": "engine_error"},
                }))
                await send({"type": "http.response.body", "body": b"".join(tail_parts), "more_body": False})
                return
            raw_fr = done_info.get("finish_reason", "stop")
            fr = "tool_calls" if (seen_tool and raw_fr == "stop") else raw_fr
            end_chunk: dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
                "x_qwen4_stats": {**done_info, "reasoning_effort": reasoning_effort},
            }
            if include_usage:
                pt = int(done_info.get("prompt_tokens", n_prompt_tokens))
                ct = int(done_info.get("completion_tokens", 0))
                end_chunk["usage"] = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            tail_parts.append(_fast_sse_bytes(end_chunk))
            tail_parts.append(b"data: [DONE]\n\n")
            await send({"type": "http.response.body", "body": b"".join(tail_parts), "more_body": False})
        finally:
            if disc_task is not None and not disc_task.done():
                disc_task.cancel()
                try:
                    await disc_task
                except (asyncio.CancelledError, Exception):
                    pass
            if not completed and not cancel_sent:
                try:
                    writer.write(pack_frame(MSG_CANCEL, encode_cancel_payload(req_id)))
                    await writer.drain()
                    self.engine.metrics.requests_cancelled += 1
                except Exception:
                    pass
            self.engine.metrics.requests_active = max(0, self.engine.metrics.requests_active - 1)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B-FP8 1-GPU Direct-SCAL OpenAI HTTP/SSE Gateway")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8084)
    ap.add_argument("--sock", default="/tmp/qwen4_fp8_serve.sock")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN4_MODEL_DIR", "./models/Qwen4-35B-A3B-FP8"))
    args = ap.parse_args()

    app = build_app(args.model_dir, args.sock)
    uvicorn.run(
        FastChatAsgiWrapper(app),
        host=args.host,
        port=args.port,
        log_level="warning",
        access_log=False,
        loop="auto",
        http="auto",
        ws="none",
    )


if __name__ == "__main__":
    main()
