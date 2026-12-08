"""Pre-packed binary weight format (`.ep4w`) & zero-copy mmap loader (`bf16/pack/ep4w_format.py`).

Readable by BOTH Python (`EP4PackReader` via `numpy.memmap` / `torch.from_numpy`) and C++20
(`bf16/runtime/ep4w_loader.cpp`, 64-byte fixed little-endian header + UTF-8 JSON manifest at offset 64, followed by
4096-byte aligned raw tensor payloads starting at `data_offset`).

Binary Layout (little-endian):
  [0..7]    char[8]  magic           = b"EP4W0001"
  [8..15]   uint64   manifest_offset = 64
  [16..23]  uint64   manifest_len    = exact UTF-8 byte length of JSON manifest
  [24..31]  uint64   data_offset     = 4096-aligned start of raw tensor payload region
  [32..39]  uint64   data_nbytes     = 4096-aligned total byte length of payload region
  [40..43]  uint32   version         = 1
  [44..47]  uint32   flags           = 0 (reserved)
  [48..51]  uint32   rank            = 0 .. world_size - 1
  [52..55]  uint32   world_size      = 4
  [56..63]  uint64   reserved        = 0
  [64 .. 64+manifest_len)            UTF-8 JSON manifest
  [64+manifest_len .. data_offset)   zero padding
  [data_offset .. data_offset+data_nbytes)
                                     4096-byte aligned raw tensor payloads; every entry's
                                     `offset` in the JSON manifest is relative to `data_offset`
                                     (so `file_offset = data_offset + offset` and in a single HBM
                                     arena `hbm_addr = arena_base + offset`).
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAGIC = b"EP4W0001"
FORMAT_NAME = "ep4w-1"
VERSION = 1
HEADER_SIZE = 64
MANIFEST_OFFSET = 64
ALIGN = 4096
DEFAULT_DATA_OFFSET = 4 << 20  # 4 MiB (1024 * 4096); ample room for JSON manifest
HEADER_FMT = "<8sQQQQIIIIQ"
assert struct.calcsize(HEADER_FMT) == HEADER_SIZE

# Canonical dtype registry:
#   name -> (itemsize, numpy_storage_dtype, torch_dtype)
DTYPE_INFO: dict[str, tuple[int, Any, torch.dtype]] = {
    "u8": (1, np.uint8, torch.uint8),
    "bf16": (2, np.uint16, torch.bfloat16),
    "f16": (2, np.float16, torch.float16),
    "f32": (4, np.float32, torch.float32),
    "i32": (4, np.int32, torch.int32),
    "i64": (8, np.int64, torch.int64),
}

TORCH_TO_EP4W_DTYPE: dict[torch.dtype, str] = {
    torch.uint8: "u8",
    torch.bfloat16: "bf16",
    torch.float16: "f16",
    torch.float32: "f32",
    torch.int32: "i32",
    torch.int64: "i64",
}

NP_TO_EP4W_DTYPE: dict[np.dtype, str] = {
    np.dtype(np.uint8): "u8",
    np.dtype(np.float16): "f16",
    np.dtype(np.float32): "f32",
    np.dtype(np.int32): "i32",
    np.dtype(np.int64): "i64",
}

_ZERO_PAGE = b"\x00" * ALIGN


def align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) // align * align


def _as_raw_bytes_view(tensor: torch.Tensor | np.ndarray, dtype: str | None) -> tuple[memoryview, str, list[int]]:
    """Return `(byte_memoryview, canonical_dtype_str, shape)` with zero extra copy whenever already contiguous on CPU."""
    if isinstance(tensor, torch.Tensor):
        t = tensor.detach()
        if t.device.type != "cpu":
            t = t.to("cpu")
        if not t.is_contiguous():
            t = t.contiguous()
        dt = dtype or TORCH_TO_EP4W_DTYPE.get(t.dtype)
        if dt is None:
            raise TypeError(f"Unsupported torch dtype for .ep4w: {t.dtype}")
        itemsize, _, expected_tdt = DTYPE_INFO[dt]
        if t.dtype != expected_tdt:
            raise TypeError(f"Tensor dtype {t.dtype} does not match requested .ep4w dtype {dt!r} ({expected_tdt})")
        shape = [int(d) for d in t.shape]
        if t.numel() == 0:
            return memoryview(b""), dt, shape
        # View as raw bytes via numpy without copying (works for bf16 too!)
        if t.dtype == torch.bfloat16:
            arr = t.view(torch.int16).numpy()
        else:
            arr = t.numpy()
        mv = memoryview(arr).cast("B")
        expected_nbytes = int(t.numel()) * itemsize
        assert len(mv) == expected_nbytes, (len(mv), expected_nbytes)
        return mv, dt, shape

    if isinstance(tensor, np.ndarray):
        arr = np.ascontiguousarray(tensor)
        if dtype is None:
            dt = NP_TO_EP4W_DTYPE.get(arr.dtype)
            if dt is None:
                raise TypeError(f"Unsupported numpy dtype for .ep4w without explicit dtype=: {arr.dtype}")
        else:
            dt = dtype
            itemsize, np_st, _ = DTYPE_INFO[dt]
            if arr.dtype != np.dtype(np_st) and arr.itemsize != itemsize:
                raise TypeError(f"Array dtype {arr.dtype} incompatible with .ep4w dtype {dt!r}")
        shape = [int(d) for d in arr.shape]
        mv = memoryview(arr).cast("B")
        return mv, dt, shape

    raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(tensor)}")


class EP4PackWriter:
    """Streaming, 4096-byte aligned `.ep4w` binary weight pack writer.

    Writes tensor payloads sequentially starting at `data_offset` (zero-copy `memoryview` writes),
    then seeks back to offset 0 at `finalize()` to emit the 64-byte header + JSON manifest.
    """

    def __init__(
        self,
        path: str | Path,
        rank: int,
        world_size: int = 4,
        metadata: dict[str, Any] | None = None,
        data_offset: int = DEFAULT_DATA_OFFSET,
    ):
        if data_offset < ALIGN or (data_offset % ALIGN) != 0:
            raise ValueError(f"data_offset must be a positive multiple of {ALIGN}, got {data_offset}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.data_offset = int(data_offset)
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._entries: list[dict[str, Any]] = []
        self._seen: set[str] = set()
        self._rel_offset: int = 0
        self._finalized: bool = False

        self._fh = open(self.path, "wb")
        # Leave header + manifest region zeroed; magic is only written upon clean finalize().
        self._fh.seek(self.data_offset)

    def __enter__(self) -> "EP4PackWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._finalized:
            self._fh.close()

    @property
    def data_bytes_written(self) -> int:
        return self._rel_offset

    @property
    def num_tensors(self) -> int:
        return len(self._entries)

    def _write_pad(self, n: int) -> None:
        while n > 0:
            chunk = min(n, ALIGN)
            self._fh.write(_ZERO_PAGE[:chunk])
            n -= chunk

    def write_tensor(
        self,
        name: str,
        tensor: torch.Tensor | np.ndarray,
        dtype: str | None = None,
    ) -> dict[str, Any]:
        """Append one 4096-byte aligned tensor payload and record its manifest entry."""
        if self._finalized:
            raise RuntimeError("EP4PackWriter already finalized")
        if name in self._seen:
            raise ValueError(f"Duplicate tensor name in .ep4w pack: {name!r}")

        mv, dt, shape = _as_raw_bytes_view(tensor, dtype)
        nbytes = len(mv)
        pad = (-self._rel_offset) % ALIGN
        if pad:
            self._write_pad(pad)
            self._rel_offset += pad

        offset = self._rel_offset
        if nbytes:
            self._fh.write(mv)
            self._rel_offset += nbytes

        entry = {
            "name": name,
            "dtype": dt,
            "shape": shape,
            "offset": offset,
            "nbytes": nbytes,
        }
        self._entries.append(entry)
        self._seen.add(name)
        return entry

    def finalize(self, extra_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Pad payload section to 4096 bytes, write JSON manifest at offset 64, and write header."""
        if self._finalized:
            raise RuntimeError("EP4PackWriter already finalized")

        tail_pad = (-self._rel_offset) % ALIGN
        if tail_pad:
            self._write_pad(tail_pad)
            self._rel_offset += tail_pad
        data_nbytes = self._rel_offset

        meta = dict(self.metadata)
        if extra_metadata:
            meta.update(extra_metadata)

        manifest: dict[str, Any] = {
            "format": FORMAT_NAME,
            "version": VERSION,
            "rank": self.rank,
            "world_size": self.world_size,
            "align": ALIGN,
            "offset_base": "data_offset",
            "data_offset": self.data_offset,
            "data_nbytes": data_nbytes,
        }
        for k, v in meta.items():
            if k not in ("format", "version", "rank", "world_size", "align", "offset_base", "data_offset", "data_nbytes", "tensors"):
                manifest[k] = v
        manifest["tensors"] = self._entries

        manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        manifest_len = len(manifest_bytes)
        if MANIFEST_OFFSET + manifest_len > self.data_offset:
            raise ValueError(
                f"JSON manifest ({manifest_len} B) exceeds reserved data_offset={self.data_offset} B "
                f"(increase data_offset to >= {align_up(MANIFEST_OFFSET + manifest_len)})"
            )

        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            MANIFEST_OFFSET,
            manifest_len,
            self.data_offset,
            data_nbytes,
            VERSION,
            0,  # flags
            self.rank,
            self.world_size,
            0,  # reserved
        )
        self._fh.seek(0)
        self._fh.write(header)
        self._fh.write(manifest_bytes)
        rem_pad = self.data_offset - (MANIFEST_OFFSET + manifest_len)
        if rem_pad:
            self._write_pad(rem_pad)
        self._fh.flush()
        self._fh.close()
        self._finalized = True

        return {
            "path": str(self.path),
            "rank": self.rank,
            "world_size": self.world_size,
            "num_tensors": len(self._entries),
            "manifest_len": manifest_len,
            "data_offset": self.data_offset,
            "data_nbytes": data_nbytes,
            "total_file_bytes": self.data_offset + data_nbytes,
        }


class EP4PackReader:
    """Zero-copy read-only `mmap` reader for `.ep4w` pre-packed binary weight files."""

    def __init__(self, path: str | Path, sequential_hint: bool = True):
        self.path = Path(path)
        self._file_size = self.path.stat().st_size
        if self._file_size < HEADER_SIZE:
            raise ValueError(f"{self.path}: file too small ({self._file_size} B < {HEADER_SIZE} B)")

        self._fd = os.open(str(self.path), os.O_RDONLY)
        try:
            raw_hdr = os.pread(self._fd, HEADER_SIZE, 0)
            if len(raw_hdr) != HEADER_SIZE:
                raise ValueError(f"{self.path}: short header read")
            (
                magic,
                manifest_offset,
                manifest_len,
                data_offset,
                data_nbytes,
                version,
                flags,
                rank,
                world_size,
                reserved,
            ) = struct.unpack(HEADER_FMT, raw_hdr)

            if magic != MAGIC:
                raise ValueError(f"{self.path}: invalid magic {magic!r} (expected {MAGIC!r})")
            if version != VERSION:
                raise ValueError(f"{self.path}: unsupported version {version} (expected {VERSION})")
            if manifest_offset != MANIFEST_OFFSET:
                raise ValueError(f"{self.path}: unexpected manifest_offset={manifest_offset} (expected {MANIFEST_OFFSET})")
            if data_offset < ALIGN or (data_offset % ALIGN) != 0:
                raise ValueError(f"{self.path}: unaligned data_offset={data_offset}")
            if manifest_offset + manifest_len > data_offset:
                raise ValueError(f"{self.path}: manifest [{manifest_offset}, {manifest_offset + manifest_len}) overlaps data_offset={data_offset}")
            if data_offset + data_nbytes > self._file_size:
                raise ValueError(f"{self.path}: truncated data section ({data_offset + data_nbytes} > {self._file_size})")

            raw_manifest = self._pread_exact(manifest_len, manifest_offset)
            manifest = json.loads(raw_manifest.decode("utf-8"))
            if manifest.get("format") != FORMAT_NAME:
                raise ValueError(f"{self.path}: unsupported format {manifest.get('format')!r}")

            self.header = {
                "magic": magic.decode("ascii"),
                "manifest_offset": manifest_offset,
                "manifest_len": manifest_len,
                "data_offset": data_offset,
                "data_nbytes": data_nbytes,
                "version": version,
                "flags": flags,
                "rank": rank,
                "world_size": world_size,
                "reserved": reserved,
            }
            self.rank: int = int(rank)
            self.world_size: int = int(world_size)
            self.data_offset: int = int(data_offset)
            self.data_nbytes: int = int(data_nbytes)

            tensors = manifest.get("tensors", [])
            if not isinstance(tensors, list):
                raise ValueError(f"{self.path}: manifest 'tensors' must be a list")

            self.tensor_list: list[dict[str, Any]] = tensors
            self.entries: dict[str, dict[str, Any]] = {}
            for e in tensors:
                name = e["name"]
                dt = e["dtype"]
                if dt not in DTYPE_INFO:
                    raise ValueError(f"{self.path}: unknown dtype {dt!r} for {name!r}")
                itemsize = DTYPE_INFO[dt][0]
                shape = e["shape"]
                offset = int(e["offset"])
                nbytes = int(e["nbytes"])
                elems = 1
                for dim in shape:
                    elems *= int(dim)
                if elems * itemsize != nbytes:
                    raise ValueError(f"{self.path}: nbytes mismatch for {name!r}: {nbytes} != {elems}*{itemsize}")
                if (offset % ALIGN) != 0:
                    raise ValueError(f"{self.path}: unaligned tensor {name!r} offset={offset}")
                if offset + nbytes > self.data_nbytes:
                    raise ValueError(f"{self.path}: tensor {name!r} out of bounds ({offset}+{nbytes} > {self.data_nbytes})")
                self.entries[name] = e

            self.meta: dict[str, Any] = {k: v for k, v in manifest.items() if k != "tensors"}

            if sequential_hint and hasattr(os, "posix_fadvise") and self.data_nbytes > 0:
                try:
                    os.posix_fadvise(self._fd, self.data_offset, self.data_nbytes, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass

            if self.data_nbytes > 0:
                self._mm: np.memmap | None = np.memmap(
                    self.path,
                    dtype=np.uint8,
                    mode="r",
                    offset=self.data_offset,
                    shape=(self.data_nbytes,),
                )
                if sequential_hint and hasattr(self._mm, "_mmap") and hasattr(self._mm._mmap, "madvise"):
                    try:
                        self._mm._mmap.madvise(mmap.MADV_SEQUENTIAL)
                    except OSError:
                        pass
            else:
                self._mm = None
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise

    def _pread_exact(self, n: int, off: int) -> bytes:
        chunks = []
        rem = n
        pos = off
        while rem > 0:
            b = os.pread(self._fd, rem, pos)
            if not b:
                raise EOFError(f"{self.path}: unexpected EOF at {pos}")
            chunks.append(b)
            rem -= len(b)
            pos += len(b)
        return b"".join(chunks)

    def __enter__(self) -> "EP4PackReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm._mmap.close()
            except Exception:
                pass
            self._mm = None
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, name: str) -> bool:
        return name in self.entries

    def has(self, name: str) -> bool:
        return name in self.entries

    def names(self) -> list[str]:
        return [e["name"] for e in self.tensor_list]

    def entry(self, name: str) -> dict[str, Any]:
        return self.entries[name]

    def file_offset(self, name: str) -> int:
        return self.data_offset + int(self.entries[name]["offset"])

    def _raw_u8_view(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if self._mm is None and self.entries[name]["nbytes"] > 0:
            raise RuntimeError("EP4PackReader is closed")
        e = self.entries[name]
        off = int(e["offset"])
        nb = int(e["nbytes"])
        if nb == 0:
            return np.empty(0, dtype=np.uint8), e
        return self._mm[off : off + nb], e

    def numpy(self, name: str) -> np.ndarray:
        """Return a zero-copy read-only NumPy view of tensor `name` (in its raw storage dtype)."""
        raw, e = self._raw_u8_view(name)
        _, np_dt, _ = DTYPE_INFO[e["dtype"]]
        return raw.view(np_dt).reshape(e["shape"])

    def tensor(self, name: str, clone: bool = False) -> torch.Tensor:
        """Return a zero-copy PyTorch CPU tensor view (or an owned copy if `clone=True`)."""
        raw, e = self._raw_u8_view(name)
        dt = e["dtype"]
        shape = tuple(e["shape"])
        _, _, torch_dt = DTYPE_INFO[dt]
        if e["nbytes"] == 0:
            return torch.empty(shape, dtype=torch_dt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if dt == "u8":
                t = torch.from_numpy(raw).reshape(shape)
            elif dt == "bf16":
                t = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).reshape(shape)
            elif dt == "f16":
                t = torch.from_numpy(raw.view(np.float16)).reshape(shape)
            elif dt == "f32":
                t = torch.from_numpy(raw.view(np.float32)).reshape(shape)
            elif dt == "i32":
                t = torch.from_numpy(raw.view(np.int32)).reshape(shape)
            elif dt == "i64":
                t = torch.from_numpy(raw.view(np.int64)).reshape(shape)
            else:
                raise ValueError(f"Unsupported dtype {dt!r}")
        return t.clone() if clone else t

    def to_device(
        self,
        name: str,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        """Load tensor `name` onto `device` (returns owned contiguous CPU clone if `device=='cpu'`)."""
        dev = torch.device(device)
        t = self.tensor(name, clone=False)
        if dev.type == "cpu":
            out = t.to(dtype) if (dtype is not None and t.dtype != dtype) else t.clone()
            return out.contiguous()
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t.to(dev, non_blocking=non_blocking).contiguous()

