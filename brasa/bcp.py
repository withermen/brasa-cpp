"""BCP (.bcp — Brasa Compressed Package) binary format reader & writer.

Layout:
  [0..8)   Magic: b"BRASA\\x01\\x00\\x00"
  [8..16)  Header JSON length (uint64 little-endian)
  [16..16+H) UTF-8 JSON header:
             {
               "format": "bcp",
               "version": 1,
               "metadata": {...},
               "config": {...},
               "tensors": [
                 {
                   "name": str,
                   "dtype": "F32"|"F16"|"BF16"|"BOOL"|"Q4_G32"|"BRASA_VQ",
                   "shape": [int, ...],
                   "offset": int,
                   "nbytes": int,
                   "meta": {...}
                 }, ...
               ]
             }
  [aligned 64B] Tensor binary payloads sequentially packed.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

BCP_MAGIC = b"BRASA\x01\x00\x00"
BCP_VERSION = 1
ALIGN = 64


class BcpWriter:
    """Streaming writer for .bcp compressed model packages (zero-copy in-place header)."""

    HEADER_RESERVE = 4 * 1024 * 1024  # 4 MB reserved at start -> no 2x disk copy on finalize()

    def __init__(self, path: str | Path, metadata: dict[str, Any] | None = None, config: dict[str, Any] | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._out_f = open(self.path, "wb")
        self._out_f.write(b"\x00" * self.HEADER_RESERVE)
        self._offset = self.HEADER_RESERVE
        self.metadata = metadata or {}
        self.config = config or {}
        self.tensors: list[dict[str, Any]] = []
        self._finalized = False

    def add_tensor(
        self,
        name: str,
        dtype: str,
        shape: tuple[int, ...] | list[int],
        payload: bytes,
        meta: dict[str, Any] | None = None,
    ) -> None:
        pad = (ALIGN - (self._offset % ALIGN)) % ALIGN
        if pad:
            self._out_f.write(b"\x00" * pad)
            self._offset += pad
        self._out_f.write(payload)
        self.tensors.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(shape),
                "offset": self._offset,
                "nbytes": len(payload),
                "meta": meta or {},
            }
        )
        self._offset += len(payload)

    def finalize(self) -> Path:
        if self._finalized:
            return self.path
        header = {
            "format": "bcp",
            "version": BCP_VERSION,
            "metadata": self.metadata,
            "config": self.config,
            "tensors": self.tensors,
        }
        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        needed = len(BCP_MAGIC) + 8 + len(hdr_bytes)
        if needed <= self.HEADER_RESERVE:
            self._out_f.seek(0)
            self._out_f.write(BCP_MAGIC)
            self._out_f.write(struct.pack("<Q", len(hdr_bytes)))
            self._out_f.write(hdr_bytes)
            self._out_f.close()
            self._finalized = True
            return self.path

        # Fallback only if metadata header exceeds 4 MB
        self._out_f.close()
        shift = ALIGN - (needed % ALIGN) if (needed % ALIGN) else 0
        new_base = needed + shift
        delta = new_base - self.HEADER_RESERVE
        for t in self.tensors:
            t["offset"] += delta
        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        tmp = self.path.with_suffix(".bcp.tmp")
        with open(tmp, "wb") as dst, open(self.path, "rb") as src:
            dst.write(BCP_MAGIC)
            dst.write(struct.pack("<Q", len(hdr_bytes)))
            dst.write(hdr_bytes)
            dst.write(b"\x00" * (new_base - len(BCP_MAGIC) - 8 - len(hdr_bytes)))
            src.seek(self.HEADER_RESERVE)
            while True:
                chunk = src.read(8 * 1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
        tmp.replace(self.path)
        self._finalized = True
        return self.path

    def __enter__(self) -> "BcpWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            if not self._out_f.closed:
                self._out_f.close()
        elif not self._finalized:
            self.finalize()


class BcpReader:
    """Zero-copy random-access reader for .bcp files."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f".bcp file not found: {self.path}")
        self._f = open(self.path, "rb")
        magic = self._f.read(len(BCP_MAGIC))
        if magic != BCP_MAGIC:
            self._f.close()
            raise ValueError(f"Invalid .bcp magic in {self.path}: {magic!r}")
        hdr_len = struct.unpack("<Q", self._f.read(8))[0]
        self.header: dict[str, Any] = json.loads(self._f.read(hdr_len).decode("utf-8"))
        self.metadata: dict[str, Any] = self.header.get("metadata", {})
        self.config: dict[str, Any] = self.header.get("config", {})
        self.tensors: dict[str, dict[str, Any]] = {t["name"]: t for t in self.header.get("tensors", [])}
        self.file_size_bytes: int = os.path.getsize(self.path)

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def get_info(self, name: str) -> dict[str, Any]:
        return self.tensors[name]

    def read_raw(self, name: str) -> bytes:
        info = self.tensors[name]
        self._f.seek(info["offset"])
        return self._f.read(info["nbytes"])

    def close(self) -> None:
        if getattr(self, "_f", None) and not self._f.closed:
            self._f.close()

    def __enter__(self) -> "BcpReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
