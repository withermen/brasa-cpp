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
    """Streaming writer for .bcp compressed model packages."""

    def __init__(self, path: str | Path, metadata: dict[str, Any] | None = None, config: dict[str, Any] | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_data_path = self.path.with_suffix(".bcp.part")
        self._data_f = open(self.tmp_data_path, "wb")
        self._offset = 0
        self.metadata = metadata or {}
        self.config = config or {}
        self.tensors: list[dict[str, Any]] = []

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
            self._data_f.write(b"\x00" * pad)
            self._offset += pad
        self._data_f.write(payload)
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
        self._data_f.close()
        header = {
            "format": "bcp",
            "version": BCP_VERSION,
            "metadata": self.metadata,
            "config": self.config,
            "tensors": self.tensors,
        }
        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        # Pad header so data starts on a 64-byte boundary
        raw_prefix = len(BCP_MAGIC) + 8 + len(hdr_bytes)
        hdr_pad = (ALIGN - (raw_prefix % ALIGN)) % ALIGN
        data_base = raw_prefix + hdr_pad

        for t in self.tensors:
            t["offset"] += data_base

        header["tensors"] = self.tensors
        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        raw_prefix = len(BCP_MAGIC) + 8 + len(hdr_bytes)
        # Recompute pad if offset digits changed header length
        new_pad = (ALIGN - (raw_prefix % ALIGN)) % ALIGN
        if raw_prefix + new_pad != data_base:
            # Adjust data_base once more cleanly
            delta = (raw_prefix + new_pad) - data_base
            data_base += delta
            for t in self.tensors:
                t["offset"] += delta
            hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            raw_prefix = len(BCP_MAGIC) + 8 + len(hdr_bytes)
            new_pad = data_base - raw_prefix
            while new_pad < 0:
                data_base += ALIGN
                for t in self.tensors:
                    t["offset"] += ALIGN
                hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                raw_prefix = len(BCP_MAGIC) + 8 + len(hdr_bytes)
                new_pad = data_base - raw_prefix

        with open(self.path, "wb") as out:
            out.write(BCP_MAGIC)
            out.write(struct.pack("<Q", len(hdr_bytes)))
            out.write(hdr_bytes)
            if new_pad > 0:
                out.write(b"\x00" * new_pad)
            with open(self.tmp_data_path, "rb") as src:
                while True:
                    chunk = src.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)

        if self.tmp_data_path.exists():
            self.tmp_data_path.unlink()
        return self.path

    def __enter__(self) -> "BcpWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            if not self._data_f.closed:
                self._data_f.close()
            if self.tmp_data_path.exists():
                self.tmp_data_path.unlink()
        elif not self._data_f.closed:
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
