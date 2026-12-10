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


class ShardedBcpWriter:
    """Writes tensors across multiple .bcp shards, each capped at `max_shard_bytes` (default 2 GB)."""

    def __init__(
        self,
        out_dir: str | Path,
        prefix: str = "model",
        max_shard_bytes: int = 2 * 1024 * 1024 * 1024,
        metadata: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        on_shard_ready: Any = None,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_shard_bytes = int(max_shard_bytes)
        self.metadata = metadata or {}
        self.config = config or {}
        self.on_shard_ready = on_shard_ready

        self._shard_idx = 0
        self._writer: BcpWriter | None = None
        self.shard_files: list[str] = []
        self.weight_map: dict[str, str] = {}
        self.tensor_meta: dict[str, dict[str, Any]] = {}
        self._finalized = False
        self._open_next_shard()

    def _open_next_shard(self) -> None:
        self._shard_idx += 1
        fname = f"{self.prefix}-{self._shard_idx:05d}.bcp"
        self._cur_name = fname
        self._cur_path = self.out_dir / fname
        self._writer = BcpWriter(self._cur_path, metadata=self.metadata, config=self.config)

    def _close_current_shard(self) -> None:
        if self._writer is None:
            return
        p = self._writer.finalize()
        self.shard_files.append(p.name)
        if self.on_shard_ready is not None:
            self.on_shard_ready(p)
        self._writer = None

    def add_tensor(
        self,
        name: str,
        dtype: str,
        shape: tuple[int, ...] | list[int],
        payload: bytes,
        meta: dict[str, Any] | None = None,
    ) -> None:
        assert self._writer is not None
        # Roll over before exceeding max_shard_bytes (unless current shard has 0 tensors)
        if self._writer.tensors and (self._writer._offset + len(payload) + ALIGN) > self.max_shard_bytes:
            self._close_current_shard()
            self._open_next_shard()
        self._writer.add_tensor(name, dtype, shape, payload, meta=meta)
        self.weight_map[name] = self._cur_name
        self.tensor_meta[name] = {"dtype": dtype, "shape": list(shape), "shard": self._cur_name, "meta": meta or {}}

    def finalize(self) -> Path:
        if self._finalized:
            return self.out_dir / f"{self.prefix}.bcp.index.json"
        if self._writer is not None and self._writer.tensors:
            self._close_current_shard()
        elif self._writer is not None:
            self._writer._out_f.close()
            if self._cur_path.exists():
                self._cur_path.unlink()
            self._writer = None

        index_path = self.out_dir / f"{self.prefix}.bcp.index.json"
        if not self.weight_map:
            # Empty group (e.g. a model without MTP): write no index and upload nothing
            self._finalized = True
            return index_path
        index_obj = {
            "format": "bcp-sharded",
            "version": BCP_VERSION,
            "max_shard_bytes": self.max_shard_bytes,
            "shards": self.shard_files,
            "metadata": self.metadata,
            "config": self.config,
            "weight_map": self.weight_map,
        }
        index_path.write_text(json.dumps(index_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        if self.on_shard_ready is not None:
            self.on_shard_ready(index_path)
        self._finalized = True
        return index_path

    def __enter__(self) -> "ShardedBcpWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            if self._writer is not None and not self._writer._out_f.closed:
                self._writer._out_f.close()
        elif not self._finalized:
            self.finalize()


class BcpReader:
    """Zero-copy random-access reader for single .bcp files OR sharded *.bcp.index.json packages."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.is_dir():
            idxs = sorted(self.path.glob("*.bcp.index.json"))
            core_idx = self.path / "model.bcp.index.json"
            if core_idx.exists():
                self.path = core_idx
            elif idxs:
                self.path = idxs[0]
            else:
                bcps = sorted(self.path.glob("*.bcp"))
                if not bcps:
                    raise FileNotFoundError(f"No .bcp or .bcp.index.json found in {self.path}")
                self.path = bcps[0]
        if not self.path.exists():
            raise FileNotFoundError(f".bcp file not found: {self.path}")

        self._shard_readers: dict[str, BcpReader] = {}
        self._f = None

        if self.path.name.endswith(".bcp.index.json"):
            idx = json.loads(self.path.read_text(encoding="utf-8"))
            self.is_sharded = True
            self.base_dir = self.path.parent
            self.header = idx
            self.metadata = idx.get("metadata", {})
            self.config = idx.get("config", {})
            self.weight_map: dict[str, str] = idx.get("weight_map", {})
            self.tensors: dict[str, dict[str, Any]] = {}
            self.file_size_bytes = 0
            for shard_name in idx.get("shards", []):
                sp = self.base_dir / shard_name
                sr = BcpReader(sp)
                self._shard_readers[shard_name] = sr
                self.file_size_bytes += sr.file_size_bytes
                for tname, tinfo in sr.tensors.items():
                    self.tensors[tname] = tinfo
            return

        self.is_sharded = False
        self._f = open(self.path, "rb")
        self._mm = None
        magic = self._f.read(len(BCP_MAGIC))
        if magic != BCP_MAGIC:
            self._f.close()
            raise ValueError(f"Invalid .bcp magic in {self.path}: {magic!r}")
        hdr_len = struct.unpack("<Q", self._f.read(8))[0]
        self.header: dict[str, Any] = json.loads(self._f.read(hdr_len).decode("utf-8"))
        self.metadata: dict[str, Any] = self.header.get("metadata", {})
        self.config: dict[str, Any] = self.header.get("config", {})
        self.tensors = {t["name"]: t for t in self.header.get("tensors", [])}
        self.file_size_bytes: int = os.path.getsize(self.path)

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def get_info(self, name: str) -> dict[str, Any]:
        return self.tensors[name]

    def read_raw(self, name: str) -> bytes:
        if self.is_sharded:
            shard_name = self.weight_map[name]
            return self._shard_readers[shard_name].read_raw(name)
        info = self.tensors[name]
        assert self._f is not None
        self._f.seek(info["offset"])
        return self._f.read(info["nbytes"])

    def read_q4_g32_rows_ssd(self, name: str, row_indices: list[int]) -> "np.ndarray":
        """Read specific rows of a Q4_G32 2D tensor directly from SSD via mmap (0 RAM/VRAM preload)."""
        import mmap
        import numpy as np
        if self.is_sharded:
            return self._shard_readers[self.weight_map[name]].read_q4_g32_rows_ssd(name, row_indices)
        info = self.tensors[name]
        rows, dim = int(info["shape"][0]), int(info["shape"][1])
        assert self._f is not None and info["dtype"] == "Q4_G32"
        if self._mm is None:
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        mm = self._mm
        g_row = dim // 32
        sc_bytes = g_row * 2
        pk_bytes = dim // 2
        sc_base = info["offset"]
        pk_base = info["offset"] + rows * sc_bytes

        out = np.empty((len(row_indices), dim), dtype=np.float32)
        for i, r in enumerate(row_indices):
            ri = int(r)
            sc = np.frombuffer(mm[sc_base + ri * sc_bytes : sc_base + (ri + 1) * sc_bytes], dtype=np.float16).astype(np.float32)[:, None]
            pk = np.frombuffer(mm[pk_base + ri * pk_bytes : pk_base + (ri + 1) * pk_bytes], dtype=np.uint8)
            q = np.empty(dim, dtype=np.float32)
            q[0::2] = (pk & 0x0F).astype(np.float32) - 8.0
            q[1::2] = ((pk >> 4) & 0x0F).astype(np.float32) - 8.0
            out[i] = (q.reshape(g_row, 32) * sc).reshape(dim)
        return out

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_f", None) and not self._f.closed:
            self._f.close()
        for sr in getattr(self, "_shard_readers", {}).values():
            sr.close()

    def __enter__(self) -> "BcpReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
