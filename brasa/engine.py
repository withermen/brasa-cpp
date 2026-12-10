"""Brasa Runtime Engine v1.1.0: Resident CUDA __dp4a cache, streaming & cross-platform .bcp loader."""
from __future__ import annotations

import ctypes
import glob
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator

import numpy as np

from .bcp import BcpReader
from .quantize import dequantize_brasa_vq_expert, dequantize_q4_g32


def _detect_gpu_sm() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            first = out.splitlines()[0].strip().replace(".", "")
            if first.isdigit():
                return f"sm_{first}"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            maj, min_ = torch.cuda.get_device_capability(0)
            return f"sm_{maj}{min_}"
    except Exception:
        pass
    return "sm_75"


def _compile_linux_so(pkg_dir: Path, arch: str) -> Path | None:
    cu_src = pkg_dir / "csrc" / "brasa_cuda.cu"
    if not cu_src.exists():
        return None
    nvcc = shutil.which("nvcc")
    if not nvcc:
        for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12/bin/nvcc", "/usr/bin/nvcc"):
            if os.path.isfile(cand):
                nvcc = cand
                break
    if not nvcc:
        return None

    cache_dir = Path.home() / ".cache" / "brasa"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_out = cache_dir / f"libbrasa_cuda_{arch}.so"
    if so_out.exists() and so_out.stat().st_mtime >= cu_src.stat().st_mtime:
        return so_out

    print(f"[Brasa] Compiling native CUDA kernel for {arch} ({nvcc})...", flush=True)
    cmd = [nvcc, "-O3", "-std=c++17", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared", str(cu_src), "-o", str(so_out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return None
    return so_out


def load_cuda_backend() -> ctypes.CDLL | None:
    """Load native brasa_cuda library on Windows or auto-JIT compile on Linux/Colab/Kaggle."""
    pkg_dir = Path(__file__).resolve().parent
    lib: ctypes.CDLL | None = None
    try:
        if sys.platform == "win32":
            cuda_dirs = []
            if os.environ.get("CUDA_PATH"):
                cuda_dirs.append(os.path.join(os.environ["CUDA_PATH"], "bin"))
            cuda_dirs.extend(sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin"), reverse=True))
            for d in cuda_dirs:
                if os.path.isdir(d) and hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(d)
            dll_path = pkg_dir / "brasa_cuda.dll"
            if dll_path.exists():
                lib = ctypes.CDLL(str(dll_path))
        else:
            so_path = pkg_dir / "libbrasa_cuda.so"
            if not so_path.exists():
                so_path = _compile_linux_so(pkg_dir, _detect_gpu_sm())
            if so_path and Path(so_path).exists():
                lib = ctypes.CDLL(str(so_path))
    except Exception:
        return None

    if lib is None:
        return None

    lib.brasa_cuda_device_info.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.brasa_cuda_device_info.restype = ctypes.c_int

    lib.brasa_dequant_q4_g32_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.brasa_dequant_q4_g32_host.restype = ctypes.c_int

    lib.brasa_matvec_q4_g32_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.brasa_matvec_q4_g32_host.restype = ctypes.c_int

    lib.brasa_matvec_vq4d_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.brasa_matvec_vq4d_host.restype = ctypes.c_int

    # v1.1.0 Persistent GPU handle + __dp4a
    lib.brasa_ctx_create.argtypes = [ctypes.c_int]
    lib.brasa_ctx_create.restype = ctypes.c_void_p
    lib.brasa_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.brasa_gpu_alloc_copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.brasa_gpu_alloc_copy.restype = ctypes.c_void_p
    lib.brasa_gpu_free.argtypes = [ctypes.c_void_p]
    lib.brasa_ctx_matvec_q4_dp4a.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.brasa_ctx_matvec_q4_dp4a.restype = ctypes.c_int
    return lib


@dataclass
class BrasaResourceBudget:
    """Automatic VRAM & RAM resource limiter/optimizer (default: 4 GB VRAM + 8 GB RAM, N-Grams on SSD)."""

    max_vram_gb: float = 4.0
    max_ram_gb: float = 8.0
    ngram_ssd: bool = True

    def compute_expert_slots(
        self,
        core_vram_gb: float,
        kv_reserve_gb: float,
        expert_vram_bytes: int,
        expert_ram_bytes: int | None = None,
        free_vram_mb: float | None = None,
    ) -> tuple[int, int]:
        vram_cap_gb = self.max_vram_gb
        if free_vram_mb is not None and free_vram_mb > 0:
            vram_cap_gb = min(vram_cap_gb, free_vram_mb / 1024.0)
        avail_vram_b = max(0.0, (vram_cap_gb - core_vram_gb - kv_reserve_gb) * (1024 ** 3))
        vram_slots = max(16, int(avail_vram_b // max(expert_vram_bytes, 1)))
        ram_b = max(0.25, self.max_ram_gb) * (1024 ** 3)
        ram_slots = max(32, int(ram_b // max(expert_ram_bytes or expert_vram_bytes, 1)))
        return vram_slots, ram_slots


class BrasaModel:
    """High-speed .bcp compressed model handle with resident CUDA __dp4a cache & streaming."""

    def __init__(
        self,
        bcp_path: str | Path,
        max_ctx_dim: int = 65536,
        max_vram_gb: float = 4.0,
        max_ram_gb: float = 8.0,
        ngram_ssd: bool = True,
    ):
        self.bcp_path = Path(bcp_path)
        self.budget = BrasaResourceBudget(max_vram_gb=max_vram_gb, max_ram_gb=max_ram_gb, ngram_ssd=ngram_ssd)
        self.reader = BcpReader(self.bcp_path)
        self.lib = load_cuda_backend()
        self._shared_cache: dict[str, np.ndarray] = {}
        self._cb_cache: dict[str, np.ndarray] = {}
        self._gpu_q4_cache: dict[str, tuple[int, int, int, int]] = {}  # name -> (d_sc, d_pk, out_f, in_f)
        self._ctx = None
        self._runner = None
        if self.lib is not None and self.device_info().get("cuda"):
            self._ctx = self.lib.brasa_ctx_create(max_ctx_dim)

    def device_info(self) -> dict[str, Any]:
        if self.lib is None:
            return {"backend": "cpu", "cuda": False}
        maj, min_ = ctypes.c_int(), ctypes.c_int()
        free_mb, total_mb = ctypes.c_double(), ctypes.c_double()
        rc = self.lib.brasa_cuda_device_info(ctypes.byref(maj), ctypes.byref(min_), ctypes.byref(free_mb), ctypes.byref(total_mb))
        if rc != 0:
            return {"backend": "cpu", "cuda": False}
        return {
            "backend": "cuda_dp4a",
            "cuda": True,
            "arch": f"sm_{maj.value}{min_.value}",
            "free_vram_mb": round(free_mb.value, 1),
            "total_vram_mb": round(total_mb.value, 1),
        }

    def info(self) -> dict[str, Any]:
        dtypes: dict[str, int] = {}
        for k in self.reader.keys():
            dt = self.reader.get_info(k)["dtype"]
            dtypes[dt] = dtypes.get(dt, 0) + 1
        return {
            "path": str(self.bcp_path),
            "size_gb": round(self.reader.file_size_bytes / 1e9, 3),
            "num_tensors": len(self.reader.tensors),
            "dtype_counts": dtypes,
            "gpu_cached_q4": len(self._gpu_q4_cache),
            "budget": {
                "max_vram_gb": self.budget.max_vram_gb,
                "max_ram_gb": self.budget.max_ram_gb,
                "ngram_ssd": self.budget.ngram_ssd,
            },
            "metadata": self.reader.metadata,
            "device": self.device_info(),
        }

    def dequantize_tensor(self, name: str) -> np.ndarray:
        info = self.reader.get_info(name)
        dt = info["dtype"]
        shape = tuple(info["shape"])
        raw = self.reader.read_raw(name)
        if dt == "Q4_G32":
            return dequantize_q4_g32(raw, shape)
        if dt == "BRASA_VQ":
            sh_name = info["meta"]["shared"]
            cb_name = info["meta"]["codebook"]
            if sh_name not in self._shared_cache:
                self._shared_cache[sh_name] = self.dequantize_tensor(sh_name)
            if cb_name not in self._cb_cache:
                cb_info = self.reader.get_info(cb_name)
                self._cb_cache[cb_name] = np.frombuffer(self.reader.read_raw(cb_name), dtype=np.float16).reshape(cb_info["shape"])
            return dequantize_brasa_vq_expert(raw, self._shared_cache[sh_name], self._cb_cache[cb_name], shape[0], shape[1])
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape)
        if dt == "BOOL":
            return np.frombuffer(raw, dtype=np.bool_).reshape(shape)
        raise ValueError(f"Unsupported dtype in .bcp: {dt}")

    def matvec_q4(self, name: str, x: np.ndarray, use_dp4a_cache: bool = True) -> np.ndarray:
        """Execute y = W @ x using resident GPU __dp4a cache if available, else legacy CUDA or CPU."""
        info = self.reader.get_info(name)
        assert info["dtype"] == "Q4_G32"
        out_f, in_f = info["shape"]
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)

        if self.lib is not None and self._ctx and use_dp4a_cache:
            if name not in self._gpu_q4_cache:
                raw = self.reader.read_raw(name)
                sc_bytes = (out_f * in_f // 32) * 2
                sc = np.ascontiguousarray(np.frombuffer(raw[:sc_bytes], dtype=np.uint8))
                pk = np.ascontiguousarray(np.frombuffer(raw[sc_bytes:], dtype=np.uint8))
                d_sc = self.lib.brasa_gpu_alloc_copy(sc.ctypes.data_as(ctypes.c_void_p), sc.nbytes)
                d_pk = self.lib.brasa_gpu_alloc_copy(pk.ctypes.data_as(ctypes.c_void_p), pk.nbytes)
                if d_sc and d_pk:
                    self._gpu_q4_cache[name] = (d_sc, d_pk, out_f, in_f)
                else:
                    if d_sc:
                        self.lib.brasa_gpu_free(d_sc)
                    if d_pk:
                        self.lib.brasa_gpu_free(d_pk)
            if name in self._gpu_q4_cache:
                d_sc, d_pk, _, _ = self._gpu_q4_cache[name]
                y = np.empty(out_f, dtype=np.float32)
                rc = self.lib.brasa_ctx_matvec_q4_dp4a(
                    self._ctx,
                    d_sc,
                    d_pk,
                    x_f32.ctypes.data_as(ctypes.c_void_p),
                    y.ctypes.data_as(ctypes.c_void_p),
                    out_f,
                    in_f,
                )
                if rc == 0:
                    return y

        if self.lib is not None and self.device_info().get("cuda"):
            raw = self.reader.read_raw(name)
            sc_bytes = (out_f * in_f // 32) * 2
            sc = np.frombuffer(raw[:sc_bytes], dtype=np.uint8)
            pk = np.frombuffer(raw[sc_bytes:], dtype=np.uint8)
            y = np.empty(out_f, dtype=np.float32)
            rc = self.lib.brasa_matvec_q4_g32_host(
                sc.ctypes.data_as(ctypes.c_void_p),
                pk.ctypes.data_as(ctypes.c_void_p),
                x_f32.ctypes.data_as(ctypes.c_void_p),
                y.ctypes.data_as(ctypes.c_void_p),
                out_f,
                in_f,
            )
            if rc == 0:
                return y
        return self.dequantize_tensor(name) @ x_f32

    def _ensure_runner(self) -> Any:
        if self._runner is None:
            keys = self.reader.keys()
            if any(k.startswith("text_model.transformer.h.") for k in keys) and any(k.endswith(".tau_alpha") for k in keys):
                from .models.moondream3 import Moondream3Runner
                self._runner = Moondream3Runner(self)
            elif any("linear_attn.in_proj_qkv" in k for k in keys):
                from .models.qwen4_moe import Qwen4MoeRunner
                self._runner = Qwen4MoeRunner(self)
        return self._runner

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
        reasoning_effort: str = "off",
    ) -> Generator[str, None, None]:
        """Stream real generated tokens from the .bcp model."""
        if hasattr(self, "_custom_chat_stream") and callable(self._custom_chat_stream):
            yield from self._custom_chat_stream(
                messages, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p
            )
            return

        runner = self._ensure_runner()
        if runner is not None:
            import inspect
            sig = inspect.signature(runner.chat_stream)
            if "reasoning_effort" in sig.parameters:
                yield from runner.chat_stream(
                    messages, max_new_tokens=max_new_tokens, temperature=temperature,
                    top_p=top_p, reasoning_effort=reasoning_effort,
                )
            else:
                yield from runner.chat_stream(
                    messages, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p
                )
            return

        raise NotImplementedError("No inference runner registered for this .bcp model architecture.")

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        reasoning_effort: str = "off",
    ) -> Generator[str, None, None]:
        """Stream completion chunks for a raw text prompt."""
        yield from self.chat_stream(
            [{"role": "user", "content": prompt}],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
        )

    def close(self) -> None:
        self._runner = None
        if self.lib is not None:
            for d_sc, d_pk, _, _ in self._gpu_q4_cache.values():
                self.lib.brasa_gpu_free(d_sc)
                self.lib.brasa_gpu_free(d_pk)
            self._gpu_q4_cache.clear()
            if self._ctx:
                self.lib.brasa_ctx_destroy(self._ctx)
                self._ctx = None
        self.reader.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def load(
    bcp_path_or_repo: str | Path,
    filename: str | None = None,
    include_ngram: bool = False,
    include_mtp: bool = False,
    max_vram_gb: float = 4.0,
    max_ram_gb: float = 8.0,
    ngram_ssd: bool = True,
) -> Any:
    """Load a .bcp model from a local path or Hugging Face repo ID.

    For repos split into groups, only the core `model` group is downloaded by default;
    pass include_ngram / include_mtp to also fetch the optional n-gram tables / MTP head.
    """
    p = Path(bcp_path_or_repo)
    if p.is_dir() and (p / "config.json").exists() and not any(p.glob("*.bcp")) and not any(p.glob("*.bcp.index.json")):
        try:
            import fuego
            return fuego.load(p)
        except ImportError:
            pass
    if not p.exists() and "/" in str(bcp_path_or_repo):
        from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
        repo_id = str(bcp_path_or_repo)
        files = list_repo_files(repo_id)
        idx_files = [f for f in files if f.endswith(".bcp.index.json")]
        if idx_files and filename is None:
            if "model.bcp.index.json" in idx_files:
                patterns = ["model-*.bcp", "model.bcp.index.json"]
                if include_ngram:
                    patterns += ["ngram-*.bcp", "ngram.bcp.index.json"]
                if include_mtp:
                    patterns += ["mtp-*.bcp", "mtp.bcp.index.json"]
            else:
                patterns = ["*.bcp", "*.bcp.index.json"]
            p = Path(snapshot_download(repo_id=repo_id, allow_patterns=patterns))
        else:
            if filename is None:
                bcp_files = [f for f in files if f.endswith(".bcp")]
                if not bcp_files:
                    raise FileNotFoundError(f"No .bcp file found in HF repo: {repo_id}")
                filename = bcp_files[0]
            p = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    return BrasaModel(p, max_vram_gb=max_vram_gb, max_ram_gb=max_ram_gb, ngram_ssd=ngram_ssd)
