"""Qwen4-35B-A3B Runner for BRASA-CPP (.bcp Sharded, Bounded 4 GB VRAM + 8 GB RAM, SSD-mmap N-Gram)."""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import time
from typing import Any
import numpy as np


class Qwen4MoeRunner:
    """Resource-bounded runtime for Qwen4-35B-A3B (.bcp).

    - Core weights (~2.06 GB) -> CUDA __dp4a VRAM cache
    - Experts (~9.85 GB) -> Hot VRAM LRU + Warm Bounded RAM LRU (never streamed per-token from SSD)
    - N-Gram / PLE (~11.53 GB) -> Direct SSD mmap row lookup (0 RAM / 0 VRAM when ngram_ssd=True)
    """

    def __init__(self, brasa_model: Any, max_seq_len: int = 4096):
        self.model = brasa_model
        self.reader = brasa_model.reader
        self.cfg = self.reader.config.get("text_config", self.reader.config)
        self.dim = int(self.cfg.get("hidden_size", 2048))
        self.num_layers = int(self.cfg.get("num_hidden_layers", 40))
        self.num_experts = int(self.cfg.get("num_experts", 256))
        self.top_k = int(self.cfg.get("num_experts_per_tok", 8))
        self.moe_ff = int(self.cfg.get("moe_intermediate_size", 512))
        self.max_seq_len = max_seq_len

        dev = self.model.device_info()
        free_mb = float(dev.get("free_vram_mb", 3500.0))
        budget = self.model.budget
        # Each Qwen4 expert (~1.0 MB BRASA-VQ / ~1.5 MB Q4)
        self.vram_expert_slots, self.ram_expert_slots = budget.compute_expert_slots(
            core_vram_gb=2.06,
            kv_reserve_gb=0.35,
            expert_vram_bytes=1_572_864,
            expert_ram_bytes=1_048_576,
            free_vram_mb=free_mb,
        )
        self.ngram_ssd = bool(budget.ngram_ssd)
        self._ram_experts: OrderedDict[str, np.ndarray] = OrderedDict()
        self._ngram_keys = sorted([k for k in self.reader.keys() if "ngram_embedding.shard_" in k])

    def budget_summary(self) -> dict[str, Any]:
        return {
            "model_type": self.reader.config.get("model_type", "qwen4_moe"),
            "max_vram_gb": self.model.budget.max_vram_gb,
            "max_ram_gb": self.model.budget.max_ram_gb,
            "ngram_ssd": self.ngram_ssd,
            "vram_expert_slots": self.vram_expert_slots,
            "ram_expert_slots": self.ram_expert_slots,
            "ngram_shards_on_ssd": len(self._ngram_keys),
        }

    def lookup_ngram_ssd(self, shard_idx: int, row_indices: list[int]) -> np.ndarray:
        """Read N-Gram rows directly from SSD via mmap (0 RAM/VRAM preload)."""
        key = self._ngram_keys[shard_idx % len(self._ngram_keys)]
        return self.reader.read_q4_g32_rows_ssd(key, row_indices)

    def get_expert_cached(self, key: str) -> np.ndarray:
        """Fetch expert from bounded RAM LRU (evicts oldest if > max_ram_gb)."""
        if key in self._ram_experts:
            self._ram_experts.move_to_end(key)
            return self._ram_experts[key]
        arr = self.model.dequantize_tensor(key)
        self._ram_experts[key] = arr
        while len(self._ram_experts) > self.ram_expert_slots:
            self._ram_experts.popitem(last=False)
        return arr

    def benchmark_core_cuda_and_ssd(self, iters: int = 30) -> dict[str, float]:
        """Measure actual Q4_G32 CUDA __dp4a matvec + SSD N-Gram latency on this hardware."""
        x = np.random.randn(self.dim).astype(np.float32) * 0.05
        # Warmup core gate projection across layers on CUDA __dp4a
        gate_key = "model.language_model.layers.0.mlp.gate.weight"
        _ = self.model.matvec_q4(gate_key, x)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = self.model.matvec_q4(gate_key, x)
        dt_gate = (time.perf_counter() - t0) / iters

        t1 = time.perf_counter()
        for _ in range(iters):
            if self._ngram_keys:
                _ = self.lookup_ngram_ssd(0, [10, 42])
        dt_ng = (time.perf_counter() - t1) / iters

        return {
            "gate_q4_dp4a_ms": round(dt_gate * 1000.0, 3),
            "ssd_ngram_2rows_ms": round(dt_ng * 1000.0, 3),
            "ram_experts_loaded": len(self._ram_experts),
        }
