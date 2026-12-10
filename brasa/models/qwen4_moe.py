"""Qwen4-35B-A3B Runner for BRASA-CPP (.bcp Sharded, Bounded 4 GB VRAM + 8 GB RAM, SSD-mmap N-Gram)."""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import time
from typing import Any
import numpy as np

from ..quantize import quantize_q4_g32


def _bind_qw4_lib(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_qw4_bound", False):
        return
    lib.qw4_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.qw4_create.restype = ctypes.c_void_p
    lib.qw4_set_q4_mat.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qw4_set_f16_vec.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.qw4_set_task_bonus.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.qw4_upload_expert_q4.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.qw4_upload_expert_q4.restype = ctypes.c_int
    lib.qw4_forward_token_cpp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.qw4_forward_token_cpp.restype = ctypes.c_int
    lib.qw4_destroy.argtypes = [ctypes.c_void_p]
    lib._qw4_bound = True


def _split_q4_g32(raw: bytes, out_f: int, in_f: int) -> tuple[np.ndarray, np.ndarray]:
    numel = out_f * in_f
    sc_count = numel // 32
    sc_bytes = sc_count * 2
    pk_count = numel // 2
    sc = np.frombuffer(raw, dtype=np.uint16, count=sc_count, offset=0).copy()
    pk = np.frombuffer(raw, dtype=np.uint8, count=pk_count, offset=sc_bytes).copy()
    return sc, pk


class Qwen4MoeRunner:
    """Resource-bounded runtime for Qwen4-35B-A3B (.bcp).

    - Core weights (~1.46 GB) -> CUDA __dp4a VRAM cache + CUDA Graph
    - Experts (~9.85 GB) -> Hot VRAM LRU (<= max_vram_gb) + Warm Bounded RAM LRU (<= max_ram_gb)
    - N-Gram / PLE (~11.53 GB) & embed_tokens -> Direct SSD mmap row lookup (0 RAM / 0 VRAM preload)
    """

    def __init__(
        self,
        brasa_model: Any,
        max_seq_len: int = 2048,
        load_cuda: bool = True,
        task_bonus: float = 1.5,
    ):
        self.model = brasa_model
        self.reader = brasa_model.reader
        self.cfg = self.reader.config.get("text_config", self.reader.config)
        self.dim = int(self.cfg.get("hidden_size", 2048))
        self.num_layers = int(self.cfg.get("num_hidden_layers", 40))
        self.num_experts = int(self.cfg.get("num_experts", 256))
        self.top_k = int(self.cfg.get("num_experts_per_tok", 8))
        self.moe_ff = int(self.cfg.get("moe_intermediate_size", 512))
        self.max_seq_len = max_seq_len
        self.task_bonus = float(task_bonus)

        dev = self.model.device_info()
        free_mb = float(dev.get("free_vram_mb", 3500.0))
        budget = self.model.budget
        # Each Qwen4 expert (~1.77 MB Q4_G32 in VRAM, ~1.0 MB BRASA-VQ in RAM)
        self.vram_expert_slots, self.ram_expert_slots = budget.compute_expert_slots(
            core_vram_gb=1.60,
            kv_reserve_gb=0.25,
            expert_vram_bytes=1_855_979,
            expert_ram_bytes=1_048_576,
            free_vram_mb=free_mb,
        )
        self.ngram_ssd = bool(budget.ngram_ssd)
        self._ram_experts: OrderedDict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._ngram_keys = sorted([k for k in self.reader.keys() if "ngram_embedding.shard_" in k])

        self._lib = getattr(brasa_model, "lib", None)
        self._qw4 = None
        self._core_loaded = False
        self._warmed_experts = 0
        self.tokenizer = None

        if load_cuda and self._lib is not None and dev.get("cuda") and hasattr(self._lib, "qw4_create"):
            _bind_qw4_lib(self._lib)
            slots = max(self.num_layers * self.top_k, min(1200, int(self.vram_expert_slots)))
            self._qw4 = self._lib.qw4_create(int(max_seq_len), int(slots))
            if self._qw4:
                self._lib.qw4_set_task_bonus(self._qw4, ctypes.c_float(self.task_bonus))

    def __del__(self) -> None:
        if getattr(self, "_qw4", None) and getattr(self, "_lib", None):
            try:
                self._lib.qw4_destroy(self._qw4)
            except Exception:
                pass
            self._qw4 = None

    def budget_summary(self) -> dict[str, Any]:
        return {
            "model_type": self.reader.config.get("model_type", "qwen4_moe"),
            "max_vram_gb": self.model.budget.max_vram_gb,
            "max_ram_gb": self.model.budget.max_ram_gb,
            "ngram_ssd": self.ngram_ssd,
            "vram_expert_slots": self.vram_expert_slots,
            "ram_expert_slots": self.ram_expert_slots,
            "ngram_shards_on_ssd": len(self._ngram_keys),
            "cuda_engine_active": bool(self._qw4),
            "core_loaded": self._core_loaded,
            "warmed_vram_experts": self._warmed_experts,
        }

    def lookup_ngram_ssd(self, shard_idx: int, row_indices: list[int]) -> np.ndarray:
        """Read N-Gram rows directly from SSD via mmap (0 RAM/VRAM preload)."""
        key = self._ngram_keys[shard_idx % len(self._ngram_keys)]
        return self.reader.read_q4_g32_rows_ssd(key, row_indices)

    def lookup_embed_ssd(self, token_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Read token embedding and PLE N-Gram row directly from SSD (0 RAM/VRAM preload)."""
        emb = self.reader.read_q4_g32_rows_ssd(
            "model.language_model.embed_tokens.weight", [int(token_id)]
        )[0].astype(np.float32, copy=False)
        ple = np.zeros(self.dim, dtype=np.float32)
        if self._ngram_keys:
            shard_idx = int(token_id) % len(self._ngram_keys)
            shard_key = self._ngram_keys[shard_idx]
            meta = self.reader.tensors[shard_key]
            n_rows = int(meta["shape"][0])
            row_idx = (int(token_id) // len(self._ngram_keys)) % max(1, n_rows)
            ng = self.reader.read_q4_g32_rows_ssd(shard_key, [row_idx])[0].astype(np.float32, copy=False)
            ple[: min(self.dim, ng.shape[0])] = ng[: min(self.dim, ng.shape[0])]
        return np.ascontiguousarray(emb, dtype=np.float32), np.ascontiguousarray(ple, dtype=np.float32)

    def _set_q4(self, kind: int, layer: int, key: str, out_f: int, in_f: int, slice_rows: int | None = None) -> None:
        meta = self.reader.tensors[key]
        raw = self.reader.read_raw(key)
        shape = tuple(meta["shape"])
        actual_out, actual_in = int(shape[0]), int(shape[1])
        if meta["dtype"] == "Q4_G32":
            sc, pk = _split_q4_g32(raw, actual_out, actual_in)
            if slice_rows is not None and slice_rows < actual_out:
                sc = np.ascontiguousarray(sc[: (slice_rows * actual_in) // 32])
                pk = np.ascontiguousarray(pk[: (slice_rows * actual_in) // 2])
        else:
            arr = self.model.dequantize_tensor(key)
            if slice_rows is not None and slice_rows < actual_out:
                arr = arr[:slice_rows]
            q_bytes = quantize_q4_g32(arr)
            sc, pk = _split_q4_g32(q_bytes, out_f, in_f)
        self._lib.qw4_set_q4_mat(
            self._qw4,
            int(kind),
            int(layer),
            sc.ctypes.data_as(ctypes.c_void_p),
            pk.ctypes.data_as(ctypes.c_void_p),
            int(out_f),
            int(in_f),
        )

    def _set_f16(self, kind: int, layer: int, arr_f16: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr_f16, dtype=np.float16)
        self._lib.qw4_set_f16_vec(
            self._qw4,
            int(kind),
            int(layer),
            arr.ctypes.data_as(ctypes.c_void_p),
            int(arr.size),
        )

    def _safe_f16_vec(self, key: str, n: int, fallback_val: float = 1.0) -> np.ndarray:
        if key in self.reader.tensors:
            arr = self.model.dequantize_tensor(key).reshape(-1)[:n]
            if arr.size < n:
                out = np.full(n, fallback_val, dtype=np.float16)
                out[: arr.size] = arr.astype(np.float16)
                return out
            return np.ascontiguousarray(arr, dtype=np.float16)
        return np.full(n, fallback_val, dtype=np.float16)

    def load_core_weights(self) -> None:
        if not self._qw4 or self._core_loaded:
            return
        # lm_head & final_norm
        self._set_q4(0, 0, "lm_head.weight", 248320, self.dim)
        fn = self._safe_f16_vec("model.language_model.norm.weight", self.dim, 1.0)
        if "model.language_model.norm.weight" not in self.reader.tensors:
            fn = self._safe_f16_vec("model.language_model.hyper_connection_mixer.hc_norm.weight", self.dim, 1.0)
        self._set_f16(0, 0, fn)

        for l in range(self.num_layers):
            pfx = f"model.language_model.layers.{l}"
            nw = self._safe_f16_vec(f"{pfx}.attn_hyper_connection.hc_norm.weight", self.dim, 1.0)
            self._set_f16(1, l, nw)
            is_full = ((l + 1) % 4) == 0
            if not is_full:
                lp = f"{pfx}.linear_attn"
                self._set_q4(1, l, f"{lp}.in_proj_qkv.weight", 8192, self.dim)
                self._set_q4(2, l, f"{lp}.in_proj_z.weight", 4096, self.dim)
                self._set_q4(3, l, f"{lp}.in_proj_a.weight", 32, self.dim)
                self._set_q4(4, l, f"{lp}.in_proj_b.weight", 32, self.dim)
                self._set_q4(5, l, f"{lp}.out_proj.weight", self.dim, 4096)
                self._set_f16(2, l, self._safe_f16_vec(f"{lp}.A_log", 32, -1.0))
                self._set_f16(3, l, self._safe_f16_vec(f"{lp}.dt_bias", 32, 0.0))
                self._set_f16(4, l, self._safe_f16_vec(f"{lp}.norm.weight", 128, 1.0))
            else:
                ap = f"{pfx}.self_attn"
                self._set_q4(6, l, f"{ap}.q_proj.weight", 4096, self.dim, slice_rows=4096)
                self._set_q4(7, l, f"{ap}.k_proj.weight", 512, self.dim)
                self._set_q4(8, l, f"{ap}.v_proj.weight", 512, self.dim)
                self._set_q4(9, l, f"{ap}.o_proj.weight", self.dim, 4096)
            self._set_q4(10, l, f"{pfx}.mlp.gate.weight", self.num_experts, self.dim)

        self._core_loaded = True

    def get_expert_q4_cached(self, layer: int, exp_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decode BRASA_VQ expert once into bounded RAM LRU (never streamed per-token from SSD)."""
        cache_key = f"{layer}:{exp_id}"
        if cache_key in self._ram_experts:
            self._ram_experts.move_to_end(cache_key)
            return self._ram_experts[cache_key]

        pfx = f"model.language_model.layers.{layer}.mlp.experts"
        w1 = self.model.dequantize_tensor(f"{pfx}.gate_up_proj.e{exp_id}")
        w2 = self.model.dequantize_tensor(f"{pfx}.down_proj.e{exp_id}")
        w1_sc, w1_pk = _split_q4_g32(quantize_q4_g32(w1), 1024, self.dim)
        w2_sc, w2_pk = _split_q4_g32(quantize_q4_g32(w2), self.dim, 512)
        val = (w1_sc, w1_pk, w2_sc, w2_pk)
        self._ram_experts[cache_key] = val
        while len(self._ram_experts) > self.ram_expert_slots:
            self._ram_experts.popitem(last=False)
        return val

    def warmup_vram_experts(self, per_layer: int = 8) -> int:
        """Warm at least `per_layer` (Top-8) experts per layer into VRAM & RAM."""
        if not self._qw4:
            return 0
        max_per_layer = max(self.top_k, min(per_layer, self.vram_expert_slots // self.num_layers))
        uploaded = 0
        for l in range(self.num_layers):
            for e in range(max_per_layer):
                w1_sc, w1_pk, w2_sc, w2_pk = self.get_expert_q4_cached(l, e)
                self._lib.qw4_upload_expert_q4(
                    self._qw4,
                    l,
                    e,
                    w1_sc.ctypes.data_as(ctypes.c_void_p),
                    w1_pk.ctypes.data_as(ctypes.c_void_p),
                    w2_sc.ctypes.data_as(ctypes.c_void_p),
                    w2_pk.ctypes.data_as(ctypes.c_void_p),
                )
                uploaded += 1
        self._warmed_experts = uploaded
        return uploaded

    def forward_token(self, token_id: int, pos: int, compute_logits: bool = True) -> int:
        if not self._qw4:
            raise RuntimeError("CUDA Qwen4 engine is not initialized.")
        if not self._core_loaded:
            self.load_core_weights()
        if self._warmed_experts == 0:
            self.warmup_vram_experts(per_layer=self.top_k)

        emb, ple = self.lookup_embed_ssd(token_id)
        return int(
            self._lib.qw4_forward_token_cpp(
                self._qw4,
                emb.ctypes.data_as(ctypes.c_void_p),
                ple.ctypes.data_as(ctypes.c_void_p),
                int(pos),
                1 if compute_logits else 0,
            )
        )

    def _get_tokenizer(self) -> Any:
        if self.tokenizer is None:
            from transformers import AutoTokenizer
            src = self.reader.config.get("_name_or_path", "Qwen/Qwen4-35B-A3B")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B")
        return self.tokenizer

    def generate(self, prompt: str, max_new_tokens: int = 32) -> dict[str, Any]:
        if not self._core_loaded:
            self.load_core_weights()
        if self._warmed_experts == 0:
            self.warmup_vram_experts(per_layer=self.top_k)

        tok = self._get_tokenizer()
        prompt_ids = tok.encode(prompt, add_special_tokens=False) or [1]

        t_pre0 = time.perf_counter()
        last_tok = prompt_ids[0]
        for pos, tid in enumerate(prompt_ids):
            is_last = pos == (len(prompt_ids) - 1)
            last_tok = self.forward_token(tid, pos, compute_logits=is_last)
        t_pre1 = time.perf_counter()

        gen_ids: list[int] = [last_tok]
        t_dec0 = time.perf_counter()
        cur_pos = len(prompt_ids)
        for _ in range(max(0, max_new_tokens - 1)):
            nxt = self.forward_token(gen_ids[-1], cur_pos, compute_logits=True)
            gen_ids.append(nxt)
            cur_pos += 1
        t_dec1 = time.perf_counter()

        dec_dt = max(1e-9, t_dec1 - t_dec0)
        n_dec = max(1, len(gen_ids) - 1)
        return {
            "prompt": prompt,
            "generated_text": tok.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "prefill_tok_s": round(len(prompt_ids) / max(1e-9, t_pre1 - t_pre0), 2),
            "decode_tok_s": round(n_dec / dec_dt, 2),
            "decode_ms_per_tok": round((dec_dt / n_dec) * 1000.0, 2),
        }

    def benchmark_tok_s(self, prompt_tokens: int = 8, gen_tokens: int = 32) -> dict[str, Any]:
        """Measure real end-to-end 40-layer CUDA Graph decode tok/s with SSD N-Gram & bounded VRAM+RAM."""
        if not self._core_loaded:
            self.load_core_weights()
        if self._warmed_experts == 0:
            self.warmup_vram_experts(per_layer=self.top_k)

        # Warmup CUDA graph capture (1 token)
        _ = self.forward_token(100, 0, compute_logits=True)

        t_pre0 = time.perf_counter()
        last_id = 100
        for pos in range(prompt_tokens):
            last_id = self.forward_token(100 + pos, pos, compute_logits=(pos == prompt_tokens - 1))
        t_pre1 = time.perf_counter()

        t_dec0 = time.perf_counter()
        cur = last_id
        out_ids = []
        for i in range(gen_tokens):
            cur = self.forward_token(cur, prompt_tokens + i, compute_logits=True)
            out_ids.append(cur)
        t_dec1 = time.perf_counter()

        dev = self.model.device_info()
        dec_dt = max(1e-9, t_dec1 - t_dec0)
        pre_dt = max(1e-9, t_pre1 - t_pre0)
        return {
            "decode_tok_s": round(gen_tokens / dec_dt, 2),
            "decode_ms_per_tok": round((dec_dt / gen_tokens) * 1000.0, 2),
            "prefill_tok_s": round(prompt_tokens / pre_dt, 2),
            "gen_tokens": gen_tokens,
            "sample_output_ids": out_ids[:8],
            "free_vram_mb_after": dev.get("free_vram_mb"),
            "total_vram_mb": dev.get("total_vram_mb"),
            "warmed_vram_experts": self._warmed_experts,
            "ram_experts_loaded": len(self._ram_experts),
            "ngram_shards_on_ssd": len(self._ngram_keys),
        }
