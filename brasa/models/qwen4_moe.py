"""Qwen4-35B-A3B Runner for BRASA-CPP (.bcp Sharded, Bounded 4 GB VRAM + 8 GB RAM, SSD-mmap N-Gram)."""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import struct
import time
from typing import Any, Literal
import numpy as np
import torch

from ..quantize import H64_NP, quantize_q4_g32


REASONING_EFFORTS = ("xhigh", "high", "low", "off")


_MISSING_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int)


def _bind_qw4_lib(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_qw4_bound_v2", False):
        return
    lib.qw4_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.qw4_create.restype = ctypes.c_void_p
    lib.qw4_set_missing_cb.argtypes = [ctypes.c_void_p, _MISSING_CB_TYPE]
    lib.qw4_set_q4_mat.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.qw4_set_f16_vec.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.qw4_set_task_bonus.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.qw4_register_ram_expert.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.qw4_upload_expert_q4.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.qw4_upload_expert_q4.restype = ctypes.c_int
    lib.qw4_forward_token_cpp.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.qw4_forward_token_cpp.restype = ctypes.c_int
    lib.qw4_forward_token_logits_cpp.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.qw4_forward_token_logits_cpp.restype = ctypes.c_int
    lib.qw4_destroy.argtypes = [ctypes.c_void_p]
    lib._qw4_bound_v2 = True


def _split_q4_g32(raw: bytes, out_f: int, in_f: int) -> tuple[np.ndarray, np.ndarray]:
    numel = out_f * in_f
    sc_count = numel // 32
    sc_bytes = sc_count * 2
    pk_count = numel // 2
    sc = np.frombuffer(raw, dtype=np.uint16, count=sc_count, offset=0).copy()
    pk = np.frombuffer(raw, dtype=np.uint8, count=pk_count, offset=sc_bytes).copy()
    return sc, pk


class Qwen4MoeRunner:
    """Exact resource-bounded runtime for Qwen4-35B-A3B (.bcp).

    - Core weights (~1.44 GB) -> CUDA __dp4a VRAM cache
    - Experts (~9.85 GB) -> Hot VRAM LRU (<= max_vram_gb) + Warm Bounded RAM LRU (<= max_ram_gb)
    - N-Gram / PLE (~11.53 GB) & embed_tokens -> Direct SSD mmap row lookup (0 RAM / 0 VRAM preload)
    """

    def __init__(
        self,
        brasa_model: Any,
        max_seq_len: int = 1024,
        load_cuda: bool = True,
        task_bonus: float = 0.0,
    ):
        self.model = brasa_model
        self.reader = brasa_model.reader
        self.cfg = self.reader.config.get("text_config", self.reader.config)
        self.dim = int(self.cfg.get("hidden_size", 2048))
        self.num_layers = int(self.cfg.get("num_hidden_layers", 40))
        self.num_experts = int(self.cfg.get("num_experts", 256))
        self.top_k = int(self.cfg.get("num_experts_per_tok", 8))
        self.moe_ff = int(self.cfg.get("moe_intermediate_size", 512))
        self.eos_id = int(self.cfg.get("eos_token_id", 248044))
        self.max_seq_len = max_seq_len
        self.task_bonus = float(task_bonus)

        dev = self.model.device_info()
        free_mb = float(dev.get("free_vram_mb", 3500.0))
        budget = self.model.budget
        self.vram_expert_slots, self.ram_expert_slots = budget.compute_expert_slots(
            core_vram_gb=1.60,
            kv_reserve_gb=0.25,
            expert_vram_bytes=1_855_979,
            expert_ram_bytes=1_048_576,
            free_vram_mb=free_mb,
        )
        self.ngram_ssd = bool(budget.ngram_ssd)
        self._ram_experts: OrderedDict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._ngram_keys = sorted(
            [k for k in self.reader.keys() if "ngram_embedding.shard_" in k],
            key=lambda s: int(s.split("shard_")[-1].split(".")[0]),
        )
        self._shard_rows = (
            int(self.reader.tensors[self._ngram_keys[0]]["shape"][0]) if self._ngram_keys else 1250028
        )
        self._ple_mults: np.ndarray | None = None
        self._ple_offsets: np.ndarray | None = None
        self._ple_vsizes: np.ndarray | None = None
        self._token_history: list[int] = []

        self._lib = getattr(brasa_model, "lib", None)
        self._qw4 = None
        self._core_loaded = False
        self._warmed_experts = 0
        self.tokenizer = None
        self._cb_ref = None
        self._use_torch_cuda = torch.cuda.is_available()
        self._h64_gpu = torch.from_numpy(H64_NP).cuda() if self._use_torch_cuda else None
        self._shared_gpu: dict[str, torch.Tensor] = {}
        self._cb_gpu: dict[str, torch.Tensor] = {}

        if load_cuda and self._lib is not None and dev.get("cuda") and hasattr(self._lib, "qw4_create"):
            _bind_qw4_lib(self._lib)
            slots = max(self.num_layers * self.top_k, min(550, int(self.vram_expert_slots)))
            self._qw4 = self._lib.qw4_create(int(max_seq_len), int(slots))
            if self._qw4:
                self._lib.qw4_set_task_bonus(self._qw4, ctypes.c_float(self.task_bonus))
                self._cb_ref = _MISSING_CB_TYPE(self._on_missing_expert)
                self._lib.qw4_set_missing_cb(self._qw4, self._cb_ref)

    def _on_missing_expert(self, layer: int, exp_id: int) -> None:
        w1_sc, w1_pk, w2_sc, w2_pk = self.get_expert_q4_cached(int(layer), int(exp_id))
        self._lib.qw4_register_ram_expert(
            self._qw4,
            int(layer),
            int(exp_id),
            w1_sc.ctypes.data_as(ctypes.c_void_p),
            w1_pk.ctypes.data_as(ctypes.c_void_p),
            w2_sc.ctypes.data_as(ctypes.c_void_p),
            w2_pk.ctypes.data_as(ctypes.c_void_p),
        )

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

    def _init_ple_tables(self) -> None:
        if self._ple_mults is not None:
            return
        pfx = "model.language_model.layers.1.ple.ple_embedding"
        self._ple_mults = np.frombuffer(self.reader.read_raw(f"{pfx}.layer_multipliers"), dtype=np.int64).astype(np.uint64)
        self._ple_offsets = np.frombuffer(self.reader.read_raw(f"{pfx}.ngram_heads_offsets"), dtype=np.int64).astype(np.uint64)
        self._ple_vsizes = np.frombuffer(self.reader.read_raw(f"{pfx}.ngram_heads_vocab_sizes"), dtype=np.int64).astype(np.uint64)

    def lookup_embed_and_ple_ssd(self, token_id: int, pos: int) -> tuple[np.ndarray, np.ndarray]:
        """Read token embedding and exact 16-head PLE N-Gram row directly from SSD."""
        emb = self.reader.read_q4_g32_rows_ssd(
            "model.language_model.embed_tokens.weight", [int(token_id)]
        )[0].astype(np.float32, copy=False)

        self._init_ple_tables()
        while len(self._token_history) <= pos:
            self._token_history.append(self.eos_id)
        self._token_history[pos] = int(token_id)

        t0 = int(token_id)
        t1 = self._token_history[pos - 1] if pos >= 1 else self.eos_id
        if t1 == self.eos_id:
            t2 = self.eos_id
        else:
            t2 = self._token_history[pos - 2] if pos >= 2 else self.eos_id
        ctx = [np.uint64(t0), np.uint64(t1), np.uint64(t2)]

        ple = np.empty(self.dim, dtype=np.float32)
        if self._ngram_keys and self._ple_mults is not None:
            h2 = int(ctx[0] * self._ple_mults[0] ^ ctx[1] * self._ple_mults[1])
            h3 = int(ctx[0] * self._ple_mults[0] ^ ctx[1] * self._ple_mults[1] ^ ctx[2] * self._ple_mults[2])
            for h in range(16):
                mh = h2 if h < 8 else h3
                row = int((mh % int(self._ple_vsizes[h])) + int(self._ple_offsets[h]))
                s_idx = (row // self._shard_rows) % len(self._ngram_keys)
                l_row = row % self._shard_rows
                vec = self.reader.read_q4_g32_rows_ssd(self._ngram_keys[s_idx], [l_row])[0]
                ple[h * 128 : (h + 1) * 128] = vec
        else:
            ple.fill(0.0)
        return np.ascontiguousarray(emb, dtype=np.float32), np.ascontiguousarray(ple, dtype=np.float32)

    def _set_q4(self, kind: int, layer: int, key: str, out_f: int, in_f: int) -> None:
        meta = self.reader.tensors[key]
        raw = self.reader.read_raw(key)
        shape = tuple(meta["shape"])
        actual_out, actual_in = int(shape[0]), int(shape[1])
        if meta["dtype"] == "Q4_G32":
            sc, pk = _split_q4_g32(raw, actual_out, actual_in)
        else:
            arr = self.model.dequantize_tensor(key)
            sc, pk = _split_q4_g32(quantize_q4_g32(arr), out_f, in_f)
        self._lib.qw4_set_q4_mat(
            self._qw4, int(kind), int(layer),
            sc.ctypes.data_as(ctypes.c_void_p),
            pk.ctypes.data_as(ctypes.c_void_p),
            int(out_f), int(in_f),
        )

    def _set_f16(self, kind: int, layer: int, key: str, n: int, fallback: float = 0.0) -> None:
        if key in self.reader.tensors:
            arr = self.model.dequantize_tensor(key).reshape(-1)[:n].astype(np.float16)
        else:
            arr = np.full(n, fallback, dtype=np.float16)
        arr = np.ascontiguousarray(arr, dtype=np.float16)
        self._lib.qw4_set_f16_vec(self._qw4, int(kind), int(layer), arr.ctypes.data_as(ctypes.c_void_p), int(arr.size))

    def load_core_weights(self) -> None:
        if not self._qw4 or self._core_loaded:
            return
        self._set_q4(0, 0, "lm_head.weight", 248320, self.dim)
        # Final hyper_connection_mixer
        self._set_f16(0, 0, "model.language_model.hyper_connection_mixer.hc_norm.weight", 8192)
        self._set_q4(26, 0, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192)
        self._set_q4(27, 0, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", 8192, 256)

        # Layer 1 PLE
        ple_pfx = "model.language_model.layers.1.ple"
        self._set_q4(30, 1, f"{ple_pfx}.key_proj.weight", 8192, 2048)
        self._set_q4(31, 1, f"{ple_pfx}.value_proj.weight", 2048, 2048)
        self._set_f16(10, 1, f"{ple_pfx}.norm_key.weight", 8192)
        self._set_f16(11, 1, f"{ple_pfx}.norm_query.weight", 8192)
        self._set_f16(12, 1, f"{ple_pfx}.norm_conv.weight", 8192)
        self._set_f16(13, 1, f"{ple_pfx}.conv1d.weight", 8192 * 4)

        for l in range(self.num_layers):
            pfx = f"model.language_model.layers.{l}"
            # Attn & MLP Hyper-Connections
            self._set_f16(1, l, f"{pfx}.attn_hyper_connection.hc_norm.weight", 8192)
            self._set_q4(20, l, f"{pfx}.attn_hyper_connection.input_mix_weight_down.weight", 256, 8192)
            self._set_q4(21, l, f"{pfx}.attn_hyper_connection.input_mix_weight_up.weight", 8192, 256)
            self._set_q4(22, l, f"{pfx}.attn_hyper_connection.block_inject_weight.weight", 4, 8192)

            self._set_f16(8, l, f"{pfx}.mlp_hyper_connection.hc_norm.weight", 8192)
            self._set_q4(23, l, f"{pfx}.mlp_hyper_connection.input_mix_weight_down.weight", 256, 8192)
            self._set_q4(24, l, f"{pfx}.mlp_hyper_connection.input_mix_weight_up.weight", 8192, 256)
            self._set_q4(25, l, f"{pfx}.mlp_hyper_connection.block_inject_weight.weight", 4, 8192)

            if ((l + 1) % 4) != 0:
                lp = f"{pfx}.linear_attn"
                self._set_q4(1, l, f"{lp}.in_proj_qkv.weight", 8192, self.dim)
                self._set_q4(2, l, f"{lp}.in_proj_z.weight", 4096, self.dim)
                self._set_q4(3, l, f"{lp}.in_proj_a.weight", 32, self.dim)
                self._set_q4(4, l, f"{lp}.in_proj_b.weight", 32, self.dim)
                self._set_q4(5, l, f"{lp}.out_proj.weight", self.dim, 4096)
                self._set_f16(2, l, f"{lp}.A_log", 32, -1.0)
                self._set_f16(3, l, f"{lp}.dt_bias", 32, 0.0)
                self._set_f16(4, l, f"{lp}.norm.weight", 128, 1.0)
                self._set_f16(5, l, f"{lp}.conv1d.weight", 8192 * 4, 0.0)
            else:
                ap = f"{pfx}.self_attn"
                self._set_q4(6, l, f"{ap}.q_proj.weight", 8192, self.dim)
                self._set_q4(7, l, f"{ap}.k_proj.weight", 512, self.dim)
                self._set_q4(8, l, f"{ap}.v_proj.weight", 512, self.dim)
                self._set_q4(9, l, f"{ap}.o_proj.weight", self.dim, 4096)
                self._set_f16(6, l, f"{ap}.q_norm.weight", 256, 0.0)
                self._set_f16(7, l, f"{ap}.k_norm.weight", 256, 0.0)

            self._set_q4(10, l, f"{pfx}.mlp.gate.weight", self.num_experts, self.dim)
            self._set_q4(11, l, f"{pfx}.mlp.shared_expert.gate_proj.weight", 512, self.dim)
            self._set_q4(12, l, f"{pfx}.mlp.shared_expert.up_proj.weight", 512, self.dim)
            self._set_q4(13, l, f"{pfx}.mlp.shared_expert.down_proj.weight", self.dim, 512)
            self._set_f16(9, l, f"{pfx}.mlp.shared_expert_gate.weight", self.dim, 0.0)

        self._core_loaded = True

    def _decode_vq_to_q4_gpu(self, key: str, out_f: int, in_f: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode BRASA_VQ expert and re-pack to Q4_G32 on CUDA (~0.4 ms/expert)."""
        meta = self.reader.tensors[key]
        if meta["dtype"] != "BRASA_VQ":
            arr = self.model.dequantize_tensor(key)
            return _split_q4_g32(quantize_q4_g32(arr), out_f, in_f)

        sh_name = meta["meta"]["shared"]
        cb_name = meta["meta"]["codebook"]
        if sh_name not in self._shared_gpu:
            self._shared_gpu[sh_name] = torch.from_numpy(self.model.dequantize_tensor(sh_name)).half().cuda()
        if cb_name not in self._cb_gpu:
            cb_info = self.reader.tensors[cb_name]
            cb_raw = self.reader.read_raw(cb_name)
            cb_np = np.frombuffer(cb_raw, dtype=np.float16).astype(np.float32)
            self._cb_gpu[cb_name] = torch.from_numpy(cb_np.copy()).cuda().reshape(tuple(cb_info["shape"]))

        payload = self.reader.read_raw(key)
        n_out = struct.unpack("<I", payload[:4])[0]
        p = 4
        idx_b, val_b = n_out * 4, n_out * 2
        n_groups = (out_f * in_f) // 64
        sc_b = n_groups * 2

        out_idx = torch.from_numpy(np.frombuffer(payload[p : p + idx_b], dtype=np.uint32).astype(np.int64)).cuda()
        p += idx_b
        out_val = torch.from_numpy(np.frombuffer(payload[p : p + val_b], dtype=np.float16).copy()).cuda().float()
        p += val_b
        scales = torch.from_numpy(np.frombuffer(payload[p : p + sc_b], dtype=np.float16).copy()).cuda().float().view(out_f, in_f // 64, 1)
        p += sc_b
        vq_idx = torch.from_numpy(np.frombuffer(payload[p:], dtype=np.uint8).astype(np.int64)).cuda()

        w_rot = (self._cb_gpu[cb_name][vq_idx].view(out_f, in_f // 64, 64) * scales).view(out_f, in_f)
        if out_f % 64 == 0:
            w_rot = (w_rot.t().reshape(-1, 64) @ self._h64_gpu).reshape(in_f, out_f).t()
        w_res = (w_rot.reshape(-1, 64) @ self._h64_gpu).reshape(out_f, in_f)
        w_res.view(-1).index_add_(0, out_idx, out_val)
        w = self._shared_gpu[sh_name].float() + w_res

        # Vectorized Q4_G32 quantize on GPU
        wg = w.reshape(-1, 32)
        mx = wg.abs().max(dim=1, keepdim=True).values
        sc = (mx / 7.0).clamp(min=1e-8).half()
        q = torch.round(wg / sc.float().clamp(min=1e-8)).clamp(-7, 7).to(torch.int8) + 8
        qu = q.to(torch.uint8)
        pk = (qu[:, 0::2] | (qu[:, 1::2] << 4)).reshape(-1)
        return sc.view(torch.uint16).reshape(-1).cpu().numpy(), pk.cpu().numpy()

    def get_expert_q4_cached(self, layer: int, exp_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decode BRASA_VQ expert once into bounded RAM LRU (never streamed per-token from SSD)."""
        cache_key = f"{layer}:{exp_id}"
        if cache_key in self._ram_experts:
            self._ram_experts.move_to_end(cache_key)
            return self._ram_experts[cache_key]

        pfx = f"model.language_model.layers.{layer}.mlp.experts"
        if self._use_torch_cuda:
            w1_sc, w1_pk = self._decode_vq_to_q4_gpu(f"{pfx}.gate_up_proj.e{exp_id}", 1024, self.dim)
            w2_sc, w2_pk = self._decode_vq_to_q4_gpu(f"{pfx}.down_proj.e{exp_id}", self.dim, 512)
        else:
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
        if not self._qw4:
            return 0
        max_per_layer = max(self.top_k, min(per_layer, self.vram_expert_slots // self.num_layers))
        uploaded = 0
        for l in range(self.num_layers):
            for e in range(max_per_layer):
                w1_sc, w1_pk, w2_sc, w2_pk = self.get_expert_q4_cached(l, e)
                self._lib.qw4_register_ram_expert(
                    self._qw4, l, e,
                    w1_sc.ctypes.data_as(ctypes.c_void_p),
                    w1_pk.ctypes.data_as(ctypes.c_void_p),
                    w2_sc.ctypes.data_as(ctypes.c_void_p),
                    w2_pk.ctypes.data_as(ctypes.c_void_p),
                )
                self._lib.qw4_upload_expert_q4(
                    self._qw4, l, e,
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

        emb, ple = self.lookup_embed_and_ple_ssd(token_id, pos)
        return int(
            self._lib.qw4_forward_token_cpp(
                self._qw4,
                emb.ctypes.data_as(ctypes.c_void_p),
                ple.ctypes.data_as(ctypes.c_void_p),
                int(pos),
                1 if compute_logits else 0,
            )
        )

    def forward_token_logits(self, token_id: int, pos: int) -> np.ndarray:
        if not self._qw4:
            raise RuntimeError("CUDA Qwen4 engine is not initialized.")
        if not self._core_loaded:
            self.load_core_weights()
        emb, ple = self.lookup_embed_and_ple_ssd(token_id, pos)
        logits = np.empty(248320, dtype=np.float32)
        self._lib.qw4_forward_token_logits_cpp(
            self._qw4,
            emb.ctypes.data_as(ctypes.c_void_p),
            ple.ctypes.data_as(ctypes.c_void_p),
            int(pos),
            logits.ctypes.data_as(ctypes.c_void_p),
        )
        return logits

    @staticmethod
    def _sample_logits(
        logits: np.ndarray,
        recent_ids: list[int],
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_penalty: float = 1.15,
    ) -> int:
        if recent_ids and repeat_penalty > 1.0:
            uniq = np.unique(np.asarray(recent_ids[-64:], dtype=np.int64))
            vals = logits[uniq]
            logits[uniq] = np.where(vals > 0, vals / repeat_penalty, vals * repeat_penalty)
        if temperature <= 0.0:
            return int(np.argmax(logits))
        # Fast top-64 nucleus sampling
        k = 64
        top_idx = np.argpartition(logits, -k)[-k:]
        top_v = logits[top_idx] / float(temperature)
        top_v -= np.max(top_v)
        probs = np.exp(top_v)
        probs /= np.sum(probs)
        order = np.argsort(-probs)
        sorted_p = probs[order]
        cum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cum, top_p)) + 1
        keep = order[: max(1, cutoff)]
        p_keep = probs[keep]
        p_keep /= np.sum(p_keep)
        return int(np.random.choice(top_idx[keep], p=p_keep))

    def _get_tokenizer(self) -> Any:
        if self.tokenizer is None:
            from pathlib import Path
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            local_tok = Path(getattr(self.reader, "base_dir", Path(self.reader.path).parent)) / "tokenizer.json"
            tok_file = str(local_tok) if local_tok.exists() else hf_hub_download("Qwen/Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json")
            raw_tok = Tokenizer.from_file(tok_file)

            class _TokAdapter:
                def __init__(self, t: Tokenizer, eos_id: int):
                    self._t = t
                    self.eos_token_id = eos_id

                def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                    return list(self._t.encode(text, add_special_tokens=add_special_tokens).ids)

                def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                    return self._t.decode(ids, skip_special_tokens=skip_special_tokens)

            self.tokenizer = _TokAdapter(raw_tok, self.eos_id)
        return self.tokenizer

    def set_task_bonus(self, bonus: float) -> None:
        self.task_bonus = float(bonus)
        if self._qw4 and self._lib:
            self._lib.qw4_set_task_bonus(self._qw4, ctypes.c_float(self.task_bonus))

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        reasoning_effort: Literal["xhigh", "high", "low", "off"] = "off",
    ):
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"Unsupported reasoning_effort={reasoning_effort!r}. Use one of {REASONING_EFFORTS}.")
        if not self._core_loaded:
            self.load_core_weights()

        tok = self._get_tokenizer()
        self._token_history.clear()
        parts = [f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.<|im_end|>\n"]
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        think_prefix = "<think></think>" if reasoning_effort == "off" else "<think>"
        parts.append(f"<|im_start|>assistant\n{think_prefix}")
        prompt_ids = tok.encode("".join(parts), add_special_tokens=False) or [1]

        last_tok = prompt_ids[0]
        for pos, tid in enumerate(prompt_ids):
            last_tok = self.forward_token(tid, pos, compute_logits=(pos == len(prompt_ids) - 1))

        cur_pos = len(prompt_ids)
        cur_tok = last_tok
        for _ in range(max_new_tokens):
            if cur_tok == self.eos_id:
                break
            piece = tok.decode([cur_tok], skip_special_tokens=True)
            if piece:
                yield piece
            cur_tok = self.forward_token(cur_tok, cur_pos, compute_logits=True)
            cur_pos += 1

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        use_chat_template: bool = True,
        reasoning_effort: Literal["xhigh", "high", "low", "off"] = "off",
        decode_task_bonus: float = 0.15,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_penalty: float = 1.15,
    ) -> dict[str, Any]:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"Unsupported reasoning_effort={reasoning_effort!r}. Use one of {REASONING_EFFORTS}.")
        if not self._core_loaded:
            self.load_core_weights()

        tok = self._get_tokenizer()
        self._token_history.clear()
        if use_chat_template:
            sys_msg = f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.<|im_end|>\n"
            think_prefix = "<think></think>" if reasoning_effort == "off" else "<think>"
            formatted = f"{sys_msg}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{think_prefix}"
        else:
            formatted = prompt
        prompt_ids = tok.encode(formatted, add_special_tokens=False) or [1]

        self.set_task_bonus(0.0)
        t_pre0 = time.perf_counter()
        last_tok = prompt_ids[0]
        for pos, tid in enumerate(prompt_ids):
            if pos == (len(prompt_ids) - 1):
                if temperature > 0.0:
                    lg = self.forward_token_logits(tid, pos)
                    last_tok = self._sample_logits(lg, [], temperature, top_p, repeat_penalty)
                else:
                    last_tok = self.forward_token(tid, pos, compute_logits=True)
            else:
                self.forward_token(tid, pos, compute_logits=False)
        t_pre1 = time.perf_counter()

        if decode_task_bonus > 0.0:
            self.set_task_bonus(decode_task_bonus)
            cur_pos = len(prompt_ids)
            if temperature > 0.0:
                lg0 = self.forward_token_logits(last_tok, cur_pos)
                nxt0 = self._sample_logits(lg0, [last_tok], temperature, top_p, repeat_penalty)
            else:
                nxt0 = self.forward_token(last_tok, cur_pos, compute_logits=True)
            gen_ids: list[int] = [last_tok, nxt0]
            cur_pos += 1
        else:
            gen_ids = [last_tok]
            cur_pos = len(prompt_ids)

        t_dec0 = time.perf_counter()
        n_timed = 0
        while len(gen_ids) < max_new_tokens:
            if gen_ids[-1] == self.eos_id:
                break
            if temperature > 0.0:
                lg = self.forward_token_logits(gen_ids[-1], cur_pos)
                nxt = self._sample_logits(lg, gen_ids, temperature, top_p, repeat_penalty)
            else:
                nxt = self.forward_token(gen_ids[-1], cur_pos, compute_logits=True)
            gen_ids.append(nxt)
            cur_pos += 1
            n_timed += 1
        t_dec1 = time.perf_counter()

        raw_text = tok.decode(gen_ids, skip_special_tokens=True)
        reasoning_text = ""
        answer_text = raw_text
        if reasoning_effort != "off" and "</think>" in raw_text:
            reasoning_text, answer_text = raw_text.split("</think>", 1)

        dec_dt = max(1e-9, t_dec1 - t_dec0)
        n_dec = max(1, n_timed)
        return {
            "prompt": prompt,
            "reasoning_effort": reasoning_effort,
            "reasoning_content": reasoning_text.strip(),
            "generated_text": answer_text.strip(),
            "raw_text": raw_text,
            "generated_ids": gen_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "ttft_ms": round((t_pre1 - t_pre0) * 1000.0, 2),
            "total_s": round(t_dec1 - t_pre0, 3),
            "prefill_tok_s": round(len(prompt_ids) / max(1e-9, t_pre1 - t_pre0), 2),
            "decode_tok_s": round(n_dec / dec_dt, 2),
            "decode_ms_per_tok": round((dec_dt / n_dec) * 1000.0, 2),
            "ram_experts_loaded": len(self._ram_experts),
        }

    def benchmark_tok_s(self, prompt_tokens: int = 8, gen_tokens: int = 32) -> dict[str, Any]:
        if not self._core_loaded:
            self.load_core_weights()
        if self._warmed_experts == 0:
            self.warmup_vram_experts(per_layer=self.top_k)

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
