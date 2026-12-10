"""Full autoregressive inference runner for Moondream3.1-9B-A2B (.bcp).

Uses native C++ CUDA __dp4a engine (`md3_*` in brasa_cuda.dll/.so) when CUDA is available
for 4 GB VRAM + RAM 2-tier caching, with automatic PyTorch fallback on CPU.
"""
from __future__ import annotations

import ctypes
import struct
from collections import OrderedDict
from typing import Any, Generator

import numpy as np
import torch
import torch.nn.functional as F

from ..bcp import BcpReader
from ..quantize import quantize_q4_g32


def _precompute_freqs_cis(dim: int, end: int, theta: float = 1500000.0, device: torch.device | str = "cpu") -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device)[: (dim // 2)] / dim))
    t = torch.arange(end, dtype=torch.float32, device=device).unsqueeze(1)
    freqs = t * freqs.unsqueeze(0)
    freqs = torch.exp(1j * freqs)
    return torch.stack([freqs.real, freqs.imag], dim=-1)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, position_ids: torch.Tensor, rot_dim: int = 32) -> torch.Tensor:
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    d_q = x_rot.shape[-1] // 2
    xq_r, xq_i = x_rot[..., :d_q], x_rot[..., d_q:]
    freqs_cos = freqs_cis[..., 0][position_ids, :].unsqueeze(0).unsqueeze(0)
    freqs_sin = freqs_cis[..., 1][position_ids, :].unsqueeze(0).unsqueeze(0)
    xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
    xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
    xq_out = torch.stack((xq_out_r, xq_out_i), dim=-1).flatten(-2)
    return torch.cat([xq_out.to(x.dtype), x_pass], dim=-1)


def _bind_md3_lib(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_md3_bound", False):
        return
    lib.md3_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.md3_create.restype = ctypes.c_void_p
    lib.md3_set_q4_mat.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.md3_set_f16_vec.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.md3_has_expert.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.md3_has_expert.restype = ctypes.c_int
    lib.md3_upload_expert_q4.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.md3_upload_expert_q4.restype = ctypes.c_int
    lib.md3_begin_token.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.md3_layer_route.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.md3_layer_route.restype = ctypes.c_int
    lib.md3_layer_moe_finish.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.md3_finish_token.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.md3_finish_token.restype = ctypes.c_int
    lib.md3_set_task_bonus.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.md3_register_ram_expert.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.md3_forward_token_cpp.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.md3_forward_token_cpp.restype = ctypes.c_int
    lib.md3_destroy.argtypes = [ctypes.c_void_p]
    lib._md3_bound = True


class Moondream3Runner:
    """High-speed autoregressive text decoder for Moondream3.1-9B-A2B stored in .bcp."""

    def __init__(self, brasa_model: Any, max_seq_len: int = 2048):
        self.model = brasa_model
        self.reader: BcpReader = brasa_model.reader
        self.dim = 2048
        self.n_layers = 24
        self.n_heads = 32
        self.n_kv_heads = 32
        self.head_dim = 64
        self.moe_start = 4
        self.top_k = 8
        self.eos_id = 0
        self.max_seq_len = max_seq_len

        from transformers import AutoTokenizer
        tok_id = self.reader.config.get("tokenizer", "moondream/starmie-v1")
        self.tokenizer = AutoTokenizer.from_pretrained(tok_id)

        self._cuda_handle = None
        self._lib = None
        self._ram_experts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._shared_gpu: dict[str, torch.Tensor] = {}
        self._cb_gpu: dict[str, torch.Tensor] = {}
        self._h64_gpu = None
        self.task_bonus: float = 1.5
        self.warmup_tokens: int = 8

        lib = getattr(brasa_model, "lib", None)
        if lib is not None and brasa_model.device_info().get("cuda") and hasattr(lib, "md3_create"):
            self._init_native_cuda(lib)
            return

        # CPU / PyTorch fallback
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.freqs_cis = _precompute_freqs_cis(32, max_seq_len, device=self.device)
        self._core: dict[str, torch.Tensor] = {}
        self._expert_lru: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.max_cached_experts = 128
        self._load_core_weights_torch()

    # ------------------------------------------------------------------
    # Fast Native C++ CUDA __dp4a Backend
    # ------------------------------------------------------------------
    def _init_native_cuda(self, lib: ctypes.CDLL) -> None:
        _bind_md3_lib(lib)
        self._lib = lib
        dev_info = self.model.device_info()
        free_mb = float(dev_info.get("free_vram_mb", 3400.0))
        if free_mb < 6000.0 and self.max_seq_len > 1024:
            self.max_seq_len = 1024
        budget = getattr(self.model, "budget", None)
        if budget is not None:
            vram_slots, ram_slots = budget.compute_expert_slots(
                core_vram_gb=0.65,
                kv_reserve_gb=0.25,
                expert_vram_bytes=3_710_976,
                free_vram_mb=max(512.0, free_mb - 650.0),
            )
            max_slots = max(64, min(640, vram_slots))
            self._max_ram_experts = ram_slots
        else:
            usable_mb = max(256.0, free_mb - 1550.0)
            max_slots = max(64, min(640, int(usable_mb / 3.6)))
            self._max_ram_experts = 1280
        self.max_cached_experts = max_slots
        self._cuda_handle = lib.md3_create(self.max_seq_len, max_slots)

        if torch.cuda.is_available():
            self._h64_gpu = torch.from_numpy(self._build_h64()).to(device="cuda", dtype=torch.float32)

        def _upload_q4(kind: int, layer: int, w_name: str, b_name: str | None = None):
            info = self.reader.get_info(w_name)
            out_f, in_f = info["shape"]
            raw = self.reader.read_raw(w_name)
            sc_bytes = (out_f * in_f // 32) * 2
            sc = np.ascontiguousarray(np.frombuffer(raw[:sc_bytes], dtype=np.uint8))
            pk = np.ascontiguousarray(np.frombuffer(raw[sc_bytes:], dtype=np.uint8))
            b_arr = None
            if b_name:
                b_arr = np.ascontiguousarray(np.frombuffer(self.reader.read_raw(b_name), dtype=np.uint8))
            lib.md3_set_q4_mat(
                self._cuda_handle, kind, layer,
                sc.ctypes.data_as(ctypes.c_void_p),
                pk.ctypes.data_as(ctypes.c_void_p),
                b_arr.ctypes.data_as(ctypes.c_void_p) if b_arr is not None else None,
                out_f, in_f,
            )

        def _upload_f16_pair(kind: int, layer: int, w_name: str, b_name: str | None = None):
            w_arr = np.ascontiguousarray(np.frombuffer(self.reader.read_raw(w_name), dtype=np.uint8))
            b_arr = np.ascontiguousarray(np.frombuffer(self.reader.read_raw(b_name), dtype=np.uint8)) if b_name else None
            n = self.reader.get_info(w_name)["shape"][0]
            lib.md3_set_f16_vec(
                self._cuda_handle, kind, layer,
                w_arr.ctypes.data_as(ctypes.c_void_p),
                b_arr.ctypes.data_as(ctypes.c_void_p) if b_arr is not None else None,
                n,
            )

        _upload_q4(0, 0, "text_model.transformer.embd.wte.weight")
        _upload_q4(1, 0, "text_model.lm_head.linear.weight", "text_model.lm_head.linear.bias")
        _upload_f16_pair(1, 0, "text_model.lm_head.ln.weight", "text_model.lm_head.ln.bias")

        for i in range(self.n_layers):
            p = f"text_model.transformer.h.{i}"
            _upload_f16_pair(0, i, f"{p}.ln.weight", f"{p}.ln.bias")
            _upload_f16_pair(2, i, f"{p}.tau_alpha")
            _upload_q4(2, i, f"{p}.mixer.Wqkv.weight", f"{p}.mixer.Wqkv.bias")
            _upload_q4(3, i, f"{p}.mixer.out_proj.weight", f"{p}.mixer.out_proj.bias")
            _upload_q4(4, i, f"{p}.tau_wq")
            _upload_q4(5, i, f"{p}.tau_wv")
            if i < self.moe_start:
                _upload_q4(6, i, f"{p}.mlp.fc1.weight", f"{p}.mlp.fc1.bias")
                _upload_q4(7, i, f"{p}.mlp.fc2.weight", f"{p}.mlp.fc2.bias")
            else:
                _upload_q4(8, i, f"{p}.gate.weight", f"{p}.gate.bias")

        self._exp_ids_buf = (ctypes.c_int * 8)()
        self._exp_w_buf = (ctypes.c_float * 8)()
        self._logits_buf = np.empty(51200, dtype=np.float32)
        self._logits_ptr = self._logits_buf.ctypes.data_as(ctypes.c_void_p)

    def _dequant_brasa_vq_to_q4_bytes(self, ekey: str) -> tuple[np.ndarray, np.ndarray]:
        info = self.reader.get_info(ekey)
        out_f, in_f = info["shape"]
        if self._h64_gpu is not None:
            raw = self.reader.read_raw(ekey)
            n_out = struct.unpack("<I", raw[:4])[0]
            p = 4
            out_idx = torch.from_numpy(np.frombuffer(raw[p : p + n_out * 4], dtype=np.uint32).astype(np.int64)).to("cuda")
            p += n_out * 4
            out_val = torch.from_numpy(np.frombuffer(raw[p : p + n_out * 2], dtype=np.float16).copy()).to("cuda", dtype=torch.float32)
            p += n_out * 2
            n_groups = (out_f * in_f) // 64
            scales = torch.from_numpy(np.frombuffer(raw[p : p + n_groups * 2], dtype=np.float16).copy()).to("cuda", dtype=torch.float32).view(out_f, in_f // 64, 1)
            p += n_groups * 2
            vq_idx = torch.from_numpy(np.frombuffer(raw[p:], dtype=np.uint8).copy()).to("cuda", dtype=torch.long)

            cb_name = info["meta"]["codebook"]
            if cb_name not in self._cb_gpu:
                cb_info = self.reader.get_info(cb_name)
                self._cb_gpu[cb_name] = torch.from_numpy(
                    np.frombuffer(self.reader.read_raw(cb_name), dtype=np.float16).copy()
                ).view(cb_info["shape"]).to("cuda", dtype=torch.float32)
            cb = self._cb_gpu[cb_name]
            w_rot = (cb[vq_idx].view(out_f, in_f // 64, 64) * scales).view(out_f, in_f)
            if out_f % 64 == 0:
                w_rot = (w_rot.t().reshape(-1, 64) @ self._h64_gpu).view(in_f, out_f).t()
            w_res = (w_rot.reshape(-1, 64) @ self._h64_gpu).view(out_f, in_f)
            w_res.reshape(-1).index_add_(0, out_idx, out_val)

            sh_name = info["meta"]["shared"]
            if sh_name not in self._shared_gpu:
                sh_arr = self.model.dequantize_tensor(sh_name)
                if len(self._shared_gpu) >= 4:
                    self._shared_gpu.pop(next(iter(self._shared_gpu)))
                self._shared_gpu[sh_name] = torch.from_numpy(sh_arr).to("cuda", dtype=torch.float32)
            w_full = self._shared_gpu[sh_name] + w_res

            # Fast GPU Q4_G32 pack
            wg = w_full.reshape(-1, 32)
            mx = wg.abs().amax(dim=1, keepdim=True)
            sc = torch.clamp(mx / 7.0, min=1e-8).half()
            sc_f = torch.clamp(sc.float(), min=1e-8)
            q = (torch.clamp(torch.round(wg / sc_f), -7, 7).to(torch.int8) + 8).to(torch.uint8)
            pk = (q[:, 0::2] | (q[:, 1::2] << 4)).reshape(-1)
            return np.ascontiguousarray(sc.cpu().numpy().view(np.uint8)), np.ascontiguousarray(pk.cpu().numpy())

        w_np = self.model.dequantize_tensor(ekey)
        q4 = quantize_q4_g32(w_np)
        sc_bytes = (out_f * in_f // 32) * 2
        return np.frombuffer(q4[:sc_bytes], dtype=np.uint8).copy(), np.frombuffer(q4[sc_bytes:], dtype=np.uint8).copy()

    def _ensure_expert_in_vram(self, layer: int, exp_id: int) -> None:
        if self._lib.md3_has_expert(self._cuda_handle, layer, exp_id):
            return
        key = (layer, exp_id)
        if key not in self._ram_experts:
            p = f"text_model.transformer.h.{layer}"
            w1_sc, w1_pk = self._dequant_brasa_vq_to_q4_bytes(f"{p}.mlp.experts.weight.e{exp_id}")
            w2_sc, w2_pk = self._dequant_brasa_vq_to_q4_bytes(f"{p}.mlp.output_experts.weight.e{exp_id}")
            self._ram_experts[key] = (w1_sc, w1_pk, w2_sc, w2_pk)
            self._lib.md3_register_ram_expert(
                self._cuda_handle, layer, exp_id,
                w1_sc.ctypes.data_as(ctypes.c_void_p),
                w1_pk.ctypes.data_as(ctypes.c_void_p),
                w2_sc.ctypes.data_as(ctypes.c_void_p),
                w2_pk.ctypes.data_as(ctypes.c_void_p),
            )
        w1_sc, w1_pk, w2_sc, w2_pk = self._ram_experts[key]
        self._lib.md3_upload_expert_q4(
            self._cuda_handle, layer, exp_id,
            w1_sc.ctypes.data_as(ctypes.c_void_p),
            w1_pk.ctypes.data_as(ctypes.c_void_p),
            w2_sc.ctypes.data_as(ctypes.c_void_p),
            w2_pk.ctypes.data_as(ctypes.c_void_p),
        )

    def _forward_native_token(
        self, token_id: int, pos: int, compute_logits: bool, temperature: float, top_p: float,
        recent_ids: list[int] | None = None,
    ) -> int:
        # Fast C++-only path when experts are in VRAM/RAM; if any missing from RAM, fall back once to decode it
        if len(self._ram_experts) >= 400:
            res = self._lib.md3_forward_token_cpp(
                self._cuda_handle, int(token_id), int(pos), 1 if compute_logits else 0,
                None if temperature <= 1e-4 else self._logits_ptr,
            )
            if res >= 0:
                if not compute_logits or temperature <= 1e-4:
                    return int(res)
                return self._sample_np(self._logits_buf, temperature, top_p, recent_ids=recent_ids)
        self._lib.md3_begin_token(self._cuda_handle, int(token_id))
        for layer in range(self.n_layers):
            is_moe = self._lib.md3_layer_route(self._cuda_handle, layer, pos, self._exp_ids_buf, self._exp_w_buf)
            if is_moe:
                for k in range(self.top_k):
                    self._ensure_expert_in_vram(layer, self._exp_ids_buf[k])
                self._lib.md3_layer_moe_finish(self._cuda_handle, layer, self._exp_ids_buf, self._exp_w_buf)
        if not compute_logits:
            return 0
        if temperature <= 1e-4:
            return int(self._lib.md3_finish_token(self._cuda_handle, None))
        self._lib.md3_finish_token(self._cuda_handle, self._logits_ptr)
        return self._sample_np(self._logits_buf, temperature, top_p, recent_ids=recent_ids)

    # ------------------------------------------------------------------
    # CPU / PyTorch Fallback
    # ------------------------------------------------------------------
    @staticmethod
    def _build_h64() -> np.ndarray:
        H = np.array([[1.0]], dtype=np.float32)
        while H.shape[0] < 64:
            H = np.block([[H, H], [H, -H]])
        return (H / np.sqrt(64.0)).astype(np.float32)

    def _load_core_weights_torch(self) -> None:
        for k in self.reader.keys():
            if not k.startswith("text_model.") or k.endswith(".codebook"):
                continue
            info = self.reader.get_info(k)
            if info["dtype"] in ("BOOL", "BRASA_VQ"):
                continue
            self._core[k] = torch.from_numpy(self.model.dequantize_tensor(k)).to(device=self.device, dtype=self.dtype)

    def _get_expert_torch(self, base_key: str, exp_id: int) -> torch.Tensor:
        ekey = f"{base_key}.e{exp_id}"
        if ekey in self._expert_lru:
            self._expert_lru.move_to_end(ekey)
            return self._expert_lru[ekey]
        t = torch.from_numpy(self.model.dequantize_tensor(ekey)).to(device=self.device, dtype=self.dtype)
        self._expert_lru[ekey] = t
        while len(self._expert_lru) > self.max_cached_experts:
            self._expert_lru.popitem(last=False)
        return t

    @torch.inference_mode()
    def _forward_step_torch(self, token_ids: list[int], kv_caches: list[Any], pos_offset: int) -> torch.Tensor:
        ids_t = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        x = F.embedding(ids_t, self._core["text_model.transformer.embd.wte.weight"])
        bsz, q_len, _ = x.shape
        pos_ids = torch.arange(pos_offset, pos_offset + q_len, dtype=torch.long, device=self.device)
        attn_mask = None
        if q_len > 1:
            total_len = pos_offset + q_len
            causal = torch.full((q_len, total_len), float("-inf"), device=self.device, dtype=self.dtype)
            for r in range(q_len):
                causal[r, : pos_offset + r + 1] = 0.0
            attn_mask = causal.unsqueeze(0).unsqueeze(0)

        for i in range(self.n_layers):
            p = f"text_model.transformer.h.{i}"
            l_in = F.layer_norm(x, (self.dim,), self._core[f"{p}.ln.weight"], self._core[f"{p}.ln.bias"])
            qkv_out = F.linear(l_in, self._core[f"{p}.mixer.Wqkv.weight"], self._core[f"{p}.mixer.Wqkv.bias"])
            q, k, v = qkv_out.split([self.dim, self.dim, self.dim], dim=-1)
            q = q.view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

            tok_feat = F.gelu(qkv_out)
            tok_q = torch.tanh(F.linear(tok_feat, self._core[f"{p}.tau_wq"])).permute(0, 2, 1)
            tok_v = torch.tanh(F.linear(tok_feat, self._core[f"{p}.tau_wv"])).permute(0, 2, 1)
            pos_f = pos_ids.to(q.dtype) + 1.0
            tau_pos = 1.0 + (torch.sigmoid(self._core[f"{p}.tau_alpha"][:, None] * pos_f.log()) - 0.5)
            q = _apply_rotary_emb(q * (tok_q + tau_pos[None]).unsqueeze(-1), self.freqs_cis, pos_ids, rot_dim=32)
            k = _apply_rotary_emb(k, self.freqs_cis, pos_ids, rot_dim=32)
            v = v * (tok_v + tau_pos[None]).unsqueeze(-1)

            if kv_caches[i] is None:
                k_all, v_all = k, v
            else:
                k_all = torch.cat([kv_caches[i][0], k], dim=2)
                v_all = torch.cat([kv_caches[i][1], v], dim=2)
            kv_caches[i] = (k_all, v_all)
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask).transpose(1, 2).reshape(bsz, q_len, self.dim)
            l_attn = F.linear(attn_out, self._core[f"{p}.mixer.out_proj.weight"], self._core[f"{p}.mixer.out_proj.bias"])

            if i < self.moe_start:
                h = F.gelu(F.linear(l_in, self._core[f"{p}.mlp.fc1.weight"], self._core[f"{p}.mlp.fc1.bias"]), approximate="tanh")
                l_mlp = F.linear(h, self._core[f"{p}.mlp.fc2.weight"], self._core[f"{p}.mlp.fc2.bias"])
            else:
                flat_in = l_in.reshape(-1, self.dim)
                topk_logits, topk_idxs = torch.topk(F.linear(flat_in, self._core[f"{p}.gate.weight"], self._core[f"{p}.gate.bias"]), self.top_k, dim=-1)
                topk_weights = F.softmax(topk_logits.float(), dim=-1).to(self.dtype)
                out_flat = torch.zeros_like(flat_in)
                for t_idx in range(flat_in.shape[0]):
                    xt = flat_in[t_idx : t_idx + 1]
                    acc = torch.zeros_like(xt)
                    for k_pos in range(self.top_k):
                        eid = int(topk_idxs[t_idx, k_pos].item())
                        h1, g = F.linear(xt, self._get_expert_torch(f"{p}.mlp.experts.weight", eid)).chunk(2, dim=-1)
                        acc = acc + topk_weights[t_idx, k_pos] * F.linear(F.gelu(h1) * (g + 1.0), self._get_expert_torch(f"{p}.mlp.output_experts.weight", eid))
                    out_flat[t_idx] = acc.squeeze(0)
                l_mlp = out_flat.view(bsz, q_len, self.dim)
            x = x + l_attn + l_mlp

        last_h = F.layer_norm(x[:, -1, :], (self.dim,), self._core["text_model.lm_head.ln.weight"], self._core["text_model.lm_head.ln.bias"])
        return F.linear(last_h, self._core["text_model.lm_head.linear.weight"], self._core["text_model.lm_head.linear.bias"]).squeeze(0).float()

    @staticmethod
    def _sample_np(
        logits: np.ndarray, temperature: float, top_p: float,
        recent_ids: list[int] | None = None, rep_penalty: float = 1.12,
    ) -> int:
        if temperature <= 1e-4:
            return int(np.argmax(logits))
        if recent_ids and rep_penalty > 1.0:
            l = logits.copy()
            for tid in set(recent_ids):
                if 0 <= tid < l.shape[0]:
                    l[tid] = l[tid] / rep_penalty if l[tid] > 0 else l[tid] * rep_penalty
            l = l / float(temperature)
        else:
            l = logits / float(temperature)
        l -= np.max(l)
        probs = np.exp(l)
        probs /= np.sum(probs)
        if top_p < 1.0:
            order = np.argsort(probs)[::-1]
            cum = np.cumsum(probs[order])
            cut = int(np.searchsorted(cum, top_p)) + 1
            keep = order[:cut]
            kp = probs[keep]
            kp /= np.sum(kp)
            return int(np.random.choice(keep, p=kp))
        return int(np.random.choice(len(probs), p=probs))

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 256,
        temperature: float = 0.75,
        top_p: float = 0.9,
    ) -> Generator[str, None, None]:
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "user":
                parts.append(f"Question: {content}")
            elif role == "assistant":
                parts.append(f"Answer: {content}")
        prompt_str = "\n".join(parts)
        prompt_ids = [1, 15381, 2] + self.tokenizer.encode(prompt_str, add_special_tokens=False) + [3]

        if self._cuda_handle is not None:
            self._lib.md3_set_task_bonus(self._cuda_handle, 0.0)
            for idx, tid in enumerate(prompt_ids):
                is_last = idx == len(prompt_ids) - 1
                next_id = self._forward_native_token(tid, idx, is_last, temperature, top_p)
            pos = len(prompt_ids)
            generated: list[int] = []
            prev_text = ""
            for step in range(max_new_tokens):
                if step == self.warmup_tokens and self.task_bonus > 0:
                    self._lib.md3_set_task_bonus(self._cuda_handle, float(self.task_bonus))
                if next_id == self.eos_id or next_id == 9:
                    break
                generated.append(next_id)
                cur_text = self.tokenizer.decode(generated, skip_special_tokens=True)
                delta = cur_text[len(prev_text) :]
                if delta:
                    prev_text = cur_text
                    yield delta
                next_id = self._forward_native_token(
                    next_id, pos, True, temperature, top_p, recent_ids=generated[-64:],
                )
                pos += 1
            self._lib.md3_set_task_bonus(self._cuda_handle, 0.0)
            return

        kv_caches: list[Any] = [None] * self.n_layers
        logits = self._forward_step_torch(prompt_ids, kv_caches, pos_offset=0)
        pos = len(prompt_ids)
        next_id = self._sample_np(logits.cpu().numpy(), temperature, top_p)
        generated = []
        prev_text = ""
        for _ in range(max_new_tokens):
            if next_id == self.eos_id or next_id == 9:
                break
            generated.append(next_id)
            cur_text = self.tokenizer.decode(generated, skip_special_tokens=True)
            delta = cur_text[len(prev_text) :]
            if delta:
                prev_text = cur_text
                yield delta
            logits = self._forward_step_torch([next_id], kv_caches, pos_offset=pos)
            pos += 1
            next_id = self._sample_np(logits.cpu().numpy(), temperature, top_p)

    def __del__(self) -> None:
        try:
            if getattr(self, "_cuda_handle", None) and getattr(self, "_lib", None):
                self._lib.md3_destroy(self._cuda_handle)
                self._cuda_handle = None
        except Exception:
            pass
