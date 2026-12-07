"""Full autoregressive inference runner for Moondream3.1-9B-A2B (.bcp)."""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Generator

import numpy as np
import torch
import torch.nn.functional as F

from ..bcp import BcpReader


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


class Moondream3Runner:
    """Autoregressive text decoder for Moondream3.1-9B-A2B stored in .bcp."""

    def __init__(self, brasa_model: Any, max_seq_len: int = 2048):
        self.model = brasa_model
        self.reader: BcpReader = brasa_model.reader
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        self.dim = 2048
        self.n_layers = 24
        self.n_heads = 32
        self.n_kv_heads = 32
        self.head_dim = 64
        self.moe_start = 4
        self.top_k = 8
        self.eos_id = 0
        self.max_seq_len = max_seq_len

        # Load tokenizer (moondream/starmie-v1)
        from transformers import AutoTokenizer
        tok_id = self.reader.config.get("tokenizer", "moondream/starmie-v1")
        self.tokenizer = AutoTokenizer.from_pretrained(tok_id)

        self.freqs_cis = _precompute_freqs_cis(32, max_seq_len, device=self.device)
        self._core: dict[str, torch.Tensor] = {}
        self._cb_gpu: dict[str, torch.Tensor] = {}
        self._h64_gpu = torch.from_numpy(
            self._build_h64()
        ).to(device=self.device, dtype=torch.float32)
        self._expert_lru: OrderedDict[str, torch.Tensor] = OrderedDict()

        self._load_core_weights()

        # Auto-size MoE expert VRAM cache AFTER core weights are loaded (~4-8 MB per matrix)
        if self.device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info()
            avail_mb = max(128.0, (free_b / 1048576.0) - 700.0)
            self.max_cached_experts = max(24, min(2560, int(avail_mb / 6.5)))
        else:
            self.max_cached_experts = 128

    @staticmethod
    def _build_h64() -> np.ndarray:
        H = np.array([[1.0]], dtype=np.float32)
        while H.shape[0] < 64:
            H = np.block([[H, H], [H, -H]])
        return (H / np.sqrt(64.0)).astype(np.float32)

    def _get_tensor_gpu(self, name: str) -> torch.Tensor:
        if name in self._core:
            return self._core[name]
        info = self.reader.get_info(name)
        if self.device.type == "cuda" and info["dtype"] == "Q4_G32":
            shape = tuple(info["shape"])
            numel = int(np.prod(shape))
            n_groups = numel // 32
            sc_bytes = n_groups * 2
            raw = self.reader.read_raw(name)
            sc = torch.from_numpy(np.frombuffer(raw[:sc_bytes], dtype=np.float16).copy()).to(self.device, dtype=self.dtype).view(n_groups, 1)
            pk = torch.from_numpy(np.frombuffer(raw[sc_bytes:], dtype=np.uint8).copy()).to(self.device).view(n_groups, 16)
            q = torch.empty((n_groups, 32), device=self.device, dtype=self.dtype)
            q[:, 0::2] = (pk & 0x0F).to(self.dtype) - 8.0
            q[:, 1::2] = ((pk >> 4) & 0x0F).to(self.dtype) - 8.0
            return (q * sc).view(shape)
        arr = self.model.dequantize_tensor(name)
        return torch.from_numpy(arr).to(device=self.device, dtype=self.dtype)

    def _load_core_weights(self) -> None:
        # Load embedding, lm_head, layer norms, attention, dense MLP, and MoE routers/shared anchors
        for k in self.reader.keys():
            if not k.startswith("text_model."):
                continue
            if k.endswith(".codebook"):
                continue
            info = self.reader.get_info(k)
            if info["dtype"] in ("BOOL", "BRASA_VQ"):
                continue
            self._core[k] = self._get_tensor_gpu(k)

    def _get_expert(self, base_key: str, exp_id: int) -> torch.Tensor:
        ekey = f"{base_key}.e{exp_id}"
        if ekey in self._expert_lru:
            self._expert_lru.move_to_end(ekey)
            return self._expert_lru[ekey]
        if self.device.type == "cuda":
            import struct
            info = self.reader.get_info(ekey)
            out_f, in_f = info["shape"]
            raw = self.reader.read_raw(ekey)
            n_out = struct.unpack("<I", raw[:4])[0]
            p = 4
            out_idx = torch.from_numpy(np.frombuffer(raw[p : p + n_out * 4], dtype=np.uint32).astype(np.int64)).to(self.device)
            p += n_out * 4
            out_val = torch.from_numpy(np.frombuffer(raw[p : p + n_out * 2], dtype=np.float16).copy()).to(self.device, dtype=torch.float32)
            p += n_out * 2
            n_groups = (out_f * in_f) // 64
            scales = torch.from_numpy(np.frombuffer(raw[p : p + n_groups * 2], dtype=np.float16).copy()).to(self.device, dtype=torch.float32).view(out_f, in_f // 64, 1)
            p += n_groups * 2
            vq_idx = torch.from_numpy(np.frombuffer(raw[p:], dtype=np.uint8).copy()).to(self.device, dtype=torch.long)

            cb_name = info["meta"]["codebook"]
            if cb_name not in self._cb_gpu:
                cb_info = self.reader.get_info(cb_name)
                self._cb_gpu[cb_name] = torch.from_numpy(
                    np.frombuffer(self.reader.read_raw(cb_name), dtype=np.float16).copy()
                ).view(cb_info["shape"]).to(self.device, dtype=torch.float32)
            cb = self._cb_gpu[cb_name]
            w_rot = (cb[vq_idx].view(out_f, in_f // 64, 64) * scales).view(out_f, in_f)
            if out_f % 64 == 0:
                w_rot = (w_rot.t().reshape(-1, 64) @ self._h64_gpu).view(in_f, out_f).t()
            w_res = (w_rot.reshape(-1, 64) @ self._h64_gpu).view(out_f, in_f)
            w_res.reshape(-1).index_add_(0, out_idx, out_val)
            sh_t = self._core[info["meta"]["shared"]]
            t = (sh_t.float() + w_res).to(self.dtype)
        else:
            arr = self.model.dequantize_tensor(ekey)
            t = torch.from_numpy(arr).to(device=self.device, dtype=self.dtype)
        self._expert_lru[ekey] = t
        while len(self._expert_lru) > self.max_cached_experts:
            _, evicted = self._expert_lru.popitem(last=False)
            del evicted
        return t

    @torch.inference_mode()
    def _forward_step(self, token_ids: list[int], kv_caches: list[tuple[torch.Tensor, torch.Tensor]], pos_offset: int) -> torch.Tensor:
        ids_t = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        x = F.embedding(ids_t, self._core["text_model.transformer.embd.wte.weight"])  # [1, T, 2048]
        bsz, q_len, _ = x.shape
        pos_ids = torch.arange(pos_offset, pos_offset + q_len, dtype=torch.long, device=self.device)

        if q_len > 1:
            total_len = pos_offset + q_len
            causal = torch.full((q_len, total_len), float("-inf"), device=self.device, dtype=self.dtype)
            for r in range(q_len):
                causal[r, : pos_offset + r + 1] = 0.0
            attn_mask = causal.unsqueeze(0).unsqueeze(0)
        else:
            attn_mask = None

        for i in range(self.n_layers):
            p = f"text_model.transformer.h.{i}"
            l_in = F.layer_norm(x, (self.dim,), self._core[f"{p}.ln.weight"], self._core[f"{p}.ln.bias"])

            # Attention + Tau scaling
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
            q = q * (tok_q + tau_pos[None]).unsqueeze(-1)
            v = v * (tok_v + tau_pos[None]).unsqueeze(-1)

            q = _apply_rotary_emb(q, self.freqs_cis, pos_ids, rot_dim=32)
            k = _apply_rotary_emb(k, self.freqs_cis, pos_ids, rot_dim=32)

            if kv_caches[i] is None:
                k_all, v_all = k, v
            else:
                k_prev, v_prev = kv_caches[i]
                k_all = torch.cat([k_prev, k], dim=2)
                v_all = torch.cat([v_prev, v], dim=2)
            kv_caches[i] = (k_all, v_all)

            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
            attn_out = attn_out.transpose(1, 2).reshape(bsz, q_len, self.dim)
            l_attn = F.linear(attn_out, self._core[f"{p}.mixer.out_proj.weight"], self._core[f"{p}.mixer.out_proj.bias"])

            # MLP (Dense 0..3, MoE 4..23)
            if i < self.moe_start:
                h = F.linear(l_in, self._core[f"{p}.mlp.fc1.weight"], self._core[f"{p}.mlp.fc1.bias"])
                h = F.gelu(h, approximate="tanh")
                l_mlp = F.linear(h, self._core[f"{p}.mlp.fc2.weight"], self._core[f"{p}.mlp.fc2.bias"])
            else:
                flat_in = l_in.reshape(-1, self.dim)
                router_logits = F.linear(flat_in, self._core[f"{p}.gate.weight"], self._core[f"{p}.gate.bias"])
                topk_logits, topk_idxs = torch.topk(router_logits, self.top_k, dim=-1)
                topk_weights = F.softmax(topk_logits.float(), dim=-1).to(self.dtype)

                out_flat = torch.zeros_like(flat_in)
                up_base = f"{p}.mlp.experts.weight"
                dn_base = f"{p}.mlp.output_experts.weight"
                for t_idx in range(flat_in.shape[0]):
                    xt = flat_in[t_idx : t_idx + 1]
                    acc = torch.zeros_like(xt)
                    for k_pos in range(self.top_k):
                        eid = int(topk_idxs[t_idx, k_pos].item())
                        w1 = self._get_expert(up_base, eid)
                        w2 = self._get_expert(dn_base, eid)
                        h_full = F.linear(xt, w1)
                        h1, g = h_full.chunk(2, dim=-1)
                        h_act = F.gelu(h1) * (g + 1.0)
                        acc = acc + topk_weights[t_idx, k_pos] * F.linear(h_act, w2)
                    out_flat[t_idx] = acc.squeeze(0)
                l_mlp = out_flat.view(bsz, q_len, self.dim)

            x = x + l_attn + l_mlp

        last_h = F.layer_norm(x[:, -1, :], (self.dim,), self._core["text_model.lm_head.ln.weight"], self._core["text_model.lm_head.ln.bias"])
        logits = F.linear(last_h, self._core["text_model.lm_head.linear.weight"], self._core["text_model.lm_head.linear.bias"])
        return logits.squeeze(0).float()

    def _sample(self, logits: torch.Tensor, temperature: float, top_p: float) -> int:
        if temperature <= 1e-4:
            return int(torch.argmax(logits).item())
        probs = F.softmax(logits / float(temperature), dim=-1)
        if top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            mask = cum - sorted_p > top_p
            sorted_p[mask] = 0.0
            sorted_p /= sorted_p.sum()
            choice = torch.multinomial(sorted_p, 1)
            return int(sorted_idx[choice].item())
        return int(torch.multinomial(probs, 1).item())

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> Generator[str, None, None]:
        # Build Moondream3 query prompt using starmie-v1 template: [1, 15381, 2] + text + [3]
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

        kv_caches: list[Any] = [None] * self.n_layers
        logits = self._forward_step(prompt_ids, kv_caches, pos_offset=0)
        pos = len(prompt_ids)
        next_id = self._sample(logits, temperature, top_p)

        generated: list[int] = []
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
            logits = self._forward_step([next_id], kv_caches, pos_offset=pos)
            pos += 1
            next_id = self._sample(logits, temperature, top_p)
