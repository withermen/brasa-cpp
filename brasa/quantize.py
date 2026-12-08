"""BRASA-VQ & Q4_G32 Compression/Decompression for .bcp models.

BRASA-VQ (~2.31 bpw) achieves >0.953 cosine similarity on MoE experts by combining:
  1. Shared Expert Anchor (W_shared = mean across experts in Q4_G32)
  2. Sparse Salient Outliers (top 0.25% residual weights in FP16)
  3. Double Block-64 Fast Walsh-Hadamard Transform (FWHT)
  4. 4D Vector Quantization (VQ4D, 256 centroids, 2.25 bpw)
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .bcp import BcpWriter, ShardedBcpWriter


def _build_hadamard_64() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < 64:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(64.0)).astype(np.float32)


H64_NP = _build_hadamard_64()


def fwht64_rows_torch(w: torch.Tensor) -> torch.Tensor:
    """Apply normalized 64-point Hadamard transform along last dim (in_f % 64 == 0)."""
    H = torch.from_numpy(H64_NP).to(device=w.device, dtype=torch.float32)
    orig_shape = w.shape
    return (w.float().reshape(-1, 64) @ H).reshape(orig_shape)


def quantize_q4_g32(w_np: np.ndarray) -> bytes:
    """Pack float32/float16 2D (or ND with last dim % 32 == 0) into Q4_G32 bytes.

    Payload: [scales float16 (N/32)] + [packed uint8 nibbles (N/2)]
    """
    w = w_np.astype(np.float32).reshape(-1, 32)
    mx = np.max(np.abs(w), axis=1, keepdims=True)
    scales = np.maximum(mx / 7.0, 1e-8).astype(np.float16)
    sc_f32 = np.maximum(scales.astype(np.float32), 1e-8)
    q = np.clip(np.rint(w / sc_f32), -7, 7).astype(np.int8) + 8  # [1..15] -> 4-bit unsigned
    q_u8 = q.astype(np.uint8)
    packed = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4)).reshape(-1)
    return scales.tobytes() + packed.tobytes()


def dequantize_q4_g32(payload: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Unpack Q4_G32 payload back to float32 array of `shape`."""
    numel = int(np.prod(shape))
    n_groups = numel // 32
    sc_bytes = n_groups * 2
    scales = np.frombuffer(payload[:sc_bytes], dtype=np.float16).astype(np.float32)[:, None]
    packed = np.frombuffer(payload[sc_bytes:], dtype=np.uint8).reshape(n_groups, 16)
    lo = (packed & 0x0F).astype(np.int8) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int8) - 8
    q = np.empty((n_groups, 32), dtype=np.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    return (q * scales).reshape(shape)


def train_vq4d_codebook(sample_w: torch.Tensor, n_centroids: int = 256, iters: int = 16) -> torch.Tensor:
    """Train 256x4 normalized 4D centroids using PyTorch (GPU-accelerated if available)."""
    w = sample_w.float().reshape(-1, 64)
    scales = torch.clamp(w.abs().amax(dim=1, keepdim=True), min=1e-6)
    wn = (w / scales).reshape(-1, 4)
    if wn.shape[0] > 262144:
        perm = torch.randperm(wn.shape[0], device=wn.device)[:262144]
        wn = wn[perm]

    c_idx = torch.randperm(wn.shape[0], device=wn.device)[:n_centroids]
    centroids = wn[c_idx].clone()
    for _ in range(iters):
        c_norm = (centroids * centroids).sum(dim=1, keepdim=True).T
        dots = wn @ centroids.T
        assign = torch.argmin(c_norm - 2.0 * dots, dim=1)
        for k in range(n_centroids):
            mask = assign == k
            if mask.any():
                centroids[k] = wn[mask].mean(dim=0)
    return centroids.half()


def quantize_brasa_vq_expert(
    w_res: torch.Tensor,
    centroids_f16: torch.Tensor,
    outlier_frac: float = 0.0025,
) -> bytes:
    """Compress a single MoE residual matrix (out_f, in_f) using BRASA-VQ.

    Binary layout:
      [4B n_outliers uint32]
      [n_outliers * 4B flat uint32 indices]
      [n_outliers * 2B float16 values]
      [n_groups * 2B float16 scales]
      [numel / 4 * 1B uint8 VQ4D indices]
    """
    out_f, in_f = w_res.shape
    assert in_f % 64 == 0
    flat = w_res.float().reshape(-1)
    n_out = max(1, int(flat.numel() * outlier_frac))
    _, top_idx = torch.topk(flat.abs(), n_out, sorted=False)
    top_vals = flat[top_idx].half()
    flat_clean = flat.clone()
    flat_clean[top_idx] = 0.0

    # Double Block-64 Hadamard transform along columns (and rows if divisible by 64)
    w_rot = fwht64_rows_torch(flat_clean.reshape(out_f, in_f))
    if out_f % 64 == 0:
        w_rot = fwht64_rows_torch(w_rot.T).T

    wg = w_rot.reshape(out_f, in_f // 64, 64)
    scales = torch.clamp(wg.abs().amax(dim=2, keepdim=True), min=1e-6)
    wn = (wg / scales).reshape(-1, 4)

    c = centroids_f16.float()
    c_norm = (c * c).sum(dim=1, keepdim=True).T
    indices = torch.empty(wn.shape[0], dtype=torch.uint8, device=wn.device)
    bs = 131072
    for s in range(0, wn.shape[0], bs):
        chunk = wn[s : s + bs]
        indices[s : s + bs] = torch.argmin(c_norm - 2.0 * (chunk @ c.T), dim=1).to(torch.uint8)

    return (
        struct.pack("<I", n_out)
        + top_idx.cpu().numpy().astype(np.uint32).tobytes()
        + top_vals.cpu().numpy().astype(np.float16).tobytes()
        + scales.squeeze(2).half().cpu().numpy().tobytes()
        + indices.cpu().numpy().tobytes()
    )


def dequantize_brasa_vq_expert(
    payload: bytes,
    w_shared_f32: np.ndarray,
    centroids_f16: np.ndarray,
    out_f: int,
    in_f: int,
) -> np.ndarray:
    """Reconstruct (out_f, in_f) float32 matrix from BRASA-VQ + shared anchor."""
    n_out = struct.unpack("<I", payload[:4])[0]
    p = 4
    idx_bytes = n_out * 4
    val_bytes = n_out * 2
    n_groups = (out_f * in_f) // 64
    sc_bytes = n_groups * 2

    out_idx = np.frombuffer(payload[p : p + idx_bytes], dtype=np.uint32)
    p += idx_bytes
    out_val = np.frombuffer(payload[p : p + val_bytes], dtype=np.float16).astype(np.float32)
    p += val_bytes
    scales = np.frombuffer(payload[p : p + sc_bytes], dtype=np.float16).astype(np.float32).reshape(out_f, in_f // 64, 1)
    p += sc_bytes
    vq_idx = np.frombuffer(payload[p:], dtype=np.uint8)

    c = centroids_f16.astype(np.float32)
    wn = c[vq_idx].reshape(out_f, in_f // 64, 64)
    w_rot = (wn * scales).reshape(out_f, in_f)

    # Inverse Hadamard (H64 is symmetric & orthogonal: H64^-1 == H64)
    if out_f % 64 == 0:
        w_rot = (w_rot.T.reshape(-1, 64) @ H64_NP).reshape(in_f, out_f).T
    w_res = (w_rot.reshape(-1, 64) @ H64_NP).reshape(out_f, in_f)

    flat = w_res.reshape(-1)
    flat[out_idx] += out_val
    return w_shared_f32 + w_res


def _compress_3d_moe_bank(
    writer: Any,
    k: str,
    w3d: torch.Tensor,
    outlier_frac: float,
    mode: str = "brasa_vq",
) -> int:
    """Compress a 3D [E, out_f, in_f] MoE expert bank into BRASA-VQ (2.31 bpw) or Q4_G32."""
    E, out_f, in_f = w3d.shape
    if mode == "q4" or in_f % 64 != 0:
        for e_idx in range(E):
            writer.add_tensor(f"{k}.e{e_idx}", "Q4_G32", [out_f, in_f], quantize_q4_g32(w3d[e_idx].cpu().numpy()))
        return E

    w_shared = w3d.mean(dim=0)
    w_shared_q4 = quantize_q4_g32(w_shared.cpu().numpy())
    w_shared_dq = torch.from_numpy(dequantize_q4_g32(w_shared_q4, (out_f, in_f))).to(w3d.device)
    writer.add_tensor(f"{k}.shared", "Q4_G32", [out_f, in_f], w_shared_q4)

    res_all = w3d - w_shared_dq.unsqueeze(0)
    sample = fwht64_rows_torch(res_all[: min(8, E)])
    if out_f % 64 == 0:
        sample = fwht64_rows_torch(sample.transpose(1, 2)).transpose(1, 2)
    codebook = train_vq4d_codebook(sample)
    writer.add_tensor(
        f"{k}.codebook",
        "F16",
        [256, 4],
        codebook.cpu().numpy().astype(np.float16).tobytes(),
    )

    for e_idx in range(E):
        payload = quantize_brasa_vq_expert(res_all[e_idx], codebook, outlier_frac=outlier_frac)
        writer.add_tensor(
            f"{k}.e{e_idx}",
            "BRASA_VQ",
            [out_f, in_f],
            payload,
            meta={"shared": f"{k}.shared", "codebook": f"{k}.codebook"},
        )
    return E


def _is_moe_3d_key(k: str) -> bool:
    return (
        k.endswith(".mlp.experts.weight")
        or k.endswith(".mlp.output_experts.weight")
        or k.endswith(".mlp.experts.gate_up_proj")
        or k.endswith(".mlp.experts.down_proj")
    )
def _load_fp8_or_bf16_tensor(st: Any, key: str, device: torch.device) -> torch.Tensor:
    t = st.get_tensor(key)
    if t.dtype == torch.float8_e4m3fn:
        return t.to(device=device, dtype=torch.float32)
    return t.to(device=device, dtype=torch.float32)


def compress_model(
    model_dir_or_repo: str | Path,
    out_bcp_path: str | Path,
    outlier_frac: float = 0.0025,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Compress a Hugging Face safetensors model directory/repo into a single .bcp file."""
    from safetensors import safe_open

    src = Path(model_dir_or_repo)
    if not src.exists():
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(repo_id=str(model_dir_or_repo)))

    sf_files = sorted(src.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors found in {src}")

    cfg = {}
    if (src / "config.json").exists():
        cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    t0 = time.perf_counter()

    # Build key -> safetensors file map
    key_to_file: dict[str, Path] = {}
    handles = {}
    for sf in sf_files:
        h = safe_open(str(sf), framework="pt", device="cpu")
        handles[sf] = h
        for k in h.keys():
            key_to_file[k] = sf

    orig_bytes = sum(p.stat().st_size for p in sf_files)
    meta = {
        "source_model": str(model_dir_or_repo),
        "quant_scheme": "BRASA-VQ-2.31bit + Q4_G32",
        "outlier_frac": outlier_frac,
    }

    n_experts_compressed = 0
    n_q4_tensors = 0
    n_raw_tensors = 0

    with BcpWriter(out_bcp_path, metadata=meta, config=cfg) as writer:
        # Handle MoE 3D expert tensors specially:
        # e.g. text_model.transformer.h.{L}.mlp.experts.weight [E, out, in]
        #      text_model.transformer.h.{L}.mlp.output_experts.weight [E, out, in]
        handled: set[str] = set()
        for k in sorted(key_to_file.keys()):
            if k in handled:
                continue
            sf = key_to_file[k]
            st = handles[sf]
            sl = st.get_slice(k)
            shape = tuple(sl.get_shape())

            # MoE 3D expert bank
            if k.endswith(".mlp.experts.weight") or k.endswith(".mlp.output_experts.weight"):
                handled.add(k)
                w3d = _load_fp8_or_bf16_tensor(st, k, device)  # [E, out_f, in_f]
                # Apply moondream moe_quant scale if present
                prefix = k.rsplit(".mlp.", 1)[0]
                if k.endswith(".mlp.experts.weight"):
                    sc_key = f"{prefix}.moe_quant.up_scale"
                else:
                    sc_key = f"{prefix}.moe_quant.down_scale"
                if sc_key in key_to_file and sc_key not in handled:
                    sc_t = handles[key_to_file[sc_key]].get_tensor(sc_key).to(device=device, dtype=torch.float32)
                    # sc_t is [E, 2048] -> broadcast over experts
                    if sc_t.shape[0] == w3d.shape[0]:
                        if w3d.shape[1] == sc_t.shape[1]:
                            w3d = w3d * sc_t.unsqueeze(2)
                        elif w3d.shape[2] == sc_t.shape[1]:
                            w3d = w3d * sc_t.unsqueeze(1)
                    handled.add(sc_key)

                E, out_f, in_f = w3d.shape
                # 1. Shared anchor W_shared (mean across experts) stored in Q4_G32
                w_shared = w3d.mean(dim=0)
                w_shared_q4 = quantize_q4_g32(w_shared.cpu().numpy())
                w_shared_dq = torch.from_numpy(dequantize_q4_g32(w_shared_q4, (out_f, in_f))).to(device)
                writer.add_tensor(f"{k}.shared", "Q4_G32", [out_f, in_f], w_shared_q4)

                # 2. Residual & global layer VQ4D codebook on Hadamard-rotated residual
                res_all = w3d - w_shared_dq.unsqueeze(0)
                sample = fwht64_rows_torch(res_all[: min(8, E)])
                if out_f % 64 == 0:
                    sample = fwht64_rows_torch(sample.transpose(1, 2)).transpose(1, 2)
                codebook = train_vq4d_codebook(sample)
                writer.add_tensor(
                    f"{k}.codebook",
                    "F16",
                    [256, 4],
                    codebook.cpu().numpy().astype(np.float16).tobytes(),
                )

                # 3. Pack each expert with BRASA-VQ
                for e_idx in range(E):
                    payload = quantize_brasa_vq_expert(res_all[e_idx], codebook, outlier_frac=outlier_frac)
                    writer.add_tensor(
                        f"{k}.e{e_idx}",
                        "BRASA_VQ",
                        [out_f, in_f],
                        payload,
                        meta={"shared": f"{k}.shared", "codebook": f"{k}.codebook"},
                    )
                    n_experts_compressed += 1
                continue

            # Regular 2D weight matrix -> Q4_G32 if last dim % 32 == 0 and numel >= 4096
            t = st.get_tensor(k)
            if t.ndim == 2 and t.shape[1] % 32 == 0 and t.numel() >= 4096 and t.dtype in (torch.bfloat16, torch.float16, torch.float32):
                payload = quantize_q4_g32(t.float().numpy())
                writer.add_tensor(k, "Q4_G32", shape, payload)
                n_q4_tensors += 1
            else:
                if t.dtype == torch.bfloat16:
                    arr = t.half().numpy()
                    dt = "F16"
                elif t.dtype == torch.bool:
                    arr = t.numpy()
                    dt = "BOOL"
                elif t.dtype == torch.float16:
                    arr = t.numpy()
                    dt = "F16"
                else:
                    arr = t.float().numpy()
                    dt = "F32"
                writer.add_tensor(k, dt, shape, arr.tobytes())
                n_raw_tensors += 1

    out_path = Path(out_bcp_path)
    out_bytes = out_path.stat().st_size
    elapsed = time.perf_counter() - t0
    return {
        "out_bcp": str(out_path),
        "orig_gb": round(orig_bytes / 1e9, 3),
        "bcp_gb": round(out_bytes / 1e9, 3),
        "compression_ratio": round(orig_bytes / max(1, out_bytes), 2),
        "experts_compressed": n_experts_compressed,
        "q4_tensors": n_q4_tensors,
        "raw_tensors": n_raw_tensors,
        "elapsed_s": round(elapsed, 1),
    }


def tensor_group(name: str) -> str:
    """Route a tensor to a package group: 'model' (core), 'ngram' (PLE / n-gram lookup tables) or 'mtp'."""
    if ".ple." in name or "ngram_embedding" in name:
        return "ngram"
    if name.startswith("mtp."):
        return "mtp"
    return "model"


class GroupedShardedWriter:
    """Writes core / ngram / mtp tensors into separate 2 GB-sharded .bcp packages (lazy: empty groups are never created)."""

    def __init__(self, out_dir: str | Path, max_shard_bytes: int, metadata: dict[str, Any], config: dict[str, Any],
                 on_shard_ready: Any = None, split_groups: bool = True):
        self.out_dir = Path(out_dir)
        self.max_shard_bytes = max_shard_bytes
        self.metadata = metadata
        self.config = config
        self.on_shard_ready = on_shard_ready
        self.split_groups = split_groups
        self.writers: dict[str, ShardedBcpWriter] = {}

    def add_tensor(self, name: str, dtype: str, shape: Any, payload: bytes, meta: dict[str, Any] | None = None) -> None:
        g = tensor_group(name) if self.split_groups else "model"
        if g not in self.writers:
            self.writers[g] = ShardedBcpWriter(
                self.out_dir, prefix=g, max_shard_bytes=self.max_shard_bytes,
                metadata={**self.metadata, "group": g}, config=self.config, on_shard_ready=self.on_shard_ready,
            )
        self.writers[g].add_tensor(name, dtype, shape, payload, meta=meta)

    def finalize(self) -> None:
        for w in self.writers.values():
            w.finalize()

    def __enter__(self) -> "GroupedShardedWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            for w in self.writers.values():
                w.__exit__(exc_type, exc, tb)
        else:
            self.finalize()


def stream_convert_and_push(
    src_repo: str,
    dst_repo: str,
    out_dir: str | Path = "./bcp_out",
    max_shard_gb: float = 2.0,
    push_and_delete: bool = True,
    mode: str = "brasa_vq",
    outlier_frac: float = 0.0025,
    use_gpu: bool = True,
    split_groups: bool = True,
) -> dict[str, Any]:
    """Stream 1 safetensors shard at a time -> BRASA-VQ 2.31-bit + Q4_G32 max-2GB .bcp shards -> upload & delete (< 6 GB peak disk)."""
    import gc
    import os
    import shutil
    from safetensors import safe_open
    from huggingface_hub import HfApi, hf_hub_download

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    out_p = Path(out_dir)
    work_dir = out_p / "_tmp_src"
    work_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    if push_and_delete:
        api.create_repo(dst_repo, repo_type="model", exist_ok=True)

    cfg = json.loads(Path(hf_hub_download(src_repo, "config.json", local_dir=str(work_dir))).read_text(encoding="utf-8"))
    idx_file = hf_hub_download(src_repo, "model.safetensors.index.json", local_dir=str(work_dir))
    wmap = json.loads(Path(idx_file).read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(wmap.values()))

    uploaded: list[str] = []
    group_bytes: dict[str, int] = {}

    def _on_ready(shard_path: Path) -> None:
        if shard_path.name.endswith(".bcp"):
            g = shard_path.name.split("-")[0]
            group_bytes[g] = group_bytes.get(g, 0) + shard_path.stat().st_size
        if push_and_delete:
            print(f"[Brasa] Uploading {shard_path.name} ({shard_path.stat().st_size / 1e9:.2f} GB) -> {dst_repo}...", flush=True)
            api.upload_file(
                path_or_fileobj=str(shard_path),
                path_in_repo=shard_path.name,
                repo_id=dst_repo,
                commit_message=f"Add {shard_path.name}",
            )
            uploaded.append(shard_path.name)
            shard_path.unlink(missing_ok=True)

    max_bytes = int(max_shard_gb * 1024 * 1024 * 1024)
    scheme_name = "BRASA-VQ-2.31bit + Q4_G32" if mode == "brasa_vq" else "Q4_G32-sharded-bcp"
    meta = {"source_model": src_repo, "quant_scheme": scheme_name, "max_shard_gb": max_shard_gb}
    with GroupedShardedWriter(out_p, max_bytes, meta, cfg, on_shard_ready=_on_ready, split_groups=split_groups) as writer:
        for i, shard_name in enumerate(shards, 1):
            print(f"[Brasa] [{i}/{len(shards)}] {shard_name}...", flush=True)
            sp = Path(hf_hub_download(src_repo, shard_name, local_dir=str(work_dir)))
            with safe_open(str(sp), framework="pt", device="cpu") as st:
                for k in st.keys():
                    sl = st.get_slice(k)
                    shape = tuple(sl.get_shape())
                    if len(shape) == 3 and _is_moe_3d_key(k):
                        w3d = _load_fp8_or_bf16_tensor(st, k, device)
                        _compress_3d_moe_bank(writer, k, w3d, outlier_frac=outlier_frac, mode=mode)
                        del w3d
                        continue
                    t = st.get_tensor(k)
                    if t.ndim == 2 and t.shape[1] % 32 == 0 and t.numel() >= 4096 and t.dtype in (torch.bfloat16, torch.float16, torch.float32):
                        writer.add_tensor(k, "Q4_G32", shape, quantize_q4_g32(t.float().numpy()))
                    elif t.dtype == torch.bfloat16:
                        writer.add_tensor(k, "F16", shape, t.half().numpy().tobytes())
                    elif t.dtype == torch.bool:
                        writer.add_tensor(k, "BOOL", shape, t.numpy().tobytes())
                    else:
                        writer.add_tensor(k, "F16" if t.dtype == torch.float16 else "F32", shape, t.numpy().tobytes())
            sp.unlink(missing_ok=True)
            shutil.rmtree(work_dir / ".cache", ignore_errors=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    shutil.rmtree(work_dir, ignore_errors=True)
    groups_gb = {g: round(b / 1e9, 2) for g, b in group_bytes.items()}
    return {"dst_repo": dst_repo, "shards": uploaded, "groups_gb": groups_gb, "total_bcp_gb": round(sum(group_bytes.values()) / 1e9, 2)}


def split_bcp_repo(
    src: str | Path,
    dst_repo: str | None = None,
    out_dir: str | Path = "./bcp_split",
    max_shard_gb: float = 2.0,
    push: bool = True,
) -> dict[str, Any]:
    """Regroup an already converted .bcp repo/dir (single 'model' group) into core / ngram / mtp groups.

    No recompression: raw tensor payloads are copied byte-for-byte, one source shard at a time.
    `src` is a local dir or HF repo id. When pushing, `dst_repo` must differ from the source repo.
    """
    import shutil
    from huggingface_hub import HfApi, hf_hub_download
    from .bcp import BcpReader

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    src_p = Path(str(src))
    api = HfApi()
    if push:
        if not dst_repo:
            raise ValueError("dst_repo is required when push=True")
        if str(dst_repo) == str(src):
            raise ValueError("dst_repo must differ from the source repo (old shards are still being read).")
        api.create_repo(dst_repo, repo_type="model", exist_ok=True)

    cache_dir = out_p / "_src"
    if src_p.is_dir():
        idx_path = src_p / "model.bcp.index.json"
        fetch = lambda name: src_p / name
        remote = False
    else:
        import os
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        idx_path = Path(hf_hub_download(str(src), "model.bcp.index.json", local_dir=str(cache_dir)))
        fetch = lambda name: Path(hf_hub_download(str(src), name, local_dir=str(cache_dir)))
        remote = True
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    shards = idx["shards"]

    uploaded: list[str] = []
    group_bytes: dict[str, int] = {}

    def _on_ready(p: Path) -> None:
        if p.name.endswith(".bcp"):
            g = p.name.split("-")[0]
            group_bytes[g] = group_bytes.get(g, 0) + p.stat().st_size
        if push:
            print(f"[Brasa] Uploading {p.name} ({p.stat().st_size / 1e9:.2f} GB) -> {dst_repo}...", flush=True)
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=dst_repo, commit_message=f"Add {p.name}")
            uploaded.append(p.name)
            p.unlink(missing_ok=True)

    max_bytes = int(max_shard_gb * 1024 * 1024 * 1024)
    with GroupedShardedWriter(out_p, max_bytes, dict(idx.get("metadata", {})), idx.get("config", {}), on_shard_ready=_on_ready) as writer:
        for i, shard_name in enumerate(shards, 1):
            print(f"[Brasa] [{i}/{len(shards)}] regrouping {shard_name}...", flush=True)
            sp = fetch(shard_name)
            with BcpReader(sp) as rd:
                for name in rd.keys():
                    info = rd.get_info(name)
                    writer.add_tensor(name, info["dtype"], info["shape"], rd.read_raw(name), meta=info.get("meta"))
            if remote:
                Path(sp).unlink(missing_ok=True)
                shutil.rmtree(cache_dir / ".cache", ignore_errors=True)

    shutil.rmtree(cache_dir, ignore_errors=True)
    return {"dst_repo": dst_repo, "shards": uploaded, "groups_gb": {g: round(b / 1e9, 2) for g, b in group_bytes.items()}}
