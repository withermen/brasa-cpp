"""Brasa-CPP CLI (`brasa convert`, `brasa info`, `brasa bench`, `brasa serve`)."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .engine import load
from .quantize import compress_model
from .server import serve


def main() -> None:
    parser = argparse.ArgumentParser(prog="brasa", description="Brasa-CPP (.bcp) 2.3-bit MoE Compression & CUDA Runtime")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Compress a Hugging Face safetensors model into .bcp")
    p_conv.add_argument("source", help="Local model dir or Hugging Face repo ID")
    p_conv.add_argument("-o", "--out", required=True, help="Output .bcp file path")
    p_conv.add_argument("--outlier-frac", type=float, default=0.0025, help="Salient outlier fraction (default: 0.0025)")
    p_conv.add_argument("--cpu", action="store_true", help="Force CPU compression")

    p_info = sub.add_parser("info", help="Inspect a .bcp compressed model")
    p_info.add_argument("bcp_path", help="Path to .bcp file or HF repo ID")

    p_bench = sub.add_parser("bench", help="Benchmark resident CUDA __dp4a vs legacy matvec on a .bcp file")
    p_bench.add_argument("bcp_path", help="Path to .bcp file")

    p_srv = sub.add_parser("serve", help="Start an OpenAI-compatible API server (/v1/chat/completions)")
    p_srv.add_argument("model", help="Path to .bcp file, Fuego model dir, or HF repo ID")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_srv.add_argument("--model-name", default=None, help="Served model ID")

    args = parser.parse_args()
    if args.cmd == "convert":
        stats = compress_model(args.source, args.out, outlier_frac=args.outlier_frac, use_gpu=not args.cpu)
        print(json.dumps(stats, indent=2))
    elif args.cmd == "info":
        m = load(args.bcp_path)
        print(json.dumps(m.info(), indent=2))
        m.close()
    elif args.cmd == "bench":
        m = load(args.bcp_path)
        info = m.info()
        print("Device:", info["device"])
        q4_keys = [k for k in m.reader.keys() if m.reader.get_info(k)["dtype"] == "Q4_G32"]
        if q4_keys:
            k = q4_keys[0]
            shape = m.reader.get_info(k)["shape"]
            x = np.random.randn(shape[1]).astype(np.float32)
            _ = m.matvec_q4(k, x, use_dp4a_cache=True)  # warmup + upload to VRAM
            t0 = time.perf_counter()
            for _ in range(20):
                y = m.matvec_q4(k, x, use_dp4a_cache=True)
            dt = (time.perf_counter() - t0) * 1000.0 / 20.0
            print(f"Resident __dp4a Q4_G32 matvec {k} {shape}: {dt:.3f} ms/call (norm={np.linalg.norm(y):.4f})")
        m.close()
    elif args.cmd == "serve":
        serve(args.model, host=args.host, port=args.port, model_name=args.model_name)


if __name__ == "__main__":
    main()
