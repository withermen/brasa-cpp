"""Brasa-CPP: Next-Generation 2.3-bit BRASA-VQ (.bcp & 2GB-Sharded), CUDA __dp4a & OpenAI Server."""
from __future__ import annotations

from .bcp import BcpReader, BcpWriter, ShardedBcpWriter
from .engine import BrasaModel, load
from .quantize import compress_model, stream_convert_and_push
from .server import create_server, serve

__version__ = "1.3.0"
__all__ = [
    "BrasaModel",
    "BcpReader",
    "BcpWriter",
    "ShardedBcpWriter",
    "compress_model",
    "stream_convert_and_push",
    "create_server",
    "load",
    "serve",
    "__version__",
]
