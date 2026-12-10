"""Brasa-CPP: Next-Generation 2.3-bit BRASA-VQ (.bcp & 2GB-Sharded), CUDA __dp4a & OpenAI Server."""
from __future__ import annotations

from .bcp import BcpReader, BcpWriter, ShardedBcpWriter
from .engine import BrasaModel, BrasaResourceBudget, load
from .quantize import compress_model, split_bcp_repo, stream_convert_and_push, tensor_group
from .server import create_server, serve

__version__ = "1.5.0"
__all__ = [
    "BrasaModel",
    "BrasaResourceBudget",
    "BcpReader",
    "BcpWriter",
    "ShardedBcpWriter",
    "compress_model",
    "stream_convert_and_push",
    "split_bcp_repo",
    "tensor_group",
    "create_server",
    "load",
    "serve",
    "__version__",
]
