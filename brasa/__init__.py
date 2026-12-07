"""Brasa-CPP: Next-Generation 2.3-bit BRASA-VQ (.bcp) Compression, CUDA __dp4a & OpenAI Server."""
from __future__ import annotations

from .bcp import BcpReader, BcpWriter
from .engine import BrasaModel, load
from .quantize import compress_model
from .server import create_server, serve

__version__ = "1.2.1"
__all__ = ["BrasaModel", "BcpReader", "BcpWriter", "compress_model", "create_server", "load", "serve", "__version__"]
