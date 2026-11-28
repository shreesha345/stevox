"""Gemma 4 E2B runtime for an 8 GB GPU: int4 weights, custom CUDA kernels, CUDA-graph decoder."""
from .engine import Engine

__all__ = ["Engine"]
