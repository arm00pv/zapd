"""
ZapD Python SDK — Universal Block-Parallel Speculative Decoder + ctxir 5-Strata IR (Native Blood).

Exports:
  - ZapDNative          : Zero-Unsafe C-ABI ctypes bridge into `zapd.dll` / `libzapd.so` / `libzapd.dylib`
  - ZapDSpecProposer    : Drop-in speculative proposer for vLLM V1 / SGLang Spec V2 / custom PyTorch loops
  - ZapDStdioClient     : Zero-TCP persistent NDJSON client for `zapd stdio` (~55 us/call RTT)
  - generate_lossless_hf: Universal PyTorch/HuggingFace 100% lossless decoder (CUDA/ROCm/XPU/MPS/CPU)
"""

from __future__ import annotations

__version__ = "1.3.0"

from .zapd_bridge import ZapDNative
from .zapd_engine_adapter import ZapDSpecProposer
from .zapd_stdio_client import ZapDStdioClient

try:
    from .zapd_hf_decoder import generate_lossless_hf
except ImportError:  # torch/transformers optional
    generate_lossless_hf = None  # type: ignore[assignment]

__all__ = [
    "__version__",
    "ZapDNative",
    "ZapDSpecProposer",
    "ZapDStdioClient",
    "generate_lossless_hf",
]
