"""Gaussian mesh evaluation of the slab images, on the CPU or with CuPy.

``SlipSlabInduction`` selects the parts it needs, and importing this package does not import
CuPy. It does locate a system CUDA 12 toolkit, which must happen before CuPy is imported.
"""

from importlib import import_module

from .availability import use_system_cuda_toolkit

use_system_cuda_toolkit()


_MODULE_OF = {
    "GaussianImageFields": ".fields",
    "GaussianMeshParameters": ".parameters",
    "GaussianSlabSettings": ".session",
}


def __getattr__(name: str) -> type:
    """Import a public name from its module on first use."""
    if name not in _MODULE_OF:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_MODULE_OF[name], __name__), name)


__all__ = ["GaussianImageFields", "GaussianMeshParameters", "GaussianSlabSettings"]
