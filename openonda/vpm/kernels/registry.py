"""Every radial vortex kernel the solver can run, by name.

Each kernel module defines its equations once, in a ``KernelDefinition``;
this registry is the only list of kernels. Configuration checks, induction
backends, diagnostics and slip-slab images all read it.
"""

from . import gaussian, high_order_gaussian, super_gaussian, winckelmans
from .definition import KernelDefinition

KERNELS: dict[str, KernelDefinition] = {
    definition.name: definition
    for definition in (
        gaussian.DEFINITION,
        high_order_gaussian.DEFINITION,
        super_gaussian.DEFINITION,
        winckelmans.DEFINITION,
    )
}


def kernel_definition(name: str) -> KernelDefinition:
    """Return the registered definition of a case-insensitive kernel name."""
    try:
        return KERNELS[str(name).lower()]
    except KeyError as exc:
        raise ValueError(
            f"unsupported vortex kernel {name!r}; registered kernels: {sorted(KERNELS)}"
        ) from exc


def kernel_names() -> frozenset[str]:
    """Names of every registered kernel."""
    return frozenset(KERNELS)


def treecode_kernel_names() -> tuple[str, ...]:
    """Names of the kernels with a treecode far-field expansion."""
    return tuple(name for name, kernel in KERNELS.items() if kernel.supports_treecode)
