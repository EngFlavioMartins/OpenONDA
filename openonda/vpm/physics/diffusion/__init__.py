"""Viscous-diffusion schemes for the VPM solver.

One module per scheme or responsibility:

- ``core_spreading.py``     Core Spreading Method (CSM), analytic Gaussian core growth.
- ``random_walk.py``        Random Walk Method (RWM).
- ``dvh.py``, ``gbd.py``    The DVH and GBD steps (``dvh_diffusion``, ``gbd_diffusion``).
- ``lattice.py``            The grids that both use: allocation, origin and host copies.
- ``kernels.py``            Remeshing, Laplacian and copies on the device.
- ``wall.py``               The solid body on the lattice, and the strength next to its wall.
- ``regeneration.py``       Choice of the nodes that become particles, and their fields.
- ``moment_correction.py``  Moment-preserving removal of weak nodes (GBD).
- ``solenoidal_projection.py``  Removal of the divergent part of the lattice field (GBD).

:class:`~openonda.vpm.physics.engine.PhysicsEngine` composes the first two and owns the
lattice; the dispatch of DVH and GBD from the time-step algorithm lives in
``core/evolution.py``.
"""

from .core_spreading import apply_core_spreading
from .random_walk import apply_random_walk

__all__ = [
    "apply_core_spreading",
    "apply_random_walk",
]
