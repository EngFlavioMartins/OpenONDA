"""A box of nodes of a uniform Cartesian lattice."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class LatticeBox:
    """Nodes of the lattice that one step uses: a box around the particles.

    A node is named by its three indices, arrays of shape ``(..., 3)``, or by its place in
    the flattened box.
    """

    origin: np.ndarray
    """Position in m of the first node. A diffusion step uses the f32 numbers of the device."""
    spacing: float
    """Node spacing in m."""
    shape: tuple[int, int, int]
    """Nodes per axis."""

    def indices(self, nodes: np.ndarray) -> np.ndarray:
        """Return the indices, shape (N, 3), of flat nodes."""
        return np.stack(np.unravel_index(nodes, self.shape), axis=1)

    def flat(self, indices: np.ndarray) -> np.ndarray:
        """Return the flat nodes at the given indices, all of them inside the box."""
        return np.ravel_multi_index(tuple(np.moveaxis(indices, -1, 0)), self.shape)

    def contains(self, indices: np.ndarray) -> np.ndarray:
        """Return whether the given indices name a node of the box."""
        return np.all((indices >= 0) & (indices < np.asarray(self.shape)), axis=-1)

    def positions(self, indices: np.ndarray) -> np.ndarray:
        """Return the f64 positions in m of the nodes at the given indices."""
        return self.origin + self.spacing * np.asarray(indices)

    def coordinates(self, positions: np.ndarray) -> np.ndarray:
        """Return positions in m as fractional node indices."""
        return (positions - self.origin) / self.spacing
