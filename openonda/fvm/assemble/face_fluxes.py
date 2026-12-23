"""Face fluxes of the momentum equation, linear in the velocities of the two cells of a face."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..mesh.data import MeshData


@dataclass
class MomentumFaceFluxes:
    """Convective and viscous fluxes of the three velocity components.

    The flux of component ``i`` through a face, from its owner ``P`` to its
    neighbour ``N`` or out of the domain, is
    ``owner * u_P[i] + neighbour * u_N[i] + explicit[i]`` in m^4/s^2.

    Attributes
    ----------
    owner, neighbour : numpy.ndarray, shape (n_faces,)
        Implicit coefficients in m^3/s, shared by the three components.
        ``neighbour`` is zero on every boundary face without a paired cell.
    explicit : numpy.ndarray, shape (n_faces, 3)
        Part of the flux evaluated with the current velocity.
    component_diagonal : numpy.ndarray, shape (n_cells, 3), or None
        Implicit coefficients of boundary faces that differ between the
        components, summed over the faces of each cell.
    """

    owner: np.ndarray
    neighbour: np.ndarray
    explicit: np.ndarray
    n_cells: int
    component_diagonal: np.ndarray | None = None

    @classmethod
    def zeros(cls, mesh_data: MeshData) -> MomentumFaceFluxes:
        """Return zero fluxes on every face of a mesh."""
        n_faces = mesh_data["n_faces"]
        return cls(
            np.zeros(n_faces), np.zeros(n_faces), np.zeros((n_faces, 3)), mesh_data["n_cells"]
        )

    def add_component_diagonal(self, owners: np.ndarray, coefficients: np.ndarray) -> None:
        """Add ``(n_patch_faces, 3)`` implicit owner coefficients of one boundary patch."""
        if self.component_diagonal is None:
            self.component_diagonal = np.zeros((self.n_cells, 3))
        for component in range(3):
            self.component_diagonal[:, component] += np.bincount(
                owners, weights=coefficients[:, component], minlength=self.n_cells
            )
