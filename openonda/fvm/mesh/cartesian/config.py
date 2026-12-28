# SPDX-License-Identifier: GPL-3.0-or-later
"""Box, surfaces and refinements for the Cartesian mesher."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import TypeAlias

import numpy as np

from ..triangulated_surface import SurfaceBounds, TriangulatedSurface
from .surface import load_surface

Bounds: TypeAlias = SurfaceBounds


def positive_size(value: float, name: str) -> float:
    """Return ``value`` as a float, or raise ``ValueError`` if it is not finite and positive."""
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _nonempty(value: str, name: str) -> str:
    """Return a name without surrounding blanks, or raise ``ValueError`` if nothing is left."""
    value = str(value).strip()
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _bounds(value: Bounds, name: str) -> Bounds:
    """Return bounds as floats, or raise ``ValueError`` if they do not describe a box."""
    if len(value) != 6:
        raise ValueError(f"{name} must contain six coordinates")
    result = tuple(float(coordinate) for coordinate in value)
    if not all(math.isfinite(coordinate) for coordinate in result):
        raise ValueError(f"{name} must contain only finite coordinates")
    if not all(result[2 * axis] < result[2 * axis + 1] for axis in range(3)):
        raise ValueError(f"{name} must have positive extent along every axis")
    return result


@dataclass(frozen=True, slots=True)
class BoxPatches:
    """Patch names of the six sides of a box.

    Several sides can have the same name. The names do not set a boundary condition.

    Parameters
    ----------
    xmin, xmax, ymin, ymax, zmin, zmax : str
        Patch of each side.
    coupling : tuple of str, default=()
        Patches at which the FVM is coupled to the VPM. Their sides, and with a
        coupling patch also the other sides that no surface crosses, are plane
        and have rectangular cells (see
        :class:`~openonda.fvm.mesh.cartesian.mesher.CartesianMesher`).

    Examples
    --------
    >>> BoxPatches.coupled("numericalBoundary").coupling
    ('numericalBoundary',)
    """

    xmin: str
    xmax: str
    ymin: str
    ymax: str
    zmin: str
    zmax: str
    coupling: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
            object.__setattr__(self, name, _nonempty(getattr(self, name), f"patches.{name}"))
        if isinstance(self.coupling, str):
            raise TypeError("patches.coupling must be a tuple of patch names, not one string")
        coupling = tuple(_nonempty(name, "patches.coupling") for name in self.coupling)
        if len(set(coupling)) != len(coupling):
            raise ValueError("patches.coupling contains a duplicate patch name")
        unknown = sorted(set(coupling) - set(self.as_tuple()))
        if unknown:
            raise ValueError(f"patches.coupling names no box face: {unknown}")
        object.__setattr__(self, "coupling", coupling)

    @classmethod
    def coupled(cls, name: str = "numericalBoundary") -> BoxPatches:
        """Return six sides of one patch at which the FVM is coupled to the VPM."""
        return cls(name, name, name, name, name, name, coupling=(name,))

    def as_tuple(self) -> tuple[str, str, str, str, str, str]:
        """Return the names in the order xmin, xmax, ymin, ymax, zmin, zmax."""
        return (self.xmin, self.xmax, self.ymin, self.ymax, self.zmin, self.zmax)

    def coupling_sides(self) -> tuple[int, ...]:
        """Return the numbers of the coupled sides, from 0 for ``xmin`` to 5 for ``zmax``."""
        return tuple(side for side, name in enumerate(self.as_tuple()) if name in self.coupling)


@dataclass(frozen=True, slots=True)
class BoxDomain:
    """Box that bounds a mesh.

    Parameters
    ----------
    bounds : tuple of float
        Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m.
    patches : BoxPatches
        Patches of its sides.
    """

    bounds: Bounds
    patches: BoxPatches

    def __post_init__(self) -> None:
        object.__setattr__(self, "bounds", _bounds(self.bounds, "bounds"))
        if not isinstance(self.patches, BoxPatches):
            raise TypeError("patches must be a BoxPatches instance")


@dataclass(frozen=True, slots=True)
class STLSurface:
    """Closed surface of a body, read from an STL file.

    The file is read and checked when the object is made.

    Parameters
    ----------
    path : str or pathlib.Path
        STL file with coordinates in m.
    patch : str
        Patch of the faces on the surface.

    Raises
    ------
    ValueError
        If the surface is not watertight, or its triangles are not oriented alike.
    """

    path: Path | str
    patch: str
    _surface: TriangulatedSurface = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        resolved_path = Path(self.path).expanduser().resolve()
        object.__setattr__(self, "path", resolved_path)
        object.__setattr__(self, "patch", _nonempty(self.patch, "patch"))
        object.__setattr__(self, "_surface", load_surface(resolved_path))

    @property
    def triangles(self) -> np.ndarray:
        """Read-only corners of the triangles in m, shape ``(n, 3, 3)``."""
        return self._surface.triangles

    @property
    def surface_data(self) -> TriangulatedSurface:
        """The surface itself."""
        return self._surface

    @property
    def bounds(self) -> Bounds:
        """Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` of the surface in m."""
        return self._surface.bounds

    @property
    def sha256(self) -> str:
        """SHA-256 digest of the STL file."""
        return self._surface.sha256

    @property
    def kind(self) -> str:
        """Shape of the surface; ``"box"`` for a box along the axes."""
        return self._surface.kind


@dataclass(frozen=True, slots=True)
class PatchRefinement:
    """Largest cell size at one patch.

    The cells have the largest size ``background / 2**level`` that does not
    exceed ``cell_size``. With ``CartesianMesher(cell_size_anchor=...)`` they
    have exactly ``cell_size``. Only the cells that touch the patch are refined
    by default, and the 2:1 transition then doubles their size within a few
    cells of the wall.

    Parameters
    ----------
    patch : str
        Patch of a surface or of a side of the box.
    cell_size : float
        Largest cell size in m.
    thickness : float, default=0
        Distance in m from the patch over which the cells keep this size, so that
        a boundary layer of this thickness holds ``thickness / cell_size`` cells.
        A cell is refined if its box, grown by this distance, touches the patch.
    """

    patch: str
    cell_size: float
    thickness: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "patch", _nonempty(self.patch, "patch"))
        object.__setattr__(self, "cell_size", positive_size(self.cell_size, "cell_size"))
        thickness = float(self.thickness)
        if not math.isfinite(thickness) or thickness < 0.0:
            raise ValueError("thickness must be finite and non-negative")
        object.__setattr__(self, "thickness", thickness)


@dataclass(frozen=True, slots=True)
class BoxRefinement:
    """Largest cell size in a box.

    As in cfMesh, the cells have the largest size ``background / 2**level`` that
    is smaller than ``cell_size``, so that a request for exactly such a size
    halves it. With ``CartesianMesher(cell_size_anchor=...)`` the cells have
    exactly ``cell_size``. Cells that the box only cuts are refined too, and the
    smallest of several requests counts.

    Parameters
    ----------
    name : str
        Name of the box in the reports.
    bounds : tuple of float
        Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m.
    cell_size : float
        Largest cell size in m.
    """

    name: str
    bounds: Bounds
    cell_size: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _nonempty(self.name, "name"))
        object.__setattr__(self, "bounds", _bounds(self.bounds, f"{self.name}.bounds"))
        size = positive_size(self.cell_size, f"{self.name}.cell_size")
        object.__setattr__(self, "cell_size", size)


__all__ = [
    "Bounds",
    "BoxDomain",
    "BoxPatches",
    "BoxRefinement",
    "PatchRefinement",
    "STLSurface",
]
