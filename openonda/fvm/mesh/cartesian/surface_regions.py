# SPDX-License-Identifier: GPL-3.0-or-later
"""Patches of smooth regions and of box sides while a mesh is made."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import NamedTuple

import numpy as np

from ..data import MeshData
from ..triangulated_surface import SurfaceBounds
from .boundary_faces import patch_of_faces, sort_faces_by_patch
from .config import BoxPatches, STLSurface
from .feature_facets import SHARP_RIM_COSINE
from .surface import feature_regions


class SurfaceRegions(NamedTuple):
    """Smooth regions of the surfaces in a mesh.

    cfMesh keeps the edges between patches. Each region between sharp edges has
    therefore a patch of its own until the wall vertices are in their final
    places. The first region has the name of its surface.

    Attributes
    ----------
    patches : dict
        Patches of the regions of each surface, by the patch of the surface.
    labels : dict
        Region of each triangle of each surface, by the patch of the surface.
    triangles : dict
        Triangles in m of each region, by its patch.
    """

    patches: dict[str, tuple[str, ...]]
    labels: dict[str, np.ndarray]
    triangles: dict[str, np.ndarray]

    @classmethod
    def of(
        cls, surfaces: Sequence[STLSurface], bounds: SurfaceBounds, reserved: Collection[str]
    ) -> SurfaceRegions:
        """Find the regions of some surfaces in a box.

        A surface that is a box forms one region, because its walls keep their
        planes anyway. A region outside the box, such as the end cap of a body
        that crosses it, gets no wall and joins the first region of its surface.

        Raises
        ------
        ValueError
            If a region would have one of the ``reserved`` patch names.
        """
        regions = cls({}, {}, {})
        lower, upper = np.asarray(bounds[::2]), np.asarray(bounds[1::2])
        for surface in surfaces:
            corners = surface.triangles
            if surface.kind == "box":
                labels = np.zeros(len(corners), dtype=np.int64)
            else:
                labels = feature_regions(surface.surface_data, SHARP_RIM_COSINE)
            found = []
            for label in range(int(labels.max()) + 1):
                region = corners[labels == label]
                if np.all(region.max(axis=(0, 1)) > lower) and np.all(
                    region.min(axis=(0, 1)) < upper
                ):
                    found.append(label)
            found = found or [0]
            labels = np.searchsorted(found, np.where(np.isin(labels, found), labels, found[0]))
            others = [f"{surface.patch} region {i}" for i in range(1, len(found))]
            for name in others:
                if name in reserved:
                    raise ValueError(f"patch name {name!r} is reserved for a surface region")
            regions.patches[surface.patch] = (surface.patch, *others)
            regions.labels[surface.patch] = labels
            for label, name in enumerate(regions.patches[surface.patch]):
                regions.triangles[name] = corners[labels == label]
        return regions

    @property
    def merged_names(self) -> dict[str, str]:
        """Patch of the surface of each region, by the patch of the region."""
        return {name: patch for patch, names in self.patches.items() for name in names}


def split_side_patches(patches: BoxPatches) -> BoxPatches:
    """Return the patches of a box with different names for sides that share an edge.

    cfMesh keeps the edges between patches only, and would round off the edges of
    a box between sides of one patch.
    """
    names = patches.as_tuple()
    return BoxPatches(
        *(
            f"{name} side {'xyz'[side // 2]}" if name in names[: side - side % 2] else name
            for side, name in enumerate(names)
        )
    )


def merge_patches(mesh_data: MeshData, merged_names: Mapping[str, str]) -> None:
    """Join patches of a mesh in place, and sort the patches by name.

    ``merged_names`` holds the new name of each patch that is to be joined. A
    mesh without such patches is not changed.
    """
    old_names = [patch["name"] for patch in mesh_data["boundary"]]
    names = [merged_names.get(name, name) for name in old_names]
    if names != old_names:
        new_names, number = np.unique(names, return_inverse=True)
        sort_faces_by_patch(mesh_data, number[patch_of_faces(mesh_data)], new_names.tolist())
