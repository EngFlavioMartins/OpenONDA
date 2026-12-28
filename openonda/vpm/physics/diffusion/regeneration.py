"""Regeneration of particles from a diffused grid, shared by DVH and GBD.

After a scheme has diffused the vortex strength on the lattice, the nodes whose strength
magnitude reaches a threshold become the new particles. They take their labels and eddy
viscosity from the old particles at the nearest node.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import maximum_filter  # pyrefly: ignore[missing-module-attribute]

from openonda.core.lattice_box import LatticeBox
from openonda.core.nearest_lattice_node import nearest_marked_node
from openonda.core.slip_slab_images import physical_slab_share, plane_tolerance

if TYPE_CHECKING:
    from openonda.core.log_style import StepLog

    from ...particles.container import Particles

# Zone of a particle at a node that no old particle is nearest to
_BACKGROUND_ZONE = 3
# Node strength in m^3/s below which a grid counts as empty, and least threshold
_EMPTY_STRENGTH = 1e-30
_MIN_THRESHOLD = 1e-10

_REGENERATION_TITLES = {
    "GBD": "gaussian blob diffusion regeneration",
    "DVH": "discrete vortex heat method regeneration",
}


@dataclass(frozen=True, eq=False)
class NearestNodeMapping:
    """Nearest lattice node of every particle, by which nodes take the fields of particles."""

    shape: tuple[int, int, int]
    """Nodes per axis."""
    inside: np.ndarray
    """Flags of the particles whose nearest node belongs to the lattice."""
    node: np.ndarray
    """Flat nearest node of each of those particles."""
    weight: np.ndarray
    """Their weight in m^3/s, the sum of the absolute strength components."""

    @cached_property
    def _node_weight(self) -> np.ndarray:
        """Total weight of the particles nearest to each node, flat."""
        return np.bincount(self.node, weights=self.weight, minlength=int(np.prod(self.shape)))

    @cached_property
    def _nearest_populated(self) -> np.ndarray:
        """Flat index of the nearest node with a positive weight, for every node, flat."""
        return nearest_marked_node((self._node_weight > 0.0).reshape(self.shape)).ravel()

    def nodes_near_particles(self, reach: int) -> np.ndarray:
        """Flag the nodes at most ``reach`` nodes per axis from one with a positive weight."""
        populated = (self._node_weight > 0.0).reshape(self.shape)
        near = np.zeros(self.shape, dtype=bool)
        occupied = np.nonzero(populated)
        if len(occupied[0]):
            region = tuple(
                slice(max(int(index.min()) - reach, 0), int(index.max()) + reach + 1)
                for index in occupied
            )
            local = populated[region].view(np.uint8)
            near[region] = maximum_filter(local, size=2 * reach + 1, mode="constant") > 0
        return near

    def labels(
        self, particle_labels: np.ndarray, default: int, needed: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the label of every node: that of the particles with the largest total weight.

        Parameters
        ----------
        particle_labels : numpy.ndarray
            Integer label of every particle.
        default : int
            Label of a node without particles.
        needed : numpy.ndarray or None, default=None
            Flags of the nodes that take the label of the nearest populated node when they
            have no particles themselves.
        """
        labels = np.full(self.shape, default, dtype=np.int32)
        flat = labels.reshape(-1)
        own = particle_labels[self.inside]
        if len(own) == 0:
            return labels
        if np.all(own == own[0]):
            flat[self.node] = own[0]
            if needed is not None:
                labels[needed] = own[0]
            return labels
        largest = np.zeros(len(flat))
        for label in np.unique(own):
            chosen = own == label
            weight = np.bincount(
                self.node[chosen], weights=self.weight[chosen], minlength=len(flat)
            )
            heavier = weight > largest
            flat[heavier] = label
            largest[heavier] = weight[heavier]
        if needed is not None and np.any(largest > 0.0):
            empty = np.flatnonzero(needed.reshape(-1) & (largest == 0.0))
            flat[empty] = flat[self._nearest_populated[empty]]
        return labels

    def mean(self, particle_values: np.ndarray, needed: np.ndarray | None = None) -> np.ndarray:
        """Return the weighted mean of a particle value at every node, f32.

        A node without particles takes the value of the nearest populated node, so variable
        diffusion meets no node without viscosity.

        Parameters
        ----------
        particle_values : numpy.ndarray
            Value of every particle.
        needed : numpy.ndarray or None, default=None
            Flags of the nodes whose value is used; the others may hold any populated value.
        """
        mean = np.zeros(self.shape, dtype=np.float32)
        values = particle_values[self.inside].astype(np.float64)
        if not np.any(self.weight > 0.0):
            return mean
        if np.all(values == values[0]):
            mean.fill(values[0])
            return mean
        populated = self._node_weight > 0.0
        total = np.bincount(self.node, weights=self.weight * values, minlength=mean.size)
        flat = mean.reshape(-1)
        flat[populated] = total[populated] / self._node_weight[populated]
        if needed is None:
            return flat[self._nearest_populated].reshape(self.shape)
        empty = np.flatnonzero(needed.reshape(-1) & ~populated)
        filled = flat[self._nearest_populated[empty]]
        flat[~populated] = flat[populated].min()
        flat[empty] = filled
        return mean


def nearest_node_mapping(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    origin: np.ndarray,
    spacing: float,
    nx: int,
    ny: int,
    nz: int,
) -> NearestNodeMapping:
    """Return the nearest node of every particle on a lattice of ``nx`` x ``ny`` x ``nz`` nodes.

    ``position``, ``origin`` and ``spacing`` are in m and ``vortex_strength`` in m^3/s.
    """
    box = LatticeBox(np.asarray(origin), float(spacing), (nx, ny, nz))
    indices = np.rint(box.coordinates(np.asarray(position))).astype(np.intp)
    inside = box.contains(indices)
    weight = np.abs(np.asarray(vortex_strength)[inside]).sum(axis=1)
    return NearestNodeMapping(box.shape, inside, box.flat(indices[inside]), weight)


@dataclass(frozen=True)
class DiffusionSources:
    """Host copies of the particle fields that a grid diffusion step reads."""

    position: np.ndarray
    vortex_strength: np.ndarray
    zone_id: np.ndarray
    group_id: np.ndarray
    eddy_viscosity: np.ndarray

    @classmethod
    def read(
        cls, particles: Particles, slab: tuple[float, float] | None, scheme: str
    ) -> DiffusionSources:
        """Copy the fields of the particles; reject one outside the slab."""
        sources = cls(
            position=particles.position_cpu(),
            vortex_strength=particles.vortex_strength_cpu(),
            zone_id=particles.zone_id_cpu(),
            group_id=particles.group_id_cpu(),
            eddy_viscosity=particles.eddy_viscosity_cpu(),
        )
        if slab is not None:
            tolerance = plane_tolerance(slab)
            z = sources.position[:, 2].astype(np.float64)
            if np.any((z < slab[0] - tolerance) | (z > slab[1] + tolerance)):
                raise RuntimeError(f"{scheme} received a physical particle outside the slip slab")
        return sources

    def nearest_nodes(self, box: LatticeBox) -> NearestNodeMapping:
        """Return the nearest node of every particle in the active box."""
        return nearest_node_mapping(
            self.position, self.vortex_strength, box.origin, box.spacing, *box.shape
        )


@dataclass
class RegeneratedNodes:
    """The nodes that become the new particles, and the grids they take their fields from."""

    box: LatticeBox
    slab: tuple[float, float] | None
    nodes: np.ndarray
    """Flat nodes that become particles."""
    strength: np.ndarray
    """Strength in m^3/s of every node of the box, shape (nx, ny, nz, 3)."""
    magnitude: np.ndarray
    threshold: float
    """Least magnitude in m^3/s of a retained node."""
    zone_id: np.ndarray
    group_id: np.ndarray
    eddy_viscosity: np.ndarray

    def particle_fields(
        self, kinematic_viscosity: float, core_radius: float
    ) -> dict[str, np.ndarray]:
        """Return the fields of the new particles, all with one viscosity and core radius."""
        count = len(self.nodes)
        indices = self.box.indices(self.nodes)
        volume = np.full(count, self.box.spacing**3, dtype=np.float32)
        if self.slab is not None:
            # A node on a slip plane keeps half its cell inside the slab
            volume *= slab_share(self.box, self.slab)[indices[:, 2]].astype(np.float32)
        return {
            "position": self.box.positions(indices).astype(np.float32),
            "vortex_strength": self.strength.reshape(-1, 3)[self.nodes],
            "velocity": np.zeros((count, 3), dtype=np.float32),
            "particle_volume": volume,
            "core_radius": np.full(count, core_radius, dtype=np.float32),
            "kinematic_viscosity": np.full(count, kinematic_viscosity, dtype=np.float32),
            "eddy_viscosity": self.eddy_viscosity.reshape(-1)[self.nodes],
            "zone_id": self.zone_id.reshape(-1)[self.nodes],
            "group_id": self.group_id.reshape(-1)[self.nodes],
        }


def slab_share(box: LatticeBox, slab: tuple[float, float]) -> np.ndarray:
    """Return the share of each z node of the box that lies between the slip planes."""
    return physical_slab_share(box.shape[2], float(box.origin[2]), box.spacing, slab)


def select_regenerated_nodes(
    sources: DiffusionSources,
    mapping: NearestNodeMapping,
    strength: np.ndarray,
    box: LatticeBox,
    slab: tuple[float, float] | None,
    *,
    scheme: str,
    threshold: float,
    threshold_mode: str,
    capacity: int,
    logger: StepLog,
) -> RegeneratedNodes | None:
    """Return the nodes of a diffused grid that become particles, or None when none does.

    Parameters
    ----------
    sources : DiffusionSources
        Fields of the old particles.
    mapping : NearestNodeMapping
        Their nearest nodes.
    strength : numpy.ndarray
        Diffused strength in m^3/s, shape (nx, ny, nz, 3). With slip planes it is reduced here
        to the share between them.
    box : LatticeBox
        Nodes of the grid.
    slab : tuple[float, float] or None
        z of the slip planes in m.
    scheme : {"GBD", "DVH"}
        Name of the scheme in the log.
    threshold, threshold_mode
        Removal of weak nodes, see :func:`regeneration_threshold`.
    capacity : int
        Largest number of particles.
    logger : StepLog
        Step log of the solver.
    """
    if slab is not None:
        strength *= slab_share(box, slab)[None, None, :, None]
    magnitude = np.linalg.norm(strength, axis=-1)
    if magnitude.max() < _EMPTY_STRENGTH:
        logger.warning(
            f"{scheme} skipped: the scattered grid is empty; particle state is unchanged"
        )
        return None
    least = regeneration_threshold(magnitude, threshold, threshold_mode)
    nodes = np.flatnonzero(magnitude >= least)
    if len(nodes) == 0:
        logger.warning(
            f"{scheme} skipped: no grid nodes reach the strength threshold "
            f"{least:.2e} m^3/s; particle state is unchanged"
        )
        return None
    retained = magnitude.reshape(-1)[nodes].sum(dtype=np.float64) / magnitude.sum(dtype=np.float64)
    logger.section(
        _REGENERATION_TITLES[scheme],
        ("threshold", f"{least:.3e}"),
        ("nodes retained", f"{len(nodes):,}"),
        ("strength fraction retained", f"{retained:.6f}"),
    )
    if len(nodes) > capacity:
        raise RuntimeError(
            f"{scheme} regeneration needs {len(nodes)} particles, exceeding "
            f"max_n_particles={capacity}; increase the declared particle capacity"
        )
    nonzero = magnitude > 0.0
    return RegeneratedNodes(
        box=box,
        slab=slab,
        nodes=nodes,
        strength=strength,
        magnitude=magnitude,
        threshold=least,
        zone_id=mapping.labels(sources.zone_id, _BACKGROUND_ZONE),
        group_id=mapping.labels(sources.group_id, 0, nonzero),
        eddy_viscosity=mapping.mean(sources.eddy_viscosity, nonzero),
    )


def regeneration_threshold(magnitude: np.ndarray, threshold: float, mode: str) -> float:
    """Return the least strength magnitude in m^3/s of a node that becomes a particle.

    ``threshold`` is that magnitude itself with the mode ``"absolute"``, its ratio to the
    largest one with ``"relative_max"``, and the share of the total strength that the removed
    nodes may hold with ``"budget"``.
    """
    if mode == "budget":
        total = float(magnitude.sum(dtype=np.float64))
        if total <= _EMPTY_STRENGTH:
            return _MIN_THRESHOLD
        # The f32 sum of many weak nodes would lose more than the budget to rounding
        descending = -np.sort(-magnitude, axis=None)
        cumulative = np.cumsum(descending, dtype=np.float64)
        last = min(np.searchsorted(cumulative, (1.0 - threshold) * total), len(descending) - 1)
        least = float(descending[last])
    elif mode == "relative_max":
        least = threshold * float(magnitude.max())
    elif mode == "absolute":
        least = threshold
    else:
        raise ValueError(
            f"Unknown regen_threshold_mode: {mode!r}. Must be "
            "'budget', 'relative_max', or 'absolute'."
        )
    return max(least, _MIN_THRESHOLD)
