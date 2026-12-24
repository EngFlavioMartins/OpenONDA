"""One vorticity transfer on the lattice: arrays in, arrays out, no solver.

The particles of the remeshing region are spread on the lattice and blended with the FVM
strength of each lattice cube. Weak strengths are removed, the moments they carried are
restored, and the nodes that keep a strength become the new particles. Particles outside the
remeshing region are kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openonda.core.slip_slab_images import add_slab_images

from .fvm_budget import FVMBudget, fvm_budget
from .transfer_lattice import TransferLattice, scatter_m4_prime_to_lattice
from .vortex_moments import VortexMoments, strength_l1, vortex_moments
from .weak_strengths import remove_weak_node_strengths

_ON_NODE = 1.0e-5
"""Distance in spacings within which a kept particle lies on a node."""


@dataclass(frozen=True, kw_only=True)
class LatticeTransferResult:
    """Particles that one transfer puts on the nodes, the ones it keeps, and what it changed.

    Strengths are in m^3/s and in body axes; ``l1`` is a sum of strength magnitudes.

    Attributes
    ----------
    position, vortex_strength : numpy.ndarray
        Positions in m and strengths of the transferred particles, shape ``(N, 3)``.
    kept_rows : numpy.ndarray
        Rows of the input particles that stay as they are.
    remeshed_count : int
        Input particles in the remeshing region.
    merged_count : int
        Input particles outside it whose strength went to a transferred particle on their node.
    removed_node_count : int
        Nodes whose strength was removed as weak.
    removed_l1, removed_fraction : float
        Strength on these nodes, and its fraction of the strength on all nodes.
    dropped_particle_fraction : float
        Fraction of the particle strength lost on the fluid nodes of zero blending weight,
        which must keep it.
    excluded_fvm_l1 : float
        FVM strength of the lattice cubes deep in the solid, which no particle takes.
    relocated_shell_l1, dropped_shell_l1 : float
        Strength of the shell nodes that moved into the fluid, and that had no fluid node in
        reach.
    solid_particle_l1 : float
        Strength of the input particles inside walls, which are dropped.
    uncorrected_region_count, uncorrected_region_l1 : int, float
        Fluid regions that could not take the moment correction, and their strength.
    moments, uncorrected_moments : VortexMoments
        Moments that the transferred particles must hold, and those before the correction.
    reference_l1 : float
        Strength that the round-off of the moments is measured against.
    correction_fraction : float
        Strength changed by the moment correction over that on all nodes.
    budget : FVMBudget
        Strength of the transferred particles against the FVM vorticity.
    """

    position: np.ndarray
    vortex_strength: np.ndarray
    kept_rows: np.ndarray
    remeshed_count: int
    merged_count: int
    removed_node_count: int
    removed_l1: float
    removed_fraction: float
    dropped_particle_fraction: float
    excluded_fvm_l1: float
    relocated_shell_l1: float
    dropped_shell_l1: float
    solid_particle_l1: float
    uncorrected_region_count: int
    uncorrected_region_l1: float
    moments: VortexMoments
    uncorrected_moments: VortexMoments
    reference_l1: float
    correction_fraction: float
    budget: FVMBudget


def fraction_of(part: float, whole: float) -> float:
    """Return ``part / whole``, zero where there is nothing to take a fraction of."""
    return part / whole if whole > 0.0 else 0.0


def blend_lattice_strength(
    particle_strength: np.ndarray, fvm_strength: np.ndarray, blending_weight: np.ndarray
) -> np.ndarray:
    """Return ``Gamma_VPM + eta (Gamma_FVM - Gamma_VPM)`` on the nodes, in m^3/s.

    Nodes with a weight ``eta`` of one hold the FVM strength exactly, those with zero their
    particle strength, so the transfer keeps the FVM circulation of every part of the
    replacement region and all of the wake outside the transfer surface.

    Parameters
    ----------
    particle_strength, fvm_strength : numpy.ndarray
        Strengths in m^3/s of the particles spread on the nodes and of the FVM in the lattice
        cubes, shape ``(n, 3)``.
    blending_weight : numpy.ndarray
        Weight ``eta`` of each node.
    """
    strength = particle_strength + blending_weight[:, None] * (fvm_strength - particle_strength)
    replaced = blending_weight >= 1.0
    strength[replaced] = fvm_strength[replaced]
    return strength


def _check_between_slip_planes(
    position: np.ndarray, lattice: TransferLattice, position_dtype: np.dtype
) -> None:
    """Raise if a particle lies beyond a slip plane by more than storage round-off."""
    if lattice.slip_planes is None:
        return
    lower, upper = lattice.slip_planes
    round_off = 4.0 * float(np.finfo(position_dtype).eps) * max(abs(lower), abs(upper))
    margin = _ON_NODE * lattice.box.spacing + round_off
    if np.any((position[:, 2] < lower - margin) | (position[:, 2] > upper + margin)):
        raise RuntimeError("a particle of the vorticity transfer lies beyond a slip plane")


def _particle_strength_on_nodes(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    lattice: TransferLattice,
    position_dtype: np.dtype,
) -> np.ndarray:
    """Return the strength of the remeshed particles on the nodes, slab images included."""
    strength = scatter_m4_prime_to_lattice(
        position, vortex_strength, lattice, position_dtype=position_dtype
    )
    if lattice.slip_planes is not None:
        # The lattice holds the whole M4' support, so the deposits fix those of every image.
        box = lattice.box
        strength = add_slab_images(
            strength.reshape(*box.shape, 3), box.origin[2], box.spacing, lattice.slip_planes
        ).reshape(-1, 3)
    # Images of deposits beyond a slip plane can fall on the shell nodes of a wall.
    strength *= lattice.fluid_weight[:, None]
    return strength


def _dropped_particle_fraction(
    lattice: TransferLattice, particle_strength: np.ndarray, node_strength: np.ndarray
) -> float:
    """Return the fraction of the particle strength lost where the blending weight is zero."""
    nodes = (lattice.blending_weight == 0.0) & lattice.in_fluid
    lost = strength_l1(particle_strength[nodes] - node_strength[nodes])
    return fraction_of(lost, strength_l1(particle_strength[nodes]))


def _kept_particles_on_nodes(
    position: np.ndarray, kept: np.ndarray, lattice: TransferLattice, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the kept input particles that lie on a transferred node, and the rows they join.

    The M4' support reaches beyond the remeshing region, so a transferred particle can share
    its node with a kept one. ``kept`` is the mask of the kept particles and ``nodes`` holds
    the flat node of each transferred particle.
    """
    box = lattice.box
    margin = _ON_NODE * box.spacing
    last = box.positions(np.asarray(box.shape) - 1)
    near = np.all((position >= box.origin - margin) & (position <= last + margin), axis=1)
    rows = np.flatnonzero(kept & near)
    coordinates = box.coordinates(position[rows])
    nearest = np.rint(coordinates).astype(np.int64)
    on_node = np.max(np.abs(coordinates - nearest), axis=1, initial=0.0) <= _ON_NODE
    on_node &= box.contains(nearest)
    row_of_node = np.full(len(lattice.positions), -1)
    row_of_node[nodes] = np.arange(len(nodes))
    joined = row_of_node[box.flat(nearest[on_node])]
    return rows[on_node][joined >= 0], joined[joined >= 0]


def transfer_on_lattice(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    lattice: TransferLattice,
    fvm_strength: np.ndarray,
    *,
    in_solid: np.ndarray,
    position_dtype: np.dtype,
    replacement_threshold: float,
    surface_threshold: float,
) -> LatticeTransferResult:
    """Transfer the FVM vorticity to the particles near the lattice.

    Parameters
    ----------
    position, vortex_strength : numpy.ndarray
        Float64 particle positions in m and strengths in m^3/s in body coordinates, shape
        ``(N, 3)``.
    lattice : TransferLattice
        Transfer lattice.
    fvm_strength : numpy.ndarray
        FVM strength in m^3/s of each lattice cube, shape ``(n, 3)``.
    in_solid : numpy.ndarray
        Mask of the particles inside walls. They are dropped.
    position_dtype : numpy.dtype
        Precision in which the particle solver stores the positions.
    replacement_threshold, surface_threshold : float
        Strengths in m^3/s below which a node is removed where the blending weight is one, and
        where it is zero. There the particles evolve on their own, and the threshold of their
        diffusion step applies. It is linear in the weight between the two.

    Raises
    ------
    RuntimeError
        If a particle lies beyond a slip plane.
    """
    _check_between_slip_planes(position[~in_solid], lattice, position_dtype)
    region = lattice.remeshing_region_bounds
    remeshed = ~in_solid & np.all((position >= region[::2]) & (position <= region[1::2]), axis=1)
    kept = ~in_solid & ~remeshed
    particle_strength = _particle_strength_on_nodes(
        position[remeshed], vortex_strength[remeshed], lattice, position_dtype
    )
    # The Stokes integral over a cube that the wall cuts holds the vorticity of its fluid part.
    # The part of the wall sheet on the shell nodes moves into the fluid below.
    takes_fvm = (lattice.in_fluid | lattice.in_shell) & lattice.in_fvm_domain
    excluded_fvm_l1 = strength_l1(fvm_strength[~takes_fvm])
    fvm_strength = np.where(takes_fvm[:, None], fvm_strength, 0.0)
    node_strength = blend_lattice_strength(particle_strength, fvm_strength, lattice.blending_weight)
    dropped_fraction = _dropped_particle_fraction(lattice, particle_strength, node_strength)
    node_strength, relocated_shell_l1, dropped_shell_l1 = lattice.move_shell_strength(node_strength)

    threshold = (
        surface_threshold + (replacement_threshold - surface_threshold) * lattice.blending_weight
    )
    removal = remove_weak_node_strengths(lattice, node_strength, threshold)
    magnitude = np.linalg.norm(node_strength, axis=1)
    transferred = np.linalg.norm(removal.strength, axis=1) > 0.0
    removed = (magnitude > 0.0) & ~transferred
    node_l1 = float(magnitude[magnitude > 0.0].sum())
    removed_l1 = float(magnitude[removed].sum())

    nodes = np.flatnonzero(transferred)
    new_position = lattice.positions[nodes]
    uncorrected, new_strength = removal.strength[nodes], removal.corrected_strength[nodes]
    correction_l1 = strength_l1(new_strength - uncorrected)
    budget = fvm_budget(
        lattice, fvm_strength, np.where(transferred[:, None], removal.corrected_strength, 0.0)
    )

    merged, joined = _kept_particles_on_nodes(position, kept, lattice, nodes)
    merged_strength = vortex_strength[merged]
    merged_moments = vortex_moments(new_position[joined], merged_strength)
    np.add.at(new_strength, joined, merged_strength)
    kept[merged] = False
    return LatticeTransferResult(
        position=new_position,
        vortex_strength=new_strength,
        kept_rows=np.flatnonzero(kept),
        remeshed_count=int(np.count_nonzero(remeshed)),
        merged_count=len(merged),
        removed_node_count=int(np.count_nonzero(removed)),
        removed_l1=removed_l1,
        removed_fraction=fraction_of(removed_l1, node_l1),
        dropped_particle_fraction=dropped_fraction,
        excluded_fvm_l1=excluded_fvm_l1,
        relocated_shell_l1=relocated_shell_l1,
        dropped_shell_l1=dropped_shell_l1,
        solid_particle_l1=strength_l1(vortex_strength[in_solid]),
        uncorrected_region_count=removal.uncorrected_region_count,
        uncorrected_region_l1=removal.uncorrected_region_l1,
        moments=removal.moments + merged_moments,
        uncorrected_moments=vortex_moments(new_position, uncorrected) + merged_moments,
        reference_l1=node_l1 + strength_l1(merged_strength),
        correction_fraction=fraction_of(correction_l1, node_l1),
        budget=budget,
    )


__all__ = [
    "LatticeTransferResult",
    "blend_lattice_strength",
    "fraction_of",
    "transfer_on_lattice",
]
