"""How well a particle cloud represents a divergence-free vorticity field.

The invariants of a run can stay constant while its particles no longer resolve the flow. The
numbers of :func:`particle_resolution_metrics` measure the resolution itself; all grow as it is
lost.

``mean_overlap_ratio``, ``max_overlap_ratio``
    Distance ``h`` to the nearest neighbours over the core radius ``sigma``. The sum over the
    particles converges to the vorticity only while the cores overlap, ``h < sigma``. Stretching
    pulls them apart.

``vorticity_divergence_error``
    ``|div omega| / |grad omega|``, averaged with the weight ``|omega|``. The vorticity of a flow
    has no divergence; that of the particles has some, which stretching amplifies until the
    calculation diverges (Cottet & Koumoutsakos 2000).

``vortex_strength_misalignment_degrees``
    Angle between the strength of a particle and the vorticity at its center, averaged with the
    weight ``|Gamma|``. The two are parallel in a resolved field.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from openonda.core.slip_slab_images import slab_image_particles

__all__ = ["particle_resolution_metrics"]

# Core radii after which a Gaussian blob is below the round-off of single precision.
_SUPPORT_SIGMAS = 4.0
# Nearest neighbours of a node of a cubic lattice, whose mean distance is its spacing.
_NEIGHBOURS = 6
# Particles at which the metrics are evaluated.
_MAX_PROBES = 512

_METRICS = (
    "mean_core_radius",
    "mean_overlap_ratio",
    "max_overlap_ratio",
    "vorticity_divergence_error",
    "vortex_strength_misalignment_degrees",
)


def _neighbour_tree(position: np.ndarray) -> cKDTree:
    """Return a tree of the positions.

    A compacted tree of a regular lattice can write beyond its memory in SciPy; the queries give
    the same result without compaction.
    """
    return cKDTree(position, compact_nodes=False)


def _merge_coincident(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    vorticity: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Add up the strengths of particles of the same center and core radius.

    Particle groups can place several particles at one node, which does not improve the
    resolution. The last array sorts the particles by position.
    """
    blobs, first, inverse = np.unique(
        np.column_stack((position, core_radius)), axis=0, return_index=True, return_inverse=True
    )
    if len(blobs) == len(position):
        return position, vortex_strength, core_radius, vorticity, first
    combined = np.zeros((len(blobs), 3))
    np.add.at(combined, inverse, vortex_strength)
    if vorticity is not None:
        vorticity = np.asarray(vorticity)[first]
    order = np.arange(len(blobs), dtype=np.intp)
    return blobs[:, :3], combined, blobs[:, 3], vorticity, order


def _vorticity_and_divergence(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    tree: cKDTree,
    probes: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return the vorticity in 1/s at the probes and the mean relative divergence.

    The gradient of ``sum_j Gamma_j zeta_j`` is ``d omega_b / d x_a = sum_j Gamma_jb (-2 (x -
    x_j)_a / sigma_j^2) zeta_j``. The divergence is its trace.
    """
    support_radius = _SUPPORT_SIGMAS * float(core_radius.max())
    divergence, gradient_norm = np.zeros(len(probes)), np.zeros(len(probes))
    vorticity = np.zeros((len(probes), 3))
    for row, probe in enumerate(probes):
        near = np.asarray(tree.query_ball_point(position[probe], support_radius), dtype=np.intp)
        separation = position[probe] - position[near]
        sigma = core_radius[near]
        distance_sq = np.einsum("ka,ka->k", separation, separation)
        zeta = np.pi**-1.5 * np.exp(-distance_sq / sigma**2) / sigma**3
        vorticity[row] = zeta @ vortex_strength[near]
        gradient = np.einsum(
            "k,ka,kb->ab", -2.0 * zeta / sigma**2, separation, vortex_strength[near]
        )
        divergence[row] = np.trace(gradient)
        gradient_norm[row] = np.sqrt(np.einsum("ab,ab->", gradient, gradient))

    ratio = np.abs(divergence) / np.maximum(gradient_norm, np.finfo(float).tiny)
    magnitude = np.linalg.norm(vorticity, axis=1)
    total = magnitude.sum()
    if not np.isfinite(total) or total <= 0.0:
        return vorticity, float("nan")
    return vorticity, float(ratio @ (magnitude / total))


def _mean_angle(vortex_strength: np.ndarray, vorticity: np.ndarray) -> float:
    """Return the mean angle in degrees between strength and vorticity, weighted by strength."""
    weight = np.linalg.norm(vortex_strength, axis=1)
    norm = weight * np.linalg.norm(vorticity, axis=1)
    usable = norm > np.finfo(float).tiny
    if not usable.any() or not weight[usable].sum() > 0.0:
        return float("nan")
    cosine = np.einsum("ka,ka->k", vortex_strength[usable], vorticity[usable]) / norm[usable]
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return float(angle @ (weight[usable] / weight[usable].sum()))


def particle_resolution_metrics(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    vorticity: np.ndarray | None = None,
    *,
    sample_all: bool = False,
    slip_slab: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Return the resolution metrics of a particle cloud.

    Parameters
    ----------
    position, vortex_strength : ndarray, shape (N, 3)
        Particle centers in m and strengths in m^3/s.
    core_radius : ndarray, shape (N,)
        Core radii in m.
    vorticity : ndarray, shape (N, 3), or None
        Vorticity in 1/s at the centers. By default the sum over the Gaussian blobs nearby.
    sample_all : bool, default=False
        Evaluate the metrics at every particle instead of at 512 of them.
    slip_slab : tuple[float, float] or None
        Free-slip planes ``(z_min, z_max)`` in m, whose images count as neighbours.

    Returns
    -------
    dict[str, float]
        ``mean_core_radius`` in m and the metrics that the module describes. A metric that the
        cloud does not allow, such as those of fewer than seven particles, is NaN.
    """
    metrics = dict.fromkeys(_METRICS, float("nan"))
    position = np.ascontiguousarray(position, dtype=np.float64)
    vortex_strength = np.ascontiguousarray(vortex_strength, dtype=np.float64)
    core_radius = np.ascontiguousarray(core_radius, dtype=np.float64)
    if (
        len(position) <= _NEIGHBOURS
        or not np.isfinite(position).all()
        or not np.isfinite(core_radius).all()
        or core_radius.max() <= 0.0
    ):
        return metrics
    position, vortex_strength, core_radius, vorticity, order = _merge_coincident(
        position, vortex_strength, core_radius, vorticity
    )
    count = len(position)
    if count <= _NEIGHBOURS:
        return metrics
    mean_core_radius = float(core_radius.mean())
    if slip_slab is not None:
        # The images follow the particles, so the indices of the particles stay the same
        image_position, image_strength, owner = slab_image_particles(
            position, vortex_strength, slip_slab, _SUPPORT_SIGMAS * float(core_radius.max())
        )
        position = np.concatenate((position, image_position))
        vortex_strength = np.concatenate((vortex_strength, image_strength))
        core_radius = np.concatenate((core_radius, core_radius[owner]))

    tree = _neighbour_tree(position)
    if sample_all or count <= _MAX_PROBES:
        probes = np.arange(count, dtype=np.intp)
    else:
        probes = order[np.linspace(0, count - 1, _MAX_PROBES, dtype=np.intp)]
    # Blobs of different radii at one point are no neighbours of each other
    distinct = np.unique(position, axis=0)
    if len(distinct) <= _NEIGHBOURS:
        return metrics
    spacing_tree = tree if len(distinct) == len(position) else _neighbour_tree(distinct)
    distances, _ = spacing_tree.query(position[probes], k=_NEIGHBOURS + 1, workers=-1)
    overlap = distances[:, 1:].mean(axis=1) / np.maximum(core_radius[probes], np.finfo(float).tiny)

    probe_vorticity, divergence = _vorticity_and_divergence(
        position, vortex_strength, core_radius, tree, probes
    )
    if vorticity is not None:
        probe_vorticity = np.asarray(vorticity, dtype=np.float64)[probes]
    metrics["mean_core_radius"] = mean_core_radius
    metrics["mean_overlap_ratio"] = float(overlap.mean())
    metrics["max_overlap_ratio"] = float(overlap.max())
    metrics["vorticity_divergence_error"] = divergence
    metrics["vortex_strength_misalignment_degrees"] = _mean_angle(
        vortex_strength[probes], probe_vorticity
    )
    return metrics
