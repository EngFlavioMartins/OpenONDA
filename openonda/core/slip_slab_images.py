"""Slip-slab images of fields deposited on a Cartesian lattice.

Free-slip planes at z_min and z_max reflect vorticity as an axial vector: an
image across a plane keeps the spanwise component and reverses the in-plane
ones, and two reflections translate by twice the slab width. A nodal scalar
such as the eddy viscosity is even under every image. Grid diffusion and
the vorticity transfer both need the field of every image, for slabs of any width
down to a single lattice layer.
"""

from __future__ import annotations

import numpy as np


def slab_image_lattice(
    origin_z: float, spacing: float, planes: tuple[float, float]
) -> tuple[int, int]:
    """Lower-plane node index and image period of a slab on a z lattice.

    Nodes sit at ``origin_z + k * spacing``. The planes must lie on nodes or
    half nodes, so every image maps nodes onto nodes. Returns ``(lower,
    period)`` in node units: a reflection maps node k to ``lower - k``, and
    the images repeat every ``period`` nodes.
    """
    lower = 2.0 * (float(planes[0]) - float(origin_z)) / float(spacing)
    upper = 2.0 * (float(planes[1]) - float(origin_z)) / float(spacing)
    lower_index, upper_index = round(lower), round(upper)
    if (
        max(abs(lower - lower_index), abs(upper - upper_index)) > 1.0e-4
        or upper_index <= lower_index
    ):
        raise ValueError("slip planes must be increasing and lie on lattice nodes or half nodes")
    return int(lower_index), int(upper_index - lower_index)


def _image_maps(
    nz: int, origin_z: float, spacing: float, planes: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Direct and reflected image maps between the ``nz`` nodes of a z lattice.

    Entry (k, m) of the direct map is one when a translation by whole periods
    maps node m onto node k, and of the reflected map when an odd number of
    reflections does: ``k - m`` or ``k + m - lower`` is a multiple of the period.
    """
    lower, period = slab_image_lattice(origin_z, spacing, planes)
    node = np.arange(nz)
    direct = ((node[:, None] - node[None, :]) % period == 0).astype(np.float64)
    reflected = ((node[:, None] + node[None, :] - lower) % period == 0).astype(np.float64)
    return direct, reflected


def _sum_images(image_map: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Return the sum over m of ``image_map[k, m] * values[..., m, :]`` on every node k.

    A slab wider than the support of its deposits puts at most two images on a
    node. Their two terms are added directly instead of the full matrix product.
    """
    if np.count_nonzero(image_map, axis=1).max() > 2:
        return np.einsum("km,...mc->...kc", image_map, values)
    source = np.argsort(image_map == 0.0, axis=1, kind="stable")[:, :2]
    weight = np.take_along_axis(image_map, source, axis=1)
    total = np.take(values, source[:, 0], axis=-2) * weight[:, :1]
    overlapping = np.flatnonzero(weight[:, 1])
    total[..., overlapping, :] += (
        np.take(values, source[overlapping, 1], axis=-2) * weight[overlapping, 1:]
    )
    return total


def add_slab_images(
    deposit: np.ndarray, origin_z: float, spacing: float, planes: tuple[float, float]
) -> np.ndarray:
    """Return the field of all slab images of a vorticity ``deposit``, shape (..., nz, 3).

    Node k receives the deposit of node m once for each image that maps m onto
    k: directly when k - m is a multiple of the period, and reflected when
    k + m - lower is. A node on a plane is its own reflection, so its spanwise
    component doubles and its in-plane components cancel. The lattice must
    hold the complete support of every physical deposit.
    """
    direct, reflected = _image_maps(deposit.shape[-2], origin_z, spacing, planes)
    images = np.empty(deposit.shape, dtype=np.float64)
    images[..., :2] = _sum_images(direct - reflected, deposit[..., :2])
    images[..., 2:] = _sum_images(direct + reflected, deposit[..., 2:])
    return images


def physical_slab_share(
    nz: int, origin_z: float, spacing: float, planes: tuple[float, float]
) -> np.ndarray:
    """Share of each z node that belongs to the physical slab, shape (nz,).

    One between the planes, zero beyond them, and one half on a node-aligned
    plane, whose reflection maps the node onto itself and so counts it twice.
    """
    slab_image_lattice(origin_z, spacing, planes)
    z = float(origin_z) + float(spacing) * np.arange(nz)
    tolerance = 1.0e-4 * float(spacing)
    share = ((z > planes[0] - tolerance) & (z < planes[1] + tolerance)).astype(np.float64)
    share[np.abs(z - planes[0]) < tolerance] = 0.5
    share[np.abs(z - planes[1]) < tolerance] = 0.5
    return share


def even_slab_field(
    values: np.ndarray, origin_z: float, spacing: float, planes: tuple[float, float]
) -> np.ndarray:
    """Extend a span-even nodal scalar from the physical slab to every node.

    ``values`` has shape (..., nz); only nodes between the planes are read.
    Every other node takes the value of the physical node that one of the
    slab images maps onto it, so the result is even under every reflection.
    """
    direct, reflected = _image_maps(values.shape[-1], origin_z, spacing, planes)
    physical = values * physical_slab_share(values.shape[-1], origin_z, spacing, planes)
    return _sum_images(direct + reflected, physical[..., None])[..., 0]


# An image across a slip plane keeps the spanwise strength and reverses the
# in-plane components; vorticity is an axial vector.
AXIAL_PARITY = np.array([-1.0, -1.0, 1.0])


def plane_tolerance(planes: tuple[float, float]) -> float:
    """Distance past a slip plane at which round-off can leave a particle of the slab.

    Single-precision storage moves a particle on a plane by at most half a unit in
    the last place, and the axial velocity of a time stage vanishes there only to round-off.
    """
    z_min, z_max = float(planes[0]), float(planes[1])
    storage = float(np.finfo(np.float32).eps) * max(abs(z_min), abs(z_max))
    return 1.0e-6 * (z_max - z_min) + storage


def onto_slab_planes(position: np.ndarray, planes: tuple[float, float]) -> np.ndarray:
    """Return ``position``, shape (N, 3), with round-off past a slip plane removed.

    A particle past a plane by less than ``plane_tolerance`` moves to the nearest number of
    its own precision between the planes. One further out is left as it is. The
    input is returned itself when no particle lies past a plane.
    """
    z_min, z_max = float(planes[0]), float(planes[1])
    z = position[:, 2]
    if not len(z) or (float(z.min()) >= z_min and float(z.max()) <= z_max):
        return position
    lower, upper = np.array(planes, dtype=position.dtype)
    if float(lower) < z_min:
        lower = np.nextafter(lower, upper)
    if float(upper) > z_max:
        upper = np.nextafter(upper, lower)
    tolerance = plane_tolerance(planes)
    near = (z >= z_min - tolerance) & (z <= z_max + tolerance)
    position = position.copy()
    position[near, 2] = np.clip(z[near], lower, upper)
    return position


def fold_into_slab(
    position: np.ndarray, vortex_strength: np.ndarray, planes: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Replace every particle outside the slab by its image inside the slab.

    A particle carried across a slip plane, by a random walk or a split, is
    the same field as its image entering from the other side. The image lies
    an odd or even number of reflections away; an odd one reverses the
    in-plane strength. Particles inside the slab are returned unchanged.
    Returns float64 copies of ``position`` and ``vortex_strength``, shape (N, 3).
    """
    z_min, z_max = float(planes[0]), float(planes[1])
    width = z_max - z_min
    position = np.array(position, dtype=np.float64, copy=True).reshape(-1, 3)
    vortex_strength = np.array(vortex_strength, dtype=np.float64, copy=True).reshape(-1, 3)
    outside = np.flatnonzero((position[:, 2] < z_min) | (position[:, 2] > z_max))
    phase = np.mod(position[outside, 2] - z_min, 2.0 * width)
    odd = phase > width
    position[outside, 2] = np.where(odd, z_min + 2.0 * width - phase, z_min + phase)
    vortex_strength[outside[odd]] *= AXIAL_PARITY
    return position, vortex_strength


def slab_period_images(
    position: np.ndarray, vortex_strength: np.ndarray, planes: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Particles and their reflections across the lower plane: one image period.

    The reflections lie in [z_min - width, z_min], which a z-periodic lattice of
    period 2 * width identifies with [z_max, z_max + width]. A field deposited
    from both on that lattice is the field of every slab image. Returns
    arrays of shape (2N, 3), physical particles first.
    """
    position = np.asarray(position, dtype=np.float64).reshape(-1, 3)
    vortex_strength = np.asarray(vortex_strength, dtype=np.float64).reshape(-1, 3)
    reflected = position.copy()
    reflected[:, 2] = 2.0 * float(planes[0]) - reflected[:, 2]
    return (
        np.concatenate((position, reflected)),
        np.concatenate((vortex_strength, vortex_strength * AXIAL_PARITY)),
    )


def slab_period_lattice(spacing: float, planes: tuple[float, float]) -> tuple[float, int]:
    """Origin and node count of a z lattice spanning one image period.

    Nodes sit at ``z_min + (k + 1/2) * spacing`` for k = 0 .. count - 1, so the
    lower plane lies on a half node and a slab one spacing wide holds a
    single layer of cell centres, as on the grid-diffusion lattice. The slab
    width must be a multiple of half the spacing.
    """
    count = 2.0 * (float(planes[1]) - float(planes[0])) / float(spacing)
    if round(count) < 1 or abs(count - round(count)) > 1.0e-6 * max(1.0, count):
        raise ValueError(
            f"slip-slab width {float(planes[1]) - float(planes[0]):.6g} m must be a multiple "
            f"of half the lattice spacing {float(spacing):.6g} m"
        )
    return float(planes[0]) + 0.5 * float(spacing), int(round(count))


def slab_image_particles(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    planes: tuple[float, float],
    reach: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every image of the particles whose centre lies within ``reach`` of the slab.

    The particles themselves are not included. Returns the image positions,
    strengths, and the index of the particle each image belongs to, so that
    per-particle properties such as core radii can follow.
    """
    position = np.asarray(position, dtype=np.float64).reshape(-1, 3)
    vortex_strength = np.asarray(vortex_strength, dtype=np.float64).reshape(-1, 3)
    z_min, z_max = float(planes[0]), float(planes[1])
    period = 2.0 * (z_max - z_min)
    shells = int(np.ceil((float(reach) + period) / period))
    reflected = 2.0 * z_min - position[:, 2]
    positions, strengths, owners = [], [], []
    for shift in range(-shells, shells + 1):
        for odd, base in ((False, position[:, 2]), (True, reflected)):
            if shift == 0 and not odd:
                continue
            z = base + shift * period
            near = np.flatnonzero((z >= z_min - reach) & (z <= z_max + reach))
            if not len(near):
                continue
            image = position[near].copy()
            image[:, 2] = z[near]
            positions.append(image)
            strengths.append(vortex_strength[near] * (AXIAL_PARITY if odd else 1.0))
            owners.append(near)
    if not positions:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=np.int64)
    return np.concatenate(positions), np.concatenate(strengths), np.concatenate(owners)
