"""Device kernels of the diffusion lattice.

Every kernel works on the active box of ``nx x ny x nz`` nodes from index zero of the grids.
"""

import taichi as ti

from openonda.core.m4_kernel import m4_prime_ti


@ti.func
def _node_indices(index: ti.i32, ny: ti.i32, nz: ti.i32) -> ti.math.ivec3:
    """Return the grid indices of the node at position ``index`` of the flat active box."""
    i = index // (ny * nz)
    remainder = index - i * ny * nz
    j = remainder // nz
    return ti.Vector([i, j, remainder - j * nz])


@ti.kernel
def upload_nodes(
    source: ti.types.ndarray(),
    grid: ti.template(),
    start: ti.i32,
    count: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    is_vector: ti.template(),
):
    """Write one host chunk into the nodes from ``start`` of the flat active box."""
    for t in range(count):
        node = _node_indices(start + t, ny, nz)
        if ti.static(is_vector):
            grid[node] = ti.Vector([source[t, 0], source[t, 1], source[t, 2]])
        else:
            grid[node] = source[t]


@ti.kernel
def download_nodes(
    grid: ti.template(),
    target: ti.types.ndarray(),
    start: ti.i32,
    count: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    """Read the nodes from ``start`` of the flat active box into one host chunk."""
    for t in range(count):
        value = grid[_node_indices(start + t, ny, nz)]
        for a in ti.static(range(3)):
            target[t, a] = value[a]


@ti.kernel
def fill_zero(grid: ti.template(), nx: ti.i32, ny: ti.i32, nz: ti.i32):
    """Set a strength grid to zero in the active box."""
    for i, j, k in ti.ndrange(nx, ny, nz):
        grid[i, j, k] = ti.Vector.zero(ti.f32, 3)


@ti.kernel
def mask_solid(grid: ti.template(), solid: ti.template(), nx: ti.i32, ny: ti.i32, nz: ti.i32):
    """Set the strength of the nodes inside the solid to zero."""
    for i, j, k in ti.ndrange(nx, ny, nz):
        if solid[i, j, k] != 0:
            grid[i, j, k] = ti.Vector.zero(ti.f32, 3)


@ti.func
def _neighbour(
    node: ti.math.ivec3, axis: ti.template(), side: ti.template(), shape: ti.math.ivec3
) -> ti.math.ivec3:
    """Return the next node along ``axis``, or the node itself at the edge of the active box."""
    neighbour = node
    neighbour[axis] = ti.min(ti.max(node[axis] + side, 0), shape[axis] - 1)
    return neighbour


@ti.func
def _link_open(
    solid: ti.template(),
    links: ti.template(),
    node: ti.math.ivec3,
    neighbour: ti.math.ivec3,
    axis: ti.template(),
) -> bool:
    """Return whether the neighbour is a fluid node on the same side of every wall."""
    return solid[neighbour] == 0 and (links[ti.min(node, neighbour)] & (1 << axis)) == 0


@ti.kernel
def diffuse_uniform(
    source: ti.template(),
    target: ti.template(),
    solid: ti.template(),
    links: ti.template(),
    diffusion_number: ti.f32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    """Advance the heat equation by one explicit stage of the 7-point Laplacian.

    The diffusion number is ``nu dt / h^2``. No flux crosses the edge of the active box or a wall.
    """
    shape = ti.Vector([nx, ny, nz])
    for i, j, k in ti.ndrange(nx, ny, nz):
        node = ti.Vector([i, j, k])
        centre = source[node]
        total = ti.Vector.zero(ti.f32, 3)
        if solid[node] == 0:
            for axis in ti.static(range(3)):
                for side in ti.static((1, -1)):
                    neighbour = _neighbour(node, axis, side, shape)
                    is_open = _link_open(solid, links, node, neighbour, axis)
                    total += source[neighbour] if is_open else centre
            total = centre + diffusion_number * (total - 6.0 * centre)
        target[node] = total


@ti.kernel
def diffuse_variable(
    source: ti.template(),
    target: ti.template(),
    viscosity: ti.template(),
    solid: ti.template(),
    links: ti.template(),
    time_step_size: ti.f32,
    spacing: ti.f32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    """Advance ``div(nu grad(omega))`` by one explicit stage.

    A face takes the mean viscosity of its two nodes, and both nodes see the same flux with
    opposite signs, so the total strength is kept.
    """
    shape = ti.Vector([nx, ny, nz])
    for i, j, k in ti.ndrange(nx, ny, nz):
        node = ti.Vector([i, j, k])
        value = ti.Vector.zero(ti.f32, 3)
        if solid[node] == 0:
            flux = ti.Vector.zero(ti.f32, 3)
            for axis in ti.static(range(3)):
                for side in ti.static((1, -1)):
                    neighbour = _neighbour(node, axis, side, shape)
                    if neighbour[axis] != node[axis] and _link_open(
                        solid, links, node, neighbour, axis
                    ):
                        face_viscosity = 0.5 * (viscosity[node] + viscosity[neighbour])
                        flux += face_viscosity * (source[neighbour] - source[node])
            value = source[node] + time_step_size * flux / (spacing * spacing)
        target[node] = value


@ti.func
def _m4_weights(coordinate: ti.f32, base: ti.i32) -> ti.math.vec4:
    """Return the M4' weights of the nodes ``base - 1`` to ``base + 2`` along one axis."""
    weights = ti.Vector.zero(ti.f32, 4)
    for a in ti.static(range(4)):
        weights[a] = m4_prime_ti(coordinate - ti.cast(base + (a - 1), ti.f32))
    return weights


@ti.func
def _lagrange6_weights(coordinate: ti.f32, base: ti.i32):
    """Return the Lagrange weights of the nodes ``base - 2`` to ``base + 3`` along one axis."""
    fraction = coordinate - ti.cast(base, ti.f32)
    weights = ti.Vector.zero(ti.f32, 6)
    for a in ti.static(range(6)):
        value = 1.0
        for b in ti.static(range(6)):
            if ti.static(a != b):
                value *= (fraction - ti.cast(b - 2, ti.f32)) / ti.cast(a - b, ti.f32)
        weights[a] = value
    return weights


@ti.kernel
def scatter_strength(
    position: ti.template(),
    vortex_strength: ti.template(),
    grid: ti.template(),
    origin: ti.math.vec3,
    spacing: ti.f32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    start: ti.i32,
    count: ti.i32,
    lagrange: ti.template(),
):
    """Add the strength of the particles from ``start`` to the nodes of their stencils.

    The stencil has four nodes per axis with the M4' kernel, or six with ``lagrange``.
    """
    width = ti.static(6 if lagrange else 4)
    for local in range(count):
        particle = start + local
        coordinate = (position[particle] - origin) / spacing
        base = ti.cast(ti.floor(coordinate), ti.i32)
        weights = ti.Matrix.zero(ti.f32, 3, width)
        for axis in ti.static(range(3)):
            if ti.static(lagrange):
                line = _lagrange6_weights(coordinate[axis], base[axis])
                for a in ti.static(range(6)):
                    weights[axis, a] = line[a]
            else:
                line = _m4_weights(coordinate[axis], base[axis])
                for a in ti.static(range(4)):
                    weights[axis, a] = line[a]
        first = base - (width // 2 - 1)
        for i, j, k in ti.ndrange(width, width, width):
            node = first + ti.Vector([i, j, k])
            if 0 <= node[0] < nx and 0 <= node[1] < ny and 0 <= node[2] < nz:
                weight = weights[0, i] * weights[1, j] * weights[2, k]
                grid[node] += weight * vortex_strength[particle]


@ti.kernel
def add_slab_images(
    deposit: ti.template(),
    images: ti.template(),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    lower: ti.i32,
    period: ti.i32,
):
    """Write the field of every slip-plane image of a deposit.

    Node k takes node m directly when ``k - m`` is a multiple of the image period, and reflected
    as an axial vector when ``k + m - lower`` is; see ``openonda.core.slip_slab_images``.
    """
    offset = 4 * period * nz  # keeps both remainders positive
    for i, j, k in ti.ndrange(nx, ny, nz):
        total = ti.Vector.zero(ti.f32, 3)
        for m in range(nz):
            value = deposit[i, j, m]
            if (k - m + offset) % period == 0:
                total += value
            if (k + m - lower + offset) % period == 0:
                total += ti.Vector([-value[0], -value[1], value[2]])
        images[i, j, k] = total


@ti.kernel
def add_to_nodes(
    grid: ti.template(),
    nodes: ti.types.ndarray(),
    values: ti.types.ndarray(),
    count: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    """Add host values to the strength of distinct nodes of the flat active box."""
    for n in range(count):
        grid[_node_indices(nodes[n], ny, nz)] += ti.Vector(
            [values[n, 0], values[n, 1], values[n, 2]]
        )
