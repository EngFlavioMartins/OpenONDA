"""Mesh refinement at the edges of the wing, shared by the coupled case and its reference flow."""

import math

import openonda.fvm.mesher as msh

# Bounds in m of the first 20 % and the last 10 % of the chord, x and y
LEADING_EDGE = (-0.52, -0.29, 0.0, 0.17)
TRAILING_EDGE = (0.39, 0.52, -0.13, 0.0)
# The corners of the round trailing edge with the flat tip caps: in cells of half the interface
# size a wall face there spans the trailing edge and leaves its cell centre inside the wing.
TIP_CORNER = (0.38, 0.47, -0.11, -0.02)


def on_lattice(bounds: tuple[float, ...], spacing: float) -> tuple[float, ...]:
    """Move the bounds of a box outward onto the lattice of a spacing."""
    return tuple(
        round((math.ceil if upper else math.floor)(round(bound / spacing, 6)) * spacing, 10)
        for bound, upper in zip(bounds, (False, True) * 3, strict=True)
    )


def edge_refinements(cell_size: float, span: float) -> tuple[msh.BoxRefinement, ...]:
    """Return the boxes at the wing edges with cells of a quarter of ``cell_size`` in m."""
    tip = 0.5 * span
    whole_span = (-tip - cell_size, tip + cell_size)
    inner, outer = tip - 2 * cell_size, tip + cell_size
    boxes = {
        "trailingEdge": (*TRAILING_EDGE, *whole_span),
        "leadingEdge": (*LEADING_EDGE, *whole_span),
        "tipCornerMin": (*TIP_CORNER, -outer, -inner),
        "tipCornerMax": (*TIP_CORNER, inner, outer),
    }
    return tuple(msh.BoxRefinement(name, box, 0.25 * cell_size) for name, box in boxes.items())
