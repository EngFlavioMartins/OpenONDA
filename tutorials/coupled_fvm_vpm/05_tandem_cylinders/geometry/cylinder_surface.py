"""The long cylinder of the cylinder-shedding tutorial, moved to the centre of one tandem cylinder."""

from pathlib import Path

from openonda.core.file_output import write_text_once

CYLINDER_STL = Path(__file__).resolve().parent / "cylinder_long.stl"
CYLINDER_HALF_LENGTH = 1.5  # m, of CYLINDER_STL


def write_cylinder_stl(path, centre, half_length=CYLINDER_HALF_LENGTH):
    """Write the cylinder-shedding cylinder with its axis at ``centre`` (x, y), from -half_length to half_length.

    The stored cylinder (axis along z through the origin, 3 m long) is stretched along its axis
    only, so its section stays the same polygon at every z.
    """
    stretch = half_length / CYLINDER_HALF_LENGTH
    lines = []
    for line in CYLINDER_STL.read_text().splitlines():
        words = line.split()
        if words and words[0] == "vertex":
            x, y, z = (float(value) for value in words[1:])
            line = f"      vertex {x + centre[0]:.12e} {y + centre[1]:.12e} {z * stretch:.12e}"
        lines.append(line)
    return write_text_once(path, "\n".join(lines) + "\n")


