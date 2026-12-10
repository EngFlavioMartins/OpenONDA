"""The long cylinder of case 01, moved along the stream to the centre of one tandem cylinder."""

import os
import time
from pathlib import Path

from openonda.core.file_output import write_text_atomic

CYLINDER_STL = Path(__file__).resolve().parent / "cylinder_long.stl"
CYLINDER_HALF_LENGTH = 1.5  # m, of CYLINDER_STL


def write_cylinder_stl(path, centre, half_length=CYLINDER_HALF_LENGTH):
    """Write the case 01 cylinder with its axis at ``centre`` (x, y), from -half_length to half_length.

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
    return write_shared_text(path, "\n".join(lines) + "\n")


def write_shared_text(path, text):
    """Write ``text`` to ``path`` from the first MPI rank only, and only when it differs.

    Every MPI rank of a run executes setup.py. Replacing the same file from all ranks raced on a
    parallel file system (a rank read the STL mid-replace), so only the first rank writes; the
    others wait for the file to hold the same text.
    """
    path = Path(path)
    if _read_text(path) == text:
        return path
    if _mpi_rank() == 0:
        write_text_atomic(path, text)
        return path
    deadline = time.monotonic() + 300.0
    while time.monotonic() < deadline:
        if _read_text(path) == text:
            return path
        time.sleep(0.5)
    raise RuntimeError(f"{path} was not written by rank 0 within 300 s")


def _read_text(path):
    try:
        return path.read_text()
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return None


def _mpi_rank():
    """Rank of this process from the launcher's environment (Open MPI, MPICH/PMI, Slurm), 0 if none."""
    for name in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID"):
        value = os.environ.get(name)
        if value is not None and value.strip().isdigit():
            return int(value)
    return 0
