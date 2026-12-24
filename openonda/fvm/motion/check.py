"""Dry run of a prescribed mesh motion: does the mesh survive the whole cycle?

The rigid motion and the wall deformation of a case are applied to its mesh
without solving the flow. At each sampled time the geometry is recomputed by
the code a run uses, and the quality of the cells that change is measured. The
report names the worst value of each measure with its time and place and gives a
verdict, so a motion that would break the mesh stops a run before it starts.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import tempfile
import time as wall_clock
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from openonda.core.digest import configuration_digest

from ..assemble.time_integration import backward_coefficients
from ..mesh.topology import packed_entries
from .deforming import CELL_VOLUME_OLD, CELL_VOLUME_OLDER, MINIMUM_VOLUME_RATIO, DeformingMeshMotion
from .mesh_motion import mesh_motion_to_dict

if TYPE_CHECKING:
    from ..config.case import FVMCase
    from ..core.solver import FVMSolver
    from ..mesh.data import MeshData
    from .mesh_motion import MeshMotion

__all__ = ["MotionCheckReport", "MotionLimits", "check_mesh_motion"]

REVISION = 1
"""Changes with the measures and their limits; a stored report of another revision is not used."""
_TINY = 1.0e-300


@dataclass(frozen=True)
class MotionLimits:
    """Soft (warn) and hard (fail) limits of the measures of a mesh motion.

    Each entry is ``(warn, fail)``; ``None`` leaves a side unchecked. Smallest
    values are limits from below, the others limits from above.

    Attributes
    ----------
    volume_ratio : tuple
        Smallest cell volume over its initial volume. The fail limit is the
        guard that stops a run.
    volume_growth : tuple
        Largest cell volume over its initial volume.
    non_orthogonality : tuple
        Largest angle in degrees between the line joining two cell centres and
        the face normal; for a boundary face, between the line to the face
        centre and the normal.
    skewness : tuple
        Largest normalised distance of the face centre from the line joining
        the cell centres (the definition of OpenFOAM's checkMesh).
    mesh_courant : tuple
        Largest distance a point of the deforming zone travels in one solver
        step, over the smallest cube root of the volume of the cells around it.
    gcl_error : tuple
        Largest residual of the discrete geometric conservation law in a cell,
        over its volume rate ``V/dt``.
    """

    volume_ratio: tuple[float | None, float | None] = (0.3, MINIMUM_VOLUME_RATIO)
    volume_growth: tuple[float | None, float | None] = (4.0, None)
    non_orthogonality: tuple[float | None, float | None] = (70.0, 85.0)
    skewness: tuple[float | None, float | None] = (3.0, 4.0)
    mesh_courant: tuple[float | None, float | None] = (0.5, 1.0)
    gcl_error: tuple[float | None, float | None] = (1.0e-10, 1.0e-6)


class _Measure(NamedTuple):
    """Label and unit of a measure and which of its values is the worst."""

    label: str
    unit: str = ""
    worst: Literal["smallest", "largest"] = "largest"


# The limits of a measure are the entry of ``MotionLimits`` with its name. The
# counts fail above zero and the wall travel warns above the limit of the caller.
_MEASURES = {
    "volume_ratio": _Measure("Smallest cell volume / initial", worst="smallest"),
    "volume_growth": _Measure("Largest cell volume / initial"),
    "negative_volumes": _Measure("Cells with volume <= 0"),
    "non_orthogonality": _Measure("Largest non-orthogonality", "deg"),
    "skewness": _Measure("Largest skewness"),
    "inverted_faces": _Measure("Inverted interior faces"),
    "wall_pyramids": _Measure("Boundary faces crossed by their cell centre"),
    "mesh_courant": _Measure("Largest point travel / cell size, per step"),
    "gcl_error": _Measure("Geometric conservation residual"),
    "wall_travel": _Measure("Largest wall point travel per step", "m"),
}
_COUNTS = ("negative_volumes", "inverted_faces", "wall_pyramids")


@dataclass
class Worst:
    """Worst value of one measure, with where and when it occurred.

    Attributes
    ----------
    value : float
        The worst value over all sampled times.
    time : float
        Time in s of the sample.
    position : tuple of float or None
        Cell or face centre in m on the moved mesh.
    body_position : tuple of float or None
        The same point in the mesh coordinates before the rigid motion.
    """

    value: float
    time: float
    position: tuple[float, ...] | None = None
    body_position: tuple[float, ...] | None = None


@dataclass
class MotionCheckReport:
    """Result of :func:`check_mesh_motion`.

    Attributes
    ----------
    case : str
        Name of the case.
    status : str
        ``"pass"``, ``"warn"`` (a soft limit is exceeded) or ``"fail"``.
    n_cells, n_zone_cells : int
        Cells of the mesh and cells whose shape the deformation changes.
    times : list of float
        Sampled times in s.
    period : float
        Cycle length in s that the samples cover, from the start-up ramp on.
    time_step : float
        Solver step in s the travel measures refer to.
    worst : dict
        Worst value of each measure over the samples.
    reference : dict
        The same measures on the undeformed mesh.
    history : dict
        Worst value of each measure at every sampled time.
    findings : list of str
        One line for each limit that is exceeded.
    seconds : float
        Wall-clock time of the check.
    note : str
        Why the mesh was not sampled, empty when it was.
    """

    case: str
    status: str
    n_cells: int
    n_zone_cells: int
    times: list[float]
    period: float
    time_step: float
    worst: dict[str, Worst]
    reference: dict[str, float]
    history: dict[str, list[float]]
    findings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    note: str = ""

    def raise_if_failed(self) -> MotionCheckReport:
        """Raise ``RuntimeError`` with the report when the verdict is ``fail``."""
        if self.status == "fail":
            raise RuntimeError("The prescribed mesh motion breaks the mesh:\n" + self.summary())
        return self

    def summary(self) -> str:
        """Return the report as a table of the worst values and the verdict."""
        lines = [
            f"Mesh motion check of {self.case}: {self.n_cells} cells, "
            f"{self.n_zone_cells} in the deforming zone"
        ]
        if self.note:
            lines.append(self.note)
            return "\n".join(lines)
        lines.append(
            f"{len(self.times)} placements over {self.times[-1]:.4g} s "
            f"(a cycle of {self.period:.4g} s after the start-up ramp), "
            f"solver step {self.time_step:.4g} s"
        )
        lines.append(f"{'measure':<46}{'undeformed':>12}{'worst':>12}  {'at t [s]':>9}  where [m]")
        for name, (label, unit, _) in _MEASURES.items():
            worst = self.worst.get(name)
            if worst is None:
                continue
            centre = worst.body_position or worst.position
            place = f"({', '.join(f'{value:.3g}' for value in centre)})" if centre else ""
            text = f"{label} [{unit}]" if unit else label
            start = f"{self.reference[name]:.4g}" if name in self.reference else "-"
            lines.append(f"{text:<46}{start:>12}{worst.value:>12.4g}  {worst.time:>9.4g}  {place}")
        lines.extend(self.findings)
        lines.append(f"Verdict: {self.status.upper()} ({self.seconds:.0f} s)")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return the report as plain data for JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> MotionCheckReport:
        """Return the report of :meth:`to_dict`, also after a round trip through JSON."""
        worst = {}
        for name, entry in data["worst"].items():
            places = (entry["position"], entry["body_position"])
            worst[name] = Worst(
                entry["value"], entry["time"], *(place and tuple(place) for place in places)
            )
        return cls(**{**data, "worst": worst})


def _frequencies(motion: MeshMotion) -> list[float]:
    """Return the oscillation frequencies in Hz of the rigid motion and the deformation."""
    items: list[object] = [motion.kinematics]
    if motion.deformation is not None:
        items.append(motion.deformation.kinematics)
    found = []
    while items:
        item = items.pop()
        items.extend(getattr(item, "components", ()))
        frequency = getattr(item, "frequency", None)
        if isinstance(frequency, int | float) and frequency > 0.0:
            found.append(float(frequency))
    return found


def _sample_times(
    case: FVMCase, period: float | None, samples_per_period: int
) -> tuple[list[float], float]:
    """Return the sampled times and the cycle length, all in s."""
    step = case.numerics.time_step_size
    ramp = float(getattr(case.mesh_motion.deformation.kinematics, "ramp_time", 0.0))
    if period is None:
        frequencies = _frequencies(case.mesh_motion)
        period = 1.0 / min(frequencies) if frequencies else case.run.end_time
    interval = max(1, round(period / samples_per_period / step)) * step
    count = max(2, math.ceil((ramp + period) / interval))
    return [index * interval for index in range(count + 1)], float(period)


class _Sample(NamedTuple):
    """Worst value of a measure at one placement and where it occurs, if it has a place."""

    value: float
    position: np.ndarray | None = None


def _extreme(name: str, values: np.ndarray, positions: np.ndarray) -> _Sample:
    """Return the worst of ``values`` and its position."""
    worst = np.argmin(values) if _MEASURES[name].worst == "smallest" else np.argmax(values)
    return _Sample(float(values[worst]), positions[worst])


class _ZoneMeasures:
    """Measures the cells and faces that the deformation changes at each sampled placement.

    Parameters
    ----------
    solver : FVMSolver
        Solver that holds the moving mesh.
    motion : DeformingMeshMotion
        Its mesh motion.
    interval : float
        Time in s between two samples.
    """

    def __init__(self, solver: FVMSolver, motion: DeformingMeshMotion, interval: float) -> None:
        self._solver = solver
        self._motion = motion
        # Travel between two samples as a fraction of that in one solver step.
        self._steps = interval / solver.case.numerics.time_step_size
        self._owners = np.asarray(solver.mesh_data["owners"])
        self._neighbours = np.asarray(solver.mesh_data["neighbours"])
        self._n_interior = solver.mesh_data["n_interior_faces"]
        self._cells = motion.zone.cells
        self._faces = faces = motion.zone.cell_faces
        self._n_inner = int(np.searchsorted(faces, self._n_interior))
        entries, offsets = packed_entries(motion.face_offset, faces)
        self._nodes, self._first_node = motion.face_nodes[entries], offsets[:-1]
        self._face_of_node = np.repeat(np.arange(len(faces)), np.diff(offsets))
        self._point_size = self._point_sizes()
        self._previous_points = motion.deformed_reference(0.0)[motion.zone.points]
        self._previous_wall: np.ndarray | None = None

    def _point_sizes(self) -> np.ndarray:
        """Return the size in m, a cube root of volume, of the smallest cell at each moving point."""
        motion = self._motion
        edge = np.cbrt(motion.reference_volume)
        faces = motion.zone.faces
        size = edge[self._owners[faces]]
        inner = faces < self._n_interior
        size[inner] = np.minimum(size[inner], edge[self._neighbours[faces[inner]]])
        entries, offsets = packed_entries(motion.face_offset, faces)
        smallest = np.full(len(motion.deformed_reference(0.0)), np.inf)
        np.minimum.at(smallest, motion.face_nodes[entries], np.repeat(size, np.diff(offsets)))
        return smallest[motion.zone.points]

    def _skewness(self) -> np.ndarray:
        """Return the skewness of the faces, as defined by OpenFOAM's checkMesh."""
        geometry, faces, inner = self._solver.geo_data, self._faces, slice(0, self._n_inner)
        owner = self._owners[faces]
        centre, area = geometry["face_centre"][faces], geometry["face_area_vector"][faces]
        arm = centre - geometry["cell_centre"][owner]
        # The line of centres of an interior face, the normal distance of a boundary face.
        normal = area / (np.linalg.norm(area, axis=1)[:, np.newaxis] + _TINY)
        line = normal * np.einsum("ij,ij->i", normal, arm)[:, np.newaxis]
        line[inner] = (
            geometry["cell_centre"][self._neighbours[faces[inner]]]
            - geometry["cell_centre"][owner[inner]]
        )
        scale = np.where(np.arange(len(faces)) < self._n_inner, 0.2, 0.4)
        ratio = np.einsum("ij,ij->i", area, arm) / (np.einsum("ij,ij->i", area, line) + _TINY)
        vector = arm - ratio[:, np.newaxis] * line
        length = np.linalg.norm(vector, axis=1)
        direction = vector / (length[:, np.newaxis] + _TINY)
        offset = self._solver.mesh_data["vertex_position"][self._nodes] - centre[self._face_of_node]
        along = np.abs(np.einsum("ij,ij->i", offset, direction[self._face_of_node]))
        reach = np.maximum.reduceat(along, self._first_node)
        return length / np.maximum(reach, scale * np.linalg.norm(line, axis=1) + _TINY)

    def _conservation_residual(self) -> np.ndarray:
        """Return the residual of the geometric conservation law of the cells, over ``V / dt``."""
        solver, motion, geometry = self._solver, self._motion, self._solver.geo_data
        n_cells, flux = solver.mesh_data["n_cells"], motion.mesh_face_flux
        closure = np.bincount(self._owners, weights=flux, minlength=n_cells) - np.bincount(
            self._neighbours, weights=flux[: self._n_interior], minlength=n_cells
        )
        step = motion.time - motion.accepted_time
        new, old, older = 1.0, 1.0, 0.0
        if motion.uses_bdf2():
            new, old, older = backward_coefficients(step, solver.previous_time_step_size)
        volume = geometry["cell_volume"]
        change = (
            new * volume - old * geometry[CELL_VOLUME_OLD] + older * geometry[CELL_VOLUME_OLDER]
        )
        residual = np.abs(closure - change / step) / (np.abs(volume) / step + _TINY)
        return residual[self._cells]

    def measure(self) -> dict[str, _Sample]:
        """Return the measures at the current placement.

        A placement at the accepted time has no step behind it, so it has no
        conservation residual.
        """
        geometry, motion = self._solver.geo_data, self._motion
        cells, faces, n_inner = self._cells, self._faces, self._n_inner
        volume, cell_centre = geometry["cell_volume"][cells], geometry["cell_centre"][cells]
        ratio = volume / motion.reference_volume[cells]
        face_centre, area = geometry["face_centre"][faces], geometry["face_area_vector"][faces]
        line = geometry["cell_connection_vector"][faces]
        orientation = np.einsum("ij,ij->i", line, area)
        cosine = orientation / (np.linalg.norm(line, axis=1) * np.linalg.norm(area, axis=1) + _TINY)
        crossed = geometry["wall_distance"][faces[n_inner:]] <= 0.0
        samples = {
            "volume_ratio": _extreme("volume_ratio", ratio, cell_centre),
            "volume_growth": _extreme("volume_growth", ratio, cell_centre),
            "negative_volumes": _Sample(float(np.count_nonzero(volume <= 0.0))),
            "non_orthogonality": _extreme(
                "non_orthogonality",
                np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))),
                face_centre,
            ),
            "skewness": _extreme("skewness", self._skewness(), face_centre),
            "inverted_faces": _Sample(float(np.count_nonzero(orientation[:n_inner] <= 0.0))),
            "wall_pyramids": _Sample(float(np.count_nonzero(crossed))),
        }
        if motion.time > motion.accepted_time:
            residual = self._conservation_residual()
            samples["gcl_error"] = _extreme("gcl_error", residual, cell_centre)
        samples.update(self._travel())
        return samples

    def _travel(self) -> dict[str, _Sample]:
        """Return how far mesh and wall points moved since the last sample, per solver step."""
        motion = self._motion
        points = motion.deformed_reference(motion.time)[motion.zone.points]
        travel = np.linalg.norm(points - self._previous_points, axis=1) / self._steps
        samples = {"mesh_courant": _extreme("mesh_courant", travel / self._point_size, points)}
        self._previous_points = points
        corners = motion.wall_triangles.reshape(-1, 3)
        wall = corners + motion.deformation.kinematics.displacement(corners, motion.time)
        if self._previous_wall is not None:
            moved = np.linalg.norm(wall - self._previous_wall, axis=1).max()
            samples["wall_travel"] = _Sample(float(moved) / self._steps)
        self._previous_wall = wall
        return samples


def _verdict(
    worst: dict[str, Worst], limits: MotionLimits, travel_limit: float | None
) -> tuple[str, list[str]]:
    """Return the verdict and one line for each limit that is exceeded."""
    bounds = {
        **asdict(limits),
        **dict.fromkeys(_COUNTS, (None, 0.0)),
        "wall_travel": (travel_limit, None),
    }
    findings = {"fail": [], "warn": []}
    for name, (label, unit, side) in _MEASURES.items():
        if name not in worst:
            continue
        value = worst[name].value
        warn, fail = bounds[name]
        for level, bound in (("fail", fail), ("warn", warn)):
            if bound is not None and (value < bound if side == "smallest" else value > bound):
                findings[level].append(
                    f"{level.upper()}: {label}: {value:.4g} {unit}".rstrip()
                    + f" at t = {worst[name].time:.4g} s, limit {bound:.4g}"
                )
                break
    status = "fail" if findings["fail"] else "warn" if findings["warn"] else "pass"
    return status, findings["fail"] + findings["warn"]


def _holds_function(value: Any) -> bool:
    """Tell whether a described motion contains a Python function, whose body no digest covers."""
    if isinstance(value, dict):
        return any(_holds_function(item) for item in value.values())
    if isinstance(value, list | tuple):
        return any(_holds_function(item) for item in value)
    return callable(value)


def _build_mesh(case: FVMCase) -> MeshData:
    """Return the mesh of the case, stored under ``mesh/`` like a run does."""
    from ..mesh.construction import build_or_load_mesh, save_mesh

    source = case.mesh
    if isinstance(source, str | Path) and not Path(source).is_absolute():
        source = case.directory / source
    mesh, is_stored = build_or_load_mesh(source, cache_path=case.mesh_path)
    is_generated = callable(getattr(source, "build", None)) or callable(source)
    if is_generated and not is_stored:
        save_mesh(mesh, case.mesh_path, case.output)
    return mesh


def _sample_motion(
    case: FVMCase,
    mesh: MeshData,
    period: float | None,
    samples_per_period: int,
    limits: MotionLimits,
    travel_limit: float | None,
) -> MotionCheckReport:
    """Move the mesh through the sampled times and report its worst values."""
    from ..core.solver import FVMSolver

    times, cycle = _sample_times(case, period, samples_per_period)
    interval = times[1]
    worst: dict[str, Worst] = {}
    history: dict[str, list[float]] = {name: [] for name in _MEASURES}
    with tempfile.TemporaryDirectory(prefix="motion_check_") as scratch:
        # The solver moves the points of the mesh it is given, so it gets a copy.
        serial = replace(case, directory=Path(scratch), variant=None, mesh=deepcopy(mesh), cores=1)
        with FVMSolver(serial) as solver:
            motion = solver.mesh_motion
            motion.enforce_quality = False
            measures = _ZoneMeasures(solver, motion, interval)
            for index, time in enumerate(times):
                pose = motion.pose_at(time)
                motion.move_to(time, pose)
                for name, (value, position) in measures.measure().items():
                    history[name].append(value)
                    if name in worst:
                        previous = worst[name].value
                        smallest = _MEASURES[name].worst == "smallest"
                        if not (value < previous if smallest else value > previous):
                            continue
                    worst[name] = Worst(value, time)
                    if position is not None:
                        body = (position - pose.translation) @ pose.rotation
                        worst[name].position = tuple(position.tolist())
                        worst[name].body_position = tuple(body.tolist())
                motion.accept(time)
                if index > 0:
                    # The first sample is the start of the run, not the end of a step.
                    solver.n_committed_time_steps += 1
                    solver.previous_time_step_size = interval
    status, findings = _verdict(worst, limits, travel_limit)
    return MotionCheckReport(
        case=case.name,
        status=status,
        n_cells=int(mesh["n_cells"]),
        n_zone_cells=len(motion.zone.cells),
        times=times,
        period=cycle,
        time_step=case.numerics.time_step_size,
        worst=worst,
        reference={
            name: values[0] for name, values in history.items() if len(values) == len(times)
        },
        history=history,
        findings=findings,
    )


def check_mesh_motion(
    case: FVMCase,
    *,
    period: float | None = None,
    samples_per_period: int = 40,
    limits: MotionLimits | None = None,
    travel_limit: float | None = None,
    reuse: bool = True,
    quiet: bool = False,
) -> MotionCheckReport:
    """Apply the prescribed mesh motion of a case over a cycle and report the mesh quality.

    The flow is not solved. The mesh is built or loaded as a run does and kept
    under ``mesh/``; the check runs serially in a scratch directory, so the
    ``solution/`` folder of the case stays empty. The samples start at the
    undeformed mesh and cover the start-up ramp of the deformation and one
    full cycle.

    Parameters
    ----------
    case : FVMCase
        Case with a :class:`~openonda.fvm.motion.mesh_motion.MeshMotion`.
    period : float, optional
        Cycle length in s; the longest oscillation period of the motion by
        default, or the run length for a motion without one.
    samples_per_period : int, default=40
        Placements per cycle; the interval is rounded to whole solver steps.
    limits : MotionLimits, optional
        Soft and hard limits of the measures.
    travel_limit : float, optional
        Largest distance in m a wall point may travel in one solver step; a
        coupled case allows about a quarter of the interface cell size per
        coupling interval. Exceeding it warns.
    reuse : bool, default=True
        Return the stored report of ``mesh/<name>_motion_check.json`` when the
        mesh, the motion and the settings are unchanged. A motion given by
        Python functions is always checked again.
    quiet : bool, default=False
        Do not print the report.

    Returns
    -------
    MotionCheckReport
        Worst values with their time and place, and the verdict.
    """
    from openonda.runtime import detected_world_size

    from ..io.mesh_storage import mesh_digest

    started = wall_clock.monotonic()
    limits = MotionLimits() if limits is None else limits
    if case.mesh_motion is None:
        raise ValueError("The case has no mesh motion to check")
    store = case.directory / "mesh" / f"{case.mesh_name or case.name}_motion_check.json"
    if detected_world_size() > 1:
        # A run starts again under MPI after this check passed in its first process.
        if not store.is_file():
            raise RuntimeError(f"Check the mesh motion before the MPI launch: {store} is missing")
        return MotionCheckReport.from_dict(
            json.loads(store.read_text())["report"]
        ).raise_if_failed()

    mesh = _build_mesh(case)
    motion = mesh_motion_to_dict(case.mesh_motion)
    digest = configuration_digest(
        {
            "revision": REVISION,
            "motion": motion,
            "mesh": mesh_digest(mesh),
            "step": case.numerics.time_step_size,
            "time_scheme": case.numerics.schemes.time_scheme,
            "parameters": {
                "period": period,
                "samples": samples_per_period,
                "limits": asdict(limits),
                "travel_limit": travel_limit,
            },
        }
    )
    if reuse and store.is_file() and not _holds_function(motion):
        stored = json.loads(store.read_text())
        if stored.get("digest") == digest:
            report = MotionCheckReport.from_dict(stored["report"])
            if not quiet:
                print(report.summary() + "\n(stored report of the unchanged case)")
            return report

    if case.mesh_motion.deformation is None:
        report = MotionCheckReport(
            case=case.name,
            status="pass",
            n_cells=int(mesh["n_cells"]),
            n_zone_cells=0,
            times=[],
            period=0.0,
            time_step=case.numerics.time_step_size,
            worst={},
            reference={},
            history={},
            note="The mesh moves rigidly: its cells keep their shape.",
        )
    else:
        report = _sample_motion(case, mesh, period, samples_per_period, limits, travel_limit)
    report.seconds = wall_clock.monotonic() - started
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"digest": digest, "report": report.to_dict()}, indent=1))
    if not quiet:
        print(report.summary())
    return report
