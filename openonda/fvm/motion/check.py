"""Dry run of a prescribed mesh motion: does the mesh survive the whole cycle?

The rigid motion and the wall deformation of a case are applied to its mesh
without solving the flow. At each sampled time the geometry is recomputed by
the same code a run uses, and the quality of the cells the motion changes is
measured: cell volume, non-orthogonality, skewness, inverted faces, the
geometric conservation law and the distance the points travel in one step. The
report names the worst value of each measure with its time and place and gives
a verdict, so a motion that would break the mesh stops a run before it starts.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import tempfile
import time as wall_clock

import numpy as np

from openonda.core.digest import configuration_digest

from ..assemble.time_integration import backward_coefficients
from .deforming import CELL_VOLUME_OLD, CELL_VOLUME_OLDER, MINIMUM_VOLUME_RATIO
from .mesh_motion import mesh_motion_to_dict

__all__ = ["MotionCheckReport", "MotionLimits", "check_mesh_motion"]

REVISION = 1
"""Changes whenever the measures or their limits change; a stored report of another revision is discarded."""
TINY = 1.0e-300
_STATUS_ORDER = {"pass": 0, "warn": 1, "fail": 2}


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


# name: (label, direction of the worst value, unit, limits attribute or None)
_MEASURES = {
    "volume_ratio": ("Smallest cell volume / initial", "min", "", "volume_ratio"),
    "volume_growth": ("Largest cell volume / initial", "max", "", "volume_growth"),
    "negative_volumes": ("Cells with volume <= 0", "max", "", None),
    "non_orthogonality": ("Largest non-orthogonality", "max", "deg", "non_orthogonality"),
    "skewness": ("Largest skewness", "max", "", "skewness"),
    "inverted_faces": ("Inverted interior faces", "max", "", None),
    "wall_pyramids": ("Boundary faces crossed by their cell centre", "max", "", None),
    "mesh_courant": ("Largest point travel / cell size, per step", "max", "", "mesh_courant"),
    "gcl_error": ("Geometric conservation residual", "max", "", "gcl_error"),
    "wall_travel": ("Largest wall point travel per step", "max", "m", None),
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
    position: tuple[float, float, float] | None = None
    body_position: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("position", "body_position"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, tuple(float(c) for c in value))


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
        for name, (label, _, unit, _) in _MEASURES.items():
            worst = self.worst.get(name)
            if worst is None:
                continue
            place = (
                ""
                if worst.position is None
                else "("
                + ", ".join(f"{value:.3g}" for value in (worst.body_position or worst.position))
                + ")"
            )
            text = f"{label} [{unit}]" if unit else label
            start = self.reference.get(name)
            first = "-" if start is None else f"{start:.4g}"
            lines.append(f"{text:<46}{first:>12}{worst.value:>12.4g}  {worst.time:>9.4g}  {place}")
        lines.extend(self.findings)
        lines.append(f"Verdict: {self.status.upper()} ({self.seconds:.0f} s)")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return the report as plain data for JSON."""
        return asdict(self)


def _frequencies(motion) -> list[float]:
    """Collect the oscillation frequencies in Hz of the rigid motion and the deformation."""
    found: list[float] = []

    def visit(item) -> None:
        frequency = getattr(item, "frequency", None)
        if isinstance(frequency, int | float) and frequency > 0.0:
            found.append(float(frequency))
        for component in getattr(item, "components", ()):
            visit(component)

    visit(motion.kinematics)
    if motion.deformation is not None:
        visit(motion.deformation.kinematics)
    return found


def _sample_times(case, period, samples_per_period) -> tuple[list[float], float, float]:
    """Return the sampled times, the cycle length and the solver step, all in s."""
    step = float(case.numerics.time_step_size)
    deformation = case.mesh_motion.deformation
    ramp = 0.0 if deformation is None else float(getattr(deformation.kinematics, "ramp_time", 0.0))
    if period is None:
        frequencies = _frequencies(case.mesh_motion)
        period = 1.0 / min(frequencies) if frequencies else float(case.run.end_time)
    stride = max(1, round(period / samples_per_period / step))
    interval = stride * step
    count = max(2, math.ceil((ramp + period) / interval))
    return [k * interval for k in range(count + 1)], float(period), step


def _point_sizes(zone, n_points, owners, neighbours, n_interior) -> np.ndarray:
    """Smallest cube root of the volume of the cells around each moving point, in m."""
    size = np.full(n_points, np.inf)
    edge = np.cbrt(zone.reference_volume)
    faces = zone.faces
    owner_size = edge[owners[faces]]
    neighbour_size = np.where(
        faces < n_interior, edge[neighbours[np.minimum(faces, n_interior - 1)]], np.inf
    )
    face_size = np.minimum(owner_size, neighbour_size)
    columns = np.arange(zone.face_nodes.shape[1])[np.newaxis, :]
    present = columns < zone.face_node_counts[faces][:, np.newaxis]
    nodes = zone.face_nodes[faces]
    expanded = np.broadcast_to(face_size[:, np.newaxis], nodes.shape)
    np.minimum.at(size, nodes[present], expanded[present])
    return size


class _ZoneMeasures:
    """Measures of the cells and faces the deformation changes, from the solver geometry."""

    def __init__(self, solver, motion) -> None:
        mesh = solver.mesh_data
        self.solver = solver
        self.motion = motion
        self.owners = np.asarray(mesh["owners"])
        self.neighbours = np.asarray(mesh["neighbours"])
        self.n_interior = int(mesh["n_interior_faces"])
        self.n_cells = int(mesh["n_cells"])
        self.zone = motion.zone()
        self.cells = self.zone.cells
        faces = self.zone.cell_faces
        self.inner = faces[faces < self.n_interior]
        self.outer = faces[faces >= self.n_interior]
        self.reference_volume = self.zone.reference_volume
        self.point_size = _point_sizes(
            self.zone,
            len(mesh["vertex_position"]),
            self.owners,
            self.neighbours,
            self.n_interior,
        )
        self.moving = self.zone.points
        self.previous_points = motion.deformed_reference(0.0)[self.moving]
        self.previous_wall = None

    def _skewness(self, faces, interior) -> tuple[np.ndarray, np.ndarray]:
        """Return the skewness of ``faces`` and their centres, after OpenFOAM's checkMesh."""
        geometry = self.solver.geo_data
        points = self.solver.mesh_data["vertex_position"]
        owner = self.owners[faces]
        centre = geometry["face_centre"][faces]
        area = geometry["face_area_vector"][faces]
        arm = centre - geometry["cell_centre"][owner]
        if interior:
            line = geometry["cell_centre"][self.neighbours[faces]] - geometry["cell_centre"][owner]
            scale = 0.2
        else:
            normal = area / (np.linalg.norm(area, axis=1)[:, np.newaxis] + TINY)
            line = normal * np.einsum("ij,ij->i", normal, arm)[:, np.newaxis]
            scale = 0.4
        ratio = np.einsum("ij,ij->i", area, arm) / (np.einsum("ij,ij->i", area, line) + TINY)
        vector = arm - ratio[:, np.newaxis] * line
        length = np.linalg.norm(vector, axis=1)
        direction = vector / (length[:, np.newaxis] + TINY)
        nodes = self.zone.face_nodes[faces]
        counts = self.zone.face_node_counts[faces]
        present = np.arange(nodes.shape[1])[np.newaxis, :] < counts[:, np.newaxis]
        offsets = points[nodes] - centre[:, np.newaxis, :]
        reach = np.abs(np.einsum("nmk,nk->nm", offsets, direction))
        reach = np.where(present, reach, 0.0).max(axis=1)
        reach = np.maximum(reach, scale * np.linalg.norm(line, axis=1) + TINY)
        return length / reach, centre

    def _angles(self, faces) -> np.ndarray:
        geometry = self.solver.geo_data
        line = geometry["cell_connection_vector"][faces]
        area = geometry["face_area_vector"][faces]
        cosine = np.einsum("ij,ij->i", line, area) / (
            np.linalg.norm(line, axis=1) * np.linalg.norm(area, axis=1) + TINY
        )
        return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    def _gcl(self, step, bdf2, previous_step) -> tuple[np.ndarray, np.ndarray]:
        """Return the relative residual and the centres of the zone cells."""
        motion = self.motion
        geometry = self.solver.geo_data
        flux = motion.mesh_face_flux
        closure = np.bincount(self.owners, weights=flux, minlength=self.n_cells)
        closure -= np.bincount(
            self.neighbours[: self.n_interior],
            weights=flux[: self.n_interior],
            minlength=self.n_cells,
        )
        volume = geometry["cell_volume"]
        if bdf2:
            new, old, older = backward_coefficients(step, previous_step)
        else:
            new, old, older = 1.0, 1.0, 0.0
        rate = (
            new * volume - old * geometry[CELL_VOLUME_OLD] + older * geometry[CELL_VOLUME_OLDER]
        ) / step
        cells = self.cells
        residual = np.abs(closure[cells] - rate[cells]) / (np.abs(volume[cells]) / step + TINY)
        return residual, geometry["cell_centre"][cells]

    def measure(self, time, step, bdf2, previous_step, solver_step, *, start) -> dict[str, tuple]:
        """Return ``name -> (value, position or None)`` of every measure at the current placement.

        The start placement has no step behind it, so it has no conservation residual.
        """
        geometry = self.solver.geo_data
        motion = self.motion
        out: dict[str, tuple] = {}
        volume = geometry["cell_volume"][self.cells]
        ratio = volume / self.reference_volume[self.cells]
        centres = geometry["cell_centre"][self.cells]
        low, high = int(np.argmin(ratio)), int(np.argmax(ratio))
        out["volume_ratio"] = (float(ratio[low]), centres[low])
        out["volume_growth"] = (float(ratio[high]), centres[high])
        out["negative_volumes"] = (float(np.sum(volume <= 0.0)), None)
        angles = np.concatenate((self._angles(self.inner), self._angles(self.outer)))
        face_centres = np.concatenate(
            (geometry["face_centre"][self.inner], geometry["face_centre"][self.outer])
        )
        worst = int(np.argmax(angles))
        out["non_orthogonality"] = (float(angles[worst]), face_centres[worst])
        skew_inner, _ = self._skewness(self.inner, True)
        skew_outer, _ = self._skewness(self.outer, False)
        skew = np.concatenate((skew_inner, skew_outer))
        worst = int(np.argmax(skew))
        out["skewness"] = (float(skew[worst]), face_centres[worst])
        orientation = np.einsum(
            "ij,ij->i",
            geometry["cell_connection_vector"][self.inner],
            geometry["face_area_vector"][self.inner],
        )
        out["inverted_faces"] = (float(np.sum(orientation <= 0.0)), None)
        out["wall_pyramids"] = (float(np.sum(geometry["wall_distance"][self.outer] <= 0.0)), None)
        if not start:
            residual, cell_positions = self._gcl(step, bdf2, previous_step)
            worst = int(np.argmax(residual))
            out["gcl_error"] = (float(residual[worst]), cell_positions[worst])
        points = motion.deformed_reference(time)[self.moving]
        travel = np.linalg.norm(points - self.previous_points, axis=1) * (solver_step / step)
        number = travel / self.point_size[self.moving]
        worst = int(np.argmax(number))
        out["mesh_courant"] = (float(number[worst]), points[worst])
        self.previous_points = points
        wall = self.zone.wall_corners
        displaced = wall + motion.deformation.kinematics.displacement(wall, time)
        if self.previous_wall is not None:
            moved = np.linalg.norm(displaced - self.previous_wall, axis=1).max()
            out["wall_travel"] = (float(moved) * solver_step / step, None)
        self.previous_wall = displaced
        return out


def _better(name: str, value: float, current: float) -> bool:
    return value < current if _MEASURES[name][1] == "min" else value > current


def _findings(worst, limits: MotionLimits, travel_limit) -> tuple[str, list[str]]:
    """Return the verdict and one line for each exceeded limit."""
    status = "pass"
    lines: list[str] = []

    def raise_to(level: str, text: str) -> None:
        nonlocal status
        lines.append(f"{level.upper()}: {text}")
        if _STATUS_ORDER[level] > _STATUS_ORDER[status]:
            status = level

    for name, (label, direction, _, attribute) in _MEASURES.items():
        entry = worst.get(name)
        if entry is None:
            continue
        place = f" at t = {entry.time:.4g} s"
        if name in _COUNTS:
            if entry.value > 0.0:
                raise_to("fail", f"{label}: {int(entry.value)}{place}")
            continue
        if name == "wall_travel":
            if travel_limit is not None and entry.value > travel_limit:
                raise_to(
                    "warn",
                    f"{label} is {entry.value:.3g} m, over the {travel_limit:.3g} m the coupling allows{place}",
                )
            continue
        warn, fail = getattr(limits, attribute)
        for level, bound in (("fail", fail), ("warn", warn)):
            if bound is None:
                continue
            beyond = entry.value < bound if direction == "min" else entry.value > bound
            if beyond:
                relation = "below" if direction == "min" else "above"
                raise_to(level, f"{label} is {entry.value:.4g}, {relation} {bound:.4g}{place}")
                break
    return status, lines


def _digest(case, mesh, parameters) -> str:
    from ..io.mesh_storage import mesh_digest

    return configuration_digest(
        {
            "revision": REVISION,
            "motion": mesh_motion_to_dict(case.mesh_motion),
            "mesh": mesh_digest(mesh),
            "step": case.numerics.time_step_size,
            "time_scheme": case.numerics.schemes.time_scheme,
            "parameters": parameters,
        }
    )


def _build_mesh(case):
    """Return the case mesh, stored under ``mesh/`` like a run does."""
    from ..mesh.construction import build_or_load_mesh, save_mesh

    source = case.mesh
    if isinstance(source, str | Path) and not Path(source).is_absolute():
        source = case.directory / source
    mesh, stored = build_or_load_mesh(source, cache_path=case.mesh_path)
    generated = callable(getattr(source, "build", None)) or callable(source)
    if generated and not stored:
        save_mesh(mesh, case.mesh_path, case.output)
    return mesh


def check_mesh_motion(
    case,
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
        mesh, the motion and the settings are unchanged.
    quiet : bool, default=False
        Do not print the report.

    Returns
    -------
    MotionCheckReport
        Worst values with their time and place, and the verdict.
    """
    from openonda.runtime import detected_world_size

    from ..core.solver import FVMSolver
    from .deforming import DeformingMeshMotion

    started = wall_clock.monotonic()
    limits = MotionLimits() if limits is None else limits
    if case.mesh_motion is None:
        raise ValueError("The case has no mesh motion to check")
    store = case.directory / "mesh" / f"{case.mesh_name or case.name}_motion_check.json"
    if detected_world_size() > 1:
        # A run relaunches itself under MPI after this check passed in the first process.
        if not store.is_file():
            raise RuntimeError(f"Check the mesh motion before the MPI launch: {store} is missing")
        report = _report_from_dict(json.loads(store.read_text())["report"])
        return report.raise_if_failed()
    mesh = _build_mesh(case)
    parameters = {
        "period": period,
        "samples": samples_per_period,
        "limits": asdict(limits),
        "travel_limit": travel_limit,
    }
    digest = _digest(case, mesh, parameters)
    if reuse and store.is_file():
        stored = json.loads(store.read_text())
        if stored.get("digest") == digest:
            report = _report_from_dict(stored["report"])
            if not quiet:
                print(report.summary() + "\n(stored report of the unchanged case)")
            return report

    with tempfile.TemporaryDirectory(prefix="motion_check_") as scratch:
        # The solver moves the points of the mesh it is given, so it gets a copy.
        serial = replace(case, directory=Path(scratch), variant=None, mesh=deepcopy(mesh), cores=1)
        with FVMSolver(serial) as solver:
            motion = solver.mesh_motion
            if not isinstance(motion, DeformingMeshMotion):
                report = MotionCheckReport(
                    case.name,
                    "pass",
                    int(mesh["n_cells"]),
                    0,
                    [],
                    0.0,
                    0.0,
                    {},
                    {},
                    {},
                    note="The mesh moves rigidly: its cells keep their shape.",
                    seconds=wall_clock.monotonic() - started,
                )
                if not quiet:
                    print(report.summary())
                return report
            report = _run(case, solver, motion, period, samples_per_period, limits, travel_limit)
    report.seconds = wall_clock.monotonic() - started
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"digest": digest, "report": report.to_dict()}, indent=1))
    if not quiet:
        print(report.summary())
    return report


def _run(
    case, solver, motion, period, samples_per_period, limits, travel_limit
) -> MotionCheckReport:
    times, cycle, step = _sample_times(case, period, samples_per_period)
    interval = times[1] - times[0]
    motion.enforce_quality = False
    measures = _ZoneMeasures(solver, motion)
    worst: dict[str, Worst] = {}
    reference: dict[str, float] = {}
    history: dict[str, list[float]] = {name: [] for name in _MEASURES}
    previous_interval = interval
    for index, time in enumerate(times):
        motion.move_to(time)
        bdf2 = case.numerics.schemes.time_scheme == "backward" and index >= 2
        if index == 0:
            values = measures.measure(time, interval, False, interval, step, start=True)
            reference = {name: value for name, (value, _) in values.items()}
        else:
            values = measures.measure(time, interval, bdf2, previous_interval, step, start=False)
        pose = motion.pose
        for name, (value, position) in values.items():
            history[name].append(value)
            if name not in worst or _better(name, value, worst[name].value):
                body = None
                if position is not None:
                    body = tuple(float(c) for c in (position - pose.translation) @ pose.rotation)
                    position = tuple(float(c) for c in position)
                worst[name] = Worst(value, time, position, body)
        motion.accept(time, solver)
        if index > 0:
            # The placement of the first sample is the start, not a solver step.
            solver._n_committed_time_steps += 1
            solver._previous_time_step_size = interval
    status, findings = _findings(worst, limits, travel_limit)
    return MotionCheckReport(
        case.name,
        status,
        int(solver.mesh_data["n_cells"]),
        len(measures.cells),
        [float(t) for t in times],
        cycle,
        step,
        worst,
        reference,
        history,
        findings,
    )


def _report_from_dict(data: dict) -> MotionCheckReport:
    worst = {name: Worst(**entry) for name, entry in data["worst"].items()}
    return MotionCheckReport(**{**data, "worst": worst})
