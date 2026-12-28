"""Output of the vortex lattice: load tables below ``samples/`` and the surface frames for VTK."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import taichi as ti

from openonda.core.vtk_output import write_vtk_dataset

from .loads import compute_per_surface_forces, lift_direction, resolve_reference_velocity

if TYPE_CHECKING:
    from vtkmodules.vtkCommonDataModel import vtkFieldData

    from .solver import VLMSolver

# Lengths [m], pressures times lengths and speeds times lengths below this value give a zero ratio.
_SMALL = 1e-15
# Integrated loads of vlm_forces.csv, in column order.
_FORCE_COLUMNS = (
    "lift_coefficient",
    "drag_coefficient",
    "side_force_coefficient",
    "force_x",
    "force_y",
    "force_z",
    "unsteady_force_x",
    "unsteady_force_y",
    "unsteady_force_z",
    "moment_x",
    "moment_y",
    "moment_z",
    "lift",
    "drag",
    "dynamic_pressure",
    "reference_area",
    "rolling_moment_coefficient",
    "pitching_moment_coefficient",
    "yawing_moment_coefficient",
    "rolling_moment_coefficient_quarter_chord",
    "pitching_moment_coefficient_quarter_chord",
    "yawing_moment_coefficient_quarter_chord",
)


def _append_table(rows: list[dict[str, Any]] | pd.DataFrame, path: Path) -> None:
    """Append ``rows`` to the CSV file at ``path``, with a header when the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def record_forces(
    vlm: VLMSolver, particle_vortex_strength: np.ndarray, time: float, samples_dir: Path
) -> None:
    """Append the loads of the last solve to ``vlm_forces.csv`` and ``vlm_surface_forces.csv``.

    Parameters
    ----------
    vlm : VLMSolver
        Solver of the lattice; nothing is written before its first coupled step.
    particle_vortex_strength : ndarray, shape (n_particles, 3)
        Vector strength of the wake particles in m^3/s.
    time : float
        Physical time in s.
    samples_dir : Path
        Sample directory of the case.
    """
    forces = vlm.last_forces
    if forces is None:
        return
    surface_forces = compute_per_surface_forces(vlm, vlm.density, vlm.reference_velocity)
    units = {
        "force_density": float(vlm.lattice.force_density),
        "force_units": "N",
        "moment_units": "N*m",
    }
    row = {
        "time": time,
        **{name: forces[name] for name in _FORCE_COLUMNS},
        "bound_vortex_strength_y": float(vlm.compute_total_bound_vortex_strength()[1]),
        "wake_vortex_strength_y": float(particle_vortex_strength[:, 1].sum(dtype=np.float64)),
        "n_particles_total": len(particle_vortex_strength),
        **units,
        "reference_speed": float(np.linalg.norm(vlm.reference_velocity)),
        "reference_speed_units": "m/s",
        **{
            key: sum(surface[key] for surface in surface_forces.values())
            for key in ("power", "rotational_power", "translational_power")
        },
    }
    surface_rows = [
        {"time": time, "surface": name, **units, **values}
        for name, values in surface_forces.items()
    ]
    _append_table(surface_rows, samples_dir / "vlm_surface_forces.csv")
    _append_table([row], samples_dir / "vlm_forces.csv")


def _span_axis(bound_legs: np.ndarray) -> np.ndarray:
    """Return the unit mean direction of ``bound_legs`` with a positive largest component.

    The sign makes both halves of a mirrored wing share one axis; fins and rotated blades keep
    their own.
    """
    axis = bound_legs.mean(axis=0)
    length = np.linalg.norm(axis)
    axis = axis / length if length > 1e-12 else np.array([0.0, 1.0, 0.0])
    return -axis if axis[np.argmax(np.abs(axis))] < 0.0 else axis


def _ratio(numerator: float, denominator: float) -> float:
    """Return the ratio, or zero for a vanishing denominator."""
    return numerator / denominator if denominator > _SMALL else 0.0


@dataclass(frozen=True)
class _PanelLoads:
    """Panel arrays and wind axes of a solved lattice for the loading tables."""

    panel_force: np.ndarray
    unsteady_force: np.ndarray
    unsteady_pressure: np.ndarray
    circulation: np.ndarray
    corners: np.ndarray
    bound_midpoint: np.ndarray
    bound_leg: np.ndarray
    relative_velocity: np.ndarray
    leading_midpoint: np.ndarray
    trailing_midpoint: np.ndarray
    chord: np.ndarray
    reference_speed: float
    dynamic_pressure: float
    lift_axis: np.ndarray
    drag_axis: np.ndarray
    density: float

    @classmethod
    def from_solver(cls, vlm: VLMSolver, reference_velocity: np.ndarray) -> _PanelLoads:
        """Return the arrays of the current lattice of ``vlm``."""
        lattice = vlm.lattice
        corners = lattice.panel_corner_position.to_numpy()
        points = lattice.vortex_point_position.to_numpy()
        trailing_midpoint = 0.5 * (corners[:, 3] + corners[:, 2])
        leading_midpoint = 0.5 * (corners[:, 0] + corners[:, 1])
        reference_speed = float(np.linalg.norm(reference_velocity))
        drag_axis = np.asarray(reference_velocity) / reference_speed
        return cls(
            panel_force=lattice.panel_force.to_numpy(),
            unsteady_force=lattice.unsteady_panel_force.to_numpy(),
            unsteady_pressure=lattice.unsteady_pressure_jump_coefficient.to_numpy(),
            circulation=lattice.circulation.to_numpy(),
            corners=corners,
            bound_midpoint=lattice.bound_vortex_midpoint.to_numpy(),
            bound_leg=points[:, 2] - points[:, 1],
            relative_velocity=(
                lattice.bound_vortex_velocity.to_numpy()
                - lattice.bound_kinematic_velocity.to_numpy()
            ),
            leading_midpoint=leading_midpoint,
            trailing_midpoint=trailing_midpoint,
            chord=np.linalg.norm(trailing_midpoint - leading_midpoint, axis=1),
            reference_speed=reference_speed,
            dynamic_pressure=0.5 * vlm.density * reference_speed**2,
            lift_axis=lift_direction(drag_axis),
            drag_axis=drag_axis,
            density=float(vlm.density),
        )

    def strip_rows(
        self, strip: np.ndarray, span_axis: np.ndarray, labels: dict[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Return the spanwise row and the chordwise rows of one strip of panels."""
        circulation = self.circulation[strip]
        panel_chord = self.chord[strip]
        span_coordinate = float(np.mean(self.bound_midpoint[strip] @ span_axis))
        # The strip edges come from the corners, so the strips stay within the physical tips.
        corner_coordinates = self.corners[strip].reshape(-1, 3) @ span_axis
        position = {
            "span_coordinate": span_coordinate,
            "span_coordinate_absolute": abs(span_coordinate),
            "min_span_edge": float(corner_coordinates.min()),
            "max_span_edge": float(corner_coordinates.max()),
        }
        width = max(float(np.mean(np.abs(self.bound_leg[strip] @ span_axis))), 1e-10)
        chord = float(panel_chord.sum())
        relative_velocity = self.relative_velocity[strip]
        relative_speed = float(np.mean(np.linalg.norm(relative_velocity, axis=1)))
        force = self.panel_force[strip].sum(axis=0)
        strip_circulation = float(circulation.sum())
        lift_per_span = float(np.dot(force, self.lift_axis)) / width
        span_row = {
            **labels,
            **position,
            "local_chord": chord,
            "spanwise_station_width": width,
            "circulation": strip_circulation,
            "circulation_magnitude": abs(strip_circulation),
            "relative_speed": relative_speed,
            "section_lift_coefficient_from_circulation": _ratio(
                2.0 * abs(strip_circulation), chord * relative_speed
            ),
            "lift_per_span": lift_per_span,
            "drag_per_span": float(np.dot(force, self.drag_axis)) / width,
            "section_lift_coefficient": _ratio(lift_per_span, self.dynamic_pressure * chord),
            "section_force_x": float(force[0]),
            "section_force_y": float(force[1]),
            "section_force_z": float(force[2]),
            "section_force_units": "N",
            "force_density": self.density,
        }

        leading_midpoint = self.leading_midpoint[strip]
        panel_centre = 0.5 * (leading_midpoint + self.trailing_midpoint[strip])
        chord_fraction = (
            np.linalg.norm(panel_centre - leading_midpoint[0], axis=1) / chord
            if chord > 1e-10
            else np.zeros(len(strip))
        )
        denominator = self.reference_speed * panel_chord
        pressure = np.where(denominator > _SMALL, 2.0 * circulation / denominator, 0.0)
        pressure += self.unsteady_pressure[strip]
        chord_rows = [
            {
                **labels,
                **position,
                "chord_index": i,
                "chord_fraction": float(chord_fraction[i]),
                "panel_chord": float(panel_chord[i]),
                "panel_circulation": float(circulation[i]),
                "circulation_pressure_jump_proxy": float(pressure[i]),
                **_components("panel_force", self.panel_force[panel]),
                "panel_force_units": "N",
                "force_density": self.density,
                **_components("unsteady_force", self.unsteady_force[panel]),
                **_components("relative_velocity", relative_velocity[i]),
                "relative_velocity_units": "m/s",
                **_components("bound", self.bound_midpoint[panel]),
            }
            for i, panel in enumerate(strip)
        ]
        return span_row, chord_rows


def _components(name: str, vector: np.ndarray) -> dict[str, float]:
    """Return the columns ``name_x``, ``name_y`` and ``name_z`` of a vector."""
    return {f"{name}_{axis}": float(value) for axis, value in zip("xyz", vector, strict=True)}


def _surface_strips(
    vlm: VLMSolver, surface: str
) -> Iterator[tuple[dict[str, Any], np.ndarray, np.ndarray]]:
    """Yield the labels, the panel grid of the block and the panels of every strip of a surface."""
    surface_panels = vlm.surface_panels[surface]
    wings = list(vlm.aircraft.wings.items())
    for block in vlm.lattice.segment_blocks:
        if not surface_panels.start <= block.start < surface_panels.stop:
            continue
        wing_uid, wing = wings[block.wing_id]
        segment_uid = list(wing.segments)[block.segment_id]
        half = "mirror" if block.is_mirrored else "orig"
        for index, strip in enumerate(block.grid):
            labels = {
                "wing_uid": wing_uid,
                "segment_uid": segment_uid,
                "station_id": f"{wing_uid}:{segment_uid}:{half}:{index}",
                "half": half,
                "span_index": index,
            }
            yield labels, block.grid, strip


def loading_distributions(
    vlm: VLMSolver, surface: str, reference_velocity: np.ndarray
) -> dict[str, pd.DataFrame]:
    """Return the ``spanwise`` and ``chordwise`` loading tables of one surface of a solved lattice.

    The rows run from root to tip in each half. ``span_coordinate_normalized`` spans [-1, 1] between
    the tips, so the strip centres stay inside it.
    """
    loads = _PanelLoads.from_solver(vlm, reference_velocity)
    span_rows: list[dict[str, Any]] = []
    chord_rows: list[dict[str, Any]] = []
    for labels, grid, strip in _surface_strips(vlm, surface):
        axis = _span_axis(loads.bound_leg[grid.ravel()])
        span_row, strip_chord_rows = loads.strip_rows(strip, axis, labels)
        span_rows.append(span_row)
        chord_rows.extend(strip_chord_rows)
    order = ["half", "span_coordinate_absolute"]
    tables = {
        "spanwise": pd.DataFrame(span_rows).sort_values(order).reset_index(drop=True),
        "chordwise": pd.DataFrame(chord_rows)
        .sort_values([*order, "chord_index"])
        .reset_index(drop=True),
    }
    lower = float(tables["spanwise"]["min_span_edge"].min())
    upper = float(tables["spanwise"]["max_span_edge"].max())
    span, centre = max(upper - lower, 1e-10), 0.5 * (upper + lower)
    for table in tables.values():
        table["span_coordinate_normalized"] = 2.0 * (table["span_coordinate"] - centre) / span
    return tables


def record_loading(vlm: VLMSolver, time: float, samples_dir: Path) -> None:
    """Append the loading of every surface to ``vlm_spanwise_*.csv`` and ``vlm_chordwise_*.csv``.

    Nothing is written before the first solve; ``time`` is in s.
    """
    if not vlm.solved:
        return
    reference_velocity = vlm.reference_velocity
    if reference_velocity is None:
        reference_velocity = resolve_reference_velocity(vlm)
    for surface in vlm.surfaces:
        for direction, table in loading_distributions(vlm, surface, reference_velocity).items():
            table.insert(0, "time", time)
            table.insert(1, "surface", surface)
            _append_table(table, samples_dir / f"{table_name(direction, surface)}.csv")


def table_name(direction: str, surface: str) -> str:
    """Return the file stem of the ``spanwise`` or ``chordwise`` loading table of ``surface``."""
    return f"vlm_{direction}_{surface.replace('/', '_').replace(' ', '_')}"


# Lattice fields written as cell data of the surface frames.
CELL_FIELDS = (
    "area",
    "normal",
    "is_trailing_edge",
    "is_leading_edge",
    "wing_id",
    "segment_id",
    "is_mirrored",
    "circulation",
    "cumulative_circulation",
    "bound_vortex_velocity",
    "bound_external_velocity",
    "bound_relative_velocity",
    "velocity",
    "kinematic_velocity",
    "relative_velocity",
    "panel_force",
    "unsteady_panel_force",
    "panel_moment_correction",
    "unsteady_pressure_jump_coefficient",
)
# Definitions stored with every surface frame.
_FRAME_NOTES = {
    "velocity_frame": "inertial fluid velocity at collocation points [m/s]",
    "relative_velocity_definition": "relative_velocity = velocity - kinematic_velocity [m/s]",
    "bound_velocity_frame": "inertial fluid velocity at bound-vortex midpoints [m/s]",
    "bound_relative_velocity_definition": (
        "bound_relative_velocity = bound_vortex_velocity - bound_kinematic_velocity [m/s]"
    ),
    "cell_association": "all VLM fields are cell-centred; panel_id is lattice order",
    "circulation_pressure_jump_proxy_definition": (
        "2*circulation/(reference_speed*panel_chord) + unsteady contribution when present"
    ),
}


def _panel_fields(vlm: VLMSolver) -> dict[str, np.ndarray]:
    """Return the cell data of a surface frame in output order."""
    lattice = vlm.lattice
    fields = {name: getattr(lattice, name).to_numpy() for name in CELL_FIELDS}
    for name, values in fields.items():
        if not np.isfinite(values).all():
            raise ValueError(f"The VLM field {name} has nonfinite values")
    corners = lattice.panel_corner_position.to_numpy()
    if not np.isfinite(corners).all():
        raise ValueError("The VLM panel corners have nonfinite values")
    points = lattice.vortex_point_position.to_numpy()
    count = lattice.n_panels
    chord = np.linalg.norm(
        0.5 * (corners[:, 3] + corners[:, 2] - corners[:, 0] - corners[:, 1]), axis=1
    )

    def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        """Return the ratio, zero where the denominator vanishes."""
        zero = np.zeros(count, dtype=corners.dtype)
        return np.divide(numerator, denominator, out=zero, where=denominator > _SMALL)

    pressure = divide(2.0 * fields["circulation"], lattice.reference_speed * chord)
    pressure += fields["unsteady_pressure_jump_coefficient"]
    fields |= {
        "panel_id": np.arange(count, dtype=np.int32),
        "panel_centre": corners.mean(axis=1),
        "panel_chord": chord,
        "bound_vortex_leg": points[:, 2] - points[:, 1],
        "circulation_pressure_jump_proxy": pressure,
    }
    if lattice.force_density is not None:
        fields["panel_normal_load_coefficient"] = divide(
            np.sum(fields["panel_force"] * fields["normal"], axis=1),
            0.5 * lattice.force_density * lattice.reference_speed**2 * fields["area"],
        )
    return fields


def write_lattice_vtk(vlm: VLMSolver, filename: Path | str, *, time: float) -> Path:
    """Write the lattice and its loads as VTK PolyData with one cell per panel.

    Neither the motion nor the loads are updated. ``circulation_pressure_jump_proxy`` is the
    pressure jump of a lifting surface with the circulation of the panel, in units of the reference
    dynamic pressure; ``panel_normal_load_coefficient`` normalizes the actual normal force. It is
    left out before the first load evaluation.

    Parameters
    ----------
    vlm : VLMSolver
        Solver with a generated mesh; an unsolved lattice is written with zero loads.
    filename : path-like
        Output ``.vtp`` file, replaced atomically.
    time : float
        Physical time in s, stored as ``time`` and as the ``TimeValue`` that VTK readers expect.

    Raises
    ------
    ValueError
        If the time or a panel value is not finite.
    """
    from vtk import vtkCellArray, vtkPoints, vtkPolyData, vtkStringArray
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    if not np.isfinite(time):
        raise ValueError("The time of a VLM surface frame must be finite")
    if not vlm.solved:
        vlm.logger.warning("VLM is unsolved; saving geometry without solved loads")
    ti.sync()
    lattice = vlm.lattice
    corners = lattice.panel_corner_position.to_numpy().reshape(-1, 3)
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(corners), deep=True))
    cells = vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(np.arange(lattice.n_panels + 1, dtype=np.int64) * 4, deep=True),
        numpy_to_vtkIdTypeArray(np.arange(len(corners), dtype=np.int64), deep=True),
    )
    surface = vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(cells)

    def add(data: vtkFieldData, name: str, values: np.ndarray) -> None:
        """Attach a copy of ``values`` as the array ``name``."""
        array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
        array.SetName(name)
        data.AddArray(array)

    for name, values in _panel_fields(vlm).items():
        add(surface.GetCellData(), name, values)
    surface.GetCellData().SetActiveScalars("circulation")
    for name in ("time", "TimeValue"):
        add(surface.GetFieldData(), name, np.array([time], dtype=np.float64))
    notes = dict(_FRAME_NOTES)
    if lattice.force_density is None:
        notes["panel_force_definition"] = "panel_force is zero before the first load evaluation"
    else:
        add(surface.GetFieldData(), "force_density", np.array([lattice.force_density]))
        notes["panel_force_definition"] = "panel_force is dimensional force [N] at force_density"
        notes["panel_normal_load_coefficient_definition"] = (
            "dot(panel_force, normal)/(0.5*force_density*reference_speed^2*area)"
        )
    for name, text in notes.items():
        array = vtkStringArray()
        array.SetName(name)
        array.InsertNextValue(text)
        surface.GetFieldData().AddArray(array)
    return write_vtk_dataset(surface, Path(filename))
