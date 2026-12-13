"""
VLM output: the force and loading tables (``vlm_forces.csv``, ``vlm_surface_forces.csv``,
span- and chord-wise loading) and the lattice surface for VTK.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from openonda.core.vtk_output import write_vtk_dataset

from .loads import compute_per_surface_forces, lift_direction, resolve_reference_velocity

if TYPE_CHECKING:
    from vtkmodules.vtkCommonDataModel import vtkFieldData

    from ..particles.container import Particles
    from .solver import VLMSolver


class VLMDiagnostics:
    """Static helpers for recording VLM diagnostics and writing CSV output."""

    @staticmethod
    def record_vlm_diagnostics(
        vlm_solver: VLMSolver,
        particles: Particles,
        particle_vortex_strength: np.ndarray,
        time: float,
        samples_dir: Path,
    ) -> None:
        """Record VLM force and vector-strength scalars and flush one solver sample.

        Parameters
        ----------
        vlm_solver:
            Active ``VLMSolver`` instance.
        particles:
            Current ``Particles`` container (for particle count).
        particle_vortex_strength:
            Vortex-strength array (N, 3) for the current particles [m^3/s].
        time:
            Current simulation time [s].
        samples_dir:
            Sample directory of the case; the table is ``vlm_forces.csv``.
        """
        if vlm_solver is None or vlm_solver._last_forces is None:
            return
        forces = vlm_solver._last_forces
        # Use the same integrated three-leg field as the solver budget. A
        # quarter-chord-only reconstruction is wrong for tapered/twisted wings.
        bound_vortex_strength = vlm_solver.compute_total_bound_vortex_strength()
        bound_vortex_strength_y = float(bound_vortex_strength[1])

        n_p = particles.n_particles_total
        wake_vortex_strength_y = float(particle_vortex_strength[:, 1].sum(dtype=np.float64))

        # Coupled VLM is an owned VPM component.  The caller reaches this
        # method only after an accepted VPM step, so every row belongs to the
        # solver's accepted clock; no VLM-specific cadence may skip it.
        VLMDiagnostics.export_forces_csv(
            vlm_solver,
            forces,
            bound_vortex_strength_y,
            wake_vortex_strength_y,
            n_p,
            time,
            samples_dir,
        )

    # CSV export

    @staticmethod
    def export_forces_csv(
        vlm_solver: VLMSolver,
        forces: dict,
        bound_vortex_strength: float,
        wake_vortex_strength: float,
        n_p: int,
        time: float,
        samples_dir: Path,
    ) -> None:
        """Append one row to ``<samples_dir>/vlm_forces.csv``.

        Parameters
        ----------
        vlm_solver:
            Active ``VLMSolver`` instance.
        forces:
            Force dict returned by ``vlm_solver.compute_forces()``.
        bound_vortex_strength, wake_vortex_strength:
            Pre-computed bound and wake y-components of vector strength [m^3/s].
        n_p:
            Number of VPM particles at this step.
        time:
            Current simulation time [s].
        samples_dir:
            Sample directory of the case.
        """
        import pandas as pd

        samples_dir.mkdir(parents=True, exist_ok=True)
        csv_path = samples_dir / "vlm_forces.csv"

        force_density = float(vlm_solver._force_density)
        reference_velocity = vlm_solver._last_reference_velocity
        if reference_velocity is None:
            reference_velocity = vlm_solver.freestream_velocity
        reference_speed = (
            float(np.linalg.norm(reference_velocity)) if reference_velocity is not None else 0.0
        )

        row = {
            "time": time,
            "lift_coefficient": forces.get("lift_coefficient", 0.0),
            "drag_coefficient": forces.get("drag_coefficient", 0.0),
            "side_force_coefficient": forces.get("side_force_coefficient", 0.0),
            "force_x": forces.get("force_x", 0.0),
            "force_y": forces.get("force_y", 0.0),
            "force_z": forces.get("force_z", 0.0),
            "unsteady_force_x": forces.get("unsteady_force_x", 0.0),
            "unsteady_force_y": forces.get("unsteady_force_y", 0.0),
            "unsteady_force_z": forces.get("unsteady_force_z", 0.0),
            "moment_x": forces.get("moment_x", 0.0),
            "moment_y": forces.get("moment_y", 0.0),
            "moment_z": forces.get("moment_z", 0.0),
            "lift": forces.get("lift", 0.0),
            "drag": forces.get("drag", 0.0),
            "dynamic_pressure": forces.get("dynamic_pressure", 0.0),
            "reference_area": forces.get("reference_area", 0.0),
            "rolling_moment_coefficient": forces.get("rolling_moment_coefficient", 0.0),
            "pitching_moment_coefficient": forces.get("pitching_moment_coefficient", 0.0),
            "yawing_moment_coefficient": forces.get("yawing_moment_coefficient", 0.0),
            "rolling_moment_coefficient_quarter_chord": forces.get(
                "rolling_moment_coefficient_quarter_chord", 0.0
            ),
            "pitching_moment_coefficient_quarter_chord": forces.get(
                "pitching_moment_coefficient_quarter_chord", 0.0
            ),
            "yawing_moment_coefficient_quarter_chord": forces.get(
                "yawing_moment_coefficient_quarter_chord", 0.0
            ),
            "bound_vortex_strength_y": bound_vortex_strength,
            "wake_vortex_strength_y": wake_vortex_strength,
            "n_particles_total": n_p,
            "force_density": force_density,
            "force_units": "N",
            "moment_units": "N*m",
            "reference_speed": reference_speed,
            "reference_speed_units": "m/s",
        }
        reference_velocity = vlm_solver._last_reference_velocity
        if reference_velocity is None:
            reference_velocity = vlm_solver.freestream_velocity
        surface_forces = compute_per_surface_forces(
            vlm_solver, vlm_solver.density, reference_velocity
        )
        for key in ("power", "rotational_power", "translational_power"):
            row[key] = sum(surface[key] for surface in surface_forces.values())
        surfaces_path = csv_path.with_name("vlm_surface_forces.csv")
        pd.DataFrame(
            [
                {
                    "time": time,
                    "surface": name,
                    "force_density": force_density,
                    "force_units": "N",
                    "moment_units": "N*m",
                    **values,
                }
                for name, values in surface_forces.items()
            ]
        ).to_csv(surfaces_path, mode="a", header=not surfaces_path.exists(), index=False)
        df = pd.DataFrame([row])
        if not csv_path.exists():
            df.to_csv(csv_path, index=False)
        else:
            df.to_csv(csv_path, mode="a", header=False, index=False)


def _block_span_direction(
    vortex_point_position: np.ndarray, panel_index_grid: np.ndarray
) -> np.ndarray:
    """Return the unit span axis of one panel block from its bound vortex legs.

    The axis follows the bound legs, so fins and rotated blades get their own
    span axis; its largest component is positive so both halves share it.
    """
    block_bound_vortex_leg = (
        vortex_point_position[panel_index_grid.ravel(), 2]
        - vortex_point_position[panel_index_grid.ravel(), 1]
    )
    span_direction = block_bound_vortex_leg.mean(axis=0)
    span_direction_magnitude = np.linalg.norm(span_direction)
    span_direction = (
        span_direction / span_direction_magnitude
        if span_direction_magnitude > 1e-12
        else np.array([0.0, 1.0, 0.0])
    )
    dominant_span_axis = int(np.argmax(np.abs(span_direction)))
    if span_direction[dominant_span_axis] < 0.0:
        span_direction = -span_direction
    return span_direction


@dataclass(frozen=True)
class _PanelLoads:
    """Per-panel lattice arrays and reference values for one loading extraction."""

    panel_force: np.ndarray
    unsteady_force: np.ndarray
    unsteady_cp: np.ndarray
    circulation: np.ndarray
    panel_corner_position: np.ndarray
    bound_vortex_midpoint: np.ndarray
    bound_vortex_velocity: np.ndarray
    kinematic_velocity: np.ndarray
    vortex_point_position: np.ndarray
    leading_edge_midpoint: np.ndarray
    trailing_edge_midpoint: np.ndarray
    panel_chord: np.ndarray
    freestream_speed: float
    dynamic_pressure: float
    lift_axis: np.ndarray
    drag_direction: np.ndarray
    density: float

    @classmethod
    def from_solver(
        cls, vlm_solver: VLMSolver, reference_velocity: np.ndarray, density: float
    ) -> _PanelLoads:
        """Return the per-panel arrays of a solved lattice in wind axes."""
        lattice = vlm_solver.lattice
        n_panels = lattice.n_panels
        panel_corner_position = lattice.panel_corner_position.to_numpy()[:n_panels]
        freestream_speed = float(np.linalg.norm(reference_velocity))
        reference_direction = np.asarray(reference_velocity) / np.linalg.norm(reference_velocity)
        # The panel chord runs from the leading-edge midpoint (P+Q)/2 to the
        # trailing-edge midpoint (S+R)/2 of the panel corners.
        trailing_edge_midpoint = 0.5 * (panel_corner_position[:, 3] + panel_corner_position[:, 2])
        leading_edge_midpoint = 0.5 * (panel_corner_position[:, 0] + panel_corner_position[:, 1])
        return cls(
            panel_force=lattice.get_forces(),
            unsteady_force=lattice.unsteady_panel_force.to_numpy()[:n_panels],
            unsteady_cp=lattice.unsteady_pressure_jump_coefficient.to_numpy()[:n_panels],
            circulation=lattice.get_circulation(),
            panel_corner_position=panel_corner_position,
            bound_vortex_midpoint=lattice.bound_vortex_midpoint.to_numpy()[:n_panels],
            bound_vortex_velocity=lattice.bound_vortex_velocity.to_numpy()[:n_panels],
            kinematic_velocity=lattice.bound_kinematic_velocity.to_numpy()[:n_panels],
            vortex_point_position=lattice.vortex_point_position.to_numpy()[:n_panels],
            leading_edge_midpoint=leading_edge_midpoint,
            trailing_edge_midpoint=trailing_edge_midpoint,
            panel_chord=np.linalg.norm(trailing_edge_midpoint - leading_edge_midpoint, axis=1),
            freestream_speed=freestream_speed,
            dynamic_pressure=0.5 * density * freestream_speed**2,
            lift_axis=lift_direction(reference_direction),
            drag_direction=reference_direction.copy(),
            density=density,
        )

    def station_rows(
        self,
        station_panel_indices: np.ndarray,
        span_direction: np.ndarray,
        labels: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Return the spanwise row and the chordwise rows of one span station."""
        station_panel_force = self.panel_force[station_panel_indices]
        station_circulation = self.circulation[station_panel_indices]
        station_panel_chord = self.panel_chord[station_panel_indices]
        station_bound_vortex_midpoint = self.bound_vortex_midpoint[station_panel_indices]
        station_relative_velocity = (
            self.bound_vortex_velocity[station_panel_indices]
            - self.kinematic_velocity[station_panel_indices]
        )
        span_coordinate = float(np.mean(station_bound_vortex_midpoint @ span_direction))
        # Strip edges come from the panel corners, so a cell-centred circulation
        # stays inside the physical tips in normalized plots.
        station_corner_coordinates = (
            self.panel_corner_position[station_panel_indices].reshape(-1, 3) @ span_direction
        )
        edges = {
            "span_coordinate": span_coordinate,
            "span_coordinate_absolute": abs(span_coordinate),
            "min_span_edge": float(station_corner_coordinates.min()),
            "max_span_edge": float(station_corner_coordinates.max()),
        }
        # The station width is the bound-leg length (V3-V2) projected on the span axis.
        bound_vortex_leg = (
            self.vortex_point_position[station_panel_indices, 2]
            - self.vortex_point_position[station_panel_indices, 1]
        )
        spanwise_station_width = float(np.mean(np.abs(bound_vortex_leg @ span_direction)))
        spanwise_station_width = max(spanwise_station_width, 1e-10)
        local_chord = float(station_panel_chord.sum())
        local_relative_speed = float(np.mean(np.linalg.norm(station_relative_velocity, axis=1)))

        section_force = station_panel_force.sum(axis=0)
        section_lift = float(np.dot(section_force, self.lift_axis))
        section_drag = float(np.dot(section_force, self.drag_direction))
        section_circulation = float(station_circulation.sum())
        circulation_magnitude = abs(section_circulation)
        lift_per_span = section_lift / spanwise_station_width
        drag_per_span = section_drag / spanwise_station_width
        section_lift_coefficient = (
            lift_per_span / (self.dynamic_pressure * local_chord)
            if self.dynamic_pressure * local_chord > 1e-15
            else 0.0
        )
        section_lift_coefficient_from_circulation = (
            2.0 * circulation_magnitude / (local_chord * local_relative_speed)
            if local_chord * local_relative_speed > 1e-15
            else 0.0
        )
        span_row = {
            **labels,
            **edges,
            "local_chord": local_chord,
            "spanwise_station_width": spanwise_station_width,
            "circulation": section_circulation,
            "circulation_magnitude": circulation_magnitude,
            "relative_speed": local_relative_speed,
            "section_lift_coefficient_from_circulation": section_lift_coefficient_from_circulation,
            "lift_per_span": lift_per_span,
            "drag_per_span": drag_per_span,
            "section_lift_coefficient": section_lift_coefficient,
            "section_force_x": float(section_force[0]),
            "section_force_y": float(section_force[1]),
            "section_force_z": float(section_force[2]),
            "section_force_units": "N",
            "force_density": float(self.density),
        }

        station_leading_edge_midpoint = self.leading_edge_midpoint[station_panel_indices]
        panel_chord_centre = 0.5 * (
            station_leading_edge_midpoint + self.trailing_edge_midpoint[station_panel_indices]
        )
        # The chord fraction is the distance of each panel centre from the station's leading edge.
        if local_chord > 1e-10:
            chord_fraction = (
                np.linalg.norm(panel_chord_centre - station_leading_edge_midpoint[0], axis=1)
                / local_chord
            )
        else:
            chord_fraction = np.zeros(len(station_panel_indices))
        pressure_coefficient_denominator = self.freestream_speed * station_panel_chord
        circulation_pressure_jump_proxy = np.where(
            pressure_coefficient_denominator > 1e-15,
            2.0 * station_circulation / pressure_coefficient_denominator,
            0.0,
        )
        circulation_pressure_jump_proxy += self.unsteady_cp[station_panel_indices]
        chord_rows = []
        for i, panel in enumerate(station_panel_indices):
            chord_rows.append(
                {
                    **labels,
                    **edges,
                    "chord_index": i,
                    "chord_fraction": float(chord_fraction[i]),
                    "panel_chord": float(station_panel_chord[i]),
                    "panel_circulation": float(station_circulation[i]),
                    "circulation_pressure_jump_proxy": float(circulation_pressure_jump_proxy[i]),
                    "panel_force_x": float(station_panel_force[i, 0]),
                    "panel_force_y": float(station_panel_force[i, 1]),
                    "panel_force_z": float(station_panel_force[i, 2]),
                    "panel_force_units": "N",
                    "force_density": float(self.density),
                    "unsteady_force_x": float(self.unsteady_force[panel, 0]),
                    "unsteady_force_y": float(self.unsteady_force[panel, 1]),
                    "unsteady_force_z": float(self.unsteady_force[panel, 2]),
                    "relative_velocity_x": float(station_relative_velocity[i, 0]),
                    "relative_velocity_y": float(station_relative_velocity[i, 1]),
                    "relative_velocity_z": float(station_relative_velocity[i, 2]),
                    "relative_velocity_units": "m/s",
                    "bound_x": float(station_bound_vortex_midpoint[i, 0]),
                    "bound_y": float(station_bound_vortex_midpoint[i, 1]),
                    "bound_z": float(station_bound_vortex_midpoint[i, 2]),
                }
            )
        return span_row, chord_rows


def _sorted_distributions(pd: Any, full_span: list[dict], full_chord: list[dict]) -> dict[str, Any]:
    """Return the span and chord tables sorted root to tip with a normalized span.

    The normalized span uses the strip edges, so panel-centred stations stay
    strictly inside [-1, 1] and the tips remain free for a zero-circulation closure.
    """
    df_span = (
        pd.DataFrame(full_span)
        .sort_values(["half", "span_coordinate_absolute"])
        .reset_index(drop=True)
    )
    df_chord = (
        pd.DataFrame(full_chord)
        .sort_values(["half", "span_coordinate_absolute", "chord_index"])
        .reset_index(drop=True)
    )
    if not df_span.empty:
        span_min = float(df_span["min_span_edge"].min())
        span_max = float(df_span["max_span_edge"].max())
        b = span_max - span_min
        b = max(b, 1e-10)
        y_mid = 0.5 * (span_max + span_min)
        df_span["span_coordinate_normalized"] = 2.0 * (df_span["span_coordinate"] - y_mid) / b
        df_chord["span_coordinate_normalized"] = 2.0 * (df_chord["span_coordinate"] - y_mid) / b
    else:
        df_span["span_coordinate_normalized"] = np.nan
        df_chord["span_coordinate_normalized"] = np.nan
    return {"spanwise": df_span, "chordwise": df_chord}


class VLMLoadingDistribution:
    """Static helpers for extracting and exporting chord/span loading distributions."""

    # Record hook called by the solver

    @staticmethod
    def record_loading_distributions(
        vlm_solver: VLMSolver,
        time: float,
        samples_dir: Path,
    ) -> None:
        """Export mandatory solver-clock loading distributions for each surface.

        Coupled VLM output is dispatched by the owning VPM accepted-step
        run. Output failures propagate so a run cannot claim success
        while required scientific samples are missing.
        """
        reference_velocity = vlm_solver._last_reference_velocity
        if reference_velocity is None:
            reference_velocity = resolve_reference_velocity(vlm_solver)
        density = vlm_solver.density

        for surface_name in vlm_solver.surfaces:
            distributions = VLMLoadingDistribution.extract_distributions(
                vlm_solver, surface_name, reference_velocity, density
            )
            VLMLoadingDistribution.export_distribution_csv(
                vlm_solver,
                surface_name,
                distributions,
                time,
                samples_dir,
            )

    # Grid index

    @staticmethod
    def build_surface_grid_index(vlm_solver: VLMSolver, surface_name: str) -> list[dict]:
        """Return one entry per (wing, segment) block belonging to surface_name.

        Each entry:
          wing_uid, segment_uid, segment_id, n_chordwise_panels, n_spanwise_panels, symmetry,
          original_panel_indices  : np.ndarray (n_spanwise_panels, n_chordwise_panels) of panel flat indices,
          mirrored_panel_indices: np.ndarray (n_spanwise_panels, n_chordwise_panels) | None
        """
        surface_panels = vlm_solver._surface_panels[surface_name]
        blocks = {
            (block["wing_id"], block["segment_order"], block["is_mirrored"]): block
            for block in vlm_solver.lattice.segment_blocks
        }

        def panel_indices(block: dict) -> np.ndarray:
            first = block["start"]
            return np.arange(first, first + block["nc"] * block["ns"]).reshape(
                block["ns"], block["nc"]
            )

        surface_blocks: list[dict] = []
        global_segment_id = 0  # sequential segment ID across all wings of the aircraft
        for wing_id, (wing_uid, wing) in enumerate(vlm_solver.aircraft.wings.items()):
            for segment_order, (segment_uid, segment) in enumerate(wing.segments.items()):
                original = blocks[(wing_id, segment_order, False)]
                mirrored = blocks.get((wing_id, segment_order, True))
                if surface_panels.start <= original["start"] < surface_panels.stop:
                    surface_blocks.append(
                        {
                            "wing_uid": wing_uid,
                            "segment_uid": segment_uid,
                            "segment_id": global_segment_id,
                            "n_chordwise_panels": segment.n_chordwise_panels,
                            "n_spanwise_panels": segment.n_spanwise_panels,
                            "symmetry": wing.symmetry,
                            "original_panel_indices": panel_indices(original),
                            "mirrored_panel_indices": (
                                None if mirrored is None else panel_indices(mirrored)
                            ),
                        }
                    )
                global_segment_id += 1

        return surface_blocks

    # Extraction

    @staticmethod
    def extract_distributions(
        vlm_solver: VLMSolver,
        surface_name: str,
        reference_velocity: np.ndarray | None,
        density: float,
    ) -> dict[str, Any]:
        """Extract spanwise and chordwise loading from existing per-panel arrays.

        Returns {'spanwise': pd.DataFrame, 'chordwise': pd.DataFrame}.

        Raises ValueError if the solver is solved and ``reference_velocity`` is
        missing or zero.
        """
        import pandas as pd

        if not vlm_solver._solved:
            return {"spanwise": pd.DataFrame(), "chordwise": pd.DataFrame()}

        if reference_velocity is None or np.linalg.norm(reference_velocity) <= 1e-10:
            raise ValueError(
                "Loading distributions need a nonzero reference velocity; "
                "the VLM solver has not advanced and none was given"
            )
        loads = _PanelLoads.from_solver(vlm_solver, reference_velocity, density)
        full_span: list[dict] = []
        full_chord: list[dict] = []
        for surface_block in VLMLoadingDistribution.build_surface_grid_index(
            vlm_solver, surface_name
        ):
            for half, panel_index_grid in [
                ("orig", surface_block["original_panel_indices"]),
                ("mirror", surface_block["mirrored_panel_indices"]),
            ]:
                if panel_index_grid is None:
                    continue
                span_direction = _block_span_direction(
                    loads.vortex_point_position, panel_index_grid
                )
                for j in range(surface_block["n_spanwise_panels"]):
                    wing_uid = surface_block["wing_uid"]
                    segment_uid = surface_block["segment_uid"]
                    labels = {
                        "wing_uid": wing_uid,
                        "segment_uid": segment_uid,
                        "station_id": f"{wing_uid}:{segment_uid}:{half}:{j}",
                        "half": half,
                        "span_index": j,
                    }
                    span_row, chord_rows = loads.station_rows(
                        panel_index_grid[j], span_direction, labels
                    )
                    full_span.append(span_row)
                    full_chord.extend(chord_rows)
        return _sorted_distributions(pd, full_span, full_chord)

    # EXPORT

    @staticmethod
    def export_distribution_csv(
        vlm_solver: VLMSolver,
        surface_name: str,
        distributions: dict[str, Any],
        time: float,
        samples_dir: Path,
    ) -> None:
        """Append one time-step's distributions to the per-surface CSVs."""
        import pandas as pd

        samples_dir.mkdir(parents=True, exist_ok=True)

        safe_name = surface_name.replace("/", "_").replace(" ", "_")

        for key, fname_tpl in [
            ("spanwise", f"vlm_spanwise_{safe_name}.csv"),
            ("chordwise", f"vlm_chordwise_{safe_name}.csv"),
        ]:
            df: pd.DataFrame = distributions.get(key, pd.DataFrame())
            if df.empty:
                continue

            # prepend metadata columns
            df = df.copy()
            df.insert(0, "time", time)
            df.insert(1, "surface", surface_name)

            csv_path = samples_dir / fname_tpl
            if not csv_path.exists():
                df.to_csv(csv_path, index=False)
            else:
                df.to_csv(csv_path, mode="a", header=False, index=False)


# Optional fields are exported only when present in the recorded state.
# In particular, absent unsteady loads must never be presented as measured zeros.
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


def write_lattice_vtk(vlm_solver: VLMSolver, filename: Path | str, *, time: float) -> Path:
    """Atomically write the accepted lattice and its loads as PolyData.

    The lattice is written as it is: motion is not advanced and loads are not
    recomputed. Panel corners retain their stored precision. ``velocity`` and
    ``bound_vortex_velocity`` are inertial fluid velocities; the corresponding
    ``relative_velocity`` fields subtract the prescribed body motion. Circulation
    is in [m^2/s], and ``panel_force`` is the force in newtons at the solve
    density when the lattice records a force density. The dimensionless
    ``circulation_pressure_jump_proxy`` combines the circulation-based
    lifting-surface estimate and any recorded unsteady contribution. It is
    distinct from ``panel_normal_load_coefficient``, which normalizes the
    actual normal panel force. All fields are selectable in ParaView.
    """
    from vtk import vtkCellArray, vtkPoints, vtkPolyData
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    if not vlm_solver._solved:
        vlm_solver.logger.warning("VLM is unsolved; saving geometry without solved loads")
    lattice = vlm_solver.lattice
    ti.sync()
    fields = {
        name: getattr(lattice, name).to_numpy()[: lattice.n_panels]
        for name in ("panel_corner_position", "vortex_point_position", *CELL_FIELDS)
    }
    reference_speed = lattice.reference_speed
    force_density = lattice.force_density

    corners = np.asarray(fields["panel_corner_position"])
    if corners.ndim != 3 or corners.shape[1:] != (4, 3) or not np.isfinite(corners).all():
        raise ValueError("VLM surface corners must be finite with shape (panels, 4, 3)")
    if not np.isfinite(time) or not np.isfinite(reference_speed):
        raise ValueError("VLM surface time and reference speed must be finite")
    count = len(corners)
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(corners.reshape(-1, 3)), deep=True))
    cells = vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(np.arange(count + 1, dtype=np.int64) * 4, deep=True),
        numpy_to_vtkIdTypeArray(np.arange(count * 4, dtype=np.int64), deep=True),
    )
    surface = vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(cells)

    def add(data: vtkFieldData, name: str, values: np.ndarray) -> None:
        """Attach a named deep-copy array to VTK cell or field data."""
        array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
        array.SetName(name)
        data.AddArray(array)

    computed_area = None
    if "area" not in fields:
        # Geometry determines area independently of the stored solution.
        # Reuse this value when normalizing the recorded normal force.
        computed_area = 0.5 * np.linalg.norm(
            np.cross(
                corners[:, 2] - corners[:, 0],
                corners[:, 1] - corners[:, 3],
            ),
            axis=1,
        )
        if not np.isfinite(computed_area).all():
            raise ValueError("Invalid geometry-derived VLM panel area")

    cell_data = surface.GetCellData()
    for name in CELL_FIELDS:
        if name in fields:
            values = np.asarray(fields[name])
            if values.shape not in ((count,), (count, 3)) or not np.isfinite(values).all():
                raise ValueError(f"Invalid saved VLM field {name}")
            add(cell_data, name, values)
    add(cell_data, "panel_id", np.arange(count, dtype=np.int32))
    add(cell_data, "panel_centre", corners.mean(axis=1))
    chord = np.linalg.norm(
        0.5 * (corners[:, 3] + corners[:, 2] - corners[:, 0] - corners[:, 1]),
        axis=1,
    )
    add(cell_data, "panel_chord", chord)
    if computed_area is not None:
        add(cell_data, "area", computed_area)
    if "vortex_point_position" in fields:
        vortex = np.asarray(fields["vortex_point_position"])
        add(cell_data, "bound_vortex_leg", vortex[:, 2] - vortex[:, 1])
    if "circulation" in fields:
        denominator = reference_speed * chord
        pressure = np.divide(
            2.0 * fields["circulation"],
            denominator,
            out=np.zeros(count, dtype=corners.dtype),
            where=denominator > 1e-15,
        )
        if "unsteady_pressure_jump_coefficient" in fields:
            pressure += fields["unsteady_pressure_jump_coefficient"]
        add(cell_data, "circulation_pressure_jump_proxy", pressure)
        cell_data.SetActiveScalars("circulation")
    if force_density is not None:
        force_density = float(force_density)
        if not np.isfinite(force_density) or force_density <= 0.0:
            raise ValueError("VLM force density must be finite and positive")
        area = np.asarray(fields["area"]) if "area" in fields else computed_area
        if {"panel_force", "normal"} <= set(fields) and area is not None:
            denominator = 0.5 * force_density * reference_speed**2 * area
            normal_load = np.divide(
                np.sum(np.asarray(fields["panel_force"]) * np.asarray(fields["normal"]), axis=1),
                denominator,
                out=np.zeros(count, dtype=corners.dtype),
                where=denominator > 1e-15,
            )
            add(cell_data, "panel_normal_load_coefficient", normal_load)
    # VTK requires the exact metadata key TimeValue to recover physical time
    # from standalone VTP file series.  It is not a model field; the native
    # API and scientific arrays keep their snake_case names.
    for name in ("time", "TimeValue"):
        add(surface.GetFieldData(), name, np.array([time], dtype=np.float64))
    from vtk import vtkStringArray

    metadata = {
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
    if force_density is not None:
        add(surface.GetFieldData(), "force_density", np.array([force_density], dtype=np.float64))
        metadata["panel_force_definition"] = "panel_force is dimensional force [N] at force_density"
        metadata["panel_normal_load_coefficient_definition"] = (
            "dot(panel_force, normal)/(0.5*force_density*reference_speed^2*area)"
        )
    else:
        metadata["panel_force_definition"] = (
            "panel_force units are preserved from input; force density unavailable"
        )
    for name, value in metadata.items():
        array = vtkStringArray()
        array.SetName(name)
        array.InsertNextValue(value)
        surface.GetFieldData().AddArray(array)
    return write_vtk_dataset(surface, Path(filename))
