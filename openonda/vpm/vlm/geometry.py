"""Surface geometry of the vortex-lattice method (WingSegment, Wing, Aircraft) and its JSON files."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

# Velocities [m/s] and lengths [m] below this value have no direction.
VLM_SMALL_VELOCITY = 1e-10
# Coordinate that a symmetry plane (1: XY, 2: XZ, 3: YZ) mirrors.
MIRRORED_AXIS = {1: 2, 2: 1, 3: 0}


class ReferenceValues(TypedDict, total=False):
    """Reference values of the force and moment coefficients."""

    area: float  # reference area [m^2]
    chord: float  # reference chord [m]
    span: float  # reference span [m]
    geometry_centre: np.ndarray  # area-weighted geometry centre [m]
    reference_point: np.ndarray  # moment reference point [m]


@dataclass
class WingSegment:
    """Quadrilateral wing segment.

    The corners run a (root leading edge), b (tip leading edge), c (tip trailing edge) and d (root
    trailing edge), counter-clockwise seen from the side of the normal.

    Parameters
    ----------
    uid : str
        Identifier of the segment, unique in its wing.
    vertex_position : dict[str, array_like]
        Position in m of the corners ``a``, ``b``, ``c`` and ``d``.
    n_chordwise_panels, n_spanwise_panels : int
        Number of panels along the chord and along the span.
    """

    uid: str
    vertex_position: dict[str, np.ndarray]
    n_chordwise_panels: int = 8
    n_spanwise_panels: int = 16

    def __post_init__(self) -> None:
        missing = set("abcd") - set(self.vertex_position)
        if missing:
            raise ValueError(f"Segment {self.uid} misses the corners {sorted(missing)}")
        self.vertex_position = {
            key: np.array(position, dtype=float) for key, position in self.vertex_position.items()
        }
        for name in ("n_chordwise_panels", "n_spanwise_panels"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")

    @property
    def area(self) -> float:
        """Area in m^2 of the two triangles a-b-c and a-c-d."""
        a, b, c, d = (self.vertex_position[key] for key in "abcd")
        first = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
        second = 0.5 * np.linalg.norm(np.cross(c - a, d - a))
        return float(first + second)

    @property
    def centre(self) -> np.ndarray:
        """Mean position in m of the corners."""
        a, b, c, d = (self.vertex_position[key] for key in "abcd")
        return 0.25 * (a + b + c + d)


@dataclass
class Wing:
    """Wing of one or more segments, joined from root to tip.

    Parameters
    ----------
    uid : str
        Identifier of the wing, unique in its aircraft.
    segments : dict[str, WingSegment]
        Segments by identifier, in root-to-tip order.
    symmetry : {0, 1, 2, 3}
        Plane that mirrors the wing: 0 none, 1 the XY, 2 the XZ and 3 the YZ plane.
    """

    uid: str
    segments: dict[str, WingSegment] = field(default_factory=dict)
    symmetry: int = 0

    def __post_init__(self) -> None:
        if self.symmetry not in (0, 1, 2, 3):
            raise ValueError(f"symmetry must be 0, 1, 2, or 3, got {self.symmetry}")

    @property
    def area(self) -> float:
        """Wing area in m^2 without the mirrored half."""
        return sum(segment.area for segment in self.segments.values())

    @property
    def span(self) -> float:
        """Extent of the wing across its mean chord in m, without the mirrored half.

        The spanwise direction is the mean quarter-chord (bound-leg) direction
        with its component along the mean chord removed, so sweep does not
        lengthen the span and the wing may lie along any axis.
        """
        if not self.segments:
            return 0.0
        vertices = [segment.vertex_position for segment in self.segments.values()]
        bound = sum(0.75 * (v["b"] - v["a"]) + 0.25 * (v["c"] - v["d"]) for v in vertices)
        chord = sum((v["d"] - v["a"]) + (v["c"] - v["b"]) for v in vertices)
        chord_length = np.linalg.norm(chord)
        if chord_length > 0.0:
            bound = bound - (bound @ chord) / chord_length**2 * chord
        bound_length = np.linalg.norm(bound)
        if bound_length == 0.0:
            return 0.0
        extent = [v[key] @ bound / bound_length for v in vertices for key in "abcd"]
        return float(max(extent) - min(extent))

    def add_segment(self, segment: WingSegment) -> None:
        """Add ``segment`` at the tip of the wing."""
        if segment.uid in self.segments:
            raise ValueError(f"Segment {segment.uid} already exists in wing {self.uid}")
        self.segments[segment.uid] = segment


@dataclass
class Aircraft:
    """Set of wings with the reference values of their coefficients.

    Parameters
    ----------
    uid : str
        Identifier of the aircraft.
    wings : dict[str, Wing]
        Wings by identifier.
    refs : ReferenceValues
        Reference values; derived from the wings when empty, and again by :meth:`add_wing`.
    """

    uid: str
    wings: dict[str, Wing] = field(default_factory=dict)
    refs: ReferenceValues = field(default_factory=ReferenceValues)

    def __post_init__(self) -> None:
        if not self.refs:
            self.compute_default_refs()

    def add_wing(self, wing: Wing) -> None:
        """Add ``wing`` and derive the reference values again."""
        if wing.uid in self.wings:
            raise ValueError(f"Wing {wing.uid} already exists in aircraft {self.uid}")
        self.wings[wing.uid] = wing
        self.compute_default_refs()

    def compute_default_refs(self) -> None:
        """Derive the reference values from the wings, with their mirrored halves.

        The area is the total of the wings, the span that of the longest wing and the chord their
        ratio. An aircraft without wings gets unit values.

        Raises
        ------
        ValueError
            If the wings have no area or no span.
        """
        if not self.wings:
            self.refs = {
                "area": 1.0,
                "chord": 1.0,
                "span": 1.0,
                "geometry_centre": np.zeros(3),
                "reference_point": np.zeros(3),
            }
            return
        area = 0.0
        span = 0.0
        weighted_centre = np.zeros(3)
        weight = 0.0
        for wing in self.wings.values():
            halves = 2 if wing.symmetry > 0 else 1
            area += halves * wing.area
            span = max(span, halves * wing.span)
            for segment in wing.segments.values():
                centre = segment.centre
                weighted_centre += segment.area * centre
                weight += segment.area
                if wing.symmetry > 0:
                    centre[MIRRORED_AXIS[wing.symmetry]] *= -1.0
                    weighted_centre += segment.area * centre
                    weight += segment.area
        if not area > 0.0 or not span > 0.0:
            raise ValueError(
                f"Aircraft {self.uid} has reference area {area} m^2 and span "
                f"{span} m; both must be positive"
            )
        centre = weighted_centre / weight
        self.refs = {
            "area": area,
            "chord": area / span,
            "span": span,
            "geometry_centre": centre,
            "reference_point": centre.copy(),
        }

    def total_n_panels(self) -> int:
        """Return the number of panels with those of the mirrored halves."""
        return sum(
            (2 if wing.symmetry > 0 else 1) * segment.n_chordwise_panels * segment.n_spanwise_panels
            for wing in self.wings.values()
            for segment in wing.segments.values()
        )


def trapezoidal_wing(
    uid: str,
    *,
    root_chord: float,
    tip_chord: float,
    half_span: float,
    n_chordwise_panels: int,
    n_spanwise_panels: int,
    sweep_degrees: float = 0.0,
    angle_of_attack_degrees: float = 0.0,
) -> Aircraft:
    """Return a flat wing of two halves mirrored in the plane y = 0.

    The leading edge of the root is at the origin and the chord runs towards +x.

    Parameters
    ----------
    uid : str
        Identifier of the surface.
    root_chord, tip_chord : float
        Chord in m at y = 0 and at the tips.
    half_span : float
        Distance in m from the root to a tip.
    n_chordwise_panels, n_spanwise_panels : int
        Number of panels along the chord and along one half.
    sweep_degrees : float, default=0.0
        Sweep of the leading edge.
    angle_of_attack_degrees : float, default=0.0
        Turn about the leading edge of the root, positive with the nose up.

    Returns
    -------
    Aircraft
        Surface with its reference values.
    """
    angle = np.radians(angle_of_attack_degrees)
    tip_offset = half_span * np.tan(np.radians(sweep_degrees))

    def corner(x: float, y: float) -> np.ndarray:
        return np.array([x * np.cos(angle), y, 0.0 - x * np.sin(angle)])

    corners = {
        "a": corner(0.0, 0.0),
        "b": corner(tip_offset, half_span),
        "c": corner(tip_offset + tip_chord, half_span),
        "d": corner(root_chord, 0.0),
    }
    wing = Wing(uid="main_wing", symmetry=2)
    wing.add_segment(WingSegment("segment_0", corners, n_chordwise_panels, n_spanwise_panels))
    aircraft = Aircraft(uid=uid)
    aircraft.add_wing(wing)
    aircraft.compute_default_refs()
    return aircraft


def surface_to_dict(aircraft: Aircraft) -> dict[str, Any]:
    """Return the geometry and the reference values as a JSON mapping."""
    refs = aircraft.refs
    return {
        "uid": aircraft.uid,
        "wings": [
            {
                "uid": wing.uid,
                "symmetry": wing.symmetry,
                "segments": [
                    {
                        "uid": segment.uid,
                        "vertex_position": {
                            key: position.tolist()
                            for key, position in segment.vertex_position.items()
                        },
                        "n_chordwise_panels": segment.n_chordwise_panels,
                        "n_spanwise_panels": segment.n_spanwise_panels,
                    }
                    for segment in wing.segments.values()
                ],
            }
            for wing in aircraft.wings.values()
        ],
        "refs": {
            "area": refs["area"],
            "chord": refs["chord"],
            "span": refs["span"],
            "geometry_centre": np.asarray(refs["geometry_centre"]).tolist(),
            "reference_point": np.asarray(refs["reference_point"]).tolist(),
        },
    }


def save_surface(aircraft: Aircraft, filepath: str | Path) -> None:
    """Write the surface geometry and reference values of ``aircraft`` as JSON.

    Parameters
    ----------
    aircraft : Aircraft
        Surface to save.
    filepath : str or Path
        Output file; missing parent directories are created.
    """
    output_path = Path(filepath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as stream:
        json.dump(surface_to_dict(aircraft), stream, indent=2)


def load_surface(filepath: str | Path) -> Aircraft:
    """Load a surface geometry written by :func:`save_surface`.

    Parameters
    ----------
    filepath : str or Path
        Path to the surface JSON file.

    Returns
    -------
    Aircraft
        Aircraft with its wings, segments and reference values.

    Raises
    ------
    KeyError
        If the file lacks a key that :func:`save_surface` writes.
    """
    with Path(filepath).open() as stream:
        data = json.load(stream)

    aircraft = Aircraft(uid=data["uid"])
    for wing_data in data["wings"]:
        wing = Wing(uid=wing_data["uid"], symmetry=wing_data["symmetry"])
        for segment_data in wing_data["segments"]:
            wing.add_segment(
                WingSegment(
                    uid=segment_data["uid"],
                    vertex_position=segment_data["vertex_position"],
                    n_chordwise_panels=segment_data["n_chordwise_panels"],
                    n_spanwise_panels=segment_data["n_spanwise_panels"],
                )
            )
        aircraft.add_wing(wing)
    refs = data["refs"]
    aircraft.refs = {
        "area": refs["area"],
        "chord": refs["chord"],
        "span": refs["span"],
        "geometry_centre": np.array(refs["geometry_centre"]),
        "reference_point": np.array(refs["reference_point"]),
    }
    return aircraft
