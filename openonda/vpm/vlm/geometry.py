"""Aircraft geometry primitives for the VLM (WingSegment, Wing, Aircraft) and their JSON files."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

# Small velocity or length below which a VLM direction is undefined
VLM_SMALL_VELOCITY = 1e-10


class ReferenceValues(TypedDict, total=False):
    """Reference values for force and moment coefficients."""

    area: float  # reference area [m^2]
    chord: float  # reference chord [m]
    span: float  # reference span [m]
    geometry_centre: np.ndarray  # area-weighted geometry centre [m]
    reference_point: np.ndarray  # moment reference point [m]


@dataclass
class WingSegment:
    """
    Quadrilateral wing segment with parametric definition.

    A segment is defined by 4 corner vertex_position (a, b, c, d):
        a -------- b    (Leading edge: a-b)
        |          |
        |          |
        d -------- c    (Trailing edge: d-c)

    Vertices are ordered counter-clockwise looking from above (+Z direction).
    Normal should point upward for typical wing orientation.

    Attributes:
        uid: Unique identifier for this segment
        vertex_position: Dict with keys 'a', 'b', 'c', 'd' mapping to [x, y, z] coordinates
        n_chordwise_panels: Number of chordwise panels
        n_spanwise_panels: Number of spanwise panels
    """

    uid: str
    vertex_position: dict[str, np.ndarray]
    n_chordwise_panels: int = 8
    n_spanwise_panels: int = 16

    def __post_init__(self) -> None:
        """Validate segment definition."""
        required_vertices = {"a", "b", "c", "d"}
        if not required_vertices.issubset(self.vertex_position.keys()):
            raise ValueError(
                f"Segment {self.uid} missing vertex_position. Required: {required_vertices}"
            )

        for key in self.vertex_position:
            if not isinstance(self.vertex_position[key], np.ndarray):
                self.vertex_position[key] = np.array(self.vertex_position[key], dtype=float)

        if self.n_chordwise_panels < 1:
            raise ValueError(f"n_chordwise_panels must be >= 1, got {self.n_chordwise_panels}")
        if self.n_spanwise_panels < 1:
            raise ValueError(f"n_spanwise_panels must be >= 1, got {self.n_spanwise_panels}")

    @property
    def area(self) -> float:
        """Approximate segment area (assumes planar quadrilateral)."""
        # Split into two triangles: (a,b,c) and (a,c,d)
        v1 = self.vertex_position["b"] - self.vertex_position["a"]
        v2 = self.vertex_position["c"] - self.vertex_position["a"]
        v3 = self.vertex_position["d"] - self.vertex_position["a"]

        area1 = 0.5 * np.linalg.norm(np.cross(v1, v2))
        area2 = 0.5 * np.linalg.norm(np.cross(v2, v3))
        return float(area1 + area2)

    @property
    def centre(self) -> np.ndarray:
        """Segment centre point."""
        return 0.25 * (
            self.vertex_position["a"]
            + self.vertex_position["b"]
            + self.vertex_position["c"]
            + self.vertex_position["d"]
        )

    @property
    def normal(self) -> np.ndarray:
        """Segment normal vector (normalized)."""
        # Use diagonals to get normal
        diag1 = self.vertex_position["c"] - self.vertex_position["a"]
        diag2 = self.vertex_position["d"] - self.vertex_position["b"]
        n = np.cross(diag1, diag2)
        n_mag = np.linalg.norm(n)
        return n / n_mag if n_mag > 1e-10 else np.array([0.0, 0.0, 1.0])


@dataclass
class Wing:
    """
    Wing composed of one or more segments.

    Attributes:
        uid: Unique identifier
        segments: Ordered dict of WingSegment objects
        symmetry: Mirror symmetry plane
            0: No symmetry
            1: XY plane (mirror in Z)
            2: XZ plane (mirror in Y)
            3: YZ plane (mirror in X)
    """

    uid: str
    segments: dict[str, WingSegment] = field(default_factory=dict)
    symmetry: int = 0

    def __post_init__(self) -> None:
        """Validate wing definition."""
        if self.symmetry not in (0, 1, 2, 3):
            raise ValueError(f"symmetry must be 0, 1, 2, or 3, got {self.symmetry}")

    @property
    def area(self) -> float:
        """Total wing area (excluding symmetry)."""
        return sum(seg.area for seg in self.segments.values())

    @property
    def span(self) -> float:
        """Extent of the wing across its mean chord, excluding symmetry, in m.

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
        """Add a segment to this wing."""
        if segment.uid in self.segments:
            raise ValueError(f"Segment {segment.uid} already exists in wing {self.uid}")
        self.segments[segment.uid] = segment


@dataclass
class Aircraft:
    """
    Complete aircraft model consisting of multiple wings.

    Attributes:
        uid: Unique identifier
        wings: Dict of Wing objects
        refs: Reference values for coefficient calculations
            - 'area': Reference area (m^2)
            - 'chord': Reference chord (m)
            - 'span': Reference span (m)
            - 'geometry_centre': Geometry centre [x, y, z] (m)
            - 'reference_point': Moment reference centre [x, y, z] (m)
    """

    uid: str
    wings: dict[str, Wing] = field(default_factory=dict)
    refs: ReferenceValues = field(default_factory=ReferenceValues)

    def __post_init__(self) -> None:
        """Initialize reference values if not provided."""
        if not self.refs:
            self.compute_default_refs()

    def add_wing(self, wing: Wing) -> None:
        """Add a wing to this aircraft."""
        if wing.uid in self.wings:
            raise ValueError(f"Wing {wing.uid} already exists in aircraft {self.uid}")
        self.wings[wing.uid] = wing
        # Recompute reference values when geometry changes
        self.compute_default_refs()

    def compute_default_refs(self) -> None:
        """Compute default reference values from geometry."""
        if not self.wings:
            # Set minimal defaults
            self.refs = {
                "area": 1.0,
                "chord": 1.0,
                "span": 1.0,
                "geometry_centre": np.array([0.0, 0.0, 0.0]),
                "reference_point": np.array([0.0, 0.0, 0.0]),
            }
            return

        # Compute total area and span (accounting for symmetry)
        total_area = 0.0
        max_span = 0.0
        for wing in self.wings.values():
            wing_area = wing.area
            wing_span = wing.span
            # Account for symmetry (wings are mirrored)
            if wing.symmetry > 0:
                wing_area *= 2  # Mirrored half
                wing_span *= 2  # Full span
            total_area += wing_area
            max_span = max(max_span, wing_span)

        total_vol = 0.0
        weighted_centre = np.zeros(3)
        for wing in self.wings.values():
            for seg in wing.segments.values():
                vol = seg.area
                weighted_centre += vol * seg.centre
                total_vol += vol
                if wing.symmetry > 0:
                    mirrored_centre = seg.centre.copy()
                    mirrored_centre[{1: 2, 2: 1, 3: 0}[wing.symmetry]] *= -1.0
                    weighted_centre += vol * mirrored_centre
                    total_vol += vol

        geometry_centre = (
            weighted_centre / total_vol if total_vol > 1e-10 else np.array([0.0, 0.0, 0.0])
        )

        if not total_area > 0.0 or not max_span > 0.0:
            raise ValueError(
                f"Aircraft {self.uid} has reference area {total_area} m^2 and span "
                f"{max_span} m; both must be positive"
            )
        self.refs = {
            "area": total_area,
            "chord": total_area / max_span,
            "span": max_span,
            "geometry_centre": geometry_centre,
            "reference_point": geometry_centre.copy(),
        }

    @property
    def total_area(self) -> float:
        """Total aircraft area."""
        return sum(wing.area for wing in self.wings.values())

    def total_n_panels(self) -> int:
        """Total number of panels (including symmetry)."""
        count = 0
        for wing in self.wings.values():
            for seg in wing.segments.values():
                n_panels = seg.n_chordwise_panels * seg.n_spanwise_panels
                count += n_panels * (2 if wing.symmetry > 0 else 1)
        return count


def surface_to_dict(aircraft: Aircraft) -> dict[str, Any]:
    """Return the input geometry and reference values as a portable JSON mapping."""
    wings: list[dict[str, Any]] = []
    for wing in aircraft.wings.values():
        segments: list[dict[str, Any]] = []
        for segment in wing.segments.values():
            segments.append(
                {
                    "uid": segment.uid,
                    "vertex_position": {k: v.tolist() for k, v in segment.vertex_position.items()},
                    "n_chordwise_panels": segment.n_chordwise_panels,
                    "n_spanwise_panels": segment.n_spanwise_panels,
                }
            )
        wings.append({"uid": wing.uid, "symmetry": wing.symmetry, "segments": segments})

    refs = aircraft.refs
    return {
        "uid": aircraft.uid,
        "wings": wings,
        "refs": {
            "area": refs.get("area", 1.0),
            "chord": refs.get("chord", 1.0),
            "span": refs.get("span", 1.0),
            "geometry_centre": np.asarray(refs.get("geometry_centre", np.zeros(3))).tolist(),
            "reference_point": np.asarray(refs.get("reference_point", np.zeros(3))).tolist(),
        },
    }


def save_surface(aircraft: Aircraft, filepath: str) -> None:
    """Write the surface geometry and reference values of ``aircraft`` as JSON.

    Parameters
    ----------
    aircraft : Aircraft
        Surface to save.
    filepath : str
        Output file; missing parent directories are created.
    """
    output_path = Path(filepath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(surface_to_dict(aircraft), f, indent=2)


def load_surface(filepath: str) -> Aircraft:
    """Load a surface geometry written by :func:`save_surface`.

    Parameters
    ----------
    filepath : str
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
    with open(filepath) as f:
        data = json.load(f)

    aircraft = Aircraft(uid=data["uid"])
    for wing_data in data["wings"]:
        wing = Wing(uid=wing_data["uid"], symmetry=wing_data["symmetry"])
        for seg_data in wing_data["segments"]:
            wing.add_segment(
                WingSegment(
                    uid=seg_data["uid"],
                    vertex_position={
                        k: np.array(v) for k, v in seg_data["vertex_position"].items()
                    },
                    n_chordwise_panels=seg_data["n_chordwise_panels"],
                    n_spanwise_panels=seg_data["n_spanwise_panels"],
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
