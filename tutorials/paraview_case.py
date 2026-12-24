"""Shared ParaView layout of the tutorials: the flow in 3D beside its force histories.

The file ``postprocessing/paraview_state.py`` of a tutorial says what to show and calls
:func:`build`. Open it from the case folder with
``paraview --state=postprocessing/paraview_state.py``, or write one image with
``pvpython postprocessing/paraview_state.py --screenshot out.png``.

The left view shows what the run wrote to ``solution/``: an FVM slice coloured by the
vorticity magnitude, the strongest particles, lifting surfaces, moving walls and STL bodies.
The charts on the right read CSV histories from ``samples/``. A curve is drawn up to the
current animation time, so the forces follow the flow.
"""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import dataclass, field
import glob
import inspect
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from paraview import servermanager
from paraview.simple import (
    Calculator,
    CellDatatoPointData,
    ColorBy,
    ConvertToPointCloud,
    CreateLayout,
    CreateView,
    Delete,
    GetAnimationScene,
    GetColorTransferFunction,
    GetScalarBar,
    MaskPoints,
    ProgrammableSource,
    PVDReader,
    SaveScreenshot,
    SetActiveView,
    Show,
    Slice,
    STLReader,
    Threshold,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

Vector = tuple[float, float, float]
# The value of a curve at each time.
Curve = dict[float, float]

COLOURS = (
    (0.0, 0.45, 0.70),
    (0.84, 0.37, 0.0),
    (0.0, 0.62, 0.45),
    (0.80, 0.47, 0.65),
    (0.34, 0.71, 0.91),
    (0.90, 0.62, 0.0),
)
SURFACE_COLOUR = (0.25, 0.45, 0.75)
WALL_COLOUR = (0.6, 0.6, 0.6)


@dataclass
class Series:
    """One curve of a chart.

    Attributes
    ----------
    label : str
        Name in the legend.
    file : str
        CSV file relative to the samples folder of the run; may be a glob pattern.
    column : str
        Column of the file.
    scale : float, default=1.0
        Factor on the values.
    match : tuple of str, default=()
        Rows to use, by their name in ``match_column``; the values of one time
        are added. Empty uses every row.
    match_column : str, default="patch"
        Column of the names: ``patch`` for FVM forces, ``surface`` for lifting surfaces.
    """

    label: str
    file: str
    column: str
    scale: float = 1.0
    match: tuple[str, ...] = ()
    match_column: str = "patch"


@dataclass
class Chart:
    """One chart beside the flow; with ``clip_transient`` the start-up spike may leave the axis."""

    title: str
    y_label: str
    series: list[Series]
    x_label: str = "Time, t (s)"
    clip_transient: bool = True


@dataclass
class Scene:
    """What the 3D view shows.

    The vorticity levels come from a random sample of the points at the time
    shown, so a few extreme values at walls or in single particles do not set them.

    Attributes
    ----------
    particle_fraction : float, default=0.02
        Particles below this fraction of the ``colour_percentile`` of their
        vorticity are hidden.
    vorticity_floor : float, optional
        Vorticity in 1/s below which particles are hidden, in place of the fraction.
    colour_percentile : float, default=99.0
        Percentile of the vorticity at the upper end of the colour scale.
    vorticity_range : tuple of float, optional
        Fixed colour scale in 1/s.
    slice_normal : tuple of float, optional
        Normal of the plane that cuts the FVM field; None leaves the field out.
    slice_origin : tuple of float, optional
        Point in m of that plane, by default the middle of the mesh.
    stls : list of str
        STL files of bodies, relative to the case folder.
    camera_direction, camera_up : tuple of float
        Viewing direction and upward direction of the camera.
    particle_size : float, default=2.0
        Size of a particle in pixels.
    focus : tuple of float, optional
        Centre of the view in m, by default that of the data.
    zoom : float, default=1.0
        Values above one move the camera closer.
    """

    particle_fraction: float = 0.02
    vorticity_floor: float | None = None
    colour_percentile: float = 99.0
    vorticity_range: tuple[float, float] | None = None
    slice_normal: Vector | None = (0.0, 0.0, 1.0)
    slice_origin: Vector | None = None
    stls: list[str] = field(default_factory=list)
    camera_direction: Vector = (0.0, 0.0, -1.0)
    camera_up: Vector = (0.0, 1.0, 0.0)
    particle_size: float = 2.0
    focus: Vector | None = None
    zoom: float = 1.0


def run_folder(case_dir: Path, run: str | None) -> tuple[Path, Path]:
    """Return the solution and samples folders of a run.

    Without a name it is ``solution/`` itself when that holds a ``.pvd`` file,
    else its run folder with the newest one.
    """
    solution = case_dir / "solution"
    if run:
        return solution / run, case_dir / "samples" / run
    if any(solution.glob("*.pvd")):
        return solution, case_dir / "samples"
    candidates = [p.parent for p in solution.glob("*/*.pvd")] + [
        p.parent.parent for p in solution.glob("*/*/*.pvd")
    ]
    if not candidates:
        return solution, case_dir / "samples"
    newest = max(candidates, key=lambda p: max(f.stat().st_mtime for f in p.rglob("*.pvd")))
    return newest, case_dir / "samples" / newest.relative_to(solution)


def _curve_specification(chart: Chart, samples: Path) -> dict[str, Any]:
    """Return the curves of a chart as JSON values for :func:`read_curves`."""
    return {
        "samples": str(samples),
        "series": [
            {
                "label": s.label,
                "file": s.file,
                "column": s.column,
                "scale": s.scale,
                "match": list(s.match),
                "match_column": s.match_column,
            }
            for s in chart.series
        ],
    }


# ParaView runs a copy of this function inside its programmable source, where NumPy versions
# replace ``sum``, ``min`` and ``max``: it uses the names of the standard library only.
def read_curves(specification: dict) -> dict[str, dict[float, float]]:
    """Read the curves of :func:`_curve_specification`, by label; rows without a number are left."""
    curves = {}
    for s in specification["series"]:
        values = {}
        for path in sorted(glob.glob(os.path.join(specification["samples"], s["file"]))):
            with open(path, newline="") as stream:
                for row in csv.DictReader(stream):
                    if s["match"] and row.get(s["match_column"]) not in s["match"]:
                        continue
                    try:
                        time, value = float(row["time"]), float(row[s["column"]])
                    except (KeyError, TypeError, ValueError):
                        continue
                    key = (path, row.get(s["match_column"]) if s["match"] else None)
                    values.setdefault(round(time, 12), {})[key] = value
        curves[s["label"]] = {t: s["scale"] * math.fsum(v.values()) for t, v in values.items()}
    return curves


# Table of a programmable source: the times of all curves and the values up to the time shown.
_TABLE_SCRIPT = f"""
import csv, glob, json, math, os
from vtkmodules.vtkCommonCore import vtkDoubleArray
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as sddp

{inspect.getsource(read_curves)}

info = self.GetOutputInformation(0)
now = info.Get(sddp.UPDATE_TIME_STEP()) if info.Has(sddp.UPDATE_TIME_STEP()) else float("inf")
curves = read_curves(json.loads(SPECIFICATION))
times = sorted(set().union(*curves.values()))
columns = {{"time": times}}
for label, curve in curves.items():
    columns[label] = [curve.get(t, math.nan) if t <= now + 1e-12 else math.nan for t in times]
for name, values in columns.items():
    array = vtkDoubleArray()
    array.SetName(name)
    for value in values:
        array.InsertNextValue(value)
    output.AddColumn(array)
"""
_TIME_SCRIPT = """
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as sddp
self.GetOutputInformation(0).Set(sddp.TIME_RANGE(), [0.0, 1.0e30], 2)
"""


def _axis_ranges(
    curves: dict[str, Curve], skip_fraction: float = 0.1
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Return the time span of the curves and a range of values without the start-up transient.

    The range covers the 1st to the 99th percentile after the first
    ``skip_fraction`` of the run, with a margin.
    """
    times = sorted(set().union(*curves.values()))
    if len(times) < 2:
        return None, None
    span = (times[0], times[-1])
    start = times[0] + skip_fraction * (times[-1] - times[0])
    values = sorted(
        v for curve in curves.values() for t, v in curve.items() if t >= start and not math.isnan(v)
    )
    if not values:
        return span, None
    low, high = (values[int(fraction * (len(values) - 1))] for fraction in (0.01, 0.99))
    margin = 0.1 * (high - low) or 0.1 * abs(high) or 1.0
    return span, (low - margin, high + margin)


def chart_view(chart: Chart, samples: Path) -> Any:
    """Return a ParaView chart of the curves, read from the ``samples`` folder."""
    specification = _curve_specification(chart, samples)
    source = ProgrammableSource(registrationName=chart.title)
    source.OutputDataSetType = "vtkTable"
    source.Script = f"SPECIFICATION = {json.dumps(specification)!r}\n{_TABLE_SCRIPT}"
    source.ScriptRequestInformation = _TIME_SCRIPT
    view = CreateView("XYChartView")
    view.ChartTitle = chart.title
    view.LeftAxisTitle = chart.y_label
    view.BottomAxisTitle = chart.x_label
    view.ShowLegend = 1
    view.LegendLocation = "TopRight"
    representation = Show(source, view, "XYChartRepresentation")
    representation.UseIndexForXAxis = 0
    representation.XArrayName = "time"
    # These properties are flat lists: a label followed by its values, for each curve.
    labels = [s.label for s in chart.series]
    colours, widths = [], []
    for i, label in enumerate(labels):
        colours += [label, *map(str, COLOURS[i % len(COLOURS)])]
        widths += [label, "2"]
    representation.SeriesVisibility = labels
    representation.SeriesColor = colours
    representation.SeriesLineThickness = widths
    time_range, value_range = _axis_ranges(read_curves(specification))
    if time_range:
        view.BottomAxisUseCustomRange = 1
        view.BottomAxisRangeMinimum, view.BottomAxisRangeMaximum = time_range
    if value_range and chart.clip_transient:
        view.LeftAxisUseCustomRange = 1
        view.LeftAxisRangeMinimum, view.LeftAxisRangeMaximum = value_range
    return view


def _vorticity_magnitude(source: Any, name: str) -> Any:
    """Return a filter that adds the vorticity magnitude to the points of ``source``."""
    calculator = Calculator(registrationName=f"{name} |vorticity|", Input=source)
    calculator.AttributeType = "Point Data"
    calculator.ResultArrayName = "vorticity_magnitude"
    calculator.Function = "mag(vorticity)"
    return calculator


def _sample(source: Any, count: int = 50_000) -> np.ndarray:
    """Return the vorticity magnitude at up to ``count`` random points at the time shown."""
    mask = MaskPoints(Input=source)
    mask.OnRatio = 1
    mask.MaximumNumberofPoints = count
    mask.RandomSampling = 1
    mask.GenerateVertices = 0
    mask.UpdatePipeline(GetAnimationScene().TimeKeeper.Time)
    data = servermanager.Fetch(mask)
    Delete(mask)
    array = data.GetPointData().GetArray("vorticity_magnitude") if data is not None else None
    return vtk_to_numpy(array) if array is not None else np.zeros(0)


def _stack_charts(layout: Any, charts: list[Any]) -> None:
    """Put chart views below each other to the right of the first view of a layout.

    ParaView numbers the cells of a layout as a binary tree: the halves of
    cell ``n`` are ``2 n + 1`` and ``2 n + 2``.
    """
    if not charts:
        return
    layout.SplitHorizontal(0, 0.62)
    cell = 2
    for index, view in enumerate(charts[:-1]):
        layout.SplitVertical(cell, 1.0 / (len(charts) - index))
        layout.AssignView(2 * cell + 1, view)
        cell = 2 * cell + 2
    layout.AssignView(cell, charts[-1])


def _history_end(charts: list[Chart], samples: Path) -> float | None:
    """Return the last time in s of all curves, or None without any."""
    ends = [
        max(curve)
        for chart in charts
        for curve in read_curves(_curve_specification(chart, samples)).values()
        if curve
    ]
    return max(ends, default=None)


def finish(
    layout: Any,
    render: Any,
    refresh: Callable[[], None] | None = None,
    size: tuple[int, int] = (1600, 700),
    history_end: float | None = None,
    scene: Scene | None = None,
) -> None:
    """Go to the first saved time, or with ``--last`` the last, frame the view and save an image.

    Parameters
    ----------
    layout, render : ParaView proxies
        Layout and its 3D view.
    refresh : callable, optional
        Sets the colour and particle ranges at the time shown.
    size : tuple of int, default=(1600, 700)
        Size of the layout in pixels.
    history_end : float, optional
        Last time in s of the curves, which may lie beyond the last flow field.
    scene : Scene, optional
        Gives the focus and the zoom of the camera.
    """
    animation = GetAnimationScene()
    animation.UpdateAnimationUsingDataTimeSteps()
    times = list(animation.TimeKeeper.TimestepValues or [])
    if times:
        end = max(times[-1], history_end) if history_end is not None else times[-1]
        animation.StartTime, animation.EndTime = times[0], end
        animation.AnimationTime = end if "--last" in sys.argv else times[0]
    if refresh is not None:
        refresh()
    render.ResetCamera(False)
    if scene is not None:
        camera = render.GetActiveCamera()
        if scene.focus is not None:
            shift = [f - c for f, c in zip(scene.focus, camera.GetFocalPoint(), strict=True)]
            camera.SetFocalPoint(*scene.focus)
            camera.SetPosition(*[p + d for p, d in zip(camera.GetPosition(), shift, strict=True)])
        if scene.zoom != 1.0:
            camera.Dolly(scene.zoom)
    layout.SetSize(*size)
    SetActiveView(render)
    if "--screenshot" in sys.argv:
        target = sys.argv[sys.argv.index("--screenshot") + 1]
        SaveScreenshot(target, layout, ImageResolution=list(size))


class _Flow:
    """The 3D view of a run: FVM slices, particles, surfaces and the levels of their colours."""

    def __init__(self, scene: Scene, solution: Path) -> None:
        self.scene = scene
        self.solution = solution
        self.render = CreateView("RenderView")
        self.render.OrientationAxesVisibility = 1
        self.render.UseColorPaletteForBackground = 0
        self.render.Background = [1.0, 1.0, 1.0]
        self.colours = GetColorTransferFunction("vorticity_magnitude")
        self.colours.ApplyPreset("Inferno", True)
        self.colours.AutomaticRescaleRangeMode = "Never"
        # Sources whose vorticity sets the colour scale
        self.coloured: list[Any] = []
        # Slices with the FVM field they cut, and particle filters with their particles
        self.slices: list[tuple[Any, Any]] = []
        self.thresholds: list[tuple[Any, Any]] = []

    def _colour_by_vorticity(self, display: Any) -> None:
        ColorBy(display, ("POINTS", "vorticity_magnitude"))
        display.LookupTable = self.colours

    def _show_plain(self, source: Any, colour: Vector) -> None:
        display = Show(source, self.render)
        display.ColorArrayName = ["POINTS", ""]
        display.AmbientColor = display.DiffuseColor = list(colour)

    def show_fvm_slices(self) -> None:
        """Show the plane of the scene through every FVM field."""
        if self.scene.slice_normal is None:
            return
        for pvd in sorted(self.solution.rglob("fvm.pvd")):
            label = f"{pvd.parent.name} fvm"
            reader = PVDReader(registrationName=label, FileName=str(pvd))
            points = CellDatatoPointData(registrationName=f"{label} points", Input=reader)
            magnitude = _vorticity_magnitude(points, label)
            cut = Slice(registrationName=f"{label} slice", Input=magnitude)
            cut.SliceType.Normal = list(self.scene.slice_normal)
            self.slices.append((cut, reader))
            self._colour_by_vorticity(Show(cut, self.render))
            self.coloured.append(cut)

    def show_particles(self) -> None:
        """Show the particles above the vorticity level that :meth:`refresh` sets."""
        for pvd in sorted(self.solution.rglob("vpm.pvd")):
            label = f"{pvd.parent.name} vpm"
            reader = PVDReader(registrationName=label, FileName=str(pvd))
            magnitude = _vorticity_magnitude(reader, label)
            # The particle files hold points only; Threshold needs cells to keep.
            cloud = ConvertToPointCloud(registrationName=f"{label} cloud", Input=magnitude)
            cloud.CellGenerationMode = "Vertex cells"
            strong = Threshold(registrationName=f"{label} strong particles", Input=cloud)
            strong.Scalars = ["POINTS", "vorticity_magnitude"]
            strong.UpperThreshold = 1.0e30
            self.thresholds.append((strong, cloud))
            display = Show(strong, self.render)
            display.SetRepresentationType("Points")
            display.PointSize = self.scene.particle_size
            display.RenderPointsAsSpheres = 1
            self._colour_by_vorticity(display)
            self.coloured.append(cloud)

    def show_surfaces(self, case_dir: Path) -> None:
        """Show lifting surfaces, moving walls and the STL files of the scene."""
        for name, colour in (("vlm.pvd", SURFACE_COLOUR), ("walls.pvd", WALL_COLOUR)):
            for pvd in sorted(self.solution.rglob(name)):
                label = f"{pvd.parent.name} {name[:-4]}"
                reader = PVDReader(registrationName=label, FileName=str(pvd))
                self._show_plain(reader, colour)
        for path in (case_dir / stl for stl in self.scene.stls):
            if path.exists():
                reader = STLReader(registrationName=path.name, FileNames=[str(path)])
                self._show_plain(reader, WALL_COLOUR)

    def show_colour_bar(self) -> None:
        """Show the scale of the vorticity in the lower right corner."""
        bar = GetScalarBar(self.colours, self.render)
        bar.Title = "Vorticity magnitude (1/s)"
        bar.ComponentTitle = ""
        bar.Orientation = "Horizontal"
        bar.WindowLocation = "Lower Right Corner"
        bar.TitleColor = bar.LabelColor = [0.1, 0.1, 0.1]
        bar.TitleFontSize = bar.LabelFontSize = 10
        bar.ScalarBarLength = 0.22
        bar.ScalarBarThickness = 8
        bar.Visibility = 1

    def refresh(self) -> None:
        """Set the slice planes, the particle levels and the colour scale at the time shown."""
        time = GetAnimationScene().TimeKeeper.Time
        for cut, reader in self.slices:
            if self.scene.slice_origin is not None:
                cut.SliceType.Origin = list(self.scene.slice_origin)
            else:
                reader.UpdatePipeline(time)
                bounds = reader.GetDataInformation().GetBounds()
                cut.SliceType.Origin = [0.5 * (bounds[i] + bounds[i + 1]) for i in (0, 2, 4)]

        percentile = self.scene.colour_percentile
        samples = {id(source): _sample(source) for source in self.coloured}
        for strong, cloud in self.thresholds:
            floor = self.scene.vorticity_floor
            if floor is None:
                values = samples[id(cloud)]
                level = float(np.percentile(values, percentile)) if values.size else 0.0
                floor = self.scene.particle_fraction * level
            strong.LowerThreshold = floor
        if self.scene.vorticity_range:
            self.colours.RescaleTransferFunction(*self.scene.vorticity_range)
        elif self.coloured:
            values = np.concatenate(list(samples.values()))
            top = float(np.percentile(values, percentile)) if values.size else 0.0
            self.colours.RescaleTransferFunction(0.0, max(top, 1e-12))


def build(case_file: str | Path, scene: Scene, charts: list[Chart], run: str | None = None) -> Any:
    """Build the layout of a case and return it.

    Parameters
    ----------
    case_file : str or pathlib.Path
        The file ``postprocessing/paraview_state.py`` of the case.
    scene : Scene
        Contents of the 3D view.
    charts : list of Chart
        Charts beside it, from top to bottom.
    run : str, optional
        Folder of ``solution/`` to show, by default the newest; the
        environment variable ``OPENONDA_RUN`` takes its place.
    """
    case_dir = Path(case_file).resolve().parents[1]
    solution, samples = run_folder(case_dir, os.environ.get("OPENONDA_RUN", run))

    flow = _Flow(scene, solution)
    flow.show_fvm_slices()
    flow.show_particles()
    flow.show_surfaces(case_dir)
    if flow.coloured:
        flow.show_colour_bar()
    render = flow.render
    render.CameraFocalPoint = [0.0, 0.0, 0.0]
    render.CameraPosition = [-c for c in scene.camera_direction]
    render.CameraViewUp = list(scene.camera_up)

    chart_views = [chart_view(chart, samples) for chart in charts]
    layout = CreateLayout(name=case_dir.name)
    layout.AssignView(0, render)
    _stack_charts(layout, chart_views)
    finish(layout, render, flow.refresh, history_end=_history_end(charts, samples), scene=scene)
    return layout


def add_charts(layout: Any, render: Any, charts: list[Chart], samples: Path) -> None:
    """Put charts to the right of a layout with a single view.

    ``--last`` and ``--screenshot`` work as for :func:`build`.
    """
    _stack_charts(layout, [chart_view(chart, samples) for chart in charts])
    finish(layout, render, history_end=_history_end(charts, samples))
