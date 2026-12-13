"""Shared ParaView layout for the tutorial states: the flow in 3D beside its force histories.

Each tutorial's ``postprocessing/paraview_state.py`` describes what to show and calls :func:`build`.
Open it from the case folder with ``paraview --state=postprocessing/paraview_state.py``, or with
``pvpython postprocessing/paraview_state.py --screenshot out.png`` to write one image.

The left view shows what the run wrote to ``solution/``: an FVM slice coloured by the
vorticity magnitude, the strongest particles, lifting surfaces, moving walls and STL bodies.
The charts on the right read CSV histories from ``samples/``. Each curve is drawn in full in
light grey and in colour up to the current animation time, so the forces follow the flow.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from paraview.simple import (
    Calculator,
    CellDatatoPointData,
    ColorBy,
    ConvertToPointCloud,
    Delete,
    CreateLayout,
    CreateView,
    GetAnimationScene,
    GetColorTransferFunction,
    GetScalarBar,
    MaskPoints,
    PVDReader,
    ProgrammableSource,
    SaveScreenshot,
    SetActiveView,
    Show,
    Slice,
    STLReader,
    Threshold,
)

COLOURS = ((0.0, 0.45, 0.70), (0.84, 0.37, 0.0), (0.0, 0.62, 0.45), (0.80, 0.47, 0.65),
           (0.34, 0.71, 0.91), (0.90, 0.62, 0.0))
GREY = (0.78, 0.78, 0.78)


@dataclass
class Series:
    """One curve: ``column`` of ``file`` (relative to the run's samples folder, glob allowed),
    multiplied by ``scale``. ``match`` keeps rows whose ``match_column`` (``patch`` for FVM
    forces, ``surface`` for VLM surfaces) is one of the given names, summed at each time."""

    label: str
    file: str
    column: str
    scale: float = 1.0
    match: tuple[str, ...] = ()
    match_column: str = "patch"


@dataclass
class Chart:
    title: str
    y_label: str
    series: list[Series]
    x_label: str = "Time, t (s)"
    clip_transient: bool = True  # value axis leaves out the start-up spike


@dataclass
class Scene:
    """What the 3D view shows.

    Vorticity levels come from a random sample of the points at the time shown, so a few
    extreme values near walls or in single particles do not set them. Particles below
    ``particle_fraction`` of the particles' ``colour_percentile`` are hidden (or below
    ``vorticity_floor``, when given). The colour scale runs from zero to the
    ``colour_percentile`` of everything coloured, unless ``vorticity_range`` fixes it.
    ``slice_normal`` cuts the FVM field through the middle of its mesh, or through
    ``slice_origin``; None leaves the FVM field out."""

    particle_fraction: float = 0.02
    vorticity_floor: float | None = None
    colour_percentile: float = 99.0
    vorticity_range: tuple[float, float] | None = None
    slice_normal: tuple[float, float, float] | None = (0.0, 0.0, 1.0)
    slice_origin: tuple[float, float, float] | None = None
    stls: list[str] = field(default_factory=list)
    camera_direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    camera_up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    particle_size: float = 2.0
    focus: tuple[float, float, float] | None = None  # centre of the view, default the data
    zoom: float = 1.0  # > 1 moves the camera closer


def run_folder(case_dir: Path, run: str | None) -> tuple[Path, Path]:
    """The solution and samples folders of one run: ``run`` if given, else ``solution/``
    itself when it holds a .pvd file, else its most recently written run folder."""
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
    relative = newest.relative_to(solution)
    return newest, case_dir / "samples" / relative


# The curves are read by plain Python here (for the axis ranges) and inside ParaView's
# programmable source (for the table), so this code uses the standard library only.
# ParaView replaces ``sum`` inside programmable sources, hence ``math.fsum``.
_CURVES_CODE = r'''
import csv, glob, math, os
def read_curves(spec):
    curves = {}
    for s in spec["series"]:
        values = {}
        for path in sorted(glob.glob(os.path.join(spec["samples"], s["file"]))):
            with open(path, newline="") as handle:
                for row in csv.DictReader(handle):
                    if s["match"] and row.get(s["match_column"]) not in s["match"]:
                        continue
                    try:
                        t, v = float(row["time"]), float(row[s["column"]])
                    except (KeyError, TypeError, ValueError):
                        continue
                    key = (path, row.get(s["match_column"]) if s["match"] else None)
                    values.setdefault(round(t, 12), {})[key] = v
        curves[s["label"]] = {t: s["scale"] * math.fsum(d.values()) for t, d in values.items()}
    return curves
'''
_namespace: dict = {}
exec(_CURVES_CODE, _namespace)  # noqa: S102
read_curves = _namespace["read_curves"]

_TABLE_SCRIPT = _CURVES_CODE + r'''
import json
from vtkmodules.vtkCommonCore import vtkDoubleArray
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as sddp
info = self.GetOutputInformation(0)
now = info.Get(sddp.UPDATE_TIME_STEP()) if info.Has(sddp.UPDATE_TIME_STEP()) else float("inf")
curves = read_curves(json.loads(SPEC))
times = sorted(set().union(*[c.keys() for c in curves.values()])) if curves else []
time_array = vtkDoubleArray()
time_array.SetName("time")
for t in times:
    time_array.InsertNextValue(t)
output.AddColumn(time_array)
for label, curve in curves.items():
    shown = vtkDoubleArray()
    shown.SetName(label)
    for t in times:
        v = curve.get(t, math.nan)
        shown.InsertNextValue(v if t <= now + 1e-12 else math.nan)
    output.AddColumn(shown)
'''


def _axis_ranges(curves, skip_fraction=0.1):
    """Time span of all curves, and a value range that leaves out the start-up transient:
    the first ``skip_fraction`` of the run, then the 1st to 99th percentile with a margin."""
    times = sorted(set().union(*[c.keys() for c in curves.values()])) if curves else []
    if len(times) < 2:
        return None, None
    start = times[0] + skip_fraction * (times[-1] - times[0])
    values = sorted(v for c in curves.values() for t, v in c.items() if t >= start and v == v)
    if not values:
        return (times[0], times[-1]), None
    low, high = values[int(0.01 * (len(values) - 1))], values[int(0.99 * (len(values) - 1))]
    margin = 0.1 * (high - low) or 0.1 * abs(high) or 1.0
    return (times[0], times[-1]), (low - margin, high + margin)


_TIME_SCRIPT = r'''
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as sddp
self.GetOutputInformation(0).Set(sddp.TIME_RANGE(), [0.0, 1.0e30], 2)
'''


def chart_view(chart: Chart, samples: Path):
    """An XY chart of the series of ``chart``, read from the ``samples`` folder."""
    spec = {
        "samples": str(samples),
        "series": [
            {"label": s.label, "file": s.file, "column": s.column, "scale": s.scale,
             "match": list(s.match), "match_column": s.match_column}
            for s in chart.series
        ],
    }
    source = ProgrammableSource(registrationName=chart.title)
    source.OutputDataSetType = "vtkTable"
    source.Script = f"SPEC = {json.dumps(json.dumps(spec))}\n" + _TABLE_SCRIPT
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
    labels = [s.label for s in chart.series]
    representation.SeriesVisibility = labels
    representation.SeriesColor = sum(
        ([label, *map(str, COLOURS[i % len(COLOURS)])] for i, label in enumerate(labels)), []
    )
    representation.SeriesLineThickness = sum(([label, "2"] for label in labels), [])
    time_range, value_range = _axis_ranges(read_curves(spec))
    if time_range:
        view.BottomAxisUseCustomRange = 1
        view.BottomAxisRangeMinimum, view.BottomAxisRangeMaximum = time_range
    if value_range and chart.clip_transient:
        view.LeftAxisUseCustomRange = 1
        view.LeftAxisRangeMinimum, view.LeftAxisRangeMaximum = value_range
    return view


def _magnitude(source, name):
    calculator = Calculator(registrationName=f"{name} |vorticity|", Input=source)
    calculator.AttributeType = "Point Data"
    calculator.ResultArrayName = "vorticity_magnitude"
    calculator.Function = "mag(vorticity)"
    return calculator


def _sample(source, count=50_000):
    """|vorticity| at up to ``count`` random points of ``source`` at the time shown."""
    import numpy as np
    from paraview import servermanager
    from vtkmodules.util.numpy_support import vtk_to_numpy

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


def _layout(render, chart_views, name, layout=None):
    if layout is None:
        layout = CreateLayout(name=name)
        layout.AssignView(0, render)
    if chart_views:
        layout.SplitHorizontal(0, 0.62)
        cell = 2
        for index, view in enumerate(chart_views):
            if index < len(chart_views) - 1:
                layout.SplitVertical(cell, 1.0 / (len(chart_views) - index))
                layout.AssignView(2 * cell + 1, view)
                cell = 2 * cell + 2
            else:
                layout.AssignView(cell, view)
    return layout


def _history_end(charts, samples) -> float | None:
    ends = [max(c) for chart in charts for c in _curves(chart, samples).values() if c]
    return max(ends) if ends else None


def _curves(chart, samples):
    return read_curves({
        "samples": str(samples),
        "series": [
            {"label": s.label, "file": s.file, "column": s.column, "scale": s.scale,
             "match": list(s.match), "match_column": s.match_column}
            for s in chart.series
        ],
    })


def finish(layout, render, refresh=None, size=(1600, 700), history_end=None, scene=None):
    """Go to the first or (``--last``) the last saved time, set the colour and particle
    ranges there, frame the view, and with ``--screenshot FILE`` save the layout."""
    scene_time = GetAnimationScene()
    scene_time.UpdateAnimationUsingDataTimeSteps()
    times = list(scene_time.TimeKeeper.TimestepValues or [])
    if times:
        # A run that saved few flow frames still shows its whole force history at the end.
        end = max(times[-1], history_end) if history_end is not None else times[-1]
        scene_time.StartTime, scene_time.EndTime = times[0], end
        scene_time.AnimationTime = end if "--last" in sys.argv else times[0]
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


def build(case_file, scene: Scene, charts: list[Chart], run: str | None = None):
    """Build the layout for the case whose ``postprocessing/paraview_state.py`` is ``case_file``."""
    case_dir = Path(case_file).resolve().parents[1]
    run = os.environ.get("OPENONDA_RUN", run)
    solution, samples = run_folder(case_dir, run)

    render = CreateView("RenderView")
    render.OrientationAxesVisibility = 1
    render.UseColorPaletteForBackground = 0
    render.Background = [1.0, 1.0, 1.0]
    lut = GetColorTransferFunction("vorticity_magnitude")
    lut.ApplyPreset("Inferno", True)
    lut.AutomaticRescaleRangeMode = "Never"
    coloured, thresholds, cuts = [], [], []

    def colour(display):
        ColorBy(display, ("POINTS", "vorticity_magnitude"))
        display.LookupTable = lut

    def plain(display, rgb):
        display.ColorArrayName = ["POINTS", ""]
        display.AmbientColor = display.DiffuseColor = list(rgb)

    if scene.slice_normal is not None:
        for pvd in sorted(solution.rglob("fvm.pvd")):
            label = f"{pvd.parent.name} fvm"
            reader = PVDReader(registrationName=label, FileName=str(pvd))
            points = CellDatatoPointData(registrationName=f"{label} points", Input=reader)
            magnitude = _magnitude(points, label)
            cut = Slice(registrationName=f"{label} slice", Input=magnitude)
            cut.SliceType.Normal = list(scene.slice_normal)
            cuts.append((cut, reader))
            colour(Show(cut, render))
            coloured.append(cut)

    for pvd in sorted(solution.rglob("vpm.pvd")):
        label = f"{pvd.parent.name} vpm"
        reader = PVDReader(registrationName=label, FileName=str(pvd))
        magnitude = _magnitude(reader, label)
        # The particle files hold points only; Threshold needs cells to keep.
        cloud = ConvertToPointCloud(registrationName=f"{label} cloud", Input=magnitude)
        cloud.CellGenerationMode = "Vertex cells"
        strong = Threshold(registrationName=f"{label} strong particles", Input=cloud)
        strong.Scalars = ["POINTS", "vorticity_magnitude"]
        strong.UpperThreshold = 1.0e30
        thresholds.append((strong, cloud))
        display = Show(strong, render)
        display.SetRepresentationType("Points")
        display.PointSize = scene.particle_size
        display.RenderPointsAsSpheres = 1
        colour(display)
        coloured.append(cloud)

    for name, rgb in (("vlm.pvd", (0.25, 0.45, 0.75)), ("walls.pvd", (0.6, 0.6, 0.6))):
        for pvd in sorted(solution.rglob(name)):
            reader = PVDReader(registrationName=f"{pvd.parent.name} {name[:-4]}", FileName=str(pvd))
            plain(Show(reader, render), rgb)

    for stl in scene.stls:
        path = case_dir / stl
        if path.exists():
            plain(Show(STLReader(registrationName=path.name, FileNames=[str(path)]), render), (0.6, 0.6, 0.6))

    if coloured:
        bar = GetScalarBar(lut, render)
        bar.Title = "Vorticity magnitude (1/s)"
        bar.ComponentTitle = ""
        bar.Orientation = "Horizontal"
        bar.WindowLocation = "Lower Right Corner"
        bar.TitleColor = bar.LabelColor = [0.1, 0.1, 0.1]
        bar.TitleFontSize = bar.LabelFontSize = 10
        bar.ScalarBarLength = 0.22
        bar.ScalarBarThickness = 8
        bar.Visibility = 1

    def refresh():
        time = GetAnimationScene().TimeKeeper.Time
        for cut, reader in cuts:
            if scene.slice_origin is not None:
                cut.SliceType.Origin = list(scene.slice_origin)
            else:
                reader.UpdatePipeline(time)
                b = reader.GetDataInformation().GetBounds()
                cut.SliceType.Origin = [0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])]
        import numpy as np

        samples = {id(source): _sample(source) for source in coloured}
        level = {
            key: float(np.percentile(values, scene.colour_percentile)) if values.size else 0.0
            for key, values in samples.items()
        }
        for strong, cloud in thresholds:
            floor = scene.vorticity_floor
            if floor is None:
                floor = scene.particle_fraction * level[id(cloud)]
            strong.LowerThreshold = floor
        if scene.vorticity_range:
            lut.RescaleTransferFunction(*scene.vorticity_range)
        elif coloured:
            pooled = np.concatenate([v for v in samples.values() if v.size] or [np.zeros(1)])
            top = float(np.percentile(pooled, scene.colour_percentile))
            lut.RescaleTransferFunction(0.0, max(top, 1e-12))

    render.CameraFocalPoint = [0.0, 0.0, 0.0]
    render.CameraPosition = [-c for c in scene.camera_direction]
    render.CameraViewUp = list(scene.camera_up)

    chart_views = [chart_view(chart, samples) for chart in charts]
    layout = _layout(render, chart_views, case_dir.name)
    finish(layout, render, refresh, history_end=_history_end(charts, samples), scene=scene)
    return layout


def add_charts(layout, render, charts: list[Chart], samples: Path) -> None:
    """Put ``charts`` to the right of an existing single-view layout, stacked vertically,
    and honour ``--last`` and ``--screenshot`` as :func:`build` does."""
    _layout(render, [chart_view(chart, samples) for chart in charts], None, layout)
    finish(layout, render, history_end=_history_end(charts, samples))
