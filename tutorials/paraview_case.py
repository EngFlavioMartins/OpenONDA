"""Shared ParaView layout for the tutorial states: the flow in 3D beside its force histories.

Each tutorial's ``assets/paraview_state.py`` describes what to show and calls :func:`build`.
Open it from the case folder with ``paraview --state=assets/paraview_state.py``, or with
``pvpython assets/paraview_state.py --screenshot out.png`` to write one image.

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
    CreateLayout,
    CreateView,
    GetAnimationScene,
    GetColorTransferFunction,
    GetScalarBar,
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


@dataclass
class Scene:
    """What the 3D view shows. ``vorticity_floor`` hides particles and slice values below it;
    ``slice_normal`` cuts the FVM field (None leaves it out)."""

    vorticity_floor: float = 0.0
    slice_normal: tuple[float, float, float] | None = (0.0, 0.0, 1.0)
    slice_origin: tuple[float, float, float] | None = None
    vorticity_range: tuple[float, float] | None = None
    stls: list[str] = field(default_factory=list)
    camera_direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    camera_up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    particle_size: float = 2.0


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


# The chart table is computed inside ParaView, so the script is self-contained.
_TABLE_SCRIPT = r'''
import csv, glob, json, math, os
from vtkmodules.vtkCommonCore import vtkDoubleArray
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as sddp
spec = json.loads(SPEC)
info = self.GetOutputInformation(0)
now = info.Get(sddp.UPDATE_TIME_STEP()) if info.Has(sddp.UPDATE_TIME_STEP()) else float("inf")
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
    curves[s["label"]] = {t: s["scale"] * sum(d.values()) for t, d in values.items()}
times = sorted(set().union(*[c.keys() for c in curves.values()])) if curves else []
time_array = vtkDoubleArray(); time_array.SetName("time")
for t in times:
    time_array.InsertNextValue(t)
output.AddColumn(time_array)
for label, curve in curves.items():
    full, shown = vtkDoubleArray(), vtkDoubleArray()
    full.SetName(label + " (whole run)"); shown.SetName(label)
    for t in times:
        v = curve.get(t, math.nan)
        full.InsertNextValue(v)
        shown.InsertNextValue(v if t <= now + 1e-12 else math.nan)
    output.AddColumn(full); output.AddColumn(shown)
'''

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
    visible, colours, thickness = [], [], []
    for index, s in enumerate(chart.series):
        colour = COLOURS[index % len(COLOURS)]
        visible += [s.label + " (whole run)", s.label]
        colours += [s.label + " (whole run)", *map(str, GREY), s.label, *map(str, colour)]
        thickness += [s.label + " (whole run)", "1", s.label, "2"]
    representation.SeriesVisibility = visible
    representation.SeriesColor = colours
    representation.SeriesLineThickness = thickness
    representation.SeriesLabel = sum(
        ([s.label + " (whole run)", " ", s.label, s.label] for s in chart.series), []
    )
    return view


def _vorticity_colouring(display, vorticity_range):
    ColorBy(display, ("POINTS", "vorticity_magnitude"))
    lut = GetColorTransferFunction("vorticity_magnitude")
    lut.ApplyPreset("Inferno (matplotlib)", True)
    if vorticity_range:
        lut.RescaleTransferFunction(*vorticity_range)
        lut.AutomaticRescaleRangeMode = "Never"


def _magnitude(source, name):
    calculator = Calculator(registrationName=f"{name} |vorticity|", Input=source)
    calculator.AttributeType = "Point Data"
    calculator.ResultArrayName = "vorticity_magnitude"
    calculator.Function = "mag(vorticity)"
    return calculator


def build(case_file: str, scene: Scene, charts: list[Chart], run: str | None = None):
    """Build the layout for the case whose ``assets/paraview_state.py`` is ``case_file``."""
    case_dir = Path(case_file).resolve().parents[1]
    run = os.environ.get("OPENONDA_RUN", run)
    solution, samples = run_folder(case_dir, run)

    render = CreateView("RenderView")
    render.OrientationAxesVisibility = 1
    render.UseColorPaletteForBackground = 0
    render.Background = [1.0, 1.0, 1.0]
    shown = []

    for pvd in sorted(solution.rglob("fvm.pvd")):
        reader = PVDReader(registrationName=f"{pvd.parent.name} fvm", FileName=str(pvd))
        points = CellDatatoPointData(registrationName=f"{pvd.parent.name} fvm points", Input=reader)
        magnitude = _magnitude(points, f"{pvd.parent.name} fvm")
        if scene.slice_normal is None:
            continue
        cut = Slice(registrationName=f"{pvd.parent.name} fvm slice", Input=magnitude)
        cut.SliceType.Normal = list(scene.slice_normal)
        if scene.slice_origin is not None:
            cut.SliceType.Origin = list(scene.slice_origin)
        display = Show(cut, render)
        _vorticity_colouring(display, scene.vorticity_range)
        shown.append(display)

    for pvd in sorted(solution.rglob("vpm.pvd")):
        reader = PVDReader(registrationName=f"{pvd.parent.name} vpm", FileName=str(pvd))
        magnitude = _magnitude(reader, f"{pvd.parent.name} vpm")
        strong = Threshold(registrationName=f"{pvd.parent.name} strong particles", Input=magnitude)
        strong.Scalars = ["POINTS", "vorticity_magnitude"]
        strong.LowerThreshold = scene.vorticity_floor
        strong.UpperThreshold = 1.0e30
        display = Show(strong, render)
        display.SetRepresentationType("Points")
        display.PointSize = scene.particle_size
        display.RenderPointsAsSpheres = 1
        _vorticity_colouring(display, scene.vorticity_range)
        shown.append(display)

    for name, colour in (("vlm.pvd", (0.25, 0.45, 0.75)), ("walls.pvd", (0.6, 0.6, 0.6))):
        for pvd in sorted(solution.rglob(name)):
            reader = PVDReader(registrationName=f"{pvd.parent.name} {name[:-4]}", FileName=str(pvd))
            display = Show(reader, render)
            display.AmbientColor = display.DiffuseColor = list(colour)
            shown.append(display)

    for stl in scene.stls:
        path = case_dir / stl
        if path.exists():
            display = Show(STLReader(registrationName=path.name, FileNames=[str(path)]), render)
            display.AmbientColor = display.DiffuseColor = [0.6, 0.6, 0.6]

    if shown:
        lut = GetColorTransferFunction("vorticity_magnitude")
        bar = GetScalarBar(lut, render)
        bar.Title = "Vorticity magnitude, |ω| (1/s)"
        bar.ComponentTitle = ""
        bar.Visibility = 1

    render.CameraPosition = [-c for c in scene.camera_direction]
    render.CameraFocalPoint = [0.0, 0.0, 0.0]
    render.CameraViewUp = list(scene.camera_up)
    render.ResetCamera(False)

    chart_views = [chart_view(chart, samples) for chart in charts]
    layout = CreateLayout(name=case_dir.name)
    if chart_views:
        layout.SplitHorizontal(0, 0.6)
        layout.AssignView(1, render)
        cell = 2
        for index, view in enumerate(chart_views):
            if index < len(chart_views) - 1:
                layout.SplitVertical(cell, 1.0 / (len(chart_views) - index))
                layout.AssignView(2 * cell + 1, view)
                cell = 2 * cell + 2
            else:
                layout.AssignView(cell, view)
    else:
        layout.AssignView(0, render)
    layout.SetSize(1600, 700)
    SetActiveView(render)

    scene_time = GetAnimationScene()
    scene_time.UpdateAnimationUsingDataTimeSteps()
    if "--last" in sys.argv:
        scene_time.AnimationTime = scene_time.EndTime
    if "--screenshot" in sys.argv:
        target = sys.argv[sys.argv.index("--screenshot") + 1]
        SaveScreenshot(target, layout, ImageResolution=[1600, 700])
    return layout


def add_charts(layout, charts: list[Chart], samples: Path, fraction: float = 0.62) -> None:
    """Put ``charts`` to the right of an existing single-view layout, stacked vertically."""
    views = [chart_view(chart, samples) for chart in charts]
    layout.SplitHorizontal(0, fraction)
    cell = 2
    for index, view in enumerate(views):
        if index < len(views) - 1:
            layout.SplitVertical(cell, 1.0 / (len(views) - index))
            layout.AssignView(2 * cell + 1, view)
            cell = 2 * cell + 2
        else:
            layout.AssignView(cell, view)
