"""Frames and videos of a coupled run with a moving or deforming body.

A frame shows the body, as a shaded solid from the wall files of the run, in the vorticity of
the FVM cells and of the particles outside the FVM box, drawn as soft discs. It has a
vorticity scale and an inset with the forces. A case script describes its scene with
:class:`Scene` and calls :func:`main`, which has three steps::

    python -m postprocessing.render_<case>_animation pack     # optional
    python -m postprocessing.render_<case>_animation frames
    python -m postprocessing.render_<case>_animation video

``pack`` keeps the discs of every saved state in ``samples/flow_points/``, about 40 bytes per
disc. With that folder, the wall files and the force history, frames with another view or
colour range take seconds and do not need the full fields.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image

from .video import (
    PRESENTATION_DIR,
    PRESENTATION_SIZE,
    PRESENTATION_TEXT_SCALE,
    collection_files,
    disc_actor,
    write_presentation_video,
    write_state_files,
)

if TYPE_CHECKING:
    import pyvista as pv
    import vtk

PACKED_FOLDER = "flow_points"  # samples/<this>.pvd and samples/<this>/points_<state>.vtp
FRAMES_FOLDER = "presentation_frames"  # solution/<this>/frame_<state>.png
TIME_TOLERANCE = 1.0e-9  # relative, between the times of the FVM, particle and wall frames
COLOUR_STEPS = 64  # of the vorticity colour scale
OVERRIDES = (
    "maximum",
    "cut",
    "opaque",
    "orbit",
    "wall_clearance",
    "wall_fade",
    "disc_scale",
    "peak_opacity",
)  # Scene values set by --<name>
TEXT_STYLE = {
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "text.color": "white",
    "axes.labelcolor": "white",
    "axes.edgecolor": "white",
    "axes.linewidth": 1.5,
    "xtick.color": "white",
    "ytick.color": "white",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.top": False,
    "ytick.right": False,
    "legend.frameon": False,
}
MAGNITUDE_COLORMAP = LinearSegmentedColormap.from_list(
    "vorticity_magnitude", ["#031a3c", "#0d58b7", "#3791ed", "#73c0ff", "#e4f3ff"], N=256
)
SIGNED_COLORMAP = LinearSegmentedColormap.from_list(
    "vorticity_signed",
    ["#a8ecff", "#2f9bf0", "#0b2a66", "#14101c", "#6b1230", "#e2461f", "#ffc15a"],
    N=256,
)


@dataclass(frozen=True)
class Force:
    """One curve of the force inset.

    Parameters
    ----------
    column : str
        Column of ``samples/forces_history.csv``.
    label : str
        Label of the curve, in mathtext.
    colour : str
        Matplotlib colour.
    divisor : float, default=1.0
        The curve shows the column over this value, in N for a force.
    """

    column: str
    label: str
    colour: str
    divisor: float = 1.0


@dataclass(frozen=True)
class Scene:
    """What the video of a case shows, and from where.

    Parameters
    ----------
    name : str
        Name of the video file.
    title : str
        Title in the frame.
    fvm_bounds : tuple of float
        FVM box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m; particles inside it are
        not drawn.
    spacing : float
        Particle spacing in m.
    period : float
        Period of the motion in s, the unit of the time axis.
    view : dict
        Camera, see :func:`camera`.
    maximum : float
        Vorticity in 1/s at the end of the colour scale.
    cut, opaque : float
        Discs at or below ``cut`` (1/s) are not drawn; the opacity rises linearly from
        there to ``peak_opacity`` at ``opaque``.
    forces : tuple of Force
        Curves of the force inset.
    component : {'x', 'y', 'z'}, optional
        Signed vorticity component to colour by; by default the magnitude.
    box_angle : callable, optional
        Angle in rad, as a function of the time in s, by which the FVM box has turned about
        the z axis.
    variant : str, default=''
        Folder of the run inside ``solution/`` and ``samples/``.
    force_start : float, default=1.0
        Number of periods at the start that the inset leaves out.
    orbit : float, default=0.0
        Angle in degrees by which the camera turns about the vertical axis over the video.
    wall_clearance : float, default=0.0
        Discs closer than this to the body, in m, are not drawn: the boundary layer would
        hide the body.
    wall_fade : float, default=0.0
        Distance in m beyond the clearance over which the discs fade in.
    disc_scale : float, default=1.2
        Disc radius over the cell size or the particle spacing.
    peak_opacity : float, default=0.8
        Largest opacity of a disc; below one the body shows through.
    body_colour : str
        Colour of the body.
    frames_per_second : int, default=30
        Rate of the video.
    size : tuple of int
        Width and height of a frame in px.
    scale_bar : tuple of float
        Left, bottom, width and height of the vorticity scale, in figure fractions.
    """

    name: str
    title: str
    fvm_bounds: tuple[float, ...]
    spacing: float
    period: float
    view: dict[str, Any]
    maximum: float
    cut: float
    opaque: float
    forces: tuple[Force, ...]
    component: str | None = None
    box_angle: Callable[[float], float] | None = None
    variant: str = ""
    force_start: float = 1.0
    orbit: float = 0.0
    wall_clearance: float = 0.0
    wall_fade: float = 0.0
    disc_scale: float = 1.2
    peak_opacity: float = 0.8
    body_colour: str = "#d9c7a6"
    frames_per_second: int = 30
    size: tuple[int, int] = PRESENTATION_SIZE
    scale_bar: tuple[float, ...] = (0.935, 0.52, 0.014, 0.30)


@dataclass(frozen=True)
class SavedState:
    """Time in s of a saved state and its FVM, particle and wall files."""

    time: float
    fvm: Path
    vpm: Path
    walls: Path


@dataclass(frozen=True)
class DiscCloud:
    """Discs of one frame.

    Parameters
    ----------
    positions : numpy.ndarray
        Disc centres in m, of shape ``(N, 3)``.
    values : numpy.ndarray
        Vorticity magnitude or signed component in 1/s, of shape ``(N,)``.
    sizes : numpy.ndarray
        Cell size or particle spacing in m, of shape ``(N,)``.
    fade : numpy.ndarray, optional
        Factor on the opacity, of shape ``(N,)``; by default one.
    """

    positions: np.ndarray
    values: np.ndarray
    sizes: np.ndarray
    fade: np.ndarray | None = None


def saved_states(solution: str | Path) -> list[SavedState]:
    """Return the states with an FVM, a particle and a wall file in a solution folder."""
    solution = Path(solution)
    fvm, vpm, walls = (
        collection_files(solution / f"{name}.pvd") for name in ("fvm", "vpm", "walls")
    )
    wall_times = np.array([time for time, _ in walls])
    particle_times = np.array([time for time, _ in vpm])
    states = []
    for time, path in fvm:
        matches = [_nearest(times, time) for times in (particle_times, wall_times)]
        if all(match is not None for match in matches):
            states.append(SavedState(time, path, vpm[matches[0]][1], walls[matches[1]][1]))
    return states


def _nearest(times: np.ndarray, time: float) -> int | None:
    """Return the index of the time that equals ``time``, or None if there is none."""
    index = int(np.argmin(np.abs(times - time))) if len(times) else None
    if index is None or abs(times[index] - time) > TIME_TOLERANCE * max(1.0, abs(time)):
        return None
    return index


def _vorticity_value(vorticity: np.ndarray, component: str | None) -> np.ndarray:
    """Return the magnitude, or the signed component, of vorticity vectors."""
    if component is None:
        return np.linalg.norm(vorticity, axis=1)
    return vorticity[:, "xyz".index(component)]


def _outside_box(points: np.ndarray, scene: Scene, time: float) -> np.ndarray:
    """Whether each point lies outside the FVM box at a time in s."""
    if scene.box_angle is not None:
        cosine, sine = np.cos(scene.box_angle(time)), np.sin(scene.box_angle(time))
        points = points @ np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    bounds = np.asarray(scene.fvm_bounds, dtype=float)
    return np.any((points < bounds[::2]) | (points > bounds[1::2]), axis=1)


def disc_cloud(
    fvm_data: pv.DataSet, particle_data: pv.DataSet, scene: Scene, time: float = 0.0
) -> DiscCloud:
    """Return the discs above the cut: FVM cells, and particles outside the FVM box.

    Parameters
    ----------
    fvm_data, particle_data : pyvista.DataSet
        FVM and particle frame of one state, with the field ``vorticity`` in 1/s.
    scene : Scene
        FVM box, particle spacing, cut and vorticity component.
    time : float, default=0.0
        Time in s of the state, for a box that turns.
    """
    cells = np.asarray(fvm_data.cell_data["vorticity"], dtype=float)
    cell_value = _vorticity_value(cells, scene.component)
    drawn = np.abs(cell_value) > scene.cut
    sizes = np.cbrt(np.asarray(fvm_data.cell_data["cell_volume"], dtype=float))
    centres = np.asarray(fvm_data.cell_centers().points, dtype=float)

    particles = np.asarray(particle_data.points, dtype=float)
    particle_value = _vorticity_value(
        np.asarray(particle_data["vorticity"], dtype=float), scene.component
    )
    kept = _outside_box(particles, scene, time) & (np.abs(particle_value) > scene.cut)
    return DiscCloud(
        positions=np.vstack([centres[drawn], particles[kept]]),
        values=np.concatenate([cell_value[drawn], particle_value[kept]]),
        sizes=np.concatenate([sizes[drawn], np.full(int(kept.sum()), scene.spacing)]),
    )


def packing_key(scene: Scene) -> str:
    """Return the scene values that decide which discs are packed, as text."""
    bounds = ",".join(f"{value:g}" for value in scene.fvm_bounds)
    return f"cut={scene.cut:g};component={scene.component or 'magnitude'};bounds={bounds}"


def write_packed(cloud: DiscCloud, time: float, path: str | Path, scene: Scene) -> None:
    """Write the discs of one state, at ``time`` in s, to a compressed point file."""
    import pyvista as pv

    mesh = pv.PolyData(cloud.positions)
    mesh["vorticity"] = cloud.values.astype(np.float32)
    mesh["size"] = cloud.sizes.astype(np.float32)
    mesh.field_data["time"] = [time]
    mesh.field_data["packing"] = [packing_key(scene)]
    mesh.save(path, binary=True, compression="lzma")


def read_packed(path: str | Path, scene: Scene) -> DiscCloud:
    """Read the discs of one state; the file must fit the box, cut and component of the scene."""
    import pyvista as pv

    mesh = pv.read(path)
    if str(mesh.field_data["packing"][0]) != packing_key(scene):
        raise ValueError(f"{path} was packed with other cut, component or FVM box: pack again")
    return DiscCloud(
        np.asarray(mesh.points, dtype=float),
        np.asarray(mesh["vorticity"], dtype=float),
        np.asarray(mesh["size"], dtype=float),
    )


def pack(
    solution: str | Path, samples: str | Path, scene: Scene, *, worker: tuple[int, int] = (0, 1)
) -> None:
    """Keep the discs of every saved state in ``samples/flow_points/``.

    The files depend on the FVM box, the cut and the vorticity component of the scene.

    Parameters
    ----------
    solution, samples : str or pathlib.Path
        Folders of the run.
    scene : Scene
        Scene of the case.
    worker : tuple of int, default=(0, 1)
        ``(k, n)`` writes every n-th state from the k-th.
    """
    import pyvista as pv

    states = saved_states(solution)

    def write(index: int, path: Path) -> int:
        state = states[index]
        cloud = disc_cloud(pv.read(state.fvm), pv.read(state.vpm), scene, state.time)
        write_packed(cloud, state.time, path, scene)
        return len(cloud.values)

    write_state_files(
        samples, PACKED_FOLDER, [state.time for state in states], write, worker=worker
    )


def camera(view: dict[str, Any], azimuth: float = 0.0) -> dict[str, Any]:
    """Return the camera of a view turned about the vertical axis z.

    Parameters
    ----------
    view : dict
        ``toward_camera``, the direction from the focal point to the camera,
        ``focal_point`` and ``distance`` in m, and ``view_angle`` in degrees.
    azimuth : float, default=0.0
        Angle in degrees by which the camera turns about the focal point.

    Returns
    -------
    dict
        ``focal_point`` and ``position`` in m, ``view_up`` and ``view_angle``.
    """
    toward = np.asarray(view["toward_camera"], dtype=float)
    angle = np.radians(azimuth)
    cosine, sine = np.cos(angle), np.sin(angle)
    toward = np.array(
        [cosine * toward[0] - sine * toward[1], sine * toward[0] + cosine * toward[1], toward[2]]
    )
    toward /= np.linalg.norm(toward)
    up = np.array([0.0, 0.0, 1.0]) - toward[2] * toward
    focal = np.asarray(view["focal_point"], dtype=float)
    return {
        "focal_point": focal,
        "position": focal + view["distance"] * toward,
        "view_up": up / np.linalg.norm(up),
        "view_angle": view["view_angle"],
    }


def scene_discs(cloud: DiscCloud, camera_position: Sequence[float], scene: Scene) -> vtk.vtkActor:
    """Return the actor of the discs, coloured as in the scene, the farthest first."""
    order = np.argsort(-np.linalg.norm(cloud.positions - np.asarray(camera_position), axis=1))
    values = cloud.values[order]
    if scene.component is None:
        position_on_scale = np.clip(values / scene.maximum, 0.0, 1.0)
        colormap = MAGNITUDE_COLORMAP
    else:
        position_on_scale = np.clip(0.5 * (values / scene.maximum + 1.0), 0.0, 1.0)
        colormap = SIGNED_COLORMAP
    step = np.minimum(np.floor(position_on_scale * COLOUR_STEPS), COLOUR_STEPS - 1)
    rgba = np.empty((len(values), 4), dtype=np.uint8)
    rgba[:, :3] = np.round(colormap((step + 0.5) / COLOUR_STEPS)[:, :3] * 255)
    opacity = scene.peak_opacity * np.clip(
        (np.abs(values) - scene.cut) / (scene.opaque - scene.cut), 0.0, 1.0
    )
    if cloud.fade is not None:
        opacity = opacity * cloud.fade[order]
    rgba[:, 3] = np.round(opacity * 255)
    return disc_actor(cloud.positions[order], rgba, scene.disc_scale * cloud.sizes[order])


def keep_clear_of_wall(
    cloud: DiscCloud, body: pv.PolyData, clearance: float, fade: float = 0.0
) -> DiscCloud:
    """Return the discs at least ``clearance`` (m) from the wall vertices of the body.

    Their opacity rises linearly from zero at that distance to full ``fade`` (m) further out.
    """
    if clearance <= 0.0 or body.n_points == 0:
        return cloud
    from scipy.spatial import cKDTree

    distance, _ = cKDTree(np.asarray(body.points)).query(cloud.positions)
    kept = distance >= clearance
    factor = np.clip((distance[kept] - clearance) / fade, 0.0, 1.0) if fade > 0.0 else None
    return DiscCloud(cloud.positions[kept], cloud.values[kept], cloud.sizes[kept], factor)


def new_plotter(size: tuple[int, int]) -> pv.Plotter:
    """Return an off-screen plotter of a size in px, with a black background.

    Raises RuntimeError without an OpenGL context: VTK would crash at the first frame.
    """
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=list(size), lighting="light kit")
    plotter.set_background("black")
    plotter.enable_anti_aliasing("ssaa")
    window = plotter.render_window
    window.Initialize()
    window.MakeCurrent()
    if not window.IsCurrent():
        plotter.close()
        raise RuntimeError("no OpenGL context for rendering; install EGL (libegl1) or use xvfb-run")
    return plotter


def render_scene(
    plotter: pv.Plotter, cloud: DiscCloud, body: pv.PolyData, scene: Scene, azimuth: float
) -> np.ndarray:
    """Return the RGB image of the discs and the body, the view turned by ``azimuth`` degrees."""
    view = camera(scene.view, azimuth)
    plotter.clear_actors()
    cloud = keep_clear_of_wall(cloud, body, scene.wall_clearance, scene.wall_fade)
    plotter.add_actor(scene_discs(cloud, view["position"], scene))
    if body.n_points:
        plotter.add_mesh(
            body.compute_normals(cell_normals=False, split_vertices=False),
            color=scene.body_colour,
            smooth_shading=True,
            specular=0.4,
            specular_power=25.0,
            ambient=0.15,
        )
    plotter.camera.position = view["position"]
    plotter.camera.focal_point = view["focal_point"]
    plotter.camera.up = view["view_up"]
    plotter.camera.view_angle = view["view_angle"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True)


def read_forces(path: str | Path) -> dict[str, np.ndarray]:
    """Return the columns of a force history; of rows with equal times the last one counts."""
    data = np.atleast_1d(
        np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    )
    _, keep = np.unique(data["time"][::-1], return_index=True)
    data = data[len(data) - 1 - keep]
    return {name: np.asarray(data[name]) for name in data.dtype.names if name != "patch"}


def _force_window(
    curves: Sequence[np.ndarray], periods: np.ndarray, start: float
) -> tuple[float, float, float, float]:
    """Return the first and last period and the lowest and highest value of the force inset."""
    first = start if periods[-1] > 2.0 * start else periods[0]
    values = np.concatenate([curve[periods >= first] for curve in curves])
    low, high = np.percentile(values, [0.5, 99.5])
    pad = 0.1 * (high - low) if high > low else 0.1
    return first, periods[-1], low - pad, high + pad


def compose(
    image: np.ndarray, time: float, forces: dict[str, np.ndarray], scene: Scene
) -> Image.Image:
    """Add the title, the time, the vorticity scale and the force inset to an image.

    Parameters
    ----------
    image : numpy.ndarray
        RGB image from :func:`render_scene`.
    time : float
        Time in s of the state.
    forces : dict of str to numpy.ndarray
        Force history from :func:`read_forces`.
    scene : Scene
        Scene of the case.
    """
    width, height = scene.size
    text = PRESENTATION_TEXT_SCALE
    curves = [forces[force.column] / force.divisor for force in scene.forces]
    periods = forces["time"] / scene.period
    now = forces["time"] <= time + 1.0e-9 * max(1.0, abs(time))
    window = _force_window(curves, periods, scene.force_start)
    with plt.rc_context({**TEXT_STYLE, "font.size": 22 * text}):
        figure = plt.figure(figsize=(width / height * 5.0, 5.0), dpi=height / 5.0)
        figure.patch.set_facecolor("black")
        axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        axes.imshow(image, interpolation="antialiased")
        axes.set_axis_off()
        figure.text(0.03, 0.93, scene.title, fontsize=30 * text, va="top")
        figure.text(
            0.03, 0.865, rf"$t/T$ = {time / scene.period:.2f}", fontsize=24 * text, va="top"
        )
        _scale_bar(figure, scene, text)
        _force_inset(figure, scene, periods, now, curves, window, text)
        figure.canvas.draw()
        frame = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
        plt.close(figure)
    return frame


def _scale_bar(figure: Figure, scene: Scene, text: float) -> None:
    """Draw the vorticity scale, with fonts scaled by ``text``."""
    bar = figure.add_axes(scene.scale_bar)
    if scene.component is None:
        limits, ticks, colormap = (0.0, scene.maximum), (0.0, scene.maximum), MAGNITUDE_COLORMAP
        label = r"$|\omega|$ [1/s]"
    else:
        limits, ticks = (-scene.maximum, scene.maximum), (-scene.maximum, 0.0, scene.maximum)
        colormap, label = SIGNED_COLORMAP, rf"$\omega_{scene.component}$ [1/s]"
    figure.colorbar(plt.cm.ScalarMappable(Normalize(*limits), colormap), cax=bar, ticks=ticks)
    bar.set_yticklabels([f"{tick:g}" for tick in ticks], fontsize=24 * text)
    bar.tick_params(direction="out", length=8 * text, width=1.5)
    bar.set_title(label, fontsize=24 * text, pad=20 * text, loc="right")


def _force_inset(
    figure: Figure,
    scene: Scene,
    periods: np.ndarray,
    now: np.ndarray,
    curves: Sequence[np.ndarray],
    window: tuple[float, float, float, float],
    text: float,
) -> None:
    """Draw the force curves over the periods, bright up to the current time (``now``)."""
    first, last, low, high = window
    inset = figure.add_axes((0.085, 0.11, 0.23, 0.17))
    inset.set_facecolor("none")
    for force, curve in zip(scene.forces, curves, strict=True):
        inset.plot(periods, curve, color=force.colour, alpha=0.25, linewidth=1.5)
        inset.plot(periods[now], curve[now], color=force.colour, linewidth=2.5)
        inset.plot(
            periods[now][-1],
            np.clip(curve[now][-1], low, high),
            "o",
            color=force.colour,
            markeredgecolor="white",
            markersize=7 * text**0.5,
            clip_on=False,
        )
        inset.annotate(
            force.label,
            (1.0, curve[-1]),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=force.colour,
            fontsize=22 * text,
        )
    inset.set_xlim(first, max(last, first + 1.0e-9))
    inset.set_ylim(low, high)
    inset.locator_params(axis="x", nbins=4)
    inset.locator_params(axis="y", nbins=3)
    inset.yaxis.set_major_formatter(FormatStrFormatter("%.2g"))
    inset.set_xlabel(r"$t/T$", fontsize=22 * text)
    inset.tick_params(labelsize=20 * text)
    inset.spines[["top", "right"]].set_visible(False)


class Run:
    """Saved states of one run, read from the packed discs if there are any.

    Parameters
    ----------
    scene : Scene
        Scene of the case.
    folder : str or pathlib.Path
        Folder with ``solution/`` and ``samples/``.
    frames : str or pathlib.Path, optional
        Folder of the PNG frames, by default ``solution/presentation_frames``.
    """

    def __init__(self, scene: Scene, folder: str | Path, frames: str | Path | None = None) -> None:
        self.scene = scene
        self.solution = Path(folder) / "solution" / scene.variant
        self.samples = Path(folder) / "samples" / scene.variant
        self.frames = Path(frames) if frames else self.solution / FRAMES_FOLDER
        packed = self.samples / f"{PACKED_FOLDER}.pvd"
        self.packed = collection_files(packed) if packed.exists() else None
        if self.packed is None:
            self.states = saved_states(self.solution)
        else:
            walls = collection_files(self.solution / "walls.pvd")
            wall_times = np.array([time for time, _ in walls])
            self.states = [
                SavedState(time, Path(), Path(), walls[self._wall_index(wall_times, time)][1])
                for time, _ in self.packed
            ]

    @staticmethod
    def _wall_index(wall_times: np.ndarray, time: float) -> int:
        """Return the index of the wall file at a time in s."""
        index = _nearest(wall_times, time)
        if index is None:
            raise FileNotFoundError(f"walls.pvd has no state at t = {time:g}")
        return index

    def load(self, index: int) -> tuple[DiscCloud, pv.PolyData]:
        """Return the discs and the body of one state."""
        import pyvista as pv

        state = self.states[index]
        body = pv.read(state.walls)
        if self.packed is not None:
            return read_packed(self.packed[index][1], self.scene), body
        return disc_cloud(pv.read(state.fvm), pv.read(state.vpm), self.scene, state.time), body


def render_frames(run: Run, indices: Iterable[int], *, overwrite: bool = False) -> list[Path]:
    """Render the frames of some states and return their files.

    Frames that exist are kept unless ``overwrite`` is set.
    """
    scene = run.scene
    forces = read_forces(run.samples / "forces_history.csv")
    run.frames.mkdir(parents=True, exist_ok=True)
    plotter = new_plotter(scene.size)
    count = len(run.states)
    paths = []
    for index in indices:
        path = run.frames / f"frame_{index:04d}.png"
        paths.append(path)
        if path.exists() and not overwrite:
            continue
        cloud, body = run.load(index)
        azimuth = scene.orbit * index / max(count - 1, 1)
        image = render_scene(plotter, cloud, body, scene, azimuth)
        compose(image, run.states[index].time, forces, scene).save(path)
        print(
            f"  {path.name} t = {run.states[index].time:g}, {len(cloud.values)} discs", flush=True
        )
    plotter.close()
    return paths


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    """Return the parsed command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, help="folder with solution/ and samples/")
    parser.add_argument("--frames", type=Path, help="folder of the PNG frames")
    steps = parser.add_subparsers(dest="step", required=True)
    pack_step = steps.add_parser("pack", help="keep the drawn discs of every state")
    pack_step.add_argument("--worker", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    frames_step = steps.add_parser("frames", help="render the PNG frames")
    frames_step.add_argument("--index", type=int, nargs="+", help="states to render, for a test")
    frames_step.add_argument("--every", type=int, default=1, help="render every n-th state")
    frames_step.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    frames_step.add_argument("--overwrite", action="store_true")
    for name in OVERRIDES:
        frames_step.add_argument(f"--{name.replace('_', '-')}", type=float, help="scene value")
    video_step = steps.add_parser("video", help="encode the frames as an H.264 video")
    video_step.add_argument("--fps", type=int, help="frames per second; default of the scene")
    video_step.add_argument("--interpolate", action="store_true", help="RIFE, when installed")
    video_step.add_argument("--out", type=Path, help="video file; default in docs/assets")
    return parser.parse_args(argv)


def _with_overrides(scene: Scene, arguments: argparse.Namespace) -> Scene:
    """Return the scene with the values that the command line sets."""
    values = {
        name: getattr(arguments, name) for name in OVERRIDES if getattr(arguments, name) is not None
    }
    if arguments.size:
        values["size"] = tuple(arguments.size)
    return replace(scene, **values)


def main(scene: Scene, case_dir: str | Path, argv: Sequence[str] | None = None) -> None:
    """Run one step, ``pack``, ``frames`` or ``video``, of the command line of a case.

    Parameters
    ----------
    scene : Scene
        Scene of the case.
    case_dir : str or pathlib.Path
        Folder with ``solution/`` and ``samples/``; ``--run`` gives another one.
    argv : sequence of str, optional
        Arguments, by default those of the process.
    """
    arguments = _arguments(argv)
    run = Run(scene, arguments.run or case_dir, arguments.frames)
    if arguments.step == "pack":
        pack(run.solution, run.samples, scene, worker=tuple(arguments.worker))
    elif arguments.step == "frames":
        indices = arguments.index or range(0, len(run.states), arguments.every)
        run.scene = _with_overrides(scene, arguments)
        render_frames(run, indices, overwrite=arguments.overwrite)
    else:
        frames = sorted(run.frames.glob("frame_*.png"))
        out = arguments.out or PRESENTATION_DIR / f"{scene.name}.mp4"
        write_presentation_video(
            frames,
            out,
            arguments.fps or scene.frames_per_second,
            frame_dir=run.frames,
            interpolate=arguments.interpolate,
        )
        print(f"  Saved: {out} from {len(frames)} frames")
