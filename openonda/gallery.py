"""Frames, GIFs and videos of the tutorial animations.

The script of a case reads its saved states, chooses the camera and adds its bodies. This module
holds what the animations share: the two formats, the particles, the vorticity scale, the curves
of the inset and the files that come out.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize, to_rgb
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .video import (
    PRESENTATION_DIR,
    PRESENTATION_SIZE,
    PRESENTATION_TEXT_SCALE,
    collection_files,
    outside_box,
    vorticity_discs,
    vorticity_points,
    write_presentation_video,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    import pyvista as pv

GALLERY_SIZE = (800, 500)  # px, of the GIFs in the main README
VIDEO_FRAMES_PER_SECOND = 10  # saved states per second in a video of fewer than 600 states
BODY_COLOUR = "#9c9c9c"
BOX_COLOUR = "#d9d9d9"
ORANGE, GREEN = "#f39c1f", "#9bd75a"  # curves of the inset
COLOUR_STEPS = 16

GALLERY_STYLE = {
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
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5,
    "xtick.top": False,
    "ytick.right": False,
    "legend.frameon": False,
}
VORTICITY_COLORMAP = LinearSegmentedColormap.from_list(
    "gallery_vorticity", ["#031a3c", "#0d58b7", "#3791ed", "#73c0ff", "#c9e6fd"], N=COLOUR_STEPS
)


def tinted_colormap(colour: str) -> LinearSegmentedColormap:
    """Return a colour map from a dark shade of ``colour`` through it to white."""
    shades = [to_rgb(colour) * np.array(0.45), colour, "#ffffff"]
    return LinearSegmentedColormap.from_list(f"tint_{colour}", shades, N=COLOUR_STEPS)


@dataclass(frozen=True)
class FrameFormat:
    """Size of a frame and the place of its parts.

    Parameters
    ----------
    inset : tuple of float
        Left, bottom, width and height of the curves, as fractions of the frame.
    bar : tuple of float, optional
        The same of the vorticity scale.
    size : tuple of int
        Width and height in px.
    font_size : float
        Size of the text in pt for a frame of 5 in height.
    text : float
        Factor on all text sizes.
    render_scale : int
        The scene is drawn this many times larger and then reduced, which smooths its edges.
    video : bool
        True for the full-HD video, whose particles are soft discs; False for the GIF, whose
        particles are small spheres.
    height : float
        Height of the figure in in.
    depth_peeling : bool
        True to blend the translucent surfaces of the scene in their order from the camera.
    """

    inset: tuple[float, float, float, float]
    bar: tuple[float, float, float, float] | None = None
    size: tuple[int, int] = GALLERY_SIZE
    font_size: float = 22.0
    text: float = 1.0
    render_scale: int = 2
    video: bool = False
    height: float = 5.0
    depth_peeling: bool = False


def video_format(
    inset: tuple[float, float, float, float],
    bar: tuple[float, float, float, float] | None = None,
    font_size: float = 22.0,
) -> FrameFormat:
    """Return the format of the full-HD video, its scene drawn at its own size."""
    return FrameFormat(
        inset,
        bar,
        size=PRESENTATION_SIZE,
        font_size=font_size,
        text=PRESENTATION_TEXT_SCALE,
        render_scale=1,
        video=True,
    )


@dataclass(frozen=True)
class ParticleLook:
    """How the vorticity of the particles is drawn.

    Parameters
    ----------
    disc_radius : float
        Radius of a disc of the video in m, about 0.8 of the particle spacing.
    cut, opaque : float
        Vorticity in 1/s at which a disc starts to show and at which it hides what is behind it.
    point_size : float
        Diameter of a sphere of the GIF in px of the reduced frame.
    opacity : numpy.ndarray
        Opacity of the spheres over the steps of the colour scale.
    """

    disc_radius: float
    cut: float
    opaque: float
    point_size: float = 3.0
    opacity: np.ndarray = field(default_factory=lambda: np.linspace(0.2, 1.0, COLOUR_STEPS))


def oblique_view(
    focal_point: Sequence[float],
    toward_camera: Sequence[float],
    distance: float,
    *,
    shift: tuple[float, float] = (0.0, 0.0),
    view_up: Sequence[float] = (0.0, 0.0, 1.0),
    view_angle: float = 30.0,
) -> dict[str, Any]:
    """Return a camera that looks at a point from a direction.

    Parameters
    ----------
    focal_point : sequence of float
        Point in the middle of the picture, in m.
    toward_camera : sequence of float
        Direction from that point to the camera, of any length.
    distance : float
        Distance of the camera in m.
    shift : tuple of float
        Distances in m by which the focal point moves to the right and up in the picture.
    view_up : sequence of float
        Direction that points up in the picture.
    view_angle : float
        Vertical angle of view in degrees.
    """
    focal_point = np.asarray(focal_point, dtype=float)
    direction = np.asarray(toward_camera, dtype=float)
    direction = direction / np.linalg.norm(direction)
    view_up = np.asarray(view_up, dtype=float)
    right = np.cross(view_up, direction)
    right /= np.linalg.norm(right)
    focal_point = focal_point + shift[0] * right + shift[1] * np.cross(direction, right)
    return {
        "focal_point": focal_point,
        "position": focal_point + distance * direction,
        "view_up": view_up,
        "view_angle": view_angle,
    }


def saved_files(
    solution: str | Path, names: Sequence[str], stride: int = 1
) -> list[tuple[float, list[Path]]]:
    """Return the time in s and the files of every ``stride``-th saved state.

    A state counts when each collection ``<solution>/<name>.pvd`` holds it.
    """
    collections = [
        {round(time, 6): path for time, path in collection_files(Path(solution) / f"{name}.pvd")}
        for name in names
    ]
    times = sorted(set.intersection(*map(set, collections)))
    return [(time, [files[time] for files in collections]) for time in times[::stride]]


def read_states(
    files: Iterable[tuple[float, list[Path]]],
) -> Iterator[tuple[float, list[pv.DataSet]]]:
    """Yield the time and the data sets of the states of :func:`saved_files`, one by one."""
    import pyvista as pv

    for time, paths in files:
        yield time, [pv.read(path) for path in paths]


def new_plotter(size: Sequence[int], anti_aliasing: str | None = None) -> pv.Plotter:
    """Return an off-screen plotter with a black background.

    Parameters
    ----------
    size : sequence of int
        Width and height in px.
    anti_aliasing : str, optional
        Name of a PyVista method, for example ``"fxaa"`` or ``"ssaa"``.

    Raises
    ------
    RuntimeError
        Without an OpenGL context; VTK would crash at the first frame.
    """
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=list(size), lighting="light kit")
    plotter.set_background("black")
    if anti_aliasing is not None:
        plotter.enable_anti_aliasing(anti_aliasing)
    window = plotter.render_window
    window.Initialize()
    window.MakeCurrent()
    if not window.IsCurrent():
        plotter.close()
        raise RuntimeError("no OpenGL context for rendering; install EGL (libegl1) or use xvfb-run")
    return plotter


def add_vorticity(
    plotter: pv.Plotter,
    layout: FrameFormat,
    view: dict[str, Any],
    points: np.ndarray,
    vorticity: np.ndarray,
    maximum: float,
    look: ParticleLook,
    colormap: Colormap = VORTICITY_COLORMAP,
) -> None:
    """Add points coloured by their vorticity: discs in the video, spheres in the GIF.

    Parameters
    ----------
    plotter : pyvista.Plotter
        Plotter of the frame.
    layout : FrameFormat
        Format of the frame.
    view : dict
        Camera from :func:`oblique_view`.
    points : numpy.ndarray
        Positions in m, of shape ``(N, 3)``.
    vorticity : numpy.ndarray
        Vorticity vectors, of shape ``(N, 3)``, or magnitudes, of shape ``(N,)``, in 1/s.
    maximum : float
        Vorticity in 1/s at the end of the colour scale.
    look : ParticleLook
        Radius and opacity of the discs and spheres.
    colormap : matplotlib colormap
        Colours over ``[0, maximum]``.
    """
    import pyvista as pv

    points, vorticity = np.asarray(points), np.asarray(vorticity)
    if len(points) == 0:
        return
    if vorticity.ndim == 2:
        vorticity = np.linalg.norm(vorticity, axis=1)
    if layout.video:
        discs = vorticity_discs(
            points,
            vorticity,
            view["position"],
            radius=look.disc_radius,
            cut=look.cut,
            opaque=look.opaque,
            maximum=maximum,
            colormap=colormap,
        )
        plotter.add_actor(discs)
        return
    cloud = pv.PolyData(points)
    cloud["vorticity magnitude"] = vorticity
    add_field(
        plotter,
        cloud,
        maximum,
        look.opacity,
        colormap,
        render_points_as_spheres=True,
        point_size=look.point_size * layout.render_scale,
    )


def add_coupled_vorticity(
    plotter: pv.Plotter,
    layout: FrameFormat,
    view: dict[str, Any],
    flow: pv.DataSet,
    particles: pv.DataSet,
    box: Sequence[float],
    maximum: float,
    look: ParticleLook,
    *,
    hidden: Sequence[float] | None = None,
) -> None:
    """Add the vorticity of an FVM domain and of the particles around it, with one scale.

    The video shows the FVM cells and the particles outside the FVM domain as discs. The GIF
    shows the plane z = 0 of the FVM and the particles as spheres.

    Parameters
    ----------
    plotter, layout, view, maximum, look
        As for :func:`add_vorticity`.
    flow, particles : pyvista.DataSet
        FVM and particle frame of one state, with the field ``vorticity`` in 1/s.
    box : sequence of float
        FVM domain ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m.
    hidden : sequence of float, optional
        Box in m whose particles the GIF leaves out, so that the plane shows; ``box`` by default.
    """
    if layout.video:
        points, vorticity = vorticity_points(flow, particles, box)
        add_vorticity(plotter, layout, view, points, vorticity, maximum, look)
        return
    plane = flow.slice(normal="z", origin=(0.0, 0.0, 0.0)).cell_data_to_point_data()
    plane["vorticity magnitude"] = np.linalg.norm(np.asarray(plane["vorticity"]), axis=1)
    add_field(plotter, plane, maximum, look.opacity)
    shown = outside_box(particles.points, box if hidden is None else hidden)
    add_vorticity(
        plotter,
        layout,
        view,
        np.asarray(particles.points)[shown],
        np.asarray(particles["vorticity"])[shown],
        maximum,
        look,
    )


def add_groups(
    plotter: pv.Plotter,
    layout: FrameFormat,
    view: dict[str, Any],
    particles: pv.DataSet,
    maximum: float,
    look: ParticleLook,
    colormaps: Sequence[Colormap],
    first_group: int = 0,
) -> None:
    """Add the particles of each group in its own colour map, as :func:`add_vorticity`.

    ``colormaps`` starts with the group id ``first_group``.
    """
    if particles.n_points == 0:
        return
    group = np.asarray(particles["group_id"])
    for number, colormap in enumerate(colormaps, start=first_group):
        shed = group == number
        add_vorticity(
            plotter,
            layout,
            view,
            np.asarray(particles.points)[shed],
            np.asarray(particles["vorticity"])[shed],
            maximum,
            look,
            colormap,
        )


def add_field(
    plotter: pv.Plotter,
    data: pv.DataSet,
    maximum: float,
    opacity: np.ndarray,
    colormap: Colormap = VORTICITY_COLORMAP,
    **options: Any,
) -> None:
    """Add a data set coloured by its array ``vorticity magnitude`` in 1/s, without a scale."""
    plotter.add_mesh(
        data,
        scalars="vorticity magnitude",
        cmap=colormap,
        clim=(0.0, maximum),
        opacity=opacity,
        show_scalar_bar=False,
        **options,
    )


def add_box(plotter: pv.Plotter, bounds: Sequence[float], radius: float) -> None:
    """Add the edges of a box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` as tubes, in m."""
    import pyvista as pv

    edges = pv.Box(bounds=bounds).extract_feature_edges()
    plotter.add_mesh(edges.tube(radius=radius), color=BOX_COLOUR, smooth_shading=True)


def take_image(plotter: pv.Plotter, view: dict[str, Any]) -> np.ndarray:
    """Draw the scene from a camera of :func:`oblique_view` and return its RGB image."""
    plotter.camera.position = view["position"]
    plotter.camera.focal_point = view["focal_point"]
    plotter.camera.up = view["view_up"]
    plotter.camera.view_angle = view["view_angle"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True)


def compose(
    image: np.ndarray,
    size: tuple[int, int],
    annotate: Callable[[Figure], None],
    style: dict[str, Any],
    height: float = 5.0,
) -> Image.Image:
    """Return a scene image with text and curves on it.

    Parameters
    ----------
    image : numpy.ndarray
        RGB image of the scene; it fills the frame.
    size : tuple of int
        Width and height of the frame in px.
    annotate : callable
        ``annotate(figure)`` draws on the figure of the frame.
    style : dict
        Matplotlib settings of the text and axes.
    height : float
        Height of the figure in in, to which the text sizes in pt refer.
    """
    with plt.rc_context(style):
        figure = plt.figure(figsize=(height * size[0] / size[1], height), dpi=size[1] / height)
        figure.patch.set_facecolor("black")
        scene = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        scene.imshow(image, interpolation="antialiased")
        scene.set_axis_off()
        annotate(figure)
        figure.canvas.draw()
        frame = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
        plt.close(figure)
    return frame


def render_frames(
    layout: FrameFormat,
    view: dict[str, Any],
    states: Iterable[tuple[float, Any]],
    draw: Callable[[pv.Plotter, float, Any], None],
    annotate: Callable[[Figure, float], None],
) -> Iterator[Image.Image]:
    """Yield one frame per state.

    Parameters
    ----------
    layout : FrameFormat
        Format of the frames.
    view : dict
        Camera from :func:`oblique_view`.
    states : iterable of tuple
        Time in s and data of each state; an iterator that reads one state at a time keeps
        the memory small.
    draw : callable
        ``draw(plotter, time, data)`` adds the particles and bodies of one state.
    annotate : callable
        ``annotate(figure, time)`` adds the vorticity scale and the curves.
    """
    window = [layout.render_scale * pixels for pixels in layout.size]
    plotter = new_plotter(window, "fxaa" if layout.video else None)
    if layout.depth_peeling:
        # Peeling on a multisampled window leaves the translucent surfaces out on some renderers.
        plotter.render_window.SetMultiSamples(0)
        plotter.enable_depth_peeling()
    style = {**GALLERY_STYLE, "font.size": layout.font_size * layout.text}
    try:
        for time, data in states:
            plotter.clear()
            draw(plotter, time, data)
            image = take_image(plotter, view)
            yield compose(
                image,
                layout.size,
                lambda figure, time=time: annotate(figure, time),
                style,
                layout.height,
            )
    finally:
        plotter.close()


def add_vorticity_scale(
    figure: Figure,
    layout: FrameFormat,
    maximum: float,
    *,
    font_size: float = 30.0,
    pad: float = 28.0,
    **title: Any,
) -> None:
    """Add the colour scale of the vorticity, labelled at its two ends.

    ``font_size`` and ``pad``, the gap below the title, are in pt before the factor
    ``layout.text``; ``title`` goes to ``Axes.set_title``.
    """
    text = layout.text
    bar = figure.add_axes(layout.bar)
    colours = plt.cm.ScalarMappable(Normalize(0.0, maximum), VORTICITY_COLORMAP)
    figure.colorbar(colours, cax=bar, ticks=(0.0, maximum))
    bar.set_yticklabels(["0", f"{maximum:g}"], fontsize=font_size * text)
    bar.tick_params(direction="out", length=10 * text, width=1.5)
    bar.set_title(r"$|\omega|$ [1/s]", fontsize=font_size * text, pad=pad * text, **title)


def add_inset(figure: Figure, layout: FrameFormat) -> Axes:
    """Add the axes of the curves, transparent and open at the top and right."""
    inset = figure.add_axes(layout.inset)
    inset.set_facecolor("none")
    inset.spines[["top", "right"]].set_visible(False)
    return inset


def trace(
    inset: Axes,
    layout: FrameFormat,
    abscissa: np.ndarray,
    values: np.ndarray,
    reached: np.ndarray,
    colour: str,
    *,
    label: str | None = None,
    limits: tuple[float, float] | None = None,
) -> None:
    """Draw a curve, faint over its whole length and bright up to the present state.

    Parameters
    ----------
    inset : matplotlib.axes.Axes
        Axes from :func:`add_inset`.
    layout : FrameFormat
        Format of the frame.
    abscissa, values : numpy.ndarray
        Points of the curve.
    reached : numpy.ndarray
        True for the points up to the time of the frame.
    colour : str
        Colour of the curve.
    label : str, optional
        Entry in the legend.
    limits : tuple of float, optional
        Lowest and highest value at which the dot of the present state is drawn.
    """
    inset.plot(abscissa, values, color=colour, alpha=0.25, linewidth=1.5)
    inset.plot(abscissa[reached], values[reached], color=colour, linewidth=2.5, label=label)
    if not np.any(reached):
        return
    present = values[reached][-1]
    inset.plot(
        abscissa[reached][-1],
        present if limits is None else np.clip(present, *limits),
        "o",
        color=colour,
        markeredgecolor="white",
        markersize=8 * layout.text**0.5,
        clip_on=False,
    )


def label_curve(inset: Axes, height: float, label: str, colour: str) -> None:
    """Write the name of a curve right of the axes, at a height on their value axis."""
    inset.annotate(
        label,
        (1.0, height),
        xycoords=("axes fraction", "data"),
        xytext=(10, 0),
        textcoords="offset points",
        va="center",
        color=colour,
    )


def write_gif(
    frames: Sequence[Image.Image],
    path: str | Path,
    durations: float | Sequence[float],
    hold: float | None = None,
) -> None:
    """Write a GIF that repeats, all frames with one palette, which keeps the file small.

    Parameters
    ----------
    frames : sequence of PIL.Image.Image
        RGB frames of equal size.
    path : str or pathlib.Path
        File to write.
    durations : float or sequence of float
        Time in s of every frame, or of each one.
    hold : float, optional
        Time in s of the last frame, by default as long as the others.
    """
    width, height = frames[0].size
    last = len(frames) - 1
    chosen = [frames[round(last * quarter / 4)] for quarter in (1, 2, 3, 4)]
    sample = Image.new("RGB", (width, len(chosen) * height))
    for row, frame in enumerate(chosen):
        sample.paste(frame, (0, row * height))
    palette = sample.quantize(colors=256)
    reduced = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    seconds = np.broadcast_to(durations, len(frames)).astype(float)
    if hold is not None:
        seconds[-1] = hold
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    reduced[0].save(
        path,
        save_all=True,
        append_images=reduced[1:],
        duration=[round(1000 * time) for time in seconds],
        loop=0,
    )
    print(f"  Saved: {path}")


def write_video(
    frames: Iterable[Image.Image],
    path: str | Path,
    folder: str | Path,
    frames_per_second: int = VIDEO_FRAMES_PER_SECOND,
) -> None:
    """Write the full-HD video and keep its frames as PNG files.

    Parameters
    ----------
    frames : iterable of PIL.Image.Image
        RGB frames of equal size; each one is saved before the next is taken.
    path : str or pathlib.Path
        H.264 file to write.
    folder : str or pathlib.Path
        Folder of the PNG files; those of an earlier video are removed.
    frames_per_second : int
        Rate of a video of fewer than 600 frames.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("frame_*.png"):
        old.unlink()
    files = []
    for number, frame in enumerate(frames):
        files.append(folder / f"frame_{number:04d}.png")
        frame.save(files[-1])
    write_presentation_video(files, path, frames_per_second, frame_dir=folder)
    print(f"  Saved: {path} and {len(files)} frames in {folder}")


def write_animation(
    frames: Iterable[Image.Image],
    layout: FrameFormat,
    arguments: argparse.Namespace,
    name: str,
    *,
    media: str | Path,
    frame_folder: str | Path,
    hold: float | None = None,
) -> None:
    """Write the GIF or the video that the command line asks for.

    Parameters
    ----------
    frames : iterable of PIL.Image.Image
        Frames from :func:`render_frames`.
    layout : FrameFormat
        Format of the frames.
    arguments : argparse.Namespace
        Arguments parsed by :func:`animation_arguments`.
    name : str
        Name of the file without its suffix, when the arguments name no file.
    media : str or pathlib.Path
        Folder of the GIF. The video goes to ``docs/assets/presentation/``.
    frame_folder : str or pathlib.Path
        Folder in which the frames of the video stay.
    hold : float, optional
        Time in s of the last frame of the GIF, by default as long as the others.
    """
    if layout.video:
        write_video(frames, arguments.output or PRESENTATION_DIR / f"{name}.mp4", frame_folder)
    else:
        path = arguments.output or Path(media) / f"{name}.gif"
        write_gif(list(frames), path, 1.0 / arguments.fps, hold)


def animation_arguments(description: str, fps: float | None = 20.0) -> argparse.ArgumentParser:
    """Return the command line that the animation scripts share.

    It holds the format, the file and, unless ``fps`` is None, the rate of the GIF with that
    default.
    """
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "format",
        nargs="?",
        choices=("gif", "presentation"),
        default="gif",
        help="the README gallery GIF, or a full-HD H.264 video for slides",
    )
    parser.add_argument(
        "--output", type=Path, help="file to write; default media/ or docs/assets/presentation/"
    )
    if fps is not None:
        parser.add_argument("--fps", type=float, default=fps, help="GIF: saved states per second")
    return parser
