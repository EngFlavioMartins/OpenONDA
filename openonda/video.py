"""Vorticity discs, reduced point files and H.264 videos for the tutorial animations.

The vorticity is drawn as unlit discs with a soft edge, blended from the farthest to the
nearest. They are transparent below a cut and opaque from a second value, so that weak
vorticity does not veil the vortex tubes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import TYPE_CHECKING

import numpy as np

from .core.vtk_output import read_collection, write_collection

if TYPE_CHECKING:
    from matplotlib.colors import Colormap
    from PIL.Image import Image
    import pyvista as pv
    import vtk

PRESENTATION_SIZE = (1920, 1080)  # px
PRESENTATION_TEXT_SCALE = 0.55  # of the README gallery font sizes, which suit an 800 x 500 GIF
PRESENTATION_FPS = 60
PRESENTATION_SECONDS = 10.0
_DOCS = Path(__file__).resolve().parents[1] / "docs"
# Default folder of the videos: that of the documentation in a source checkout
PRESENTATION_DIR = (
    _DOCS / "assets" / "presentation" if _DOCS.is_dir() else Path("presentation").resolve()
)

# Executable of the frame interpolator, https://github.com/nihui/rife-ncnn-vulkan (MIT licence)
RIFE = Path(
    os.environ.get(
        "OPENONDA_RIFE",
        Path.home() / "opt" / "rife-ncnn-vulkan-20221029-ubuntu" / "rife-ncnn-vulkan",
    )
)
RIFE_MODEL = "rife-v4.6"

VORTICITY_POINTS = "vorticity_points"  # samples/<this>.pvd and samples/<this>/points_<state>.vtp

_DISC_SHADER = (
    "//VTK::Color::Impl\n"
    "float dist = dot(offsetVCVSOutput.xy, offsetVCVSOutput.xy);\n"
    "if (dist > 1.0) { discard; }\n"
    "opacity = opacity * (1.0 - smoothstep(0.0, 1.0, dist));\n"
)
_H264_OPTIONS = (
    *("-c:v", "libx264", "-preset", "slow", "-crf", "16"),
    *("-pix_fmt", "yuv420p", "-movflags", "+faststart"),
)


def disc_actor(points: np.ndarray, rgba: np.ndarray, radius: float | np.ndarray) -> vtk.vtkActor:
    """Return an actor that draws soft discs, in the order of the points.

    Parameters
    ----------
    points : numpy.ndarray
        Disc centres in m, of shape ``(N, 3)``, the farthest from the camera first.
    rgba : numpy.ndarray
        Colour and opacity of each disc, uint8 of shape ``(N, 4)``.
    radius : float or numpy.ndarray
        Disc radius in m, one value or one per disc.
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    vertices = vtk.vtkPoints()
    vertices.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    discs = vtk.vtkPolyData()
    discs.SetPoints(vertices)
    colours = numpy_to_vtk(rgba, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    colours.SetName("rgba")
    discs.GetPointData().SetScalars(colours)

    mapper = vtk.vtkPointGaussianMapper()
    mapper.SetInputData(discs)
    if np.ndim(radius) == 0:
        mapper.SetScaleFactor(float(radius))
    else:
        radii = numpy_to_vtk(np.ascontiguousarray(radius, dtype=np.float32), deep=True)
        radii.SetName("radius")
        discs.GetPointData().AddArray(radii)
        mapper.SetScaleArray("radius")
        mapper.SetScaleFactor(1.0)
    mapper.SetColorModeToDirectScalars()
    mapper.SetScalarModeToUsePointData()
    mapper.EmissiveOff()
    mapper.SetSplatShaderCode(_DISC_SHADER)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.ForceTranslucentOn()
    return actor


def vorticity_discs(
    points: np.ndarray,
    vorticity: np.ndarray,
    camera_position: Sequence[float],
    *,
    radius: float,
    cut: float,
    opaque: float,
    maximum: float,
    colormap: Colormap,
    steps: int = 16,
) -> vtk.vtkActor:
    """Return an actor that draws points as discs coloured by their vorticity.

    Parameters
    ----------
    points : numpy.ndarray
        Disc centres in m, of shape ``(N, 3)``.
    vorticity : numpy.ndarray
        Vorticity magnitude in 1/s, of shape ``(N,)``.
    camera_position : sequence of float
        Position of the camera in m; the discs are sorted by their distance from it.
    radius : float
        Disc radius in m.
    cut, opaque : float
        Discs at or below ``cut`` (1/s) are left out; the opacity rises linearly from there
        to full at ``opaque``.
    maximum : float
        Vorticity in 1/s at the end of the colour map.
    colormap : matplotlib colormap
        Colours over ``[0, maximum]``.
    steps : int, default=16
        Number of colours taken from the map.
    """
    points = np.asarray(points, dtype=float)
    vorticity = np.asarray(vorticity, dtype=float)
    drawn = vorticity > cut
    points, vorticity = points[drawn], vorticity[drawn]
    order = np.argsort(-np.linalg.norm(points - np.asarray(camera_position), axis=1))
    points, vorticity = points[order], vorticity[order]

    step = np.clip(np.floor(vorticity / maximum * steps), 0, steps - 1)
    rgba = np.empty((len(vorticity), 4), dtype=np.uint8)
    rgba[:, :3] = np.round(colormap((step + 0.5) / steps)[:, :3] * 255)
    rgba[:, 3] = np.round(np.clip((vorticity - cut) / (opaque - cut), 0.0, 1.0) * 255)
    return disc_actor(points, rgba, radius)


def write_state_files(
    samples: str | Path,
    name: str,
    times: Sequence[float],
    write: Callable[[int, Path], int],
    *,
    worker: tuple[int, int] = (0, 1),
) -> None:
    """Write one point file per saved state, several processes at a time if wanted.

    Files that exist are kept. ``samples/<name>.pvd`` lists the states once every file
    ``samples/<name>/points_<state>.vtp`` is there.

    Parameters
    ----------
    samples : str or pathlib.Path
        Samples folder of the run.
    name : str
        Name of the folder and of the collection.
    times : sequence of float
        Time in s of each state.
    write : callable
        ``write(state, path)`` writes the file of one state and returns its number of points.
    worker : tuple of int, default=(0, 1)
        ``(k, n)`` writes every n-th state from the k-th.
    """
    folder = Path(samples) / name
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / f"points_{state:06d}.vtp" for state in range(len(times))]
    first, workers = worker
    for state in range(first, len(times), workers):
        if not files[state].exists():
            partial = files[state].with_suffix(".part.vtp")
            count = write(state, partial)
            partial.rename(files[state])
            print(f"  {files[state].name} t = {times[state]:g}, {count} points", flush=True)
    if all(path.exists() for path in files):
        entries = [(time, f"{name}/{path.name}") for time, path in zip(times, files, strict=True)]
        write_collection(Path(samples) / f"{name}.pvd", entries)


def collection_files(path: str | Path) -> list[tuple[float, Path]]:
    """Return the ``(time, file)`` pairs of a ParaView collection, in time order."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return sorted((time, path.parent / name) for time, name in read_collection(path))


def outside_box(points: np.ndarray, bounds: Sequence[float]) -> np.ndarray:
    """Return which points lie outside a box ``(xmin, xmax, ymin, ymax, zmin, zmax)``."""
    points, bounds = np.asarray(points), np.asarray(bounds, dtype=float)
    return np.any((points < bounds[::2]) | (points > bounds[1::2]), axis=1)


def vorticity_points(
    fvm_data: pv.DataSet, particle_data: pv.DataSet, fvm_bounds: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the FVM cell centres and the particles outside the FVM box, with their vorticity.

    Parameters
    ----------
    fvm_data, particle_data : pyvista.DataSet
        FVM and particle frame of one state, with the field ``vorticity`` in 1/s.
    fvm_bounds : sequence of float
        FVM box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m.

    Returns
    -------
    points, vorticity : numpy.ndarray
        Positions in m and vorticity magnitudes in 1/s.
    """
    particles = np.asarray(particle_data.points)
    outside = outside_box(particles, fvm_bounds)
    points = np.vstack([np.asarray(fvm_data.cell_centers().points), particles[outside]])
    vorticity = np.concatenate(
        [
            np.linalg.norm(np.asarray(fvm_data.cell_data["vorticity"]), axis=1),
            np.linalg.norm(np.asarray(particle_data["vorticity"]), axis=1)[outside],
        ]
    )
    return points, vorticity


def write_vorticity_points(
    solution: str | Path,
    samples: str | Path,
    fvm_bounds: Sequence[float],
    cut: float,
    *,
    worker: tuple[int, int] = (0, 1),
) -> None:
    """Keep the points that the videos draw, about 5 % of the fields.

    ``samples/vorticity_points/`` then holds enough to make the videos again.

    Parameters
    ----------
    solution, samples : str or pathlib.Path
        Folders of the run; ``solution`` holds ``fvm.pvd`` and ``vpm.pvd``.
    fvm_bounds : sequence of float
        FVM box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m.
    cut : float
        Vorticity in 1/s at or below which a point is left out.
    worker : tuple of int, default=(0, 1)
        ``(k, n)`` writes every n-th state from the k-th.
    """
    import pyvista as pv

    fvm, particles = (
        dict(collection_files(Path(solution) / f"{name}.pvd")) for name in ("fvm", "vpm")
    )
    times = sorted(set(fvm) & set(particles))

    def write(state: int, path: Path) -> int:
        time = times[state]
        points, vorticity = vorticity_points(
            pv.read(fvm[time]), pv.read(particles[time]), fvm_bounds
        )
        drawn = vorticity > cut
        # Single precision would change the order of discs at equal distances from the camera.
        mesh = pv.PolyData(points[drawn])
        mesh["vorticity_magnitude"] = vorticity[drawn]
        mesh.field_data["time"] = [time]
        mesh.save(path, binary=True, compression="lzma")
        return mesh.n_points

    write_state_files(samples, VORTICITY_POINTS, times, write, worker=worker)


def vorticity_point_states(samples: str | Path) -> list[tuple[float, Path]]:
    """Return ``(time, file)`` of the states kept by :func:`write_vorticity_points`."""
    return collection_files(Path(samples) / f"{VORTICITY_POINTS}.pvd")


def read_vorticity_points(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the points in m and vorticity magnitudes in 1/s of one kept state."""
    import pyvista as pv

    mesh = pv.read(path)
    vorticity = np.asarray(mesh["vorticity_magnitude"], dtype=float)
    return np.asarray(mesh.points, dtype=float), vorticity


def _interpolate_frames(frame_dir: Path, count: int) -> Path | None:
    """Fill in frames between ``count`` states with RIFE; None when there are enough states."""
    if count < 2:
        return None
    per_state = math.ceil(PRESENTATION_FPS * PRESENTATION_SECONDS / (count - 1))
    if per_state == 1:
        return None
    folder = frame_dir.with_name(frame_dir.name + "_interpolated")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    command = [RIFE, "-i", frame_dir, "-o", folder, "-m", RIFE.parent / RIFE_MODEL]
    command += ["-n", (count - 1) * per_state + 1, "-g", 0, "-j", "1:1:1"]
    subprocess.run([str(item) for item in command], check=True, capture_output=True)
    return folder


def write_presentation_video(
    frames: Sequence[Image | Path],
    path: str | Path,
    frames_per_second: int,
    *,
    hold: float = 1.0,
    frame_dir: str | Path | None = None,
    interpolate: bool = False,
) -> None:
    """Write one H.264 video with one frame per saved state.

    A run with at least ``PRESENTATION_FPS * PRESENTATION_SECONDS`` states plays at
    ``PRESENTATION_FPS``.

    Parameters
    ----------
    frames : sequence of PIL.Image.Image or pathlib.Path
        RGB frames of equal size, or the files in ``frame_dir``.
    path : str or pathlib.Path
        Video file.
    frames_per_second : int
        Rate of a run with fewer states.
    hold : float, default=1.0
        Time in s for which the last frame stays.
    frame_dir : str or pathlib.Path, optional
        Folder with the same frames as PNG files, in order of their names; ffmpeg then
        reads them from there.
    interpolate : bool, default=False
        Fill in frames between the states of ``frame_dir`` with RIFE, when it is installed,
        so that the video plays at ``PRESENTATION_FPS``.
    """
    if not frames:
        raise ValueError("a video needs at least one frame")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = frames_per_second
    if len(frames) >= PRESENTATION_FPS * PRESENTATION_SECONDS:
        rate = PRESENTATION_FPS
    ffmpeg = ["ffmpeg", "-y", "-loglevel", "error"]
    if frame_dir is not None:
        frame_dir = Path(frame_dir)
        source = ["-pattern_type", "glob", "-i", str(frame_dir / "*.png")]
        if interpolate and RIFE.exists():
            folder = _interpolate_frames(frame_dir, len(frames))
            if folder is not None:
                source, rate = ["-i", str(folder / "%08d.png")], PRESENTATION_FPS
        last = ["-vf", f"tpad=stop_mode=clone:stop_duration={hold}"]
        command = [*ffmpeg, "-framerate", str(rate), *source, *last, *_H264_OPTIONS, str(path)]
        subprocess.run(command, check=True)
        return
    width, height = frames[0].size
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    command = [*ffmpeg, *raw, "-framerate", str(rate), "-i", "-", *_H264_OPTIONS, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in [*frames, *[frames[-1]] * round(hold * rate)]:
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise RuntimeError(f"ffmpeg failed to write {path}")
