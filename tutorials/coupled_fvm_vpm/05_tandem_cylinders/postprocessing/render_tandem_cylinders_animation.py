"""Animate the shared wake of the tandem cylinders, with the lift of both.

python -m postprocessing.render_tandem_cylinders_animation               the README gallery GIF, 800 x 500,
                                                                 of the last two shedding periods
                                                                 of the fixed cylinders, in
                                                                 media/tandem_cylinders.gif
python -m postprocessing.render_tandem_cylinders_animation presentation  a 1920 x 1080 H.264 video for
                                                                 slides of every saved state, in
                                                                 docs/assets/presentation/; its
                                                                 frames are kept in
                                                                 solution/<run>/presentation_frames/

--run names the run (solution/<run>/, fixed by default; the files of another one carry its name),
--case-dir the case folder of the run, --output a folder for the GIF or the video and its frames,
and --limit N renders only N states spread over the animation, for a quick look. One saved state is
one frame, without interpolation. Each cylinder has its FVM box; the particles are in the inertial
frame, and a heaving downstream cylinder moves with its box.
"""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pyvista as pv

from openonda.plotting import (
    PRESENTATION_DIR,
    PRESENTATION_SIZE,
    PRESENTATION_TEXT_SCALE,
    vorticity_discs,
    write_presentation_video,
)

CASE_DIR = Path(__file__).resolve().parents[1]
NAME = "tandem_cylinders"
DEFAULT_RUN = "fixed"

DIAMETER = 1.0  # [m]
FREESTREAM_SPEED = 1.0  # [m/s]
CYLINDERS = {"upstream": (0.0, 0.0), "downstream": (5.0, 0.0)}  # [m], centres
FVM_DOMAIN = (-2.0, 2.8, -2.4, 2.4)  # [m], x and y bounds of each box relative to its centre
FVM_HEIGHT = 2.08  # [m], the span between the slip planes
SHEDDING_PERIOD = 5.2  # [s], St = 0.192 of Papaioannou et al. (2006)
GIF_PERIODS = 2  # shedding periods at the end of the run in the GIF

IMAGE_SIZE = (800, 500)  # [px]
RENDER_SCALE = 2  # GIF: render at twice the size, then downsample smoothly
FRAMES_PER_SECOND = 20  # GIF: saved states per second
VIDEO_FRAMES_PER_SECOND = 30  # video: saved states per second, 400 states in 13 s
OMEGA_MAX = 1.5  # [1/s], as the single cylinder of the cylinder-shedding tutorial

# Oblique view from above and downstream, toward_camera pointing to the camera. Each frame is a
# figure 5 in tall at height / 5 dpi; `text` scales the gallery font sizes for a 1080p slide, whose
# scene is drawn at its own size.
FORMATS = {
    "gif": dict(
        size=IMAGE_SIZE,
        text=1.0,
        discs=False,
        bar=(0.80, 0.53, 0.04, 0.29),
        inset=(0.12, 0.17, 0.29, 0.24),
        view=dict(
            toward_camera=(0.9, -0.9, 1.2),
            focal_point=(12.5, 1.2, 0.0),
            distance=58.0,
            view_angle=17.0,
        ),
    ),
    "presentation": dict(
        size=PRESENTATION_SIZE,
        text=PRESENTATION_TEXT_SCALE,
        discs=True,
        bar=(0.90, 0.58, 0.016, 0.27),
        inset=(0.07, 0.13, 0.22, 0.16),
        view=dict(
            toward_camera=(0.9, -0.9, 1.2),
            focal_point=(13.0, 2.0, 0.0),
            distance=56.0,
            view_angle=17.0,
        ),
    ),
}
# Video: the FVM cells and the particles outside the FVM box as vorticity discs
# (openonda.plotting), transparent below DISC_CUT and opaque from DISC_OPAQUE.
DISC_RADIUS = 0.8 * 0.08  # [m], 0.8 of the interface cell and particle spacing
DISC_CUT, DISC_OPAQUE = 0.3, 1.2  # [1/s], as the cylinder-shedding tutorial

# Dark gallery style and blue vorticity scale, as the other coupled cases.
GALLERY_STYLE = {
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 22,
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
    "gallery_vorticity", ["#031a3c", "#0d58b7", "#3791ed", "#73c0ff", "#c9e6fd"], N=16
)


def frame_files(collection: Path) -> dict[float, Path]:
    """Files of a ParaView collection by time; a time written twice keeps the later file."""
    entries = ET.parse(collection).getroot().iter("DataSet")
    return {
        round(float(entry.get("timestep")), 6): collection.parent / entry.get("file")
        for entry in entries
    }


def camera(toward_camera, focal_point, distance, view_angle) -> dict[str, np.ndarray]:
    """A fixed oblique view from above the plane of the flow."""
    toward_camera = np.asarray(toward_camera, dtype=float)
    toward_camera /= np.linalg.norm(toward_camera)
    focal_point = np.asarray(focal_point, dtype=float)
    return {
        "focal_point": focal_point,
        "position": focal_point + distance * toward_camera,
        "view_up": np.array([0.0, 0.0, 1.0]),
        "view_angle": view_angle,
    }


def centres(heave: float) -> dict[str, np.ndarray]:
    """Centres of the cylinders, the downstream one moved by its heave."""
    return {
        name: np.array(centre) + (0.0, heave if name == "downstream" else 0.0)
        for name, centre in CYLINDERS.items()
    }


def fvm_plane(paths: list[Path]) -> pv.PolyData:
    """FVM vorticity magnitude of both domains on the mid-plane of the one-cell span, at the mesh
    points; a moving mesh is written where it has moved to."""
    planes = [
        pv.read(path).slice(normal="z", origin=(0.0, 0.0, 0.0)).cell_data_to_point_data()
        for path in paths
    ]
    plane = planes[0].merge(planes[1:])
    plane["vorticity magnitude"] = np.linalg.norm(np.asarray(plane["vorticity"]), axis=1)
    return plane


def wake_particles(path: Path, heave: float) -> pv.PolyData:
    """Particles outside both FVM boxes with their vorticity magnitude."""
    particles = pv.read(path)
    points = np.asarray(particles.points)
    xmin, xmax, ymin, ymax = FVM_DOMAIN
    outside = np.ones(len(points), dtype=bool)
    for x, y in centres(heave).values():
        outside &= (
            (points[:, 0] < x + xmin)
            | (points[:, 0] > x + xmax)
            | (points[:, 1] < y + ymin)
            | (points[:, 1] > y + ymax)
        )
    cloud = pv.PolyData(points[outside])
    cloud["vorticity magnitude"] = np.linalg.norm(
        np.asarray(particles["vorticity"])[outside], axis=1
    )
    return cloud


def disc_actor(fvm_files: list[Path], particle_file: Path, heave: float, view):
    """The FVM cells of both domains and the particles outside them as vorticity discs."""
    domains = [pv.read(path) for path in fvm_files]
    cloud = wake_particles(particle_file, heave)
    points = np.vstack(
        [*(np.asarray(fvm.cell_centers().points) for fvm in domains), np.asarray(cloud.points)]
    )
    vorticity = np.concatenate(
        [
            *(np.linalg.norm(np.asarray(fvm.cell_data["vorticity"]), axis=1) for fvm in domains),
            np.asarray(cloud["vorticity magnitude"]),
        ]
    )
    return vorticity_discs(
        points,
        vorticity,
        view["position"],
        radius=DISC_RADIUS,
        cut=DISC_CUT,
        opaque=DISC_OPAQUE,
        maximum=OMEGA_MAX,
        colormap=VORTICITY_COLORMAP,
    )


def render_scene(plotter, plane, cloud, heave, view, discs=None):
    """Render one frame of FVM plane, particles, boxes and cylinders, the downstream one at
    ``heave``, returning its RGB image; the video draws the discs of disc_actor instead of the
    plane and the particle spheres."""
    plotter.clear()
    vorticity = {
        "scalars": "vorticity magnitude",
        "cmap": VORTICITY_COLORMAP,
        "clim": (0.0, OMEGA_MAX),
        "opacity": np.linspace(0.0, 1.0, 16),
        "show_scalar_bar": False,
    }
    if discs is not None:
        plotter.add_actor(discs)
    else:
        plotter.add_mesh(plane, **vorticity)
        if cloud.n_points:
            plotter.add_mesh(
                cloud, render_points_as_spheres=True, point_size=3.0 * RENDER_SCALE, **vorticity
            )
    xmin, xmax, ymin, ymax = FVM_DOMAIN
    for x, y in centres(heave).values():
        box = pv.Box(
            bounds=(xmin + x, xmax + x, ymin + y, ymax + y, -0.5 * FVM_HEIGHT, 0.5 * FVM_HEIGHT)
        )
        plotter.add_mesh(
            box.extract_feature_edges().tube(radius=0.04), color="#d9d9d9", smooth_shading=True
        )
        cylinder = pv.Cylinder(
            center=(x, y, 0.0),
            direction=(0.0, 0.0, 1.0),
            radius=0.5 * DIAMETER,
            height=FVM_HEIGHT,
            resolution=120,
        )
        plotter.add_mesh(cylinder, color="#9c9c9c", smooth_shading=True, specular=0.3)
    plotter.camera.position = view["position"]
    plotter.camera.focal_point = view["focal_point"]
    plotter.camera.up = view["view_up"]
    plotter.camera.view_angle = view["view_angle"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True)


def compose(image, time, history, span, layout):
    """Lay the rendered scene, the colour bar and the inset of the lift of both cylinders over
    ``span`` on one frame."""
    size, text = layout["size"], layout["text"]
    with plt.rc_context({**GALLERY_STYLE, "font.size": GALLERY_STYLE["font.size"] * text}):
        figure = plt.figure(figsize=(5.0 * size[0] / size[1], 5.0), dpi=size[1] / 5.0)
        figure.patch.set_facecolor("black")
        scene = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        scene.imshow(image, interpolation="antialiased")
        scene.set_axis_off()

        bar = figure.add_axes(layout["bar"])
        figure.colorbar(
            plt.cm.ScalarMappable(Normalize(0.0, OMEGA_MAX), VORTICITY_COLORMAP),
            cax=bar,
            ticks=(0.0, OMEGA_MAX),
        )
        bar.set_yticklabels(["0", f"{OMEGA_MAX:g}"], fontsize=30 * text)
        bar.tick_params(direction="out", length=10 * text, width=1.5)
        bar.set_title(r"$|\omega|$ [1/s]", fontsize=30 * text, pad=28 * text)

        inset = figure.add_axes(layout["inset"])
        inset.set_facecolor("none")
        shown = history[(history["time"] >= span[0] - 1e-9) & (history["time"] <= span[1] + 1e-9)]
        times = shown["time"].to_numpy()
        travel = times * FREESTREAM_SPEED / DIAMETER
        now = times <= time + 1e-9
        for name, label, colour in (
            ("upstream", "upstream $C_L$", "#f39c1f"),
            ("downstream", "downstream $C_L$", "#9bd75a"),
        ):
            values = shown[name].to_numpy()
            inset.plot(travel, values, color=colour, alpha=0.25, linewidth=1.5)
            inset.plot(travel[now], values[now], color=colour, linewidth=2.5, label=label)
            inset.plot(
                travel[now][-1],
                values[now][-1],
                "o",
                color=colour,
                markeredgecolor="white",
                markersize=8 * text**0.5,
                clip_on=False,
            )
        inset.legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.0, handletextpad=0.4
        )
        inset.set_xlim(travel[0], travel[-1])
        inset.locator_params(axis="both", nbins=3)
        inset.set_xlabel(r"$t\,U_\infty/D$")
        inset.spines[["top", "right"]].set_visible(False)

        figure.canvas.draw()
        frame = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
        plt.close(figure)
    return frame


def save_gif(frames, path):
    """One palette from four frames across the animation keeps the GIF small."""
    sample = Image.new("RGB", (IMAGE_SIZE[0], 4 * IMAGE_SIZE[1]))
    for row, frame in enumerate(frames[:: max(1, len(frames) // 4)][:4]):
        sample.paste(frame, (0, row * IMAGE_SIZE[1]))
    palette = sample.quantize(colors=256)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FRAMES_PER_SECOND),
        loop=0,
    )
    print(f"  Saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("format", nargs="?", choices=tuple(FORMATS), default="gif")
    parser.add_argument(
        "--run", default=DEFAULT_RUN, help="run folder: fixed or heaving"
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR, help="case folder of the run")
    parser.add_argument("--output", type=Path, help="folder of the GIF, or of the video and frames")
    parser.add_argument("--limit", type=int, help="render only this many states, for a quick look")
    arguments = parser.parse_args()
    presentation = arguments.format == "presentation"
    layout = FORMATS[arguments.format]
    solution = arguments.case_dir / "solution" / arguments.run
    samples = arguments.case_dir / "samples" / arguments.run
    name = NAME if arguments.run == DEFAULT_RUN else f"{NAME}_{arguments.run}"

    particles = frame_files(solution / "vpm.pvd")
    planes = {cylinder: frame_files(solution / cylinder / "fvm.pvd") for cylinder in CYLINDERS}
    times = sorted(set(particles).intersection(*planes.values()))
    if not presentation:
        times = [time for time in times if time >= times[-1] - GIF_PERIODS * SHEDDING_PERIOD - 1e-6]
    if arguments.limit:
        times = [
            times[i] for i in np.linspace(0, len(times) - 1, arguments.limit).round().astype(int)
        ]
    history = None
    for cylinder in CYLINDERS:
        forces = pd.read_csv(samples / cylinder / "forces_history.csv")
        forces = forces.drop_duplicates("time", keep="last")[["time", "lift_coefficient"]]
        forces = forces.rename(columns={"lift_coefficient": cylinder})
        history = forces if history is None else history.merge(forces, on="time")
    history = history.sort_values("time")
    # The heave of the downstream cylinder, zero when it is fixed
    motion_file = samples / "downstream/motion_history.csv"
    motion = (
        pd.read_csv(motion_file).drop_duplicates("time", keep="last").sort_values("time")
        if motion_file.exists()
        else pd.DataFrame({"time": [0.0], "displacement_y": [0.0]})
    )
    span = (times[0], times[-1])

    view = camera(**layout["view"])
    render_scale = 1 if presentation else RENDER_SCALE
    plotter = pv.Plotter(off_screen=True, window_size=[render_scale * n for n in layout["size"]])
    plotter.set_background("black")
    frame_dir = (
        arguments.output / "presentation_frames"
        if arguments.output
        else solution / "presentation_frames"
    )
    if presentation:
        plotter.enable_anti_aliasing("fxaa")
        frame_dir.mkdir(parents=True, exist_ok=True)
        for old in frame_dir.glob("frame_*.png"):
            old.unlink()
    else:
        plotter.enable_depth_peeling()
    frames = []
    for time in times:
        heave = float(np.interp(time, motion["time"], motion["displacement_y"]))
        fvm_files = [planes[cylinder][time] for cylinder in CYLINDERS]
        if presentation:
            discs = disc_actor(fvm_files, particles[time], heave, view)
            image = render_scene(plotter, None, None, heave, view, discs)
        else:
            plane, cloud = fvm_plane(fvm_files), wake_particles(particles[time], heave)
            image = render_scene(plotter, plane, cloud, heave, view)
        frames.append(compose(image, time, history, span, layout))
        if presentation:
            frames[-1].save(frame_dir / f"frame_{len(frames) - 1:04d}.png")
        print(f"  frame t = {time:g}", flush=True)
    plotter.close()

    if presentation:
        video = (arguments.output or PRESENTATION_DIR) / f"{name}.mp4"
        write_presentation_video(frames, video, VIDEO_FRAMES_PER_SECOND, frame_dir=frame_dir)
        print(f"  Saved: {video} and {len(frames)} frames in {frame_dir}")
        return
    save_gif(frames, (arguments.output or CASE_DIR / "media") / f"{name}.gif")


if __name__ == "__main__":
    main()
