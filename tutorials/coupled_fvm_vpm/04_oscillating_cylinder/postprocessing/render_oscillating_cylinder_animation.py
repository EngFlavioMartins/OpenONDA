"""Animate the wake of the elastically mounted cylinder, with its lift and cross-flow motion.

python -m postprocessing.render_oscillating_cylinder_animation               the README gallery GIF
python -m postprocessing.render_oscillating_cylinder_animation presentation  a 1920 x 1080 H.264 video

The GIF, media/oscillating_cylinder.gif at 800 x 500, shows the last two natural periods; the
video for slides, docs/assets/presentation/oscillating_cylinder.mp4, every saved state at 30
frames per second, its frames kept in solution/presentation_frames/. One saved state is one frame,
without interpolation. The video shows the FVM cells and the particles of the whole span as
vorticity discs, so the streamwise vortices of the three-dimensional wake stand out. --run names
another reduced velocity (solution/ur_<U_r>/; its files carry its name), --case-dir the case folder of the run, --output a folder for the GIF
or the video and its frames, and --limit N renders only N states spread over the animation, for a
quick look. The scene is drawn in the inertial frame: the FVM box and the cylinder move with the
displacement of the cylinder axis, and the particles, which the solver keeps relative to the axis,
are moved by it.
"""

import argparse
from pathlib import Path
import re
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
NAME = "oscillating_cylinder"
DEFAULT_RUN = ""  # the run of setup.py

DIAMETER = 1.0  # [m]
FREESTREAM_SPEED = 1.0  # [m/s]
FVM_DOMAIN = (-2.0, 4.0, -2.0, 2.0)  # [m], x and y bounds relative to the cylinder axis
FVM_HEIGHT = 2.04  # [m], the span between the slip planes
GIF_PERIODS = 2  # natural periods at the end of the run in the GIF

IMAGE_SIZE = (800, 500)  # [px]
RENDER_SCALE = 2  # GIF: render at twice the size, then downsample smoothly
FRAMES_PER_SECOND = 20  # GIF: saved states per second
VIDEO_FRAMES_PER_SECOND = 30  # video: saved states per second, 400 states in 13 s
OMEGA_MAX = 3.0  # [1/s]; the boundary layer saturates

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
            focal_point=(7.0, 0.2, 0.0),
            distance=36.0,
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
            focal_point=(7.6, 0.9, 0.0),
            distance=36.0,
            view_angle=17.0,
        ),
    ),
}
# Video: the FVM cells and the particles outside the FVM box as vorticity discs
# (openonda.plotting), transparent below DISC_CUT and opaque from DISC_OPAQUE.
DISC_RADIUS = 0.8 * 0.06  # [m], 0.8 of the interface cell and particle spacing
DISC_CUT, DISC_OPAQUE = 0.3, 2.0  # [1/s]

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


def fvm_plane(path: Path) -> pv.PolyData:
    """FVM vorticity magnitude on the mid-plane of the one-cell span, at the mesh points; the
    mesh is written where it has moved to."""
    plane = pv.read(path).slice(normal="z", origin=(0.0, 0.0, 0.0)).cell_data_to_point_data()
    plane["vorticity magnitude"] = np.linalg.norm(np.asarray(plane["vorticity"]), axis=1)
    return plane


def wake_particles(path: Path, displacement: np.ndarray) -> pv.PolyData:
    """Particles outside the FVM box, moved from the frame of the cylinder axis into the inertial
    frame, with their vorticity magnitude."""
    particles = pv.read(path)
    x, y = np.asarray(particles.points)[:, 0], np.asarray(particles.points)[:, 1]
    xmin, xmax, ymin, ymax = FVM_DOMAIN
    outside = (x < xmin) | (x > xmax) | (y < ymin) | (y > ymax)
    points = np.asarray(particles.points)[outside].copy()
    points[:, :2] += displacement
    cloud = pv.PolyData(points)
    cloud["vorticity magnitude"] = np.linalg.norm(
        np.asarray(particles["vorticity"])[outside], axis=1
    )
    return cloud


def disc_actor(fvm_file: Path, particle_file: Path, displacement: np.ndarray, view):
    """The FVM cells and the particles outside the FVM box as vorticity discs."""
    fvm = pv.read(fvm_file)
    cloud = wake_particles(particle_file, displacement)
    points = np.vstack([np.asarray(fvm.cell_centers().points), np.asarray(cloud.points)])
    vorticity = np.concatenate(
        [
            np.linalg.norm(np.asarray(fvm.cell_data["vorticity"]), axis=1),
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


def render_scene(plotter, plane, cloud, displacement, view, discs=None):
    """Render one frame of FVM plane, particles, box and cylinder at ``displacement``, returning
    its RGB image; the video draws the discs of disc_actor instead of the plane and the particle
    spheres."""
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
    x, y = displacement
    xmin, xmax, ymin, ymax = FVM_DOMAIN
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
    """Lay the rendered scene, the colour bar and the inset of lift and cross-flow displacement
    over ``span`` on one frame."""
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
            ("lift_coefficient", "$C_L$", "#f39c1f"),
            ("displacement_y", "$y/D$", "#9bd75a"),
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
    parser.add_argument("--run", default=DEFAULT_RUN, help="another reduced velocity, ur_<U_r>")
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR, help="case folder of the run")
    parser.add_argument("--output", type=Path, help="folder of the GIF, or of the video and frames")
    parser.add_argument("--limit", type=int, help="render only this many states, for a quick look")
    arguments = parser.parse_args()
    presentation = arguments.format == "presentation"
    layout = FORMATS[arguments.format]
    solution = arguments.case_dir / "solution" / arguments.run
    samples = arguments.case_dir / "samples" / arguments.run
    match = re.search(r"ur_([\d.]+)", arguments.run)
    natural_period = (float(match.group(1)) if match else 6.0) * DIAMETER / FREESTREAM_SPEED
    name = NAME if arguments.run == DEFAULT_RUN else f"{NAME}_{arguments.run}"

    particles = frame_files(solution / "vpm.pvd")
    planes = frame_files(solution / "fvm.pvd")
    times = sorted(set(particles) & set(planes))
    if not presentation:
        times = [time for time in times if time >= times[-1] - GIF_PERIODS * natural_period - 1e-6]
    if arguments.limit:
        times = [
            times[i] for i in np.linspace(0, len(times) - 1, arguments.limit).round().astype(int)
        ]
    forces = pd.read_csv(samples / "forces_history.csv").drop_duplicates("time", keep="last")
    motion = pd.read_csv(samples / "motion_history.csv").drop_duplicates("time", keep="last")
    history = forces.merge(motion[["time", "displacement_x", "displacement_y"]], on="time")
    history = history.sort_values("time")
    history["displacement_y"] /= DIAMETER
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
        displacement = np.array(
            [
                np.interp(time, history["time"], history["displacement_x"]),
                np.interp(time, history["time"], history["displacement_y"] * DIAMETER),
            ]
        )
        if presentation:
            discs = disc_actor(planes[time], particles[time], displacement, view)
            image = render_scene(plotter, None, None, displacement, view, discs)
        else:
            plane, cloud = fvm_plane(planes[time]), wake_particles(particles[time], displacement)
            image = render_scene(plotter, plane, cloud, displacement, view)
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
