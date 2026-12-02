"""Animate the wake of the heaving and pitching airfoil, with its lift and drag histories.

python -m assets.render_pitching_airfoil_animation               the README gallery GIF,
                                                                 800 x 500, of the last two pitch
                                                                 periods, in
                                                                 assets/pitching_airfoil.gif
python -m assets.render_pitching_airfoil_animation presentation  a 1920 x 1080 H.264 video for
                                                                 slides of every saved state, in
                                                                 docs/assets/presentation/; its
                                                                 frames are kept in
                                                                 solution/presentation_frames/

--case-dir names the case folder of the run, --output a folder for the GIF or the video and its
frames, and --limit N renders only N states spread over the animation, for a quick look. One saved
state is one frame, without interpolation; the video runs at 30 frames per second. The particles,
which the solver keeps relative to the pivot, are moved by its heave into the inertial frame.
"""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from assets.naca_surface import naca4_section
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
NAME = "pitching_airfoil"

CHORD = 1.0  # [m]
FREESTREAM_SPEED = 1.0  # [m/s]
FREQUENCY = 1.41 / (2.0 * np.pi)  # [Hz], k = 2 pi f c / U = 1.41
MEAN_PITCH = 20.0  # [deg], the angle the airfoil is drawn at, nose up
# [m], the quarter chord of the airfoil drawn at the mean angle about the mid-chord at the origin:
# the pivot of the heave and pitch, at its start position at the top of the stroke
PITCH_AXIS = (-0.25 * np.cos(np.radians(MEAN_PITCH)), 0.25 * np.sin(np.radians(MEAN_PITCH)), 0.0)
FVM_DOMAIN = (-1.6, 2.4, -1.4, 1.4)  # [m], x and y bounds in the frame of the airfoil
FVM_HEIGHT = 1.0  # [m], the span between the slip planes
GIF_PERIODS = 2  # motion periods at the end of the run in the GIF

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
            distance=34.0,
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
            distance=34.0,
            view_angle=17.0,
        ),
    ),
}
# Video: the FVM cells and the particles outside the FVM box as vorticity discs
# (openonda.plotting), transparent below DISC_CUT and opaque from DISC_OPAQUE.
DISC_RADIUS = 0.8 * 0.04  # [m], 0.8 of the interface cell and particle spacing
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


def pitch_angle(motion: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Times and pitch angles in degrees, nose up positive: the integral of the angular velocity
    about z, which is negative nose up."""
    time = motion["time"].to_numpy()
    rate = motion["angular_velocity_z"].to_numpy()
    turned = np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(time))))
    return time, -np.degrees(turned)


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


def outside_box(points: np.ndarray, angle: float, displacement: np.ndarray) -> np.ndarray:
    """Whether inertial points lie outside the FVM box, which has moved by ``displacement`` and
    turned nose up by ``angle`` degrees about the pivot: the points are moved and turned back
    into the frame of the airfoil."""
    radians = np.radians(angle)
    x = points[:, 0] - displacement[0] - PITCH_AXIS[0]
    y = points[:, 1] - displacement[1] - PITCH_AXIS[1]
    body_x = PITCH_AXIS[0] + np.cos(radians) * x - np.sin(radians) * y
    body_y = PITCH_AXIS[1] + np.sin(radians) * x + np.cos(radians) * y
    xmin, xmax, ymin, ymax = FVM_DOMAIN
    return (body_x < xmin) | (body_x > xmax) | (body_y < ymin) | (body_y > ymax)


def fvm_plane(path: Path) -> pv.PolyData:
    """FVM vorticity magnitude on the mid-plane of the one-cell span, at the mesh points."""
    plane = pv.read(path).slice(normal="z", origin=(0.0, 0.0, 0.0)).cell_data_to_point_data()
    plane["vorticity magnitude"] = np.linalg.norm(np.asarray(plane["vorticity"]), axis=1)
    return plane


def wake_particles(path: Path, angle: float, displacement: np.ndarray) -> pv.PolyData:
    """Particles outside the FVM box with their vorticity magnitude, moved from the frame of the
    pivot into the inertial frame."""
    particles = pv.read(path)
    points = np.asarray(particles.points).copy()
    points[:, :2] += displacement
    outside = outside_box(points, angle, displacement)
    cloud = pv.PolyData(points[outside])
    cloud["vorticity magnitude"] = np.linalg.norm(
        np.asarray(particles["vorticity"])[outside], axis=1
    )
    return cloud


def disc_actor(fvm_file: Path, particle_file: Path, angle: float, displacement, view):
    """The FVM cells and the particles outside the FVM box as vorticity discs."""
    fvm = pv.read(fvm_file)
    cloud = wake_particles(particle_file, angle, displacement)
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


def airfoil() -> pv.PolyData:
    """The NACA 0012 section at the mean angle, mid-chord at the origin, over the span."""
    lower, upper = naca4_section("0012", CHORD, 81)
    outline = np.vstack([lower, upper[-2:0:-1]])
    mean = np.radians(MEAN_PITCH)
    outline = outline @ np.array([[np.cos(mean), -np.sin(mean)], [np.sin(mean), np.cos(mean)]])
    points = np.column_stack([outline, np.full(len(outline), -0.5 * FVM_HEIGHT)])
    section = pv.PolyData(points, faces=np.concatenate([[len(points)], np.arange(len(points))]))
    return section.extrude((0.0, 0.0, FVM_HEIGHT), capping=True).triangulate()


def render_scene(plotter, plane, cloud, angle, displacement, section, view, discs=None):
    """Render one frame of FVM plane, particles, box and airfoil at the pitch ``angle`` from the
    mean and the heave ``displacement`` of the pivot, returning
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
                cloud, render_points_as_spheres=True, point_size=2.0 * RENDER_SCALE, **vorticity
            )
    # The FVM box and the airfoil turn nose up, clockwise about z
    xmin, xmax, ymin, ymax = FVM_DOMAIN
    box = pv.Box(bounds=(xmin, xmax, ymin, ymax, -0.5 * FVM_HEIGHT, 0.5 * FVM_HEIGHT))
    shift = (float(displacement[0]), float(displacement[1]), 0.0)
    box = box.extract_feature_edges().rotate_z(-angle, point=PITCH_AXIS).translate(shift)
    plotter.add_mesh(box.tube(radius=0.03), color="#d9d9d9", smooth_shading=True)
    plotter.add_mesh(
        section.rotate_z(-angle, point=PITCH_AXIS).translate(shift),
        color="#9c9c9c",
        smooth_shading=True,
        specular=0.3,
    )
    plotter.camera.position = view["position"]
    plotter.camera.focal_point = view["focal_point"]
    plotter.camera.up = view["view_up"]
    plotter.camera.view_angle = view["view_angle"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True)


def compose(image, time, forces, span, layout):
    """Lay the rendered scene, the colour bar and the force inset over ``span`` on one frame."""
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

        # Lift and drag over the animated span, up to the current state
        inset = figure.add_axes(layout["inset"])
        inset.set_facecolor("none")
        shown = forces[(forces["time"] >= span[0] - 1e-9) & (forces["time"] <= span[1] + 1e-9)]
        times = shown["time"].to_numpy()
        travel = times * FREESTREAM_SPEED / CHORD
        now = times <= time + 1e-9
        for name, label, colour in (
            ("lift_coefficient", "$C_L$", "#f39c1f"),
            ("drag_coefficient", "$C_D$", "#9bd75a"),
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
        inset.set_ylim(-0.8, 0.8)
        inset.set_yticks((-0.5, 0.0, 0.5))
        inset.locator_params(axis="x", nbins=3)
        inset.set_xlabel(r"$t\,U_\infty/c$")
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
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR, help="case folder of the run")
    parser.add_argument("--output", type=Path, help="folder of the GIF, or of the video and frames")
    parser.add_argument("--limit", type=int, help="render only this many states, for a quick look")
    arguments = parser.parse_args()
    presentation = arguments.format == "presentation"
    layout = FORMATS[arguments.format]
    solution = arguments.case_dir / "solution"
    samples = arguments.case_dir / "samples"
    frequency = FREQUENCY

    particles = frame_files(solution / "vpm.pvd")
    planes = frame_files(solution / "fvm.pvd")
    times = sorted(set(particles) & set(planes))
    if not presentation:
        times = [time for time in times if time >= times[-1] - GIF_PERIODS / frequency - 1e-6]
    if arguments.limit:
        times = [
            times[i] for i in np.linspace(0, len(times) - 1, arguments.limit).round().astype(int)
        ]
    forces = pd.read_csv(samples / "forces_history.csv").drop_duplicates("time", keep="last")
    motion = pd.read_csv(samples / "motion_history.csv").drop_duplicates("time", keep="last")
    motion = motion.sort_values("time")
    motion_time, angle = pitch_angle(motion)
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
    section = airfoil()
    frames = []
    for time in times:
        pitch = float(np.interp(time, motion_time, angle))
        displacement = np.array(
            [np.interp(time, motion_time, motion[f"displacement_{axis}"]) for axis in "xy"]
        )
        if presentation:
            discs = disc_actor(planes[time], particles[time], pitch, displacement, view)
            image = render_scene(plotter, None, None, pitch, displacement, section, view, discs)
        else:
            plane = fvm_plane(planes[time])
            cloud = wake_particles(particles[time], pitch, displacement)
            image = render_scene(plotter, plane, cloud, pitch, displacement, section, view)
        frames.append(compose(image, time, forces, span, layout))
        if presentation:
            frames[-1].save(frame_dir / f"frame_{len(frames) - 1:04d}.png")
        print(f"  frame t = {time:g}", flush=True)
    plotter.close()

    if presentation:
        video = (arguments.output or PRESENTATION_DIR) / f"{NAME}.mp4"
        write_presentation_video(frames, video, VIDEO_FRAMES_PER_SECOND, frame_dir=frame_dir)
        print(f"  Saved: {video} and {len(frames)} frames in {frame_dir}")
        return
    save_gif(frames, (arguments.output or CASE_DIR / "assets") / f"{NAME}.gif")


if __name__ == "__main__":
    main()
