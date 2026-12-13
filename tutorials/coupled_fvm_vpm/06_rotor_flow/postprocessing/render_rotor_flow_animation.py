"""Animate the wake of the NTNU Blind Test rotor, with its thrust and power coefficients.

python -m postprocessing.render_rotor_flow_animation               the README gallery GIF, 800 x 500, of
                                                           the last two revolutions, in
                                                           media/rotor_flow.gif
python -m postprocessing.render_rotor_flow_animation presentation  a 1920 x 1080 H.264 video for slides of
                                                           every saved state, in
                                                           docs/assets/presentation/
                                                           coupled_rotor_flow.mp4; its frames are
                                                           kept in solution/presentation_frames/

--case-dir names the case folder of the run, --output a folder for the GIF or the video and its
frames, and --limit N renders only N states spread over the animation, for a quick look. One saved
state is one frame, without interpolation. The GIF draws the FVM vorticity on the plane z = 0
through the rotor axis and the particles outside the turning FVM box as spheres; the video draws
the FVM cells and those particles as vorticity discs. The blades and the box turn with the
azimuth of the rotor, the time integral of its angular velocity.
"""

import argparse
import math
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
GIF_NAME = "rotor_flow"
VIDEO_NAME = "coupled_rotor_flow"  # rotor_flow.mp4 is the VLM rotor's
BLADES = tuple(CASE_DIR / "geometry" / f"blade_{index}.stl" for index in range(3))

ROTOR_RADIUS = 0.447  # [m]
FREESTREAM_SPEED = 10.0  # [m/s]
AIR_DENSITY = 1.2  # [kg/m^3]
ANGULAR_VELOCITY = 6.0 * FREESTREAM_SPEED / ROTOR_RADIUS  # [rad/s], tip-speed ratio 6
PERIOD = 2.0 * math.pi / ANGULAR_VELOCITY  # [s]
REFERENCE_FORCE = 0.5 * AIR_DENSITY * FREESTREAM_SPEED**2 * math.pi * ROTOR_RADIUS**2  # [N]
FVM_DISK = (-0.192, 0.240, -0.624, 0.624, -0.624, 0.624)  # [m], the turning box, as setup.py
GIF_REVOLUTIONS = 2  # at the end of the run

IMAGE_SIZE = (800, 500)  # [px]
RENDER_SCALE = 2  # GIF: render at twice the size, then downsample smoothly
FRAMES_PER_SECOND = 20  # GIF: saved states per second
VIDEO_FRAMES_PER_SECOND = 30  # video: saved states per second, 400 states in 13 s
VIEW_DIRECTION = (
    -0.6,
    -1.0,
    0.7,
)  # toward the camera, from upstream of the rotor
OMEGA_MAX = 150.0  # [1/s], about 7 U/R: the tip vortices; the blade boundary layers saturate
OPACITY = np.concatenate([np.zeros(4), np.linspace(0.3, 1.0, 12)])  # GIF plane, 16 colour steps
# Each frame is a figure 5 in tall at height / 5 dpi; `text` scales the gallery font sizes for a
# 1080p slide. `distance` is the camera distance, `shift` and `drop` the focal point right of and
# below the wake centre, per extent of the final wake.
FORMATS = {
    "gif": dict(
        size=IMAGE_SIZE,
        text=1.0,
        discs=False,
        distance=1.35,
        shift=-0.05,
        drop=0.06,
        bar=(0.05, 0.62, 0.035, 0.26),
        inset=(0.64, 0.17, 0.32, 0.16),
    ),
    "presentation": dict(
        size=PRESENTATION_SIZE,
        text=PRESENTATION_TEXT_SCALE,
        discs=True,
        distance=2.4,
        shift=0.03,
        drop=0.06,
        bar=(0.04, 0.62, 0.016, 0.25),
        inset=(0.72, 0.13, 0.22, 0.12),
    ),
}
# Video: vorticity discs (openonda.plotting), transparent below DISC_CUT and opaque from
# DISC_OPAQUE, 0.8 of the particle spacing and of the FVM cells of the tip vortices
PARTICLE_DISC_RADIUS = 0.8 * 0.012  # [m]
FVM_DISC_RADIUS = 0.8 * 0.003  # [m]
DISC_CUT, DISC_OPAQUE = 45.0, 120.0  # [1/s], about 2 and 5.4 U/R

# README gallery style: white DejaVu Serif text on black, a stepped blue vorticity scale
GALLERY_STYLE = {
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 20,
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


def coefficients(samples: Path) -> pd.DataFrame:
    """Thrust and power coefficients of the rotor, the sums over the blades at each time."""
    forces = pd.read_csv(samples / "blade_forces.csv").drop_duplicates(
        ["time", "patch"], keep="last"
    )
    rotor = forces.groupby("time")[["total_force_x", "rotational_power"]].sum().reset_index()
    rotor["CT"] = rotor["total_force_x"] / REFERENCE_FORCE
    rotor["CP"] = rotor["rotational_power"] / (REFERENCE_FORCE * FREESTREAM_SPEED)
    return rotor


def azimuth(samples: Path) -> tuple[np.ndarray, np.ndarray]:
    """Times and the angle in degrees the rotor has turned about +x since t = 0 (negative: it
    turns about -x)."""
    motion = pd.read_csv(samples / "motion_history.csv").drop_duplicates("time", keep="last")
    motion = motion.sort_values("time")
    time = motion["time"].to_numpy()
    rate = motion["angular_velocity_x"].to_numpy()
    turned = np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(time))))
    return time, np.degrees(turned)


def camera(bounds: np.ndarray, distance: float, shift: float, drop: float) -> dict[str, np.ndarray]:
    """A fixed view from upstream of one side, with the rotor near the left of the frame."""
    lower, upper = bounds[::2], bounds[1::2]
    centre = 0.5 * (lower + upper)
    length = float(np.max(upper - lower))
    toward_camera = np.asarray(VIEW_DIRECTION, dtype=float)
    toward_camera /= np.linalg.norm(toward_camera)
    view_up = np.array([0.0, 0.0, 1.0])
    screen_right = np.cross(-toward_camera, view_up)
    screen_right /= np.linalg.norm(screen_right)
    screen_up = np.cross(screen_right, -toward_camera)
    focal_point = centre + length * (shift * screen_right - drop * screen_up)
    return {
        "focal_point": focal_point,
        "position": focal_point + distance * length * toward_camera,
        "view_up": view_up,
    }


def outside_disk(points: np.ndarray, turned: float) -> np.ndarray:
    """Whether points lie outside the FVM box, which has turned by ``turned`` degrees about +x:
    the points are turned back into the frame of the rotor."""
    radians = np.radians(-turned)
    y = np.cos(radians) * points[:, 1] - np.sin(radians) * points[:, 2]
    z = np.sin(radians) * points[:, 1] + np.cos(radians) * points[:, 2]
    body = np.column_stack([points[:, 0], y, z])
    lower, upper = np.asarray(FVM_DISK[::2]), np.asarray(FVM_DISK[1::2])
    return np.any((body < lower) | (body > upper), axis=1)


def wake_particles(path: Path, turned: float) -> pv.PolyData:
    """Particles outside the FVM box with their vorticity magnitude."""
    particles = pv.read(path)
    points = np.asarray(particles.points)
    outside = outside_disk(points, turned) if particles.n_points else np.zeros(0, dtype=bool)
    cloud = pv.PolyData(points[outside])
    cloud["vorticity magnitude"] = np.linalg.norm(
        np.asarray(particles["vorticity"])[outside], axis=1
    )
    return cloud


def fvm_plane(path: Path) -> pv.PolyData:
    """FVM vorticity magnitude on the plane z = 0 through the rotor axis, at the mesh points."""
    plane = pv.read(path).slice(normal="z", origin=(0.0, 0.0, 0.0)).cell_data_to_point_data()
    plane["vorticity magnitude"] = np.linalg.norm(np.asarray(plane["vorticity"]), axis=1)
    return plane


def disc_actors(fvm_file: Path, particle_file: Path, turned: float, view) -> list:
    """The FVM cells and the particles outside the box as vorticity discs, each with its size."""
    fvm = pv.read(fvm_file)
    cloud = wake_particles(particle_file, turned)
    actors = []
    for points, vorticity, radius in (
        (
            np.asarray(fvm.cell_centers().points),
            np.linalg.norm(np.asarray(fvm.cell_data["vorticity"]), axis=1),
            FVM_DISC_RADIUS,
        ),
        (np.asarray(cloud.points), np.asarray(cloud["vorticity magnitude"]), PARTICLE_DISC_RADIUS),
    ):
        if np.any(vorticity > DISC_CUT):
            actors.append(
                vorticity_discs(
                    points,
                    vorticity,
                    view["position"],
                    radius=radius,
                    cut=DISC_CUT,
                    opaque=DISC_OPAQUE,
                    maximum=OMEGA_MAX,
                    colormap=VORTICITY_COLORMAP,
                )
            )
    return actors


def render_scene(plotter, plane, cloud, blades, turned, view, discs=None):
    """Render one frame of the FVM plane, the particles, the box and the blades turned by
    ``turned`` degrees, returning its RGB image; the video draws the discs instead of the plane
    and the particle spheres."""
    plotter.clear()
    field = {
        "scalars": "vorticity magnitude",
        "cmap": VORTICITY_COLORMAP,
        "clim": (0.0, OMEGA_MAX),
        "show_scalar_bar": False,
    }
    if discs is not None:
        for actor in discs:
            plotter.add_actor(actor)
    else:
        plotter.add_mesh(plane, opacity=OPACITY, **field)
        if cloud.n_points:
            plotter.add_mesh(
                cloud,
                render_points_as_spheres=True,
                point_size=2.0 * RENDER_SCALE,
                opacity=np.linspace(0.2, 1.0, 16),
                **field,
            )
    disk = pv.Box(bounds=FVM_DISK).extract_feature_edges().rotate_x(turned, point=(0, 0, 0))
    plotter.add_mesh(disk.tube(radius=0.004), color="#d9d9d9", smooth_shading=True)
    for blade in blades:
        plotter.add_mesh(
            blade.rotate_x(turned, point=(0, 0, 0)), color="#9c9c9c", smooth_shading=True
        )
    plotter.camera.position = view["position"]
    plotter.camera.focal_point = view["focal_point"]
    plotter.camera.up = view["view_up"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True)


def compose(image, time, rotor, span, layout):
    """Lay the rendered scene, the colour bar and the inset of thrust and power over ``span`` on
    one frame."""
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
        bar.set_yticklabels(["0", f"{OMEGA_MAX:g}"], fontsize=24 * text)
        bar.tick_params(direction="out", length=10 * text, width=1.5)
        bar.set_title(r"$|\omega|$ [1/s]", fontsize=24 * text, pad=14 * text, loc="left")

        inset = figure.add_axes(layout["inset"])
        inset.set_facecolor("none")
        shown = rotor[(rotor["time"] >= span[0] - 1e-9) & (rotor["time"] <= span[1] + 1e-9)]
        times = shown["time"].to_numpy()
        revolutions = times / PERIOD
        now = times <= time + 1e-9
        for name, label, colour in (("CT", "$C_T$", "#f39c1f"), ("CP", "$C_P$", "#9bd75a")):
            values = shown[name].to_numpy()
            inset.plot(revolutions, values, color=colour, alpha=0.25, linewidth=1.5)
            inset.plot(revolutions[now], values[now], color=colour, linewidth=2.5, label=label)
            inset.plot(
                revolutions[now][-1],
                values[now][-1],
                "o",
                color=colour,
                markeredgecolor="white",
                markersize=8 * text**0.5,
                clip_on=False,
            )
        inset.set_xlim(revolutions[0], revolutions[-1])
        inset.locator_params(axis="both", nbins=3)
        inset.set_xlabel("revolutions")
        inset.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 0.98),
            ncols=2,
            handlelength=1.0,
            handletextpad=0.4,
            columnspacing=0.8,
        )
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

    particles = frame_files(solution / "vpm.pvd")
    planes = frame_files(solution / "fvm.pvd")
    times = sorted(set(particles) & set(planes))
    if not presentation:
        times = [time for time in times if time >= times[-1] - GIF_REVOLUTIONS * PERIOD - 1e-6]
    if arguments.limit:
        times = [
            times[i] for i in np.linspace(0, len(times) - 1, arguments.limit).round().astype(int)
        ]
    rotor = coefficients(samples)
    motion_time, turned = azimuth(samples)
    blades = [pv.read(path) for path in BLADES]
    span = (times[0], times[-1])

    # One view for every frame, set by the final wake and the box
    final = pv.read(particles[times[-1]])
    bounds = np.array(final.bounds) if final.n_points else np.array(FVM_DISK)
    bounds[::2] = np.minimum(bounds[::2], FVM_DISK[::2])
    bounds[1::2] = np.maximum(bounds[1::2], FVM_DISK[1::2])
    view = camera(bounds, layout["distance"], layout["shift"], layout["drop"])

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
        angle = float(np.interp(time, motion_time, turned))
        if presentation:
            discs = disc_actors(planes[time], particles[time], angle, view)
            image = render_scene(plotter, None, None, blades, angle, view, discs)
        else:
            plane, cloud = fvm_plane(planes[time]), wake_particles(particles[time], angle)
            image = render_scene(plotter, plane, cloud, blades, angle, view)
        frames.append(compose(image, time, rotor, span, layout))
        if presentation:
            frames[-1].save(frame_dir / f"frame_{len(frames) - 1:04d}.png")
        print(f"  frame t = {time:g}", flush=True)
    plotter.close()

    if presentation:
        video = (arguments.output or PRESENTATION_DIR) / f"{VIDEO_NAME}.mp4"
        write_presentation_video(frames, video, VIDEO_FRAMES_PER_SECOND, frame_dir=frame_dir)
        print(f"  Saved: {video} and {len(frames)} frames in {frame_dir}")
        return
    save_gif(frames, (arguments.output or CASE_DIR / "media") / f"{GIF_NAME}.gif")


if __name__ == "__main__":
    main()
