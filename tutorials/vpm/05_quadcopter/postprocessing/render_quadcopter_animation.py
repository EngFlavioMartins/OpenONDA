"""Animate the particle wakes of the four rotors, with their thrust and power.

Each frame shows the particles and blade surfaces written at one output time,
coloured by the rotor that shed them and brightened by their vorticity. The
inset traces the thrust and power coefficients, averaged over the four rotors,
up to that time. The result is ``media/quadcopter_flow.gif``, shown in the
README gallery.

python -m postprocessing.render_quadcopter_animation               the README gallery GIF, 800 x 500
python -m postprocessing.render_quadcopter_animation presentation  a 1920 x 1080 H.264 video for slides, in
                                                           docs/assets/presentation/, one frame per
                                                           saved state; its frames are kept in
                                                           solution/quadcopter/presentation_frames/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap, to_rgb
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
SOLUTION_DIR = CASE_DIR / "solution" / "quadcopter"
FORCES = CASE_DIR / "samples" / "quadcopter" / "vlm_surface_forces.csv"
OUTPUT = CASE_DIR / "media" / "quadcopter_flow.gif"
PRESENTATION = PRESENTATION_DIR / "quadcopter_flow.mp4"
PRESENTATION_FRAMES = SOLUTION_DIR / "presentation_frames"

IMAGE_SIZE = (800, 500)  # [px], as the other gallery animations
RENDER_SCALE = 2  # GIF: render at twice the size, then downsample smoothly
VIEW_DIRECTION = (-0.45, -1.0, 0.55)  # toward the camera
# Each frame is a figure 5 in tall at height / 5 dpi; `text` scales the gallery font sizes for a
# 1080p slide, whose scene is drawn at its own size. `distance` is the camera distance and `shift`
# the wake left of the frame centre, per height of the final wake; the video steps back, so that
# the final wake clears the bottom edge.
FORMATS = {
    "gif": dict(size=IMAGE_SIZE, text=1.0, discs=False, distance=2.9, shift=0.17,
                inset=(0.64, 0.6, 0.32, 0.22)),
    "presentation": dict(size=PRESENTATION_SIZE, text=PRESENTATION_TEXT_SCALE, discs=True,
                         distance=3.3, shift=0.05, inset=(0.72, 0.66, 0.22, 0.16)),
}
VIDEO_FRAMES_PER_SECOND = 10  # video: saved states per second
# Video: the particles as discs (openonda.plotting) in their rotor's colour map, transparent below
# DISC_CUT and opaque from DISC_OPAQUE, as fractions of the colour scale.
DISC_RADIUS = 0.8 * (0.15 - 0.03) / 12  # [m], 0.8 of the particle spacing, blade span / 12 panels
DISC_CUT, DISC_OPAQUE = 0.25, 0.7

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
ROTOR_COLOURS = ("#3d9bff", "#ff4fa3", "#ffd23f", "#3fe0b8")  # rotors 0 to 3
ROTOR_COLORMAPS = tuple(
    LinearSegmentedColormap.from_list(
        f"rotor_{index}", [to_rgb(colour) * np.array(0.45), colour, "#ffffff"], N=16
    )
    for index, colour in enumerate(ROTOR_COLOURS)
)


def performance() -> tuple[pd.DataFrame, float]:
    """Thrust and input-power coefficients averaged over the rotors, and the rotation period."""
    metadata = json.loads((SOLUTION_DIR / "vpm_metadata.json").read_text(encoding="utf-8"))
    vlm = metadata["configuration"]["numerics"]["vlm"]
    blade = vlm["surfaces"][0]
    # Rotor radius: the outer quarter-chord point of the first blade
    segment = blade["geometry"]["wings"][0]["segments"][0]
    a, b, c, d = (np.asarray(segment["vertex_position"][key]) for key in "abcd")
    radius = max(np.linalg.norm((0.75 * le + 0.25 * te)[:2]) for le, te in ((a, d), (b, c)))
    omega = abs(blade["kinematics"]["angular_speed"])

    # Thrust and fluid power of each rotor, summed over its blades
    data = pd.read_csv(FORCES)
    data["rotor"] = data.surface.str.rsplit("_blade_", n=1).str[0]
    rotors = (
        data.groupby(["rotor", "time"], sort=True)
        .agg(thrust=("force_z", "sum"), fluid_power=("rotational_power", "sum"))
        .reset_index()
    )
    reference = vlm["density"] * np.pi * radius**2 * (omega * radius) ** 2
    rotors["CT"] = rotors.thrust / reference
    # Shaft input is the negative of the fluid-on-blade power
    rotors["CP"] = -rotors.fluid_power / (reference * omega * radius)
    return rotors.groupby("time")[["CT", "CP"]].mean(), 2 * np.pi / omega


def read_series(collection: Path) -> list[tuple[float, pv.DataSet]]:
    """Every dataset of a ParaView collection with its time."""
    reader = pv.get_reader(str(collection))
    frames = []
    for time in reader.time_values:
        reader.set_active_time_value(time)
        frames.append((float(time), reader.read()[0]))
    return frames


def camera(bounds: np.ndarray, distance: float, shift: float) -> dict[str, np.ndarray]:
    """A fixed view from above one side, with the vehicle at the top and its wake below."""
    lower, upper = bounds[::2], bounds[1::2]
    centre = 0.5 * (lower + upper)
    height = float(upper[2] - lower[2])
    toward_camera = np.asarray(VIEW_DIRECTION, dtype=float)
    toward_camera /= np.linalg.norm(toward_camera)
    view_up = np.array([0.0, 0.0, 1.0])
    screen_right = np.cross(view_up, toward_camera)
    screen_right /= np.linalg.norm(screen_right)
    # Aim right of the wake, so it clears the force inset
    focal_point = centre + shift * height * screen_right
    return {
        "focal_point": focal_point,
        "position": focal_point + distance * height * toward_camera,
        "view_up": view_up,
    }


def render_scene(plotter, particles, blades, view, omega_max, discs=False):
    """Render one frame of particles and blades, returning its RGB image; the video draws the
    particles as discs."""
    plotter.clear()
    # The rotors start from rest, before they have shed any particle
    if particles.n_points:
        points = np.asarray(particles.points)
        vorticity = np.linalg.norm(np.asarray(particles["vorticity"]), axis=1)
        rotor = np.asarray(particles["group_id"]) - 1
        # One hue per rotor; weak vorticity fades out, so the tip vortices stand out
        for index, colormap in enumerate(ROTOR_COLORMAPS):
            shed = rotor == index
            if not np.any(shed):
                continue
            if discs:
                plotter.add_actor(vorticity_discs(
                    points[shed], vorticity[shed], view["position"], radius=DISC_RADIUS,
                    cut=DISC_CUT * omega_max, opaque=DISC_OPAQUE * omega_max, maximum=omega_max,
                    colormap=colormap,
                ))
                continue
            cloud = pv.PolyData(points[shed])
            cloud["vorticity magnitude"] = vorticity[shed]
            plotter.add_mesh(
                cloud,
                scalars="vorticity magnitude",
                cmap=colormap,
                clim=(0.0, omega_max),
                opacity=np.linspace(0.2, 1.0, 16),
                render_points_as_spheres=True,
                point_size=2.0 * RENDER_SCALE,
                show_scalar_bar=False,
            )
    plotter.add_mesh(blades, color="#9c9c9c", smooth_shading=True)
    plotter.camera.position = view["position"]
    plotter.camera.focal_point = view["focal_point"]
    plotter.camera.up = view["view_up"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True)


def compose(image, time, coefficients, period, layout):
    """Lay the rendered scene and the force inset on one frame in the given format."""
    size, text = layout["size"], layout["text"]
    with plt.rc_context({**GALLERY_STYLE, "font.size": GALLERY_STYLE["font.size"] * text}):
        figure = plt.figure(figsize=(5.0 * size[0] / size[1], 5.0), dpi=size[1] / 5.0)
        figure.patch.set_facecolor("black")
        scene = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        scene.imshow(image, interpolation="antialiased")
        scene.set_axis_off()

        # Thrust and power up to this time; the rest of the history stays faint
        inset = figure.add_axes(layout["inset"])
        inset.set_facecolor("none")
        revolutions = coefficients.index.to_numpy() / period
        now = coefficients.index.to_numpy() <= time + 1e-9
        for name, scale, label, colour in (
            ("CT", 1.0e3, r"$10^3C_T$", "#f39c1f"),
            ("CP", 1.0e4, r"$10^4C_P$", "#9bd75a"),
        ):
            values = scale * coefficients[name].to_numpy()
            inset.plot(revolutions, values, color=colour, alpha=0.25, linewidth=1.5)
            inset.plot(revolutions[now], values[now], color=colour, linewidth=2.5, label=label)
            if np.any(now):
                inset.plot(
                    revolutions[now][-1],
                    values[now][-1],
                    "o",
                    color=colour,
                    markeredgecolor="white",
                    markersize=8 * text**0.5,
                    clip_on=False,
                )
        inset.set_xlim(0.0, np.ceil(revolutions.max()))
        settled = revolutions > 1.0
        low = min(
            1.0e3 * coefficients["CT"][settled].min(), 1.0e4 * coefficients["CP"][settled].min()
        )
        high = max(
            1.0e3 * coefficients["CT"][settled].max(), 1.0e4 * coefficients["CP"][settled].max()
        )
        inset.set_ylim(np.floor(low - 0.5), np.ceil(high + 0.5))
        inset.locator_params(axis="x", nbins=3)
        inset.locator_params(axis="y", nbins=3)
        inset.set_xlabel("revolutions")
        inset.legend(
            loc="lower center",
            bbox_to_anchor=(0.45, 0.98),
            ncols=2,
            fontsize=18 * text,
            handlelength=1.0,
            handletextpad=0.4,
            columnspacing=0.8,
        )
        inset.spines[["top", "right"]].set_visible(False)

        figure.canvas.draw()
        frame = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3])
        plt.close(figure)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("format", nargs="?", choices=tuple(FORMATS), default="gif")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    layout = FORMATS[args.format]
    size = layout["size"]
    render_scale = 1 if layout["discs"] else RENDER_SCALE

    particles = read_series(SOLUTION_DIR / "vpm.pvd")
    blades = read_series(SOLUTION_DIR / "vlm.pvd")
    coefficients, period = performance()

    # One brightness scale for every frame, the median of their vorticity peaks, and one view
    peaks = [
        np.percentile(np.linalg.norm(cloud["vorticity"], axis=1), 99.5)
        for _, cloud in particles
        if cloud.n_points
    ]
    omega_max = float(f"{np.median(peaks):.1g}")
    final = particles[-1][1]
    bounds = np.array(final.bounds)
    view = camera(bounds, layout["distance"], layout["shift"])

    plotter = pv.Plotter(off_screen=True, window_size=[render_scale * pixels for pixels in size])
    plotter.set_background("black")
    if layout["discs"]:
        plotter.enable_anti_aliasing("fxaa")
        PRESENTATION_FRAMES.mkdir(parents=True, exist_ok=True)
        for old in PRESENTATION_FRAMES.glob("frame_*.png"):
            old.unlink()
    frames = []
    for (time, cloud), (_, surface) in zip(particles, blades, strict=True):
        image = render_scene(plotter, cloud, surface, view, omega_max, layout["discs"])
        frames.append(compose(image, time, coefficients, period, layout))
        if layout["discs"]:
            frames[-1].save(PRESENTATION_FRAMES / f"frame_{len(frames) - 1:04d}.png")
    plotter.close()

    if layout["discs"]:
        write_presentation_video(
            frames, PRESENTATION, VIDEO_FRAMES_PER_SECOND, frame_dir=PRESENTATION_FRAMES
        )
        print(f"  Saved: {PRESENTATION} and {len(frames)} frames in {PRESENTATION_FRAMES}")
        return

    # One palette for every frame, from four frames across the animation, keeps the GIF small
    sample = Image.new("RGB", (IMAGE_SIZE[0], 4 * IMAGE_SIZE[1]))
    for row, frame in enumerate(frames[len(frames) // 4 :: len(frames) // 4][:4]):
        sample.paste(frame, (0, row * IMAGE_SIZE[1]))
    palette = sample.quantize(colors=256)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]

    # Hold the final wake for one second before the animation repeats
    durations = [round(1000 / args.fps)] * (len(frames) - 1) + [1000]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"  Saved: {args.output}")


if __name__ == "__main__":
    main()
