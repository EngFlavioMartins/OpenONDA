"""Render the particles of saved backups, coloured by their vorticity.

Every pixel shows the strongest vorticity along its line of sight, relative to the peak vorticity
of the initial rings, so the cores stay visible inside weaker vorticity. A particle is drawn as a
Gaussian spot of its core radius.

``python -m postprocessing.render_rings`` writes ``media/<flow>_scenes.png``, with the runs of
one flow in rows at the same times, and ``media/<flow>.gif``, with the runs without and with the
closure side by side at the finest spacing that has both.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

from postprocessing.postprocess import MODEL_STYLES, cases, particle_spacing
from postprocessing.turbulence_statistics import backups

CASE_DIR = Path(__file__).resolve().parents[1]
VORTICITY_RANGE = (0.06, 1.5)  # |w| / max |w| at t = 0: not drawn below, top of the colour map
COLOURS = LinearSegmentedColormap.from_list(
    "vorticity", ["#05070A", "#123B6B", "#1D7FA8", "#6FD0C8", "#F6E3A1", "#F28C38"]
)
COLOUR_EXPONENT = 0.6  # below 1 the weak vorticity gets more of the colour map
VIEW_ANGLE = 30.0  # [deg], vertical
IMAGE_SIZE = (800, 600)  # [px] of one view
SCENE_TIMES = {
    "collision": (0.0, 6.0, 8.0, 10.0, 12.0),
    "leapfrog": (0.0, 5.0, 10.0, 15.0, 20.0),
}
# Camera position relative to the focal point, in R_0, and the focal point rule
CAMERAS = {
    "collision": {"offset": (16.7, -11.6, 12.8), "focus": "origin", "view_up": (0.0, 0.0, 1.0)},
    "leapfrog": {"offset": (1.5, -7.0, 3.0), "focus": "centroid", "view_up": (0.0, 0.0, 1.0)},
}
FRAME_INTERVAL = 0.5  # [s] between animation frames


def load(path):
    """Position, vorticity magnitude, time and core radius of one backup."""
    with h5py.File(path, "r") as handle:
        particles = handle["particles"]
        return (
            particles["position"][()],
            np.linalg.norm(particles["vorticity"][()], axis=1),
            float(handle["solver"].attrs["time"]),
            float(np.median(particles["core_radius"][()])),
        )


def run_label(case, model):
    spacing = f"h = R\u2080/{1.0 / particle_spacing(case):.0f}"
    return f"{MODEL_STYLES[model]['label']}, {spacing}"


def project(position, focus, camera):
    """Pixel coordinates of the particles and the image scale at each, in px per metre."""
    offset = np.asarray(camera["offset"])
    towards = -offset / np.linalg.norm(offset)
    right = np.cross(towards, camera["view_up"])
    right /= np.linalg.norm(right)
    relative = position - focus - offset
    depth = relative @ towards
    scale = 0.5 * IMAGE_SIZE[1] / np.tan(np.radians(0.5 * VIEW_ANGLE)) / depth
    x = 0.5 * IMAGE_SIZE[0] + scale * (relative @ right)
    y = 0.5 * IMAGE_SIZE[1] - scale * (relative @ np.cross(right, towards))
    return x, y, scale


def strongest_vorticity(x, y, spot, vorticity):
    """Image of the largest vorticity on each line of sight, from Gaussian spots of radius ``spot``."""
    width, height = IMAGE_SIZE
    order = np.argsort(vorticity)  # the strongest particle of a pixel is written last
    x, y, spot, vorticity = (values[order] for values in (x, y, spot, vorticity))
    image = np.zeros(width * height)
    reach = int(np.ceil(2.0 * spot.max()))
    for shift_y in range(-reach, reach + 1):
        for shift_x in range(-reach, reach + 1):
            column = np.floor(x).astype(np.int64) + shift_x
            row = np.floor(y).astype(np.int64) + shift_y
            seen = (column >= 0) & (column < width) & (row >= 0) & (row < height)
            distance = np.hypot(column + 0.5 - x, row + 0.5 - y)[seen] / spot[seen]
            layer = np.zeros_like(image)
            layer[row[seen] * width + column[seen]] = vorticity[seen] * np.exp(-(distance**2))
            np.maximum(image, layer, out=image)
    return image.reshape(height, width)


def render(path, flow, reference, *, label=None):
    """One view of one backup as an RGB array."""
    position, vorticity, time, core_radius = load(path)
    camera = CAMERAS[flow]
    focus = (
        np.zeros(3)
        if camera["focus"] == "origin"
        else np.average(position, axis=0, weights=vorticity)
    )
    lowest, highest = (fraction * reference for fraction in VORTICITY_RANGE)
    drawn = vorticity >= lowest
    x, y, scale = project(position[drawn], focus, camera)
    image = strongest_vorticity(x, y, core_radius * scale, vorticity[drawn])
    level = np.clip(image / highest, 0.0, 1.0) ** COLOUR_EXPONENT
    picture = Image.fromarray(COLOURS(level, bytes=True)[..., :3])
    draw = ImageDraw.Draw(picture)
    font = ImageFont.truetype(plt.matplotlib.get_data_path() + "/fonts/ttf/DejaVuSerif.ttf", 26)
    text = f"t\u0393\u2080/R\u2080\u00b2 = {time:g}"  # t Gamma_0 / R_0^2
    draw.text((18, 14), text if label is None else f"{label}   {text}", fill="white", font=font)
    return np.asarray(picture)


def reference_vorticity(case):
    return float(load(backups(case)[0][1])[1].max())


def nearest_backup(case, time):
    timed = backups(case)
    index = int(np.argmin([abs(t - time) for t, _ in timed]))
    return timed[index] if abs(timed[index][0] - time) < 0.26 else None


def scene_figure(flow):
    """One row per run at the scene times; a run that ended leaves the rest of its row dark."""
    rows = []
    for case, model in cases(flow):
        reference = reference_vorticity(case)
        tiles = []
        for time in SCENE_TIMES[flow]:
            found = nearest_backup(case, time)
            tile = (
                render(found[1], flow, reference, label=run_label(case, model))
                if found is not None
                else np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), 5, dtype=np.uint8)
            )
            tiles.append(tile)
        rows.append(np.concatenate(tiles, axis=1))
    output = CASE_DIR / "media" / f"{flow}_scenes.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(output)


def runs_with_and_without_closure(flow):
    """The runs of one flow at the finest spacing at which every closure has a run."""
    by_spacing = {}
    for case, model in cases(flow):
        by_spacing.setdefault(particle_spacing(case), {}).setdefault(model, case)
    complete = [spacing for spacing, runs in by_spacing.items() if len(runs) == len(MODEL_STYLES)]
    if not complete:
        return []
    runs = by_spacing[min(complete)]
    return [(runs[model], model) for model in MODEL_STYLES]


def animation(flow):
    """The runs without and with the closure side by side, until the first of them ends."""
    runs = runs_with_and_without_closure(flow)
    if not runs:
        print(f"{flow}: no spacing has a run without and with the closure; no animation")
        return
    references = [reference_vorticity(case) for case, _ in runs]
    end = min(backups(case)[-1][0] for case, _ in runs)
    frames, last = [], [None] * len(runs)
    for time in np.arange(0.0, end + 1e-6, FRAME_INTERVAL):
        for index, (case, model) in enumerate(runs):
            found = nearest_backup(case, time)
            if found is not None:
                label = run_label(case, model)
                last[index] = render(found[1], flow, references[index], label=label)
        frames.append(Image.fromarray(np.concatenate(last, axis=1)).quantize(colors=255))
        print(f"{flow}: frame t = {time:.1f} s", flush=True)
    frames[0].save(
        CASE_DIR / "media" / f"{flow}.gif",
        save_all=True,
        append_images=frames[1:] + [frames[-1]] * 8,
        duration=90,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flows", nargs="*", default=["collision", "leapfrog"])
    parser.add_argument("--no-animation", action="store_true")
    arguments = parser.parse_args()
    for name in arguments.flows:
        scene_figure(name)
        if not arguments.no_animation:
            animation(name)
