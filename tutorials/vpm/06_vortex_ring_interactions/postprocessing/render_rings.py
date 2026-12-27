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
from typing import Any

import h5py
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from postprocessing.postprocess import (
    CASE_DIR,
    CLOSURE_LABELS,
    FLOWS,
    backups,
    cases,
    particle_spacing,
)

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
FRAME_DURATION = 90  # [ms]
LAST_FRAME_REPEATS = 8
TIME_TOLERANCE = 0.26  # [s], half the backup interval and round-off
FONT_FILE = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSerif.ttf"


def load(path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return the positions, vorticity magnitudes, time and core radius of one backup."""
    with h5py.File(path, "r") as handle:
        particles = handle["particles"]
        return (
            particles["position"][()],
            np.linalg.norm(particles["vorticity"][()], axis=1),
            float(handle["solver"].attrs["time"]),
            float(np.median(particles["core_radius"][()])),
        )


def run_label(case: str, closure: str) -> str:
    """Return the closure and the particle spacing of a run."""
    spacing = f"h = R\u2080/{1.0 / particle_spacing(case):.0f}"
    return f"{CLOSURE_LABELS[closure]}, {spacing}"


def project(
    position: np.ndarray, focus: np.ndarray, camera: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the pixel coordinates of the particles and the image scale at each in px/m."""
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


def strongest_vorticity(
    x: np.ndarray, y: np.ndarray, spot: np.ndarray, vorticity: np.ndarray
) -> np.ndarray:
    """Return the largest vorticity on each line of sight, from Gaussian spots.

    ``x``, ``y`` and the radius ``spot`` of the spots are in pixels.
    """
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


def render(path: Path, flow: str, reference: float, label: str) -> np.ndarray:
    """Return one view of a backup as an RGB array, relative to the vorticity ``reference``."""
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
    font = ImageFont.truetype(str(FONT_FILE), 26)
    text = f"t\u0393\u2080/R\u2080\u00b2 = {time:g}"  # t Gamma_0 / R_0^2
    draw.text((18, 14), f"{label}   {text}", fill="white", font=font)
    return np.asarray(picture)


def reference_vorticity(case: str) -> float:
    """Return the peak vorticity of the initial rings in 1/s."""
    return float(load(backups(case)[0][1])[1].max())


def nearest_backup(case: str, time: float) -> Path | None:
    """Return the backup of a run nearest to a time, or None when the run ended before."""
    saved, path = min(backups(case), key=lambda backup: abs(backup[0] - time))
    return path if abs(saved - time) < TIME_TOLERANCE else None


def scene_figure(flow: str) -> None:
    """Write one row per run at the scene times; a run that ended leaves its row dark."""
    rows = []
    for case, closure in cases(flow):
        reference = reference_vorticity(case)
        tiles = []
        for time in SCENE_TIMES[flow]:
            backup = nearest_backup(case, time)
            tile = (
                render(backup, flow, reference, run_label(case, closure))
                if backup is not None
                else np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), 5, dtype=np.uint8)
            )
            tiles.append(tile)
        rows.append(np.concatenate(tiles, axis=1))
    output = CASE_DIR / "media" / f"{flow}_scenes.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(output)


def runs_with_and_without_closure(flow: str) -> list[tuple[str, str]]:
    """Return the runs of a flow at the finest spacing that has one with each closure."""
    by_spacing: dict[float, dict[str, str]] = {}
    for case, closure in cases(flow):
        by_spacing.setdefault(particle_spacing(case), {}).setdefault(closure, case)
    complete = [spacing for spacing, runs in by_spacing.items() if len(runs) == len(CLOSURE_LABELS)]
    if not complete:
        return []
    runs = by_spacing[min(complete)]
    return [(runs[closure], closure) for closure in CLOSURE_LABELS]


def animation(flow: str) -> None:
    """Write the runs without and with the closure side by side, until the first of them ends."""
    runs = runs_with_and_without_closure(flow)
    if not runs:
        print(f"{flow}: no spacing has a run without and with the closure; no animation")
        return
    references = [reference_vorticity(case) for case, _ in runs]
    end = min(backups(case)[-1][0] for case, _ in runs)
    frames, last = [], [None] * len(runs)
    for time in np.arange(0.0, end + 1e-6, FRAME_INTERVAL):
        for index, (case, closure) in enumerate(runs):
            backup = nearest_backup(case, time)
            if backup is not None:
                last[index] = render(backup, flow, references[index], run_label(case, closure))
        frames.append(Image.fromarray(np.concatenate(last, axis=1)).quantize(colors=255))
        print(f"{flow}: frame t = {time:.1f} s", flush=True)
    frames[0].save(
        CASE_DIR / "media" / f"{flow}.gif",
        save_all=True,
        append_images=frames[1:] + [frames[-1]] * LAST_FRAME_REPEATS,
        duration=FRAME_DURATION,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flows", nargs="*", default=list(FLOWS))
    parser.add_argument("--no-animation", action="store_true")
    arguments = parser.parse_args()
    for name in arguments.flows:
        scene_figure(name)
        if not arguments.no_animation:
            animation(name)
