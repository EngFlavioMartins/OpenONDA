"""Side-by-side video of the isolation study: the four arms of one flow at the same times.

Rows are without and with the solenoidal projection (P), columns without and with the spectral cusp (C), all at
R_0/20; ``--reference`` adds the R_0/40 run with both as a fifth panel. A panel holds its last state once its run
ends, and says why in its label. ``python -m postprocessing.render_isolation collision`` writes
``media/isolation_<flow>.mp4`` (and the frames in ``media/isolation_<flow>_frames/``).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from postprocessing.render_rings import CAMERAS, IMAGE_SIZE, load, render
from postprocessing.turbulence_statistics import backups

CASE_DIR = Path(__file__).resolve().parents[1]
FRAME_STEP = 0.1  # [s] between video frames; the backups of the collision are 0.1 apart
FPS = 20
ARMS = (  # (tag, label)
    ("r20_noP_noC", "no projection, no closure"),
    ("r20_noP_C", "no projection, cusp"),
    ("r20_P_noC", "projection, no closure"),
    ("r20_P_C", "projection, cusp"),
)
REFERENCE = ("r40_P_C", "R_0/40 reference: projection, cusp")


def case_name(flow, tag):
    model = "les_cusp" if tag.endswith("_C") else "dns"
    return f"{flow}_{model}_{tag}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flow", choices=("collision", "leapfrog"))
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--end", type=float)
    arguments = parser.parse_args()
    arms = ARMS + ((REFERENCE,) if arguments.reference else ())
    cases = {}
    for tag, label in arms:
        name = case_name(arguments.flow, tag)
        if (CASE_DIR / "solution" / name / "vpm").exists():
            cases[tag] = (name, label, backups(name))
    reference = max(load(files[0][1])[1].max()
                    for _, _, files in cases.values())
    end = arguments.end or max(files[-1][0] for _, _, files in cases.values())
    frames_dir = CASE_DIR / "media" / f"isolation_{arguments.flow}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    last = {}
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    for index, time in enumerate(np.arange(0.0, end + 1e-9, FRAME_STEP)):
        tiles = []
        for tag, label in arms:
            if tag not in cases:
                tiles.append(np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), 5, dtype=np.uint8))
                continue
            name, _, files = cases[tag]
            times = np.array([t for t, _ in files])
            nearest = int(np.argmin(abs(times - time)))
            ended = time > times[-1] + 0.5 * FRAME_STEP
            if not ended:
                last[tag] = render(files[nearest][1], arguments.flow, reference, label=label)
            tile = Image.fromarray(last[tag] if tag in last else np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), np.uint8))
            if ended:
                ImageDraw.Draw(tile).text((18, IMAGE_SIZE[1] - 40), f"ended at t = {times[-1]:.2f}", fill="#E2521D", font=font)
            tiles.append(np.asarray(tile))
        while len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], 5))
        rows = [np.concatenate(tiles[i : i + 2], axis=1) for i in range(0, len(tiles), 2)]
        Image.fromarray(np.concatenate(rows, axis=0)).save(frames_dir / f"frame_{index:04d}.png")
        print(f"{arguments.flow}: t = {time:.1f}", flush=True)
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(FPS), "-i", str(frames_dir / "frame_%04d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18", str(CASE_DIR / "media" / f"isolation_{arguments.flow}.mp4")],
        check=True,
    )


if __name__ == "__main__":
    main()
