"""Panoramic presentation video of the cube flow (docs/assets/presentation/cube_flow_panorama.mp4).

The camera starts close over the cube, looking down on a thin slab of the field around the
mid-plane z = 0, a section through the shear layers and the recirculation, and moves out over the
first `--move` saved states to the presentation view of render_cube_flow_animation.py, refitted so
that the FVM box's left edge and the end of the visible wake lie near the edges of the picture,
while the slab grows to the whole wake. The scene (vorticity discs, FVM box, cube, colour bar and
drag inset) is that of render_cube_flow_animation.py. One saved state per video frame, at 60 frames
per second from 600 states, the last frame held 1 s.

From the case folder:

    python -m assets.render_cube_flow_panorama                       frames and video
    python -m assets.render_cube_flow_panorama --worker 0/3 --frames-only   (three such processes)
    python -m assets.render_cube_flow_panorama --video-only

`--run` reads a render run folder (setup.py, solution/, samples/), such as solution/render_t98_208,
the rerun that saved its fields every 0.1 s: its samples/vorticity_points.pvd when there (written by
openonda.plotting.write_vorticity_points, about 5 % of the fields' size, same frames), else its
fields. The frames go in the run's solution/, beside the fields. Frames that exist are kept, so an interrupted run continues where it stopped.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv

from openonda.plotting import (
    PRESENTATION_DIR,
    VORTICITY_POINTS,
    read_vorticity_points,
    vorticity_point_states,
    vorticity_points,
    write_presentation_video,
)

from assets import render_cube_flow_animation as anim

PANORAMA = PRESENTATION_DIR / "cube_flow_panorama.mp4"
START = dict(toward_camera=(0.12, -0.45, 1.0), focal_point=(2.2, 0.0, 0.0), distance=13.0,
             view_angle=30.0)
# The presentation direction and view angle, with the focal point and distance fitted (2 Dec 2026, on
# 17 states of the t = 98-207.7 rerun) so that the FVM box's left edge lies at 2 % of the half width
# from the left side and the visible wake (|omega| > 1/s, 99.9th percentile) ends, in the median, at
# 1.5 % from the right side.
END = dict(anim.FORMATS["presentation"]["view"], focal_point=(6.863, -0.956, 0.196), distance=39.51)
# The field is first the slab |z| <= SLAB (about three cells); after CUT_HOLD of the move its faces
# move apart to +-CUT_TOP, beyond every particle that is drawn.
SLAB, CUT_HOLD, CUT_TOP = 0.07, 0.35, 3.2  # m; fraction of the move; m


def smoothstep(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def view_at(s):
    """Camera at fraction s of the move, eased in and out."""
    e = smoothstep(s)
    a = np.asarray(START["toward_camera"], float); a /= np.linalg.norm(a)
    b = np.asarray(END["toward_camera"], float); b /= np.linalg.norm(b)
    focal = (1 - e) * np.asarray(START["focal_point"]) + e * np.asarray(END["focal_point"])
    distance = START["distance"] * (END["distance"] / START["distance"]) ** e
    angle = (1 - e) * START["view_angle"] + e * END["view_angle"]
    return anim.camera(toward_camera=(1 - e) * a + e * b, focal_point=focal, distance=distance,
                       view_angle=angle)


def slab_at(s):
    """Half thickness of the slab at fraction s of the move."""
    return SLAB + (CUT_TOP - SLAB) * smoothstep((s - CUT_HOLD) / (1.0 - CUT_HOLD))


def states(run):
    """[(time, loader)] of a run folder, loader() giving the points and |omega| to draw."""
    if (run / "samples" / f"{VORTICITY_POINTS}.pvd").exists():
        return [(time, lambda path=path: read_vorticity_points(path))
                for time, path in vorticity_point_states(run / "samples")]
    particles = anim.frame_files(run / "solution" / "vpm.pvd")
    fvm = anim.frame_files(run / "solution" / "fvm.pvd")
    return [(time, lambda p=particle_path, f=fvm_path: vorticity_points(pv.read(f), pv.read(p),
                                                                         anim.FVM_BOUNDS))
            for (time, particle_path), (_, fvm_path) in zip(particles, fvm, strict=True)]


def discs_in_slab(points, vorticity, view, half):
    """The vorticity discs of render_cube_flow_animation.py, in the slab |z| <= half only."""
    kept = np.abs(points[:, 2]) <= half
    return anim.vorticity_discs(points[kept], vorticity[kept], view["position"],
                                radius=anim.DISC_RADIUS, cut=anim.DISC_CUT,
                                opaque=anim.DISC_OPAQUE, maximum=anim.VORTICITY_MAX,
                                colormap=anim.VORTICITY_COLORMAP)


def render(plotter, discs, view, half):
    """The scene of render_cube_flow_animation.py, with the cube cut to the slab as well."""
    plotter.clear()
    plotter.add_actor(discs)
    box = pv.Box(bounds=anim.FVM_BOUNDS)
    plotter.add_mesh(box.extract_feature_edges().tube(radius=0.025), color="#d9d9d9",
                     smooth_shading=True)
    side = 0.5 * anim.CUBE_SIDE
    top = min(side, half)
    plotter.add_mesh(pv.Box(bounds=(-side, side, -side, side, -top, top)), color="#9c9c9c",
                     smooth_shading=True, specular=0.3)
    plotter.camera.position = view["position"]
    plotter.camera.focal_point = view["focal_point"]
    plotter.camera.up = view["view_up"]
    plotter.camera.view_angle = view["view_angle"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="render run folder (default: the case itself)")
    parser.add_argument("--frames", type=Path, help="default: <run>/solution/panorama_frames")
    parser.add_argument("--output", type=Path, default=PANORAMA)
    parser.add_argument("--move", type=int, default=300, help="saved states the camera move takes")
    parser.add_argument("--worker", default="0/1", help="k/n: render every n-th state from the k-th")
    parser.add_argument("--frames-only", action="store_true")
    parser.add_argument("--video-only", action="store_true")
    args = parser.parse_args()
    run = args.run or anim.CASE_DIR
    frames = args.frames or run / "solution" / "panorama_frames"
    frames.mkdir(parents=True, exist_ok=True)

    if not args.video_only:
        layout = anim.FORMATS["presentation"]
        found = states(run)
        forces = pd.read_csv(run / "samples" / "forces_history.csv")
        rank, workers = (int(v) for v in args.worker.split("/"))
        plotter = pv.Plotter(off_screen=True, window_size=list(layout["size"]),
                             lighting="light kit")
        plotter.set_background("black")
        plotter.enable_anti_aliasing("fxaa")
        for i in range(rank, len(found), workers):
            frame = frames / f"frame_{i:04d}.png"
            if frame.exists():
                continue
            time, load = found[i]
            s = i / args.move
            view, half = view_at(s), slab_at(s)
            discs = discs_in_slab(*load(), view, half)
            anim.compose(render(plotter, discs, view, half), time, forces, layout).save(frame)
            print(f"  frame {i} t = {time:g}", flush=True)
        plotter.close()

    if not args.frames_only:
        pngs = sorted(frames.glob("frame_*.png"))
        write_presentation_video(pngs, args.output, anim.VIDEO_FRAMES_PER_SECOND, frame_dir=frames)
        print(f"  Saved: {args.output} from {len(pngs)} frames in {frames}")


if __name__ == "__main__":
    main()
