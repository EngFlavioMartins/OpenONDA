"""Presentation video of the wing that tells the flow's story (docs/assets/presentation/wing_flow_story.mp4).

1. Close to the trailing edge, looking along the span at a thin slab around the mid-span plane
   z = 0, the impulsive start plays. It slows to a stop, and while the camera drifts the labels
   "Starting vortex" and "Trailing edge" fade in with arrows, then out.
2. The flow restarts and the camera follows the starting vortex downstream.
3. Fade through black to the developed flow, close to the trailing edge again. The shedding plays
   and slows to a stop. One label points at a shed vortex and another at the force inset: these
   vortices make the lift and drag fluctuate.
4. The flow restarts, and the camera moves out to a wide view while the slab grows to the whole
   span. The video plays to the last state.

The scene is that of render_wing_flow_animation.py ("presentation" layout): vorticity discs, FVM
box, wing, colour bar, lift and drag inset. 60 frames per second.

It reads two runs of setup.py that saved their fields every 0.08 s: `--start` (t = 0-6, END_TIME
6 with fields from t = 0) and `--run` (the developed flow, t = 48-96). Each run folder holds
setup.py, solution/ and samples/. When samples/vorticity_points.pvd exists (written by
openonda.plotting.write_vorticity_points, about 5 % of the fields' size), the script reads it
instead of the fields. The frames are the same.

From the case folder:

    python -m assets.render_wing_flow_story                      frames and video
    python -m assets.render_wing_flow_story --worker 0/3 --frames-only   (three such processes)
    python -m assets.render_wing_flow_story --video-only
    python -m assets.render_wing_flow_story --plan               the shots and their frames
    python -m assets.render_wing_flow_story --only 800 --size 960x540   one test frame

The frames go in the developed run's solution/ (--frames). Frames that exist are kept, so an interrupted run continues where it stopped.
"""
import argparse
from pathlib import Path

from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv

from openonda.plotting import (
    PRESENTATION_DIR,
    VORTICITY_POINTS,
    read_vorticity_points,
    vorticity_point_states,
    vorticity_points,
    write_presentation_video,
)

from assets import render_wing_flow_animation as anim

STORY = PRESENTATION_DIR / "wing_flow_story.mp4"
START_RUN = anim.SOLUTION_DIR / "render_t0_6"
DEVELOPED_RUN = anim.SOLUTION_DIR / "render_t48_96"
FRAMES = DEVELOPED_RUN / "solution" / "story_frames"  # beside the fields, out of the synced data
FPS = 60
TRAILING_EDGE = np.array([0.432, -0.066, 0.0])  # [m], of naca4412_wing.stl (10 deg)
UP = np.array([0.0, 1.0, 0.0])  # lift up, as in the tutorial's view


def view(toward, focal, distance, angle=30.0):
    """A camera key: direction toward the camera, focal point, distance, vertical view angle."""
    return dict(toward=toward, focal=focal, distance=distance, view_angle=angle)


CLOSE_START = view((0.04, 0.05, 1.0), (0.95, -0.10, 0.0), 3.0)
CLOSE_HOLD = view((0.10, 0.10, 1.0), (1.20, -0.15, 0.0), 2.7)
DOWNSTREAM = view((0.16, 0.22, 1.0), (4.2, -0.40, 0.0), 8.5)
SHED_START = view((0.05, 0.07, 1.0), (1.55, -0.25, 0.0), 4.3)
SHED_HOLD = view((0.09, 0.11, 1.0), (1.75, -0.30, 0.0), 4.0)
# The tutorial's direction and view angle (zoom 1.1), with the focal point and distance fitted
# (4 Dec 2026, 13 states of t = 48-63) so that the FVM box's left edge lies at 2 % of the half
# width from the left side and the visible wake (|omega| > 1/s, 99.9th percentile) ends, in the
# median, at 1.5 % from the right side.
WIDE = view((25.2, 22.1, 27.8), (7.163, 0.599, 0.787), 38.34, 15.0 / 1.1)

# The field is the slab |z| <= SLAB in the close shots. During the pull out, after CUT_HOLD of it,
# the slab's faces move apart to +-CUT_TOP, beyond the particle domain (|z| <= 4.8 m).
SLAB, CUT_HOLD, CUT_TOP = 0.06, 0.35, 5.0  # m; fraction of the shot; m
START_STOP = 20  # start-up state of the first stop (t = 1.6 s)
SHED_STOP = 45   # developed-flow state of the second stop
# (name, run, frames, first state, last state, playback, start view, end view, slab). Playback
# "out" eases the flow to a stop, "in" eases it from rest, "hold" keeps the first state and
# "linear" plays one state per frame. Frames None: one per state. Slab None: it grows.
SHOTS = [
    ("start", "start", 110, 0, START_STOP, "out", CLOSE_START, CLOSE_HOLD, SLAB),
    ("labels 1", "start", 240, START_STOP, START_STOP, "hold", CLOSE_HOLD, CLOSE_HOLD, SLAB),
    ("downstream", "start", 200, START_STOP, None, "in", CLOSE_HOLD, DOWNSTREAM, SLAB),
    ("fade out", "start", 24, None, None, "hold", DOWNSTREAM, DOWNSTREAM, SLAB),
    ("fade in", "run", 24, 0, 0, "hold", SHED_START, SHED_START, SLAB),
    ("shedding", "run", 130, 0, SHED_STOP, "out", SHED_START, SHED_HOLD, SLAB),
    ("labels 2", "run", 270, SHED_STOP, SHED_STOP, "hold", SHED_HOLD, SHED_HOLD, SLAB),
    ("pull out", "run", 300, SHED_STOP, SHED_STOP + 300, "in", SHED_HOLD, WIDE, None),
    ("wide", "run", None, SHED_STOP + 301, None, "linear", WIDE, WIDE, CUT_TOP),
]
# (text, target, text position as fractions of the frame from the top left). Targets are found
# per frame: the trailing edge, the starting or a shed vortex, the current C_L in the inset.
LABELS = {
    "labels 1": [("Starting vortex", "vortex", (0.62, 0.80)),
                 ("Trailing edge", "edge", (0.22, 0.20))],
    "labels 2": [("Vortices shed from the trailing edge", "vortex", (0.40, 0.14)),
                 ("cause these force fluctuations", "inset", (0.07, 0.60))],
}
SHED_RANGE = (1.2, 2.6)  # [m] downstream of the trailing edge, where the shed vortex is sought
# The inset's C_L and C_D axis: the start-up reaches C_L = 0.65.
FORCE_RANGES = {"start": (0.0, 0.8), "run": anim.FORCE_RANGE}
LABEL_IN, LABEL_OUT = (0.4, 1.2), (3.0, 3.8)  # [s] into the stop: fade in from-to, out from-to
WING_OVERLAY = 0.7  # opacity of the wing drawn over the field
WALL_GAP = 0.06  # [m], discs closer than this to the wing surface would cover it: left out
NEAR_EDGE = 0.65  # box edges nearer to the camera than this fraction of its distance: left out


def smoothstep(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def camera(key):
    toward = np.asarray(key["toward"], float)
    toward /= np.linalg.norm(toward)
    up = UP - (UP @ toward) * toward
    focal = np.asarray(key["focal"], float)
    return {"focal_point": focal, "position": focal + key["distance"] * toward,
            "view_up": up / np.linalg.norm(up), "view_angle": key["view_angle"]}


def between(a, b, e):
    """The camera key at e in [0, 1] from a to b: direction and focal point linear, distance
    geometric."""
    ta = np.asarray(a["toward"], float) / np.linalg.norm(a["toward"])
    tb = np.asarray(b["toward"], float) / np.linalg.norm(b["toward"])
    return view((1 - e) * ta + e * tb,
                (1 - e) * np.asarray(a["focal"], float) + e * np.asarray(b["focal"], float),
                a["distance"] * (b["distance"] / a["distance"]) ** e,
                (1 - e) * a["view_angle"] + e * b["view_angle"])


def plan(counts):
    """One entry per video frame: (shot, run, frame in shot, frames in shot, state, camera, slab)."""
    frames = []
    for name, run, n, first, last, playback, a, b, slab in SHOTS:
        final = counts[run] - 1
        last = final if last is None else min(last, final)
        first = last if first is None else min(first, last)
        n = n or last - first + 1
        for j in range(n):
            s = j / max(n - 1, 1)
            u = {"out": 1 - (1 - s) ** 2, "in": s * s, "linear": s, "hold": 0.0}[playback]
            state = round(first + u * (last - first))
            if slab is None:
                slab_now = SLAB + (CUT_TOP - SLAB) * smoothstep((s - CUT_HOLD) / (1 - CUT_HOLD))
            else:
                slab_now = slab
            frames.append((name, run, j, n, state, camera(between(a, b, smoothstep(s))),
                           slab_now))
    return frames


def states(run):
    """[(time, loader)] of a run folder, loader() giving the points and |omega| to draw."""
    if (run / "samples" / f"{VORTICITY_POINTS}.pvd").exists():
        return [(time, lambda path=path: read_vorticity_points(path))
                for time, path in vorticity_point_states(run / "samples")]
    solution = run / "solution"
    if not (solution / "fvm.pvd").exists():
        return []
    particles, fvm = anim.frame_files(solution / "vpm.pvd"), anim.frame_files(solution / "fvm.pvd")
    return [(time, lambda time=time: vorticity_points(pv.read(fvm[time]),
                                                      pv.read(particles[time]), anim.FVM_BOUNDS))
            for time in sorted(set(particles) & set(fvm))]


def off_wall(points, wing):
    """True for points more than WALL_GAP outside the wing."""
    low, high = np.asarray(wing.bounds)[::2], np.asarray(wing.bounds)[1::2]
    near = np.all((points >= low - 2 * WALL_GAP) & (points <= high + 2 * WALL_GAP), axis=1)
    keep = np.ones(len(points), bool)
    if near.any():
        distance = pv.PolyData(points[near]).compute_implicit_distance(wing)["implicit_distance"]
        keep[np.flatnonzero(near)] = np.asarray(distance) > WALL_GAP
    return keep


def box_edges(position, near, samples=400):
    """The FVM box's edges without their parts nearer than `near` to the camera, which would
    cross the picture as thick bars."""
    bounds = np.asarray(anim.FVM_BOUNDS).reshape(3, 2)
    corners = np.array([[x, y, z] for x in bounds[0] for y in bounds[1] for z in bounds[2]])
    points, lines = [], []
    for i, a in enumerate(corners):
        for b in corners[i + 1:]:
            if np.count_nonzero(a != b) != 1:
                continue
            edge = a + np.linspace(0, 1, samples)[:, None] * (b - a)
            run = []
            for point, far in zip(edge, np.linalg.norm(edge - position, axis=1) > near):
                if far:
                    run.append(len(points))
                    points.append(point)
                elif run:
                    lines += [[len(run), *run]] if len(run) > 1 else []
                    run = []
            lines += [[len(run), *run]] if len(run) > 1 else []
    mesh = pv.PolyData(np.array(points) if points else np.zeros((0, 3)))
    if lines:
        mesh.lines = np.concatenate(lines)
    return mesh


def shoot(plotter, cam):
    plotter.camera.position = cam["position"]
    plotter.camera.focal_point = cam["focal_point"]
    plotter.camera.up = cam["view_up"]
    plotter.camera.view_angle = cam["view_angle"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True).astype(float)


def render(plotter, points, vorticity, wing, cam, slab):
    """The scene at one camera: the discs in the slab |z| <= slab, the box, and the wing cut to
    the slab and laid over the field at WING_OVERLAY, so that it shows through the shear layers.
    Close to the field the discs grow, up to 1.5 times, or the FVM lattice shows as dots."""
    distance = np.linalg.norm(cam["position"] - cam["focal_point"])
    kept = (np.abs(points[:, 2]) <= slab) & off_wall(points, wing)
    plotter.clear()
    plotter.add_actor(anim.vorticity_discs(
        points[kept], vorticity[kept], cam["position"],
        radius=anim.DISC_RADIUS * float(np.clip(1.6 - distance / 20.0, 1.0, 1.5)),
        cut=anim.DISC_CUT, opaque=anim.DISC_OPAQUE, maximum=anim.VORTICITY_MAX,
        colormap=anim.VORTICITY_COLORMAP))
    edges = box_edges(cam["position"], NEAR_EDGE * distance)
    if edges.n_points:
        plotter.add_mesh(edges.tube(radius=0.025), color="#d9d9d9", smooth_shading=True)
    if slab < 2.5:  # the wing spans |z| <= 2.5 m
        wing = wing.clip(normal=(0, 0, 1), origin=(0, 0, slab), invert=True)
        wing = wing.clip(normal=(0, 0, -1), origin=(0, 0, -slab), invert=True)
    if wing.n_points:
        plotter.add_mesh(wing, color="#9c9c9c", smooth_shading=True, specular=0.3)
    image = shoot(plotter, cam)
    if not wing.n_points:
        return image.astype(np.uint8)
    plotter.clear()
    plotter.add_mesh(wing, color="#9c9c9c", smooth_shading=True, specular=0.3)
    alone = shoot(plotter, cam)
    mask = (alone.max(axis=2, keepdims=True) > 8) * WING_OVERLAY
    return np.round(image * (1 - mask) + alone * mask).astype(np.uint8)


def to_pixels(point, cam, size):
    """Pixel of a point in the picture of `cam`."""
    position, focal, up = (np.asarray(cam[k], float) for k in ("position", "focal_point", "view_up"))
    forward = (focal - position) / np.linalg.norm(focal - position)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    d = np.asarray(point, float) - position
    t = np.tan(np.radians(cam["view_angle"]) / 2)
    x = (d @ right) / ((d @ forward) * t * size[0] / size[1])
    y = (d @ up) / ((d @ forward) * t)
    return np.array([(x + 1) / 2 * size[0], (1 - y) / 2 * size[1]])


def vortex_centre(points, vorticity, x_range):
    """|omega|-weighted centre within 0.25 m of the strongest point in |z| < 0.1 m and x_range:
    one vortex, not the mean of the two rows."""
    inside = ((np.abs(points[:, 2]) < 0.1) & (points[:, 0] > x_range[0])
              & (points[:, 0] < x_range[1]))
    p, w = points[inside], vorticity[inside]
    near = np.linalg.norm(p - p[w.argmax()], axis=1) < 0.25
    return (p[near] * w[near, None]).sum(0) / w[near].sum()


def starting_vortex(points, vorticity):
    """|omega|-weighted centre of the vorticity above 1/s in |z| < 0.1 m within 0.5 m of the
    downstream end of the wake: the starting vortex, ahead of the shear layer."""
    strong = ((np.abs(points[:, 2]) < 0.1) & (vorticity > 1.0)
              & (points[:, 0] > TRAILING_EDGE[0] + 0.3))
    p, w = points[strong], vorticity[strong]
    tip = p[:, 0] > p[:, 0].max() - 0.5
    return (p[tip] * w[tip, None]).sum(0) / w[tip].sum()


def inset_point(time, forces, layout):
    """Pixel of the current C_L marker in the force inset of anim.compose."""
    x0, y0, width, height = layout["inset"]
    times = forces["time"].to_numpy()
    lift = np.clip(np.interp(time, times, forces["lift_coefficient"].to_numpy()), *anim.FORCE_RANGE)
    x = x0 + width * (time - times[0]) / (times[-1] - times[0])
    y = y0 + height * (lift - anim.FORCE_RANGE[0]) / np.ptp(anim.FORCE_RANGE)
    return np.array([x * layout["size"][0], (1 - y) * layout["size"][1]])


FONT = font_manager.findfont(font_manager.FontProperties(family=anim.GALLERY_STYLE["font.family"]))


def draw_labels(frame, labels, alpha):
    """Lay white text on a dark box, with an arrow to its target, over the frame at opacity
    alpha."""
    if alpha <= 0:
        return frame
    size = frame.size
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    font = ImageFont.truetype(FONT, int(0.034 * size[1]))
    white = (255, 255, 255, 255)
    pad = 0.012 * size[1]
    for text, target, (fx, fy) in labels:
        at = (fx * size[0], fy * size[1])
        box = np.asarray(pen.textbbox(at, text, font=font, anchor="lm"), float)
        pen.rounded_rectangle(tuple(box + [-pad, -pad, pad, pad]), radius=pad, fill=(0, 0, 0, 150))
        pen.text(at, text, font=font, anchor="lm", fill=white)
        # From the edge of the text box toward the target, stopping short of it.
        centre, half = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2 + pad
        d = target - centre
        start = centre + 1.05 * d / max(abs(d[0]) / half[0], abs(d[1]) / half[1])
        unit = (target - start) / np.linalg.norm(target - start)
        end = target - unit * 0.018 * size[1]
        pen.line([tuple(start), tuple(end)], fill=white, width=max(2, int(0.003 * size[1])))
        head, normal = 0.02 * size[1], np.array([-unit[1], unit[0]])
        pen.polygon([tuple(end + 0.3 * head * unit), tuple(end - head * unit + 0.5 * head * normal),
                     tuple(end - head * unit - 0.5 * head * normal)], fill=white)
    layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    return Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")


def label_alpha(j):
    seconds = j / FPS
    rise = smoothstep((seconds - LABEL_IN[0]) / (LABEL_IN[1] - LABEL_IN[0]))
    fall = 1 - smoothstep((seconds - LABEL_OUT[0]) / (LABEL_OUT[1] - LABEL_OUT[0]))
    return min(rise, fall)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=Path, default=START_RUN, help="run folder, t = 0-6")
    parser.add_argument("--run", type=Path, default=DEVELOPED_RUN, help="run folder, developed")
    parser.add_argument("--frames", type=Path, default=FRAMES)
    parser.add_argument("--output", type=Path, default=STORY)
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--worker", default="0/1", help="k/n: every n-th frame from the k-th")
    parser.add_argument("--only", type=int, help="this video frame only")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--frames-only", action="store_true")
    parser.add_argument("--video-only", action="store_true")
    args = parser.parse_args()

    found = {"start": states(args.start), "run": states(args.run)}
    frames = plan({run: max(len(found[run]), 1) for run in found})
    if args.plan:
        first = 0
        for name, *_ in SHOTS:
            shot = [f for f in frames if f[0] == name]
            used = sorted({f[4] for f in shot})
            print(f"{name:11s} frames {first:5d}-{first + len(shot) - 1:5d} "
                  f"({len(shot) / FPS:5.2f} s), states {used[0]}-{used[-1]}")
            first += len(shot)
        print(f"{len(frames)} frames, {len(frames) / FPS:.1f} s; states: "
              f"start {len(found['start'])}, run {len(found['run'])}")
        return

    args.frames.mkdir(parents=True, exist_ok=True)
    if not args.video_only:
        size = tuple(int(v) for v in args.size.split("x"))
        layout = dict(anim.FORMATS["presentation"], size=size)
        forces = {run: pd.read_csv(folder / "samples" / "forces_history.csv")
                  .drop_duplicates("time", keep="last").sort_values("time")
                  for run, folder in (("start", args.start), ("run", args.run))}
        wing = pv.read(anim.WING)
        rank, workers = (int(v) for v in args.worker.split("/"))
        picks = [args.only] if args.only is not None else range(rank, len(frames), workers)
        plotter = pv.Plotter(off_screen=True, window_size=list(size))
        plotter.set_background("black")
        plotter.enable_anti_aliasing("fxaa")
        loaded = (None, None)
        for k in picks:
            path = args.frames / f"frame_{k:05d}.png"
            if path.exists() and args.only is None:
                continue
            name, run, j, n, state, cam, slab = frames[k]
            time, load = found[run][state]
            anim.FORCE_RANGE = FORCE_RANGES[run]  # read by anim.compose
            if loaded[0] != (run, state):
                loaded = ((run, state), load())
            points, vorticity = loaded[1]
            frame = anim.compose(render(plotter, points, vorticity, wing, cam, slab), time,
                                 forces[run], layout)
            if name in LABELS:
                if run == "start":
                    vortex = starting_vortex(points, vorticity)
                else:
                    vortex = vortex_centre(points, vorticity, TRAILING_EDGE[0] + np.asarray(SHED_RANGE))
                targets = {"edge": to_pixels(TRAILING_EDGE, cam, size),
                           "vortex": to_pixels(vortex, cam, size),
                           "inset": inset_point(time, forces[run], layout)}
                frame = draw_labels(frame, [(text, targets[target], at)
                                            for text, target, at in LABELS[name]], label_alpha(j))
            if name == "fade out":
                frame = Image.fromarray((np.asarray(frame) * (1 - smoothstep((j + 1) / n)))
                                        .astype(np.uint8))
            elif name == "fade in":
                frame = Image.fromarray((np.asarray(frame) * smoothstep(j / n)).astype(np.uint8))
            frame.save(path)
            print(f"  frame {k} {name}, t = {time:.2f}", flush=True)
        plotter.close()

    if not args.frames_only and args.only is None:
        pngs = sorted(args.frames.glob("frame_*.png"))
        write_presentation_video(pngs, args.output, FPS, frame_dir=args.frames)
        print(f"  Saved: {args.output} from {len(pngs)} frames in {args.frames}")


if __name__ == "__main__":
    main()
