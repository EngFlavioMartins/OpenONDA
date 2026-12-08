"""Presentation video of the wing that tells the flow's story (docs/assets/presentation/wing_flow_story.mp4).

1. The impulsive start plays while the camera moves in on the trailing edge. The flow slows to a
   stop, and the labels "Starting vortex" and "Trailing edge" fade in with arrows, then out.
2. The flow restarts and the camera follows the starting vortex downstream.
3. Fade through black to the developed flow near the trailing edge. The camera moves back until
   the FVM box fills the view, and a slice of the FVM velocity on the mid-span plane fades in:
   "Near-body flow captured via conventional FVM" (t = 70-90 s).
4. The camera pulls out to a wide view and the flow slows to a stop. The trailing edge lights up,
   labels point at it and at the periodic shedding, and a box on the lift and drag inset opens
   into a large plot of their last oscillations, then closes. The flow plays to the last state.

The scene is that of render_wing_flow_animation.py ("presentation" layout): vorticity discs, FVM
box, wing, colour bar, lift and drag inset, all text at one size. Every disc is as wide as the
spacing of the points around it, and never narrower than DISC_PIXELS on the screen: sharp near
the wing, where the FVM cells are small, and filled in the far views. 60 frames per second.

It reads two runs of setup.py that saved their fields every 0.08 s: `--start` (t = 0-6, END_TIME
6 with fields from t = 0) and `--run` (the developed flow, t = 48-96). Each run folder holds
setup.py, solution/ and samples/. When samples/vorticity_points.pvd exists (written by
openonda.plotting.write_vorticity_points, about 5 % of the fields' size), the script reads it
instead of the fields. The frames are the same. The velocity slice is cut from the developed
run's FVM fields (solution/fvm.pvd).

From the case folder:

    python -m assets.render_wing_flow_story                      frames and video
    python -m assets.render_wing_flow_story --worker 0/3 --frames-only   (three such processes)
    python -m assets.render_wing_flow_story --video-only
    python -m assets.render_wing_flow_story --plan               the shots and their frames
    python -m assets.render_wing_flow_story --only 800 --size 960x540   one test frame

The frames go in the developed run's solution/ (--frames). Frames that exist are kept, so an
interrupted run continues where it stopped.
"""
import argparse
from pathlib import Path

from matplotlib import font_manager
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv
from scipy.spatial import cKDTree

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
FRAMES = DEVELOPED_RUN / "solution" / "story_frames_remake"  # beside the fields, off the synced data
FPS = 60
TRAILING_EDGE = np.array([0.432, -0.066, 0.0])  # [m], of naca4412_wing.stl (10 deg)
SPAN = 2.5  # [m], half span of the wing
UP = np.array([0.0, 1.0, 0.0])  # lift up, as in the tutorial's view


def view(toward, focal, distance, angle=30.0):
    """A camera key: direction toward the camera, focal point, distance, vertical view angle."""
    return dict(toward=toward, focal=focal, distance=distance, view_angle=angle)


# Oblique views from above the suction side and downstream, as the tutorial's, closer in. The
# narrow view angle (a long lens from farther away) keeps the discs near the camera from growing
# much larger than those at the focal point.
LENS = 18.0  # [deg]
APPROACH = view((0.40, 0.45, 1.0), (1.6, -0.10, 0.0), 18.0, LENS)
CLOSE_HOLD = view((0.32, 0.38, 1.0), (1.50, -0.20, 0.0), 10.5, LENS)
DOWNSTREAM = view((0.35, 0.42, 1.0), (3.8, -0.35, 0.0), 16.0, LENS)
DEVELOPED = view((0.40, 0.50, 1.0), (1.80, -0.20, 0.0), 12.0, LENS)
BOX = view((0.50, 0.50, 1.0), (1.60, -0.10, 0.0), 20.5, LENS)
BOX_DRIFT = view((0.53, 0.50, 1.0), (1.90, -0.10, 0.0), 22.0, LENS)
# The tutorial's direction and view angle (zoom 1.1), with the focal point and distance fitted
# (4 Dec 2026, 13 states of t = 48-63) so that the FVM box's left edge lies at 2 % of the half
# width from the left side and the visible wake (|omega| > 1/s, 99.9th percentile) ends, in the
# median, at 1.5 % from the right side.
WIDE = view((25.2, 22.1, 27.8), (7.163, 0.599, 0.787), 38.34, 15.0 / 1.1)

START_STOP = 20   # start-up state of the first stop (t = 1.6 s)
SLICE = (275, 525)  # developed-flow states (t = 70.08-90.08 s) with the FVM velocity slice
PAUSE = 575       # developed-flow state of the second stop (t = 94.08 s)
# (name, run, frames, first state, last state, playback, start view, end view). Playback "out"
# eases the flow to a stop, "in" eases it from rest, "hold" keeps the first state and "linear"
# plays one state per frame. Frames None: one per state. Last state None: the run's last.
SHOTS = [
    ("start", "start", 270, 0, START_STOP, "out", APPROACH, CLOSE_HOLD),
    ("labels 1", "start", 240, START_STOP, START_STOP, "hold", CLOSE_HOLD, CLOSE_HOLD),
    ("downstream", "start", 200, START_STOP, None, "in", CLOSE_HOLD, DOWNSTREAM),
    ("fade out", "start", 24, None, None, "hold", DOWNSTREAM, DOWNSTREAM),
    ("fade in", "run", 24, 0, 0, "hold", DEVELOPED, DEVELOPED),
    ("developed", "run", None, 0, SLICE[0] - 1, "linear", DEVELOPED, BOX),
    ("fvm", "run", None, SLICE[0], SLICE[1], "linear", BOX, BOX_DRIFT),
    ("pull out", "run", 200, SLICE[1] + 1, PAUSE, "out", BOX_DRIFT, WIDE),
    ("shedding", "run", 420, PAUSE, PAUSE, "hold", WIDE, WIDE),
    ("restart", "run", 50, PAUSE, None, "in", WIDE, WIDE),
]
# (text, target, text position as fractions of the frame from the top left). Targets are found
# per frame: the trailing edge, the starting or a shed vortex.
LABELS = {
    "labels 1": [("Starting vortex", "vortex", (0.60, 0.78)),
                 ("Trailing edge", "edge", (0.20, 0.22))],
    "shedding": [("Trailing edge", "edge", (0.08, 0.30)),
                 ("Periodic vortex shedding", "vortex", (0.58, 0.90))],
}
SHED_RANGE = (2.5, 4.0)  # [m] downstream of the trailing edge, where the shed vortex is sought
# The inset's C_L and C_D axis: the start-up reaches C_L = 0.65.
FORCE_RANGES = {"start": (0.0, 0.8), "run": anim.FORCE_RANGE}
LABEL_IN, LABEL_OUT = (0.4, 1.2), (3.0, 3.8)  # [s] into a stop: fade in from-to, out from-to
# The second stop: [s] into it. The trailing edge lights up and the labels show over HIGHLIGHT;
# the box appears around the last ZOOM_SPAN of the inset, opens into ZOOM_PANEL over ZOOM_OPEN,
# stays, closes over ZOOM_CLOSE and fades.
HIGHLIGHT_IN, HIGHLIGHT_OUT = (0.3, 1.0), (6.0, 6.8)
ZOOM_BOX, ZOOM_OPEN, ZOOM_CLOSE = (1.2, 1.6), (1.8, 2.8), (5.0, 6.0)
ZOOM_SPAN = 6.0  # [s] of force history in the box: four shedding periods
ZOOM_PANEL = (0.45, 0.56, 0.42, 0.34)  # left, bottom, width, height as fractions of the frame
ZOOM_TITLE = "cause these force fluctuations"
EDGE_COLOUR = "#ffd166"
WING_OVERLAY = 0.7  # opacity of the wing drawn over the field
WALL_GAP = 0.06  # [m], discs closer than this to the wing surface would cover it: left out
NEAR_EDGE = 0.65  # box edges nearer to the camera than this fraction of its distance: left out
# Discs: radius DISC_SPACING times the distance to the nearest point, at least DISC_PIXELS on the
# screen; their edges fade over the outer DISC_EDGE of the radius.
DISC_SPACING, DISC_PIXELS, DISC_EDGE = 0.8, 2.2, 0.3
# FVM velocity on the mid-span plane, faded in and out over SLICE_FADE [s] of its shot.
SPEED_MAX, SPEED_COLORMAP, SLICE_OPACITY, SLICE_FADE = 1.4, "inferno", 0.85, 0.7
SLICE_TEXT = "Near-body flow captured via conventional FVM"
BAR = (0.925, 0.58, 0.016, 0.27)  # the vorticity scale of anim.FORMATS["presentation"]
SPEED_BAR = (0.925, 0.17, 0.016, 0.27)
FONT_POINTS = anim.GALLERY_STYLE["font.size"] * anim.FORMATS["presentation"]["text"]  # all text
DISC_SHADER = (
    "//VTK::Color::Impl\n"
    "float dist = dot(offsetVCVSOutput.xy, offsetVCVSOutput.xy);\n"
    "if (dist > 1.0) { discard; }\n"
    f"opacity = opacity * (1.0 - smoothstep({(1 - DISC_EDGE) ** 2:.4f}, 1.0, dist));\n"
)


def smoothstep(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def ramp(seconds, rise, fall):
    """0 before rise, 1 between rise and fall, 0 after fall, smooth in between."""
    return min(smoothstep((seconds - rise[0]) / (rise[1] - rise[0])),
               1 - smoothstep((seconds - fall[0]) / (fall[1] - fall[0])))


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
    """One entry per video frame: (shot, run, frame in shot, frames in shot, state, camera)."""
    frames = []
    for name, run, n, first, last, playback, a, b in SHOTS:
        final = counts[run] - 1
        last = final if last is None else min(last, final)
        first = last if first is None else min(first, last)
        n = n or last - first + 1
        for j in range(n):
            s = j / max(n - 1, 1)
            # "out" slows down to the stop over the whole shot, so that the last states before it
            # take several frames each.
            u = {"out": 1 - (1 - s) ** 3, "in": s * s, "linear": s, "hold": 0.0}[playback]
            state = round(first + u * (last - first))
            frames.append((name, run, j, n, state, camera(between(a, b, smoothstep(s)))))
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


def prepare(points, vorticity, wing):
    """The points drawn (above the colour scale's cut, off the wall), their |omega| and the
    distance from each to its nearest neighbour."""
    drawn = vorticity > anim.DISC_CUT
    points, vorticity = points[drawn], vorticity[drawn]
    kept = off_wall(points, wing)
    points, vorticity = points[kept], vorticity[kept]
    spacing = cKDTree(points).query(points, k=2)[0][:, 1] if len(points) > 1 else np.ones(1)
    return points, vorticity, np.minimum(spacing, 0.04)


def discs(points, vorticity, spacing, cam, height, reveal=0.0):
    """vorticity discs (openonda.plotting.vorticity_discs) with a radius per disc: DISC_SPACING
    of its spacing, and at least DISC_PIXELS on a picture `height` pixels tall. The discs in the
    FVM box on the camera's side (z > 0) of the mid-span plane fade by `reveal`, so that the
    velocity slice on that plane shows."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    distance = np.linalg.norm(points - cam["position"], axis=1)
    order = np.argsort(-distance)
    points, vorticity, spacing, distance = (a[order] for a in (points, vorticity, spacing, distance))
    pixel = 2 * distance * np.tan(np.radians(cam["view_angle"]) / 2) / height  # [m] per pixel
    radius = np.maximum(DISC_SPACING * spacing, DISC_PIXELS * pixel)

    steps, maximum, cut, opaque = 16, anim.VORTICITY_MAX, anim.DISC_CUT, anim.DISC_OPAQUE
    step = np.clip(np.floor(vorticity / maximum * steps), 0, steps - 1)
    rgba = np.empty((len(vorticity), 4), dtype=np.uint8)
    rgba[:, :3] = np.round(anim.VORTICITY_COLORMAP((step + 0.5) / steps)[:, :3] * 255)
    alpha = np.clip((vorticity - cut) / (opaque - cut), 0.0, 1.0)
    if reveal > 0:
        bounds = np.asarray(anim.FVM_BOUNDS)
        front = np.all((points > bounds[::2]) & (points < bounds[1::2]), axis=1) & (points[:, 2] > 0)
        alpha[front] *= 1 - reveal
    rgba[:, 3] = np.round(alpha * 255)
    vertices = vtk.vtkPoints()
    vertices.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    data = vtk.vtkPolyData()
    data.SetPoints(vertices)
    colours = numpy_to_vtk(rgba, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    colours.SetName("rgba")
    data.GetPointData().SetScalars(colours)
    scale = numpy_to_vtk(np.ascontiguousarray(radius), deep=True)
    scale.SetName("radius")
    data.GetPointData().AddArray(scale)

    mapper = vtk.vtkPointGaussianMapper()
    mapper.SetInputData(data)
    mapper.SetScaleArray("radius")
    mapper.SetScaleFactor(1.0)
    mapper.SetColorModeToDirectScalars()
    mapper.SetScalarModeToUsePointData()
    mapper.EmissiveOff()
    mapper.SetSplatShaderCode(DISC_SHADER)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.ForceTranslucentOn()
    return actor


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


def speed_slice(fvm_file):
    """|u| of the FVM fields on the mid-span plane z = 0, on the mesh points."""
    plane = pv.read(fvm_file).slice(normal="z", origin=(0.0, 0.0, 0.0)).cell_data_to_point_data()
    plane["speed"] = np.linalg.norm(np.asarray(plane["velocity"]), axis=1)
    return plane


def shoot(plotter, cam):
    plotter.camera.position = cam["position"]
    plotter.camera.focal_point = cam["focal_point"]
    plotter.camera.up = cam["view_up"]
    plotter.camera.view_angle = cam["view_angle"]
    plotter.reset_camera_clipping_range()
    plotter.render()
    return plotter.screenshot(return_img=True).astype(float)


def render(plotter, drawn, wing, cam, plane=None, plane_alpha=0.0, edge_alpha=0.0):
    """The scene at one camera: the discs, the box, the velocity slice at plane_alpha, and the
    wing laid over the field at WING_OVERLAY, so that it shows through the shear layers; its
    trailing edge in EDGE_COLOUR at edge_alpha."""
    height = plotter.window_size[1]
    distance = np.linalg.norm(cam["position"] - cam["focal_point"])
    plotter.clear()
    plotter.add_actor(discs(*drawn, cam, height, reveal=plane_alpha))
    edges = box_edges(cam["position"], NEAR_EDGE * distance)
    if edges.n_points:
        plotter.add_mesh(edges.tube(radius=0.025), color="#d9d9d9", smooth_shading=True)
    if plane is not None and plane_alpha > 0:
        plotter.add_mesh(plane, scalars="speed", cmap=SPEED_COLORMAP, clim=(0.0, SPEED_MAX),
                         opacity=SLICE_OPACITY * plane_alpha, show_scalar_bar=False)
    plotter.add_mesh(wing, color="#9c9c9c", smooth_shading=True, specular=0.3)
    image = shoot(plotter, cam)
    plotter.clear()
    plotter.add_mesh(wing, color="#9c9c9c", smooth_shading=True, specular=0.3)
    alone = shoot(plotter, cam)
    mask = (alone.max(axis=2, keepdims=True) > 8) * WING_OVERLAY
    image = image * (1 - mask) + alone * mask
    if edge_alpha > 0:
        plotter.clear()
        line = pv.Line(TRAILING_EDGE - [0, 0, SPAN], TRAILING_EDGE + [0, 0, SPAN])
        radius = max(0.02, 3.0 * 2 * distance * np.tan(np.radians(cam["view_angle"]) / 2) / height)
        plotter.add_mesh(line.tube(radius=radius), color=EDGE_COLOUR, ambient=0.6)
        lit = shoot(plotter, cam)
        mask = (lit.max(axis=2, keepdims=True) > 8) * edge_alpha
        image = image * (1 - mask) + lit * mask
    return np.round(image).astype(np.uint8)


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
    """|omega|-weighted centre within 0.25 m of the strongest point in |z| < 0.3 m and x_range:
    one vortex, not the mean of the two rows."""
    inside = ((np.abs(points[:, 2]) < 0.3) & (points[:, 0] > x_range[0])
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


FONT = font_manager.findfont(font_manager.FontProperties(family=anim.GALLERY_STYLE["font.family"]))


def font_pixels(size):
    """FONT_POINTS in pixels: the frames of anim.compose are 5 inches tall."""
    return FONT_POINTS * size[1] / 5.0 / 72.0


def text_box(pen, at, text, font, pad, anchor="lm"):
    box = np.asarray(pen.textbbox(at, text, font=font, anchor=anchor), float)
    pen.rounded_rectangle(tuple(box + [-pad, -pad, pad, pad]), radius=pad, fill=(0, 0, 0, 150))
    pen.text(at, text, font=font, anchor=anchor, fill=(255, 255, 255, 255))
    return box


def blend(frame, layer, alpha):
    layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    return Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")


def draw_labels(frame, labels, alpha):
    """Lay white text on a dark box, with an arrow to its target, over the frame at opacity
    alpha."""
    if alpha <= 0:
        return frame
    size = frame.size
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    font = ImageFont.truetype(FONT, round(font_pixels(size)))
    white = (255, 255, 255, 255)
    pad = 0.012 * size[1]
    for text, target, (fx, fy) in labels:
        box = text_box(pen, (fx * size[0], fy * size[1]), text, font, pad)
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
    return blend(frame, layer, alpha)


def figure_rc():
    return {**anim.GALLERY_STYLE, "font.size": FONT_POINTS}


def render_figure(figure):
    figure.canvas.draw()
    image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba()).copy())
    plt.close(figure)
    return image


def speed_bar(size):
    """The |u| scale, laid out as the vorticity scale of anim.compose, on a transparent frame."""
    with plt.rc_context(figure_rc()):
        figure = plt.figure(figsize=(5.0 * size[0] / size[1], 5.0), dpi=size[1] / 5.0)
        figure.patch.set_alpha(0.0)
        bar = figure.add_axes(SPEED_BAR)
        figure.colorbar(plt.cm.ScalarMappable(Normalize(0.0, SPEED_MAX), SPEED_COLORMAP),
                        cax=bar, ticks=(0.0, SPEED_MAX))
        bar.set_yticklabels(["0", f"{SPEED_MAX:g}"], fontsize=FONT_POINTS)
        bar.tick_params(direction="out", length=10 * anim.FORMATS["presentation"]["text"],
                        width=1.5)
        bar.set_title(r"$|u|$ [m/s]", fontsize=FONT_POINTS, pad=FONT_POINTS * 28 / 30, x=0.2)
        return render_figure(figure)


def draw_slice_text(frame, alpha, bar):
    if alpha <= 0:
        return frame
    size = frame.size
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    font = ImageFont.truetype(FONT, round(font_pixels(size)))
    text_box(pen, (0.5 * size[0], 0.08 * size[1]), SLICE_TEXT, font, 0.012 * size[1], anchor="mm")
    layer = Image.alpha_composite(layer, bar)
    return blend(frame, layer, alpha)


def inset_pixels(travel, value, travel_range, layout):
    """Pixel of (t U/c, C) in the force inset of anim.compose."""
    x0, y0, width, height = layout["inset"]
    x = x0 + width * (travel - travel_range[0]) / (travel_range[1] - travel_range[0])
    y = y0 + height * (value - anim.FORCE_RANGE[0]) / np.ptp(anim.FORCE_RANGE)
    return np.array([x * layout["size"][0], (1 - y) * layout["size"][1]])


def zoom_window(time, forces):
    """The force history of the last ZOOM_SPAN before `time`, in t U/c."""
    times = forces["time"].to_numpy()
    inside = (times > time - ZOOM_SPAN) & (times <= time + 1e-9)
    travel = times * anim.FREESTREAM_SPEED / anim.CHORD
    return travel[inside], forces["lift_coefficient"].to_numpy()[inside], \
        forces["drag_coefficient"].to_numpy()[inside], (travel[0], travel[-1])


def zoom_panel(time, forces, size):
    """The large plot of the zoom box: C_L and C_D over the last ZOOM_SPAN, each on its own
    axis, on a dark panel ZOOM_PANEL of a frame of `size`."""
    travel, lift, drag, _ = zoom_window(time, forces)
    width, height = ZOOM_PANEL[2] * size[0], ZOOM_PANEL[3] * size[1]
    with plt.rc_context(figure_rc()):
        dpi = size[1] / 5.0
        figure = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        figure.patch.set_facecolor((0.0, 0.0, 0.0, 0.82))
        for k, (values, colour, label) in enumerate(((lift, anim.LIFT_COLOUR, "$C_L$"),
                                                     (drag, anim.DRAG_COLOUR, "$C_D$"))):
            axis = figure.add_axes((0.17, 0.60 - 0.42 * k, 0.70, 0.32))
            axis.set_facecolor("none")
            axis.plot(travel, values, color=colour, linewidth=2.5)
            axis.plot(travel[-1], values[-1], "o", color=colour, markeredgecolor="white",
                      markersize=8 * anim.FORMATS["presentation"]["text"] ** 0.5)
            low, high = values.min(), values.max()
            axis.set_ylim(low - 0.15 * (high - low), high + 0.15 * (high - low))
            axis.set_xlim(travel[0], travel[-1])
            axis.locator_params(axis="y", nbins=3)
            axis.annotate(label, (1.0, 0.5), xycoords="axes fraction", xytext=(10, 0),
                          textcoords="offset points", va="center", color=colour)
            axis.spines[["top", "right"]].set_visible(False)
            if k == 0:
                axis.set_xticklabels([])
                axis.set_title(ZOOM_TITLE, pad=12)
            else:
                axis.set_xlabel(r"$t\,U_\infty/c$")
        panel = render_figure(figure)
    ImageDraw.Draw(panel).rectangle((0, 0, panel.size[0] - 1, panel.size[1] - 1),
                                    outline=(255, 255, 255, 255), width=2)
    return panel


def draw_zoom(frame, seconds, time, forces, layout, panel):
    """The box around the last ZOOM_SPAN of the inset, its opening into `panel` and its closing,
    `seconds` into the stop."""
    box_alpha = ramp(seconds, ZOOM_BOX, (ZOOM_CLOSE[1], ZOOM_CLOSE[1] + 0.4))
    if box_alpha <= 0:
        return frame
    size = frame.size
    travel, lift, drag, travel_range = zoom_window(time, forces)
    values = np.concatenate([lift, drag])
    a = inset_pixels(travel[0], values.max(), travel_range, layout)
    b = inset_pixels(travel[-1], values.min(), travel_range, layout)
    pad = 0.006 * size[1]
    small = np.array([a[0] - pad, a[1] - pad, b[0] + pad, b[1] + pad])
    large = np.array([ZOOM_PANEL[0] * size[0], (1 - ZOOM_PANEL[1] - ZOOM_PANEL[3]) * size[1],
                      (ZOOM_PANEL[0] + ZOOM_PANEL[2]) * size[0], (1 - ZOOM_PANEL[1]) * size[1]])
    open_ = smoothstep((seconds - ZOOM_OPEN[0]) / (ZOOM_OPEN[1] - ZOOM_OPEN[0])) \
        - smoothstep((seconds - ZOOM_CLOSE[0]) / (ZOOM_CLOSE[1] - ZOOM_CLOSE[0]))
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    white = (255, 255, 255, 255)
    width = max(2, int(0.003 * size[1]))
    pen.rectangle(tuple(small), outline=white, width=width)
    if open_ > 0.002:
        now = small + smoothstep(open_) * (large - small)
        for corner in ((0, 1), (2, 1), (0, 3), (2, 3)):
            pen.line([(small[corner[0]], small[corner[1]]), (now[corner[0]], now[corner[1]])],
                     fill=(255, 255, 255, 140), width=max(1, width // 2))
        shape = (max(2, round(now[2] - now[0])), max(2, round(now[3] - now[1])))
        layer.alpha_composite(panel.resize(shape, Image.LANCZOS),
                              (round(now[0]), round(now[1])))
    return blend(frame, layer, box_alpha)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=Path, default=START_RUN, help="run folder, t = 0-6")
    parser.add_argument("--run", type=Path, default=DEVELOPED_RUN, help="run folder, developed")
    parser.add_argument("--frames", type=Path, default=FRAMES)
    parser.add_argument("--output", type=Path, default=STORY)
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--worker", default="0/1", help="k/n: every n-th frame from the k-th")
    parser.add_argument("--only", type=int, nargs="+", help="these video frames only")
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
        layout = dict(anim.FORMATS["presentation"], size=size, bar_font=FONT_POINTS)
        forces = {run: pd.read_csv(folder / "samples" / "forces_history.csv")
                  .drop_duplicates("time", keep="last").sort_values("time")
                  for run, folder in (("start", args.start), ("run", args.run))}
        fields = anim.frame_files(args.run / "solution" / "fvm.pvd")
        wing = pv.read(anim.WING)
        rank, workers = (int(v) for v in args.worker.split("/"))
        picks = args.only if args.only is not None else range(rank, len(frames), workers)
        plotter = pv.Plotter(off_screen=True, window_size=list(size))
        plotter.set_background("black")
        plotter.enable_anti_aliasing("fxaa")
        loaded, bar, panel = (None, None), None, None
        for k in picks:
            path = args.frames / f"frame_{k:05d}.png"
            if path.exists() and args.only is None:
                continue
            name, run, j, n, state, cam = frames[k]
            seconds = j / FPS
            time, load = found[run][state]
            anim.FORCE_RANGE = FORCE_RANGES[run]  # read by anim.compose
            if loaded[0] != (run, state):
                points, vorticity = load()
                loaded = ((run, state), (points, vorticity, prepare(points, vorticity, wing)))
            points, vorticity, drawn = loaded[1]
            plane, plane_alpha = None, 0.0
            if name == "fvm":
                plane_alpha = ramp(seconds, (0.0, SLICE_FADE), (n / FPS - SLICE_FADE, n / FPS))
                field = min(fields, key=lambda t: abs(t - time))
                plane = speed_slice(fields[field]) if plane_alpha > 0 else None
            edge_alpha = ramp(seconds, HIGHLIGHT_IN, HIGHLIGHT_OUT) if name == "shedding" else 0.0
            image = render(plotter, drawn, wing, cam, plane, plane_alpha, edge_alpha)
            frame = anim.compose(image, time, forces[run], layout)
            if name == "fvm":
                bar = bar or speed_bar(size)
                frame = draw_slice_text(frame, plane_alpha, bar)
            if name in LABELS:
                if run == "start":
                    vortex = starting_vortex(points, vorticity)
                else:
                    vortex = vortex_centre(points, vorticity, TRAILING_EDGE[0] + np.asarray(SHED_RANGE))
                targets = {"edge": to_pixels(TRAILING_EDGE, cam, size),
                           "vortex": to_pixels(vortex, cam, size)}
                alpha = ramp(seconds, LABEL_IN, LABEL_OUT) if name == "labels 1" else edge_alpha
                frame = draw_labels(frame, [(text, targets[target], at)
                                            for text, target, at in LABELS[name]], alpha)
            if name == "shedding":
                panel = panel or zoom_panel(time, forces[run], size)
                frame = draw_zoom(frame, seconds, time, forces[run], layout, panel)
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
