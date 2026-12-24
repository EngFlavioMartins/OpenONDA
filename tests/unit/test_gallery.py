"""Frames of the tutorial animations: the saved states, the camera, one frame and the GIF."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import pyvista as pv

from openonda import gallery
from openonda.core.vtk_output import write_collection

LAYOUT = gallery.FrameFormat(
    inset=(0.6, 0.6, 0.3, 0.3), bar=(0.1, 0.5, 0.05, 0.3), size=(160, 100), render_scale=1
)


def _write_series(folder: Path, name: str, times: list[float]) -> None:
    """Write a collection whose data sets hold as many points as their number."""
    for number, _ in enumerate(times):
        pv.PolyData(np.zeros((number + 1, 3))).save(folder / f"{name}_{number}.vtp")
    entries = [(time, f"{name}_{number}.vtp") for number, time in enumerate(times)]
    write_collection(folder / f"{name}.pvd", entries)


def test_a_state_counts_when_every_collection_holds_it(tmp_path):
    _write_series(tmp_path, "vpm", [0.0, 0.1, 0.2, 0.3])
    _write_series(tmp_path, "vlm", [0.1, 0.2, 0.3 + 1e-12])
    files = gallery.saved_files(tmp_path, ("vpm", "vlm"))
    assert [time for time, _ in files] == [0.1, 0.2, 0.3]
    states = list(gallery.read_states(gallery.saved_files(tmp_path, ("vpm", "vlm"), stride=2)))
    assert [[data.n_points for data in state] for _, state in states] == [[2, 1], [4, 3]]


def test_the_camera_shift_is_measured_in_the_picture():
    view = gallery.oblique_view((1.0, 2.0, 3.0), (0.0, -2.0, 0.0), 5.0, shift=(0.5, 0.25))
    np.testing.assert_allclose(view["focal_point"], (1.5, 2.0, 3.25))
    np.testing.assert_allclose(view["position"], (1.5, -3.0, 3.25))


@pytest.mark.parametrize("video", [False, True])
def test_a_frame_shows_the_particles_the_scale_and_the_curve(video):
    layout = gallery.video_format(LAYOUT.inset, LAYOUT.bar) if video else LAYOUT
    view = gallery.oblique_view((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), 10.0)
    look = gallery.ParticleLook(disc_radius=1.0, cut=0.1, opaque=0.5, point_size=30.0)
    times = np.linspace(0.0, 1.0, 11)

    def draw(plotter, _time, vorticity):
        gallery.add_vorticity(
            plotter, layout, view, np.zeros((len(vorticity), 3)), vorticity, 1.0, look
        )

    def annotate(figure, time):
        gallery.add_vorticity_scale(figure, layout, 1.0)
        inset = gallery.add_inset(figure, layout)
        gallery.trace(inset, layout, times, times**2, times <= time, gallery.GREEN)

    states = [(0.5, np.array([[0.0, 0.0, 0.9]])), (1.0, np.empty((0, 3)))]
    try:
        frames = list(gallery.render_frames(layout, view, states, draw, annotate))
    except RuntimeError as error:  # no OpenGL context on this machine
        pytest.skip(f"no off-screen rendering: {error}")
    assert [frame.size for frame in frames] == [layout.size] * 2
    centre = layout.size[0] // 2, layout.size[1] // 2
    assert max(frames[0].getpixel(centre)) > 100
    assert max(frames[1].getpixel(centre)) == 0


def test_the_last_frame_of_a_gif_may_stay_longer(tmp_path):
    frames = [Image.new("RGB", (8, 6), (40 * number, 0, 0)) for number in range(3)]
    path = tmp_path / "media" / "wake.gif"
    gallery.write_gif(frames, path, 0.05, hold=1.0)
    with Image.open(path) as gif:
        durations = []
        for number in range(gif.n_frames):
            gif.seek(number)
            durations.append(gif.info["duration"])
    assert durations == [50, 50, 1000]


@pytest.mark.parametrize("video", [False, True])
def test_a_coupled_frame_leaves_out_the_particles_in_the_box(video):
    layout = gallery.video_format(LAYOUT.inset) if video else LAYOUT
    view = gallery.oblique_view((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, view_up=(0.0, 1.0, 0.0))
    look = gallery.ParticleLook(disc_radius=0.5, cut=0.1, opaque=0.5, point_size=20.0)
    flow = pv.ImageData(dimensions=(3, 3, 3), origin=(-1.0, -1.0, -1.0)).cast_to_unstructured_grid()
    flow.cell_data["vorticity"] = np.zeros((flow.n_cells, 3))
    particles = pv.PolyData([(0.0, 0.0, 0.5), (2.0, 0.0, 0.0)])
    particles["vorticity"] = np.array([(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)])

    def draw(plotter, _time, data):
        gallery.add_coupled_vorticity(
            plotter, layout, view, *data, (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0), 1.0, look
        )

    try:
        frames = gallery.render_frames(
            layout, view, [(0.0, (flow, particles))], draw, lambda figure, time: None
        )
        frame = np.asarray(next(iter(frames))).max(axis=-1)
    except RuntimeError as error:
        pytest.skip(str(error))
    height, width = frame.shape
    middle = frame[height // 2 - 2 : height // 2 + 3]
    assert middle[:, width // 2 - 2 : width // 2 + 3].max() < 60
    right = width // 2 + round(2.0 * height / (2.0 * 10.0 * np.tan(np.radians(15.0))))
    assert middle[:, right - 2 : right + 3].max() > 150


def test_the_command_line_chooses_the_file(tmp_path):
    frames = [Image.new("RGB", (8, 6), (40 * number, 0, 0)) for number in range(3)]
    arguments = gallery.animation_arguments("").parse_args([])
    gallery.write_animation(
        frames, LAYOUT, arguments, "wake", media=tmp_path, frame_folder=tmp_path / "frames"
    )
    assert Image.open(tmp_path / "wake.gif").n_frames == 3
    assert not (tmp_path / "frames").exists()
