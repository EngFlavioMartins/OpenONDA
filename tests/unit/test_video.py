"""Point files and videos of the tutorial animations."""

from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
import pyvista as pv

from openonda import plotting, video
from openonda.core.vtk_output import write_collection


def _write_run(folder: Path, times):
    """Write an FVM box of eight cells and three particles, two of them outside the box."""
    cells = pv.ImageData(dimensions=(3, 3, 3), spacing=(0.5, 0.5, 0.5)).cast_to_unstructured_grid()
    cells.cell_data["vorticity"] = np.outer(np.arange(8.0), (1.0, 0.0, 0.0))
    particles = pv.PolyData(np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5], [3.0, 0.5, 0.5]]))
    particles["vorticity"] = np.outer((9.0, 5.0, 0.5), (0.0, 1.0, 0.0))
    for name, mesh in (("fvm", cells), ("vpm", particles.cast_to_unstructured_grid())):
        entries = []
        for state, time in enumerate(times):
            path = folder / name / f"{name}_{state:06d}.vtu"
            path.parent.mkdir(parents=True, exist_ok=True)
            mesh.save(path)
            entries.append((time, f"{name}/{path.name}"))
        write_collection(folder / f"{name}.pvd", entries)


def test_vorticity_points_are_listed_when_all_workers_are_done(tmp_path):
    samples = tmp_path / "samples"
    _write_run(tmp_path / "solution", (0.0, 0.1, 0.2))
    box = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    for worker in ((0, 2), (1, 2)):
        with pytest.raises(FileNotFoundError):
            video.vorticity_point_states(samples)
        video.write_vorticity_points(tmp_path / "solution", samples, box, 1.0, worker=worker)
    states = video.vorticity_point_states(samples)
    assert [time for time, _ in states] == [0.0, 0.1, 0.2]
    points, vorticity = video.read_vorticity_points(states[1][1])
    np.testing.assert_allclose(vorticity, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 5.0])
    np.testing.assert_allclose(points[-1], [2.0, 0.5, 0.5])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
@pytest.mark.parametrize("count", [1, 3])
def test_video_is_written_from_images_and_from_files(tmp_path, count):
    frames = [Image.new("RGB", (64, 48), (40 * index, 0, 0)) for index in range(count)]
    folder = tmp_path / "frames"
    folder.mkdir()
    for index, frame in enumerate(frames):
        frame.save(folder / f"{index:03d}.png")
    video.write_presentation_video(frames, tmp_path / "a.mp4", 10, hold=0.2)
    video.write_presentation_video(frames, tmp_path / "b.mp4", 10, hold=0.2, frame_dir=folder)
    assert (tmp_path / "a.mp4").stat().st_size > 0
    assert (tmp_path / "b.mp4").stat().st_size > 0


def test_plotting_forwards_the_video_names():
    assert plotting.vorticity_discs is video.vorticity_discs
    with pytest.raises(AttributeError, match="no attribute"):
        _ = plotting.missing_name


def test_figure_check_rejects_wide_figures_and_small_text(tmp_path):
    plotting.set_publication_style(use_tex=False)
    figure, axes = plotting.validation_subplots(1)
    axes[0].plot([0.0, 1.0], [0.0, 1.0])
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    plotting.fit_y_label_margins(figure, axes)
    figure.subplots_adjust(bottom=0.25)
    text = axes[0].text(0.5, 0.2, "small", fontsize=6)
    with pytest.raises(RuntimeError, match="uses 6 pt"):
        plotting.validate_figure(figure, axes)
    text.remove()
    paths = plotting.export_figure(figure, tmp_path / "plot", figure_format="both")
    assert [path.suffix for path in paths] == [".pdf", ".png"]
    figure, axes = plotting.validation_subplots(1)
    figure.set_size_inches(8.0, 4.0)
    with pytest.raises(RuntimeError, match="figure width"):
        plotting.validate_figure(figure, axes)
