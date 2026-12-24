"""Overlap of the remeshing regions of several FVM domains, at rest and during a motion."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from openonda.coupler.domain_separation import (
    _separated,
    check_interval_regions_apart,
    check_remeshing_regions_apart,
    lattice_phase,
)
from openonda.coupler.frame import box_corners

SPACING = 0.1  # m
HALF_SIZE = 0.5  # m
SPEED = 1.0  # m/s


def _share_a_point(first, second):
    """Tell by linear programming whether the hulls of two sets of corners meet."""
    count = len(first) + len(second)
    equal_points = np.hstack((first.T, -second.T))
    sums = np.vstack((np.arange(count) < len(first), np.arange(count) >= len(first)))
    result = linprog(
        np.zeros(count),
        A_eq=np.vstack((equal_points, sums)),
        b_eq=[0.0, 0.0, 0.0, 1.0, 1.0],
        bounds=(0.0, None),
    )
    return result.status == 0


def test_separating_axes_agree_with_a_search_for_a_common_point():
    rng = np.random.default_rng(3)
    answers = []
    for _ in range(200):
        boxes = []
        for _ in range(2):
            half = rng.uniform(0.1, 1.0, 3)
            corners = box_corners(np.column_stack((-half, half)).ravel())
            rotation = Rotation.random(random_state=rng).as_matrix()
            boxes.append(corners @ rotation.T + rng.uniform(-1.0, 1.0, 3))
        answers.append(_separated(*boxes))
        assert answers[-1] != _share_a_point(*boxes)
    assert 0.2 < np.mean(answers) < 0.8


def _domain(name, centre, speed=0.0, *, flow_driven=False):
    """Return a stand-in for a domain with a cubic region that moves along x."""

    def sample_poses(start_time, end_time, time_step_size):
        times = np.linspace(start_time, end_time, round((end_time - start_time) / time_step_size))
        return times, [speed * time for time in times]

    return SimpleNamespace(
        name=name,
        coupler=SimpleNamespace(vpm_particle_spacing=SPACING),
        vorticity_transfer=SimpleNamespace(
            lattice=SimpleNamespace(remeshing_region_bounds=HALF_SIZE * np.array([-1.0, 1.0] * 3))
        ),
        frame=SimpleNamespace(
            moves=speed != 0.0,
            flow_driven=flow_driven,
            sample_poses=sample_poses,
            from_body=lambda points, pose: points + (centre + (pose or 0.0), 0.0, 0.0),
        ),
        interval_pose=None,
    )


def test_regions_keep_four_spacings_between_them():
    fixed = _domain("front", 0.0)
    distance = 2.0 * HALF_SIZE + 4.0 * SPACING
    check_remeshing_regions_apart((fixed, _domain("rear", distance + 0.01)), 0.0, 1.0, 0.1)
    with pytest.raises(ValueError, match=r"'front' and 'rear' come closer.* t = 0 s"):
        check_remeshing_regions_apart((fixed, _domain("rear", distance - 0.01)), 0.0, 1.0, 0.1)


def test_moving_region_is_followed_through_the_run():
    fixed = _domain("front", 0.0)
    touching_time = 0.5  # s
    distance = 2.0 * HALF_SIZE + 4.0 * SPACING + SPEED * touching_time
    moving = _domain("rear", distance, -SPEED)
    check_remeshing_regions_apart((fixed, moving), 0.0, 0.9 * touching_time, 0.01)
    with pytest.raises(ValueError, match="'rear'") as error:
        check_remeshing_regions_apart((fixed, moving), 0.0, 1.0, 0.001)
    assert float(str(error.value).split("t = ")[1].split(" s")[0]) == pytest.approx(0.5, abs=2.0e-3)


def test_flow_driven_region_is_checked_at_the_interval_end():
    fixed, driven = _domain("front", 0.0), _domain("rear", 2.0, flow_driven=True)
    check_interval_regions_apart((fixed, driven), 1.0)
    driven.interval_pose = -0.7
    with pytest.raises(ValueError, match="t = 1 s"):
        check_interval_regions_apart((fixed, driven), 1.0)
    driven.frame.flow_driven = False
    check_interval_regions_apart((fixed, driven), 1.0)


def test_shared_lattice_does_not_depend_on_the_order_of_the_domains():
    anchors = [np.array([0.2, 0.0, 0.1]), np.array([0.1, 0.5, 0.3]), np.array([0.1, 0.4, 0.9])]
    assert lattice_phase(anchors).tolist() == [0.1, 0.4, 0.9]
    assert lattice_phase(anchors[::-1]).tolist() == [0.1, 0.4, 0.9]
