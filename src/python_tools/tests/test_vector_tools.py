import numpy as np
import numpy.testing as npt
import pytest

from vector_tools import apply_rotation, compute_angle, compute_rotation


@pytest.mark.parametrize(
    "v1, v2, expected",
    [
        ([1, 0, 0], [0, 1, 0], np.pi / 2),
        ([0, 1, 0], [1, 0, 0], np.pi / 2),  # unsigned
        ([1, 0, 0], [2, 0, 0], 0.0),
        ([1, 0, 0], [-3, 0, 0], np.pi),
        ([1, 1, 0], [1, 0, 0], np.pi / 4),
    ],
)
def test_compute_angle_single(v1, v2, expected):
    npt.assert_allclose(compute_angle(v1, v2), expected, atol=1e-12)


def test_compute_angle_batch():
    v1 = np.array([[1, 0, 0], [1, 0, 0]]).T  # shape (3, 2)
    v2 = np.array([[0, 1, 0], [1, 1, 0]]).T
    npt.assert_allclose(compute_angle(v1, v2), [np.pi / 2, np.pi / 4])


@pytest.mark.parametrize(
    "v1, v2",
    [
        ([1, 0, 0], [0, 1, 0]),
        ([1, 2, 3], [-2, 0.5, 1]),
        ([1, 0, 0], [5, 0, 0]),  # parallel
        ([1, 0, 0], [-1, 0, 0]),  # anti-parallel
        ([0, 0, 1], [0, 0, -2]),  # anti-parallel along z
    ],
)
def test_rotation_maps_v1_onto_v2_single(v1, v2):
    rot = compute_rotation(v1, v2)
    rotated = apply_rotation(v1, rot)
    npt.assert_allclose(rotated / np.linalg.norm(rotated), v2 / np.linalg.norm(v2), atol=1e-12)


def test_rotation_maps_v1_onto_v2_batch():
    rng = np.random.default_rng(0)
    v1 = rng.normal(size=(3, 10))
    v2 = rng.normal(size=(3, 10))
    v2[:, 0] = -v1[:, 0]  # include a degenerate case
    rotated = apply_rotation(v1, compute_rotation(v1, v2))
    npt.assert_allclose(
        rotated / np.linalg.norm(rotated, axis=0), v2 / np.linalg.norm(v2, axis=0), atol=1e-12
    )
