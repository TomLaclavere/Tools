"""Vector tools.

Helpers for angles and rotations between 3D vectors.

All functions accept a single vector of shape ``(3,)`` or a batch of vectors
of shape ``(3, N)`` (components along axis 0).
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def _normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=0)


def _compute_dot_product(v1, v2):
    return np.sum(_normalize(v1) * _normalize(v2), axis=0)


def _compute_cross_product(v1, v2):
    # np.cross works on the last axis, hence the transpositions for (3, N) inputs
    return np.cross(_normalize(v1).T, _normalize(v2).T).T


def compute_angle(v1, v2):
    """Angle between two vectors.

    Uses ``arctan2(|v1 x v2|, v1 . v2)``, which is numerically stable
    for both small and close-to-pi angles.

    Parameters
    ----------
    v1 : array_like
        First vector(s), shape (3,) or (3, N).
    v2 : array_like
        Second vector(s), same shape as ``v1``.

    Returns
    -------
    angle : float or numpy.ndarray
        Unsigned angle(s) in radians, in [0, pi]. Shape () or (N,).

    Examples
    --------
    >>> float(compute_angle([1, 0, 0], [0, 1, 0]))  # pi / 2
    1.5707963267948966
    """
    dot_product = _compute_dot_product(v1, v2)
    cross_norm = np.linalg.norm(_compute_cross_product(v1, v2), axis=0)
    return np.arctan2(cross_norm, dot_product)


def _any_perpendicular(v):
    """Return a unit vector perpendicular to each column of v (shape (3, N))."""
    # Cross with the basis axis least aligned with v, to avoid a null result
    helper = np.zeros_like(v)
    helper[np.argmin(np.abs(v), axis=0), np.arange(v.shape[1])] = 1.0
    return _normalize(np.cross(v.T, helper.T).T)


def compute_rotation(v1, v2):
    """Rotation.

    Compute the ``scipy.spatial.transform.Rotation`` that maps the direction of v1 onto
    the direction of v2 (rotation about the axis ``v1 x v2``).

    Parameters
    ----------
    v1 : array_like
        First vector(s), shape (3,) or (3, N).
    v2 : array_like
        Second vector(s), same shape as ``v1``.

    Returns
    -------
    rotation_instance : scipy.spatial.transform.Rotation
        Single rotation for (3,) inputs, stack of N rotations for (3, N) inputs.
    """
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    single = v1.ndim == 1
    v1_2d, v2_2d = (v1[:, None], v2[:, None]) if single else (v1, v2)

    angle = compute_angle(v1_2d, v2_2d)
    cross_product = _compute_cross_product(v1_2d, v2_2d)
    cross_norm = np.linalg.norm(cross_product, axis=0)

    # Rotation axis; for (anti)parallel vectors the cross product vanishes:
    # any axis works when angle = 0, a perpendicular one is needed when angle = pi
    degenerate = np.isclose(cross_norm, 0.0)
    rotation_axis = np.where(
        degenerate,
        _any_perpendicular(v1_2d),
        cross_product / np.where(degenerate, 1.0, cross_norm),
    )

    rotvec = (angle * rotation_axis).T
    return R.from_rotvec(rotvec[0] if single else rotvec)


def apply_rotation(v, rotation_instance):
    """Apply rotation.

    Apply the rotation instance to the vector(s) v.

    Parameters
    ----------
    v : array_like
        Vector(s) to rotate, shape (3,) or (3, N).
    rotation_instance : scipy.spatial.transform.Rotation
        Single rotation, or a stack of N rotations.

    Returns
    -------
    rotated_vector : numpy.ndarray
        Rotated vector(s), same shape as ``v``.
    """
    return rotation_instance.apply(np.asarray(v, dtype=float).T).T
