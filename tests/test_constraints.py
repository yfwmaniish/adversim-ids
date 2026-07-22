"""Immutable-feature invariant for the constraint mask.

Regression guard for the clip bug: clipping x_orig+delta to [0,1] must never
move an immutable feature, even when the original value lies outside [0,1]
(which a MinMaxScaler fit on train can produce for test rows).
"""

import numpy as np

from adversim.gym_env.constraints import apply_constraint_mask, FeatureConstraints


def test_immutable_unchanged_when_original_out_of_range():
    # feature 1 is immutable and its original value is OUT of [0,1]
    x = np.array([[0.5, 2.5, -1.0, 0.3]], dtype=np.float32)
    mask = np.array([True, False, False, True])  # 0 and 3 mutable
    delta = np.array([[0.2, 0.9, 0.9, 0.2]], dtype=np.float32)
    out = apply_constraint_mask(x, delta, mask, 0.0, 1.0)
    # immutable features preserved exactly, despite being outside [0,1]
    assert out[0, 1] == 2.5
    assert out[0, 2] == -1.0
    # mutable features perturbed then clipped into [0,1]
    assert np.isclose(out[0, 0], 0.7)
    assert np.isclose(out[0, 3], 0.5)


def test_mutable_delta_respected_and_clipped():
    x = np.array([[0.95, 0.0]], dtype=np.float32)
    mask = np.array([True, True])
    delta = np.array([[0.2, -0.2]], dtype=np.float32)
    out = apply_constraint_mask(x, delta, mask, 0.0, 1.0)
    assert np.isclose(out[0, 0], 1.0)  # clipped up
    assert np.isclose(out[0, 1], 0.0)  # clipped down


def test_feature_constraints_wrapper_preserves_immutable():
    mask = np.array([False, True, False])
    c = FeatureConstraints(mask=mask)
    x = np.array([[3.0, 0.4, -2.0]], dtype=np.float32)
    out = c.apply(x, np.full_like(x, 0.5))
    assert out[0, 0] == 3.0 and out[0, 2] == -2.0
    assert np.isclose(out[0, 1], 0.9)
