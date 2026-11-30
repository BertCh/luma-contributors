# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Regenerate the float64 pair fixture with NumPy linear algebra and SciPy rotations."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

IDENTITY = [1, 0, 0, 0]
FLIP_X = [0, 0, 0, 1]
TURN_X_TO_Y = [2**-0.5, 0, 0, 2**-0.5]

def covariance(scale, quaternion):
    scalar, horizontal, vertical, depth = quaternion
    axes = Rotation.from_quat([horizontal, vertical, depth, scalar]).as_matrix()
    return axes @ np.diag(np.square(scale)) @ axes.T

def make_pair(label, separation, scale, rotation, classes, retained):
    first = covariance(scale, IDENTITY)
    second = covariance(scale, rotation)
    average = (first + second) / 2
    displacement = np.array([separation, 0, 0])
    log_shape = (np.linalg.slogdet(first)[1] + np.linalg.slogdet(second)[1]) / 4
    log_shape -= np.linalg.slogdet(average)[1] / 2
    quadratic = displacement @ np.linalg.solve(average, displacement)
    return {
        'label': label, 'separation': separation, 'scale': scale, 'rotation': rotation,
        'classes': classes, 'coefficient': float(np.exp(log_shape - quadratic / 8)),
        'retained': retained,
    }

# The clustering rule uses a maximum distance of 0.26 * (2 + 2), minimum
# coefficient 0.5, normal angle <= 30 degrees, and equality of class IDs.
pairs = [
    make_pair('opposite signs on the same normal axis', 1, [1, 2, 2], FLIP_X, [2, 2], True),
    make_pair('perpendicular shortest axes', 1, [1, 2, 2], TURN_X_TO_Y, [2, 2], False),
    make_pair('disjoint short axes', 1, [0.2, 2, 2], IDENTITY, [2, 2], False),
    make_pair('centres beyond the scale-aware distance', 2, [1, 2, 2], IDENTITY, [2, 2], False),
    make_pair('different semantic classes', 1, [1, 2, 2], IDENTITY, [2, 3], False),
]
Path(__file__).with_name('gpu-splat-clustering-overlap-fixture.json').write_text(
    json.dumps(pairs, indent=2) + '\n'
)
