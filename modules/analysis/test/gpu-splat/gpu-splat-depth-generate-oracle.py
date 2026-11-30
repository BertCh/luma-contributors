#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate an independent float64 ray-maximum oracle using SciPy rotation and Cholesky solves."""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.transform import Rotation


def look_at(eye, target):
    forward = (target - eye).astype(float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.array([right, down, forward])


def ray_maxima(kind, size, eye, rotation, position, scales, quaternion):
    local_axes = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
    covariance = local_axes @ np.diag(scales**2) @ local_axes.T
    factor = cho_factor(covariance)
    results = []
    for row in range(size):
        for column in range(size):
            offset = np.array([column + 0.5, row + 0.5]) - size / 2
            if kind == "perspective":
                camera_ray = np.r_[offset / [8, 10], 1]
                origin = eye
            else:
                camera_ray = np.array([0, 0, 1])
                origin = eye + rotation.T @ np.r_[offset * [0.2, 0.3], 0]
            ray = rotation.T @ camera_ray
            precision_ray = cho_solve(factor, ray)
            results.append(float(precision_ray @ (position - origin) / (precision_ray @ ray)))
    return results


def main():
    size = 7
    eye = np.array([0, 0, 2])
    position = np.array([0, 4, 0])
    rotation = look_at(eye, position)
    scales = np.array([3, 2, 0.003])
    # Unnormalized [w, x, y, z], turning the long axes within the horizontal plane.
    quaternion = np.array([2, 0, 0, 1])
    oracle = {
        "width": size,
        "height": size,
        "eye": eye.tolist(),
        "position": position.tolist(),
        "scales": scales.tolist(),
        "quaternion": quaternion.tolist(),
        "perspectiveDepth": ray_maxima(
            "perspective", size, eye, rotation, position, scales, quaternion
        ),
        "orthographicDepth": ray_maxima(
            "orthographic", size, eye, rotation, position, scales, quaternion
        ),
    }
    destination = Path(__file__).with_name("gpu-splat-depth-oracle.json")
    destination.write_text(json.dumps(oracle, indent=2) + "\n")


if __name__ == "__main__":
    main()
