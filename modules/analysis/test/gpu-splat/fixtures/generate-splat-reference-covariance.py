#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the perspective covariance oracle with SciPy rotations and NumPy Jacobians."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    random = np.random.default_rng(20261127)
    world_to_camera = Rotation.from_rotvec([0.33, -0.51, 0.19]).as_matrix()
    translation = np.array([0.1, -0.25, 1.5])
    transform = np.eye(4)
    transform[:3, :3] = world_to_camera
    transform[:3, 3] = translation
    focal = [31.0, 37.0]
    low_pass = 0.3
    entries = []
    for _ in range(20):
        centre = random.uniform([-1.8, -1.5, 2.5], [1.8, 1.5, 8.5])
        world = world_to_camera.T @ (centre - translation)
        scales = random.uniform(0.08, 0.85, size=3)
        quaternion_xyzw = random.normal(size=4)
        rotation = Rotation.from_quat(quaternion_xyzw).as_matrix()
        covariance = rotation @ np.diag(scales**2) @ rotation.T
        camera_covariance = world_to_camera @ covariance @ world_to_camera.T
        horizontal, vertical, depth = centre
        jacobian = np.array([
            [focal[0] / depth, 0.0, -focal[0] * horizontal / depth**2],
            [0.0, focal[1] / depth, -focal[1] * vertical / depth**2],
        ])
        projected = jacobian @ camera_covariance @ jacobian.T + low_pass * np.eye(2)
        entries.append({
            "position": world.tolist(),
            "scales": scales.tolist(),
            "rotation": np.roll(quaternion_xyzw, 1).tolist(),
            "covariance": [projected[0, 0], projected[0, 1], projected[1, 1]],
        })
    result = {
        "camera": {
            "kind": "perspective",
            "focalLength": focal,
            "viewMatrix": transform.flatten(order="F").tolist(),
            "principalPoint": [32.5, 32.5],
            "near": 0.125,
            "far": 16.0,
        },
        "options": {"width": 65, "height": 65, "lowPassVariance": low_pass},
        "entries": entries,
    }
    path = Path(__file__).with_name("splat-reference-covariance.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
