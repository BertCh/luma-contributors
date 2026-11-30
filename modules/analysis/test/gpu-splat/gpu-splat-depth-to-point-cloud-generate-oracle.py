# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate the perspective plane fixtures using independent float64 linear solves."""

import json
from pathlib import Path

import numpy as np


eye = np.array([4.0, -3.0, 8.0], dtype=np.float64)
target = np.array([1.0, 2.0, 4.0], dtype=np.float64)
camera_forward = (target - eye) / np.linalg.norm(target - eye)
camera_right = np.cross(camera_forward, [0.0, 0.0, 1.0])
camera_right /= np.linalg.norm(camera_right)
camera_down = np.cross(camera_forward, camera_right)
world_to_camera = np.stack((camera_right, camera_down, camera_forward))
columns, rows = np.meshgrid(np.arange(3, dtype=np.float64), np.arange(3, dtype=np.float64))
homogeneous_centres = np.stack((columns.ravel() + 0.5, rows.ravel() + 0.5, np.ones(9)))
depth = 6.25


def scene_points(focal_length, principal_point):
    """Solve the intrinsics and world-to-camera systems for all nine pixels."""
    intrinsics = np.diag([*focal_length, 1.0])
    intrinsics[:2, 2] = principal_point
    camera_points = np.linalg.solve(intrinsics, homogeneous_centres * depth)
    scene = np.linalg.solve(world_to_camera, camera_points).T + eye
    return scene.ravel().tolist()


focal = 1.5 / np.tan(np.deg2rad(60.0) / 2)
output = {
    "centred": scene_points([focal, focal], [1.5, 1.5]),
    "shifted": scene_points([2.5, 4.0], [1.75, 0.75]),
}
Path(__file__).with_name("gpu-splat-depth-to-point-cloud-oracle.json").write_text(
    json.dumps(output, indent=2) + "\n", encoding="utf-8"
)
