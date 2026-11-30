#!/usr/bin/python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate the independent oblique-camera oracle beside this script."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def packed(values):
    """Round input as on the GPU, then use float64 for the oracle."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def main():
    camera_rotation = Rotation.from_euler("xyz", [18, -25, 33], degrees=True).as_matrix()
    translation = np.array([1.3, -0.8, 2.1])
    camera = np.eye(4)
    camera[:3, :3] = camera_rotation
    camera[:3, 3] = translation
    camera = packed(camera)
    focal = np.array([37.0, 48.0])
    principal = np.array([24.25, 19.75])
    low_pass = 0.3
    support = 3.0
    cases = [
        ([-0.6, -0.25, 4.5], [0.22, 0.41, 0.16], [18, 23, 34], 0.33),
        ([0.85, 0.2, 5.25], [0.12, 0.53, 0.31], [-14, 62, 7], 0.54),
        ([0.2, 1.0, 6.75], [0.43, 0.25, 0.59], [57, -22, 25], 0.85),
        ([-1.1, 0.78, 7.3], [0.56, 0.39, 0.29], [65, 24, -45], 0.48),
    ]
    rows, records = [], []
    for camera_position, scales, angles, opacity in cases:
        position = packed(camera_rotation.T @ (camera_position - translation))
        scales = packed(scales)
        quaternion = packed(Rotation.from_euler("xyz", angles, degrees=True).as_quat())
        opacity = float(packed(opacity))
        scene_rotation = Rotation.from_quat(quaternion).as_matrix()
        covariance = scene_rotation @ np.diag(scales**2) @ scene_rotation.T
        view_rotation = camera[:3, :3]
        centre = view_rotation @ position + camera[:3, 3]
        x, y, z = centre
        jacobian = np.diag(focal / z) @ np.array([[1, 0, -x / z], [0, 1, -y / z]])
        projected = jacobian @ view_rotation @ covariance @ view_rotation.T @ jacobian.T
        projected += np.eye(2) * low_pass
        inverse = np.linalg.inv(projected)
        mean = principal + focal * centre[:2] / z
        radius = float(np.ceil(support * np.sqrt(np.linalg.eigvalsh(projected)[-1])))
        rows.append(
            {
                "position": position.tolist(),
                "scale": scales.tolist(),
                "rotation": quaternion[[3, 0, 1, 2]].tolist(),
                "opacity": opacity,
            }
        )
        records.extend([*mean, z, inverse[0, 0], inverse[0, 1], inverse[1, 1], opacity, radius])
    fixture = {
        "viewMatrix": camera.flatten(order="F").tolist(),
        "rows": rows,
        "records": records,
    }
    Path(__file__).with_name("gpu-splat-frame-oracle.json").write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
