#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the independent anisotropic, unequal-mass voxel fixture."""
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

positions = np.array([[0.25, -0.50, 0.125], [-0.25, 0.25, -0.5]], dtype=np.float32)
scales = np.array([[0.5, 0.125, 0.25], [0.125, 0.375, 0.625]], dtype=np.float32)
rotations = Rotation.from_euler("xyz", [[29, 21, 81], [145, 19, -39]], degrees=True)
quaternions = np.roll(rotations.as_quat(), 1, axis=1).astype(np.float32)
opacities = np.array([0.15625, 0.25], dtype=np.float32)
colors = np.array([[1, 0.25, 0, 1], [0, 0, 1, 0.75]], dtype=np.float32)
semantic_ids = [29, 17]

# Reconstruct the actual quaternion inputs after their float32 rounding.
axes = Rotation.from_quat(np.roll(quaternions.astype(np.float64), -1, axis=1)).as_matrix()
scales64 = scales.astype(np.float64)
masses = opacities.astype(np.float64) * np.prod(scales64, axis=1)
mean = np.average(positions.astype(np.float64), axis=0, weights=masses)
offsets = positions - mean
covariances = (axes * (scales64 ** 2)[:, None, :]) @ np.swapaxes(axes, 1, 2)
covariance = np.average(covariances + offsets[:, :, None] * offsets[:, None, :],
                        axis=0, weights=masses)
opacity = min(1.0, float(masses.sum() / np.sqrt(np.linalg.det(covariance))))

fixture = {
    "positions": positions.ravel().tolist(),
    "scales": scales.ravel().tolist(),
    "rotations": quaternions.ravel().tolist(),
    "opacities": opacities.tolist(),
    "colors": colors.ravel().tolist(),
    "semanticIds": semantic_ids,
    "expected": {
        "mean": mean.tolist(),
        "covariance": covariance.ravel().tolist(),
        "opacity": opacity,
        "color": np.average(colors.astype(np.float64), axis=0, weights=masses).tolist(),
        "semanticId": semantic_ids[int(masses.argmax())],
    },
}
Path(__file__).with_name("gpu-splat-voxel-merge-oracle.json").write_text(
    json.dumps(fixture, indent=2) + "\n", encoding="utf-8"
)
