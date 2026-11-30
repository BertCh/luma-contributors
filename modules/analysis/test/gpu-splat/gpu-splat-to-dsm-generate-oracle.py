#!/usr/bin/env python3
# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the float64 conditional-elevation coefficients for the DSM slope fixture."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def get_plane_oracle(horizontal_axis):
    angle = np.deg2rad(20)
    east, north = horizontal_axis
    quaternion = [np.cos(angle / 2), east * np.sin(angle / 2), north * np.sin(angle / 2), 0]
    packed_quaternion = np.asarray(quaternion, dtype=np.float32).astype(np.float64)
    packed_scale = np.asarray([1, 0.95, 0.01], dtype=np.float32).astype(np.float64)
    axes = Rotation.from_quat(packed_quaternion[[1, 2, 3, 0]]).as_matrix()
    covariance = axes @ np.diag(packed_scale**2) @ axes.T
    # Conditioning the Gaussian's elevation on x and y uses the horizontal covariance block.
    # This is independent of the GPU's scaled inverse-covariance calculation.
    gradient = np.linalg.solve(covariance[:2, :2], covariance[:2, 2])
    return {
        "quaternion": packed_quaternion.tolist(),
        "scales": packed_scale.tolist(),
        "gradient": gradient.tolist(),
        "planeGradient": (np.tan(angle) * np.asarray([-north, east])).tolist(),
    }


destination = Path(__file__).with_name("gpu-splat-to-dsm-oracle.json")
destination.write_text(
    json.dumps(
        {
            "north": get_plane_oracle((1, 0)),
            "oblique": get_plane_oracle((0.6, 0.8)),
        },
        indent=2,
    )
    + "\n"
)
