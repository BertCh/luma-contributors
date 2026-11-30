#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the float64 grouping and central-moment reference for 500 splats."""
from collections import defaultdict
from pathlib import Path
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

state = 0x83F10A9D


def random():
    global state
    state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
    return state / 2**32


positions, scales, quaternions, opacities, colors, semantics = [], [], [], [], [], []
for row in range(500):
    group = row * 17 % 26
    pattern = group // 2
    positions.append([
        -3 + 2 * (pattern % 4) + 0.3 * (random() - 0.5),
        -1 + 2 * (pattern // 4 % 2) + 0.3 * (random() - 0.5),
        0.3 * (random() - 0.5),
    ])
    scales.append([
        (0.09 if axis == pattern % 3 else 0.21 + 0.035 * axis) + 0.03 * random()
        for axis in range(3)
    ])
    angle = 0.18 * (random() - 0.5)
    sine = math.sin(angle / 2) / math.sqrt(14)
    sign = 1 if row % 2 == 0 else -1
    quaternions.append([sign * value for value in [math.cos(angle / 2), sine, 2 * sine, 3 * sine]])
    opacities.append(0.006 + 0.01 * random())
    colors.append([
        0.125 + 0.25 * bin_index + 0.12 * (random() - 0.5)
        for bin_index in [pattern % 4, pattern // 4 % 4, pattern // 8, 3]
    ])
    semantics.append([0x80000001, 0xFFFFFFFF][group % 2])

positions, scales, quaternions, opacities, colors = [
    np.asarray(values, dtype=np.float32).astype(np.float64)
    for values in [positions, scales, quaternions, opacities, colors]
]
axes = Rotation.from_quat(np.roll(quaternions, -1, axis=1)).as_matrix()
masses = opacities * np.prod(scales, axis=1)
covariances = (axes * scales[:, None, :]**2) @ np.swapaxes(axes, 1, 2)
groups = defaultdict(list)
for row, position in enumerate(positions):
    column, line, layer = np.floor((position - [-4, -2, -1]) / 2).astype(int)
    voxel = column + 4 * (line + 2 * layer)
    normal = axes[row, :, np.argmin(scales[row])]
    face = int(np.argmax(np.abs(normal)))
    face_coordinates = np.delete(normal / normal[face], face)
    normal_bins = np.floor((face_coordinates + 1) * 1.5).astype(int).clip(0, 2)
    color_bins = np.floor(colors[row] * 4).astype(int).clip(0, 3)
    groups[(voxel, face, *normal_bins, *color_bins, semantics[row])].append(row)

results = []
output_rows = [-1] * len(positions)
for output, key in enumerate(sorted(groups)):
    rows = groups[key]
    weights = masses[rows]
    center = np.average(positions[rows], axis=0, weights=weights)
    offsets = positions[rows] - center
    covariance = np.average(
        covariances[rows] + offsets[:, :, None] * offsets[:, None, :], axis=0, weights=weights
    )
    opacity = weights.sum() / np.sqrt(np.linalg.det(covariance))
    assert opacity < 1
    for row in rows:
        output_rows[row] = output
    results.append({
        "count": len(rows),
        "center": center.tolist(),
        "covariance": covariance.ravel().tolist(),
        "opacity": float(opacity),
        "color": np.average(colors[rows], axis=0, weights=weights).tolist(),
        "semanticId": semantics[rows[np.argmax(weights)]],
    })

assert len(results) == 26
Path(__file__).with_name("gpu-splat-simplify-oracle.json").write_text(
    json.dumps({"groups": results, "outputRows": output_rows}, indent=2) + "\n", encoding="utf-8"
)
