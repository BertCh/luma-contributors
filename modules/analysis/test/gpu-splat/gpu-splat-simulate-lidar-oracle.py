# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Tabulate first returns by minimizing each Gaussian's energy with SciPy."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation


def float32_data(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


seed = 732617
random = np.random.default_rng(seed)
row_count = 12
directions = float32_data(
    np.column_stack((np.ones(40), random.uniform(-0.9, 0.9, (40, 2))))
)
centres = float32_data(
    np.column_stack((random.uniform(2, 10, row_count), random.uniform(-4, 4, (row_count, 2))))
)
scales = float32_data(
    np.column_stack((random.uniform(0.08, 0.22, row_count), random.uniform(0.7, 2.5, (row_count, 2))))
)
quaternions = float32_data(
    Rotation.from_rotvec(random.normal(0, 0.2, (row_count, 3))).as_quat()
)
opacities = float32_data(random.uniform(0.2, 0.95, row_count))
mask = np.ones(row_count, dtype=int)
mask[3] = 0
orientations = Rotation.from_quat(quaternions)
gate = (0.1, 16)
threshold = 0.33
ranges = []

for direction in directions:
    direction = direction / np.linalg.norm(direction)
    responses = []
    for row in range(row_count):
        if not mask[row]:
            continue

        def energy(distance):
            displacement = orientations[row].apply(distance * direction - centres[row], inverse=True)
            whitened = displacement / scales[row]
            return float(whitened @ whitened)

        peak = minimize_scalar(energy, bracket=(-1, 1), options={"xtol": 1e-13})
        assert peak.success
        alpha = min(0.99, opacities[row] * np.exp(-peak.fun / 2))
        if gate[0] <= peak.x <= gate[1] and peak.fun <= 3.33 ** 2 and alpha >= 1 / 255:
            responses.append((peak.x, row, alpha))

    transmission = 1
    hit = None
    for distance, row, alpha in sorted(responses):
        transmission *= 1 - alpha
        if 1 - transmission >= threshold:
            hit = distance
            break
    ranges.append(hit)

assert 10 < sum(hit is not None for hit in ranges) < len(ranges)
fixture = {
    "seed": seed,
    "scene": {
        "positions": centres.flatten().tolist(),
        "scales": scales.flatten().tolist(),
        "rotations": quaternions[:, [3, 0, 1, 2]].flatten().tolist(),
        "opacities": opacities.tolist(),
        "mask": mask.tolist(),
    },
    "directions": directions.flatten().tolist(),
    "minimumRange": gate[0],
    "maximumRange": gate[1],
    "firstSurfaceOpacity": threshold,
    "ranges": ranges,
}
Path(__file__).with_suffix(".json").write_text(json.dumps(fixture, indent=2) + "\n")
