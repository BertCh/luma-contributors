#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the seeded float64 density oracle with NumPy and SciPy."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

random = np.random.default_rng(20261127)
row_count = 31
positions = random.uniform(-1.5, 1.5, (row_count, 3)).astype(np.float32)
scales = random.uniform(0.2, 1.3, (row_count, 3)).astype(np.float32)
rotations = random.normal(size=(row_count, 4)).astype(np.float32)
opacities = random.uniform(0.1, 1, row_count).astype(np.float32)
mask = np.ones(row_count, dtype=np.uint32)
mask[5] = 0
radius, capacity, rank, minimum_alpha = 1.25, 10, 3, 0.125
volume_factor = 4 * np.pi / 3
axes = Rotation.from_quat(rotations[:, [1, 2, 3, 0]]).as_matrix()
covariances = (axes * scales.astype(np.float64)[:, None, :] ** 2) @ axes.transpose(0, 2, 1)

expected = {name: [] for name in (
    "fieldDensities", "neighborDensities", "supportCounts", "kthDistances", "kthDensities", "rowStatus"
)}
overflow = False
for row in range(row_count):
    offsets = positions[row].astype(np.float64) - positions.astype(np.float64)
    squared_distances = np.sum(offsets ** 2, axis=1)
    eligible = np.flatnonzero((squared_distances <= radius ** 2) & (np.arange(row_count) != row))
    nearest = sorted(eligible, key=lambda neighbor: (squared_distances[neighbor], neighbor))
    truncated = len(nearest) > capacity
    overflow |= truncated
    retained = [neighbor for neighbor in nearest[:capacity] if mask[neighbor]]
    flags = 4 if truncated else 0
    field, count_density, support, kth_distance, kth_density = 0., 0., 0, 0., 0.
    if mask[row]:
        terms = [
            float(opacities[neighbor]) * np.exp(
                -0.5 * offsets[neighbor] @ np.linalg.solve(covariances[neighbor], offsets[neighbor])
            )
            for neighbor in retained
        ]
        field = sum(terms)
        count_density = len(nearest) / (volume_factor * radius ** 3)
        support = sum(bool(term >= minimum_alpha) for term in terms)
        if len(retained) < rank:
            flags |= 8
        else:
            kth_distance = np.sqrt(squared_distances[retained[rank - 1]])
            kth_density = rank / (volume_factor * kth_distance ** 3)
    else:
        flags |= 2
    for column, value in zip(expected.values(), (
        field, count_density, support, kth_distance, kth_density, flags
    )):
        column.append(value)
expected.update(candidateOverflow=int(overflow), invalidCount=0)
fixture = {
    "positions": positions.ravel().tolist(),
    "scales": scales.ravel().tolist(),
    "rotations": rotations.ravel().tolist(),
    "opacities": opacities.tolist(),
    "mask": mask.tolist(),
    "radius": radius,
    "capacity": capacity,
    "neighborCount": rank,
    "minimumAlpha": minimum_alpha,
    "expected": expected,
}
Path(__file__).with_name("gpu-splat-density-fixture.json").write_text(
    json.dumps(fixture, indent=2, allow_nan=False) + "\n", encoding="utf-8"
)
