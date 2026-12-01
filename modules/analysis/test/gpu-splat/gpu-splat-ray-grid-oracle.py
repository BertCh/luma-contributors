# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate an independent float64 oracle for oblique Gaussian support boxes."""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


dimensions = (4, 3, 2)
origin = np.array([-1, -2, -1], dtype=np.float64)
cell_size = 1.25
support_sigma = 1.5
positions = np.array([[0.2, -1.8, -0.15], [1.86, 0.66, 0.73], [8, 0, 0]], dtype=np.float32)
scales = np.array([[1.17, 0.24, 0.47], [0.14, 0.91, 0.37], [0.3, 0.2, 0.1]], dtype=np.float32)
rotations = Rotation.from_euler(
    "xyz", [[20, -38, 34], [53, 20, -39], [0, 0, 0]], degrees=True
).as_quat().astype(np.float32)
matrices = Rotation.from_quat(rotations.astype(np.float64)).as_matrix()
covariances = [
    matrix @ np.diag(scale.astype(np.float64) ** 2) @ matrix.T
    for matrix, scale in zip(matrices, scales)
]
extents = support_sigma * np.sqrt(np.diagonal(covariances, axis1=1, axis2=2))
lower_bounds = positions - extents
upper_bounds = positions + extents

# Enumerate cells and intersect their half-open cuboids with the closed support boxes.
# This tests membership independently of flooring box endpoints to integer coordinates.
offsets = [0]
pairs = []
for layer, row, column in itertools.product(
    range(dimensions[2]), range(dimensions[1]), range(dimensions[0])
):
    lower_cell = origin + np.array([column, row, layer]) * cell_size
    upper_cell = lower_cell + cell_size
    touches = ((upper_bounds >= lower_cell) & (lower_bounds < upper_cell)).all(axis=1)
    pairs.extend(np.flatnonzero(touches).tolist())
    offsets.append(len(pairs))

fixture = {
    "dimensions": dimensions,
    "settings": {"origin": origin.tolist(), "cellSize": cell_size, "supportSigma": support_sigma},
    "positions": positions.flatten().tolist(),
    "scales": scales.flatten().tolist(),
    "rotations": rotations[:, [3, 0, 1, 2]].flatten().tolist(),
    "cellOffsets": offsets,
    "sceneRows": pairs,
}
path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(fixture, indent=2) + "\n")
