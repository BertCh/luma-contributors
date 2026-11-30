#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate a float64 covariance and eigendecomposition oracle from float32 inputs."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def make_fixture():
    seed = 20261127
    random = np.random.default_rng(seed)
    entries = np.triu_indices(3)
    rows = []
    while len(rows) < 50:
        scales = random.uniform(0.25, 6.0, 3).astype(np.float32).astype(np.float64)
        quaternion = random.normal(size=4).astype(np.float32).astype(np.float64)
        rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
        covariance = (rotation * scales**2) @ rotation.T
        values, vectors = np.linalg.eigh(covariance)
        # Keep the elementwise relative tolerance meaningful near cancellation; dedicated
        # closed forms in the GPU spec cover exact zero entries and repeated eigenvalues.
        if np.min(np.abs(covariance[entries])) < 0.02 * values[-1]:
            continue
        rows.append(
            dict(
                scales=scales.tolist(),
                quaternion=quaternion.tolist(),
                covariance=covariance[entries].tolist(),
                eigenvalues=values[::-1].tolist(),
                # Store unoriented vectors in descending eigenvalue order.
                axes=vectors[:, ::-1].T.tolist(),
            )
        )
    return dict(seed=seed, rows=rows)


if __name__ == "__main__":
    output = Path(__file__).with_name("gpu-splat-principal-axes-oracle.json")
    output.write_text(json.dumps(make_fixture(), indent=2) + "\n", encoding="utf-8")
