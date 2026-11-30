#!/usr/bin/python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the jittered centre ICP reference from the shared terrain scene's analytic geometry."""

import json
from pathlib import Path

import numpy as np


def make_oracle():
    # Shared terrain and raised box row order from reference/splat-test-scenes.ts.
    horizontal = np.array([(column + 0.5, 7.5 - row) for row in range(8) for column in range(8)])
    terrain = np.column_stack((horizontal, 1 + horizontal[:, 0] / 8 + horizontal[:, 1] / 16))
    box = [(2.5 + east, 2.5 + north, 3.5 + layer)
           for layer in range(2) for north in range(3) for east in range(3)]
    target = np.vstack((terrain, box))
    angle = np.deg2rad(4)
    cosine, sine = np.cos(angle), np.sin(angle)
    capture_rotation = np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]])
    jitter = 0.0005 * ((np.arange(target.size).reshape(target.shape) * 7) % 13 - 6) / 6
    source = (target + jitter) @ capture_rotation.T + [1.5, -1.25, 0.8]

    # Verify the coarse translation gives the intended nearest neighbour for every centre.
    distances = np.linalg.norm((source + [-1.5, 1.4, -1.1])[:, None] - target[None, :], axis=2)
    assert np.array_equal(distances.argmin(axis=1), np.arange(len(target)))
    # These inequalities also bound the sampled variant with offsets of at most 0.08 units.
    assert np.diag(distances).max() < 0.28
    assert np.linalg.norm(target - target.mean(axis=0), axis=1).max() < 5.2
    assert np.linalg.norm(source.mean(axis=0)) < 7
    spacing = np.linalg.norm(target[:, None] - target[None, :], axis=2)
    np.fill_diagonal(spacing, np.inf)
    assert spacing.min() == 1

    # Kabsch from double-precision SVD, independent of the GPU Horn/Jacobi solver.
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    left, _, right = np.linalg.svd((target - target_mean).T @ (source - source_mean))
    rotation = left @ right
    assert np.linalg.det(rotation) > 0
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_mean - rotation @ source_mean
    fitted = source @ rotation.T + transform[:3, 3]
    return {
        "centreTransform": transform.flatten(order="F").tolist(),
        "initialRmse": np.sqrt(np.mean(np.diag(distances) ** 2)),
        "fittedRmse": np.sqrt(np.mean(np.sum((fitted - target) ** 2, axis=1))),
    }


if __name__ == "__main__":
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(make_oracle(), indent=2) + "\n")
