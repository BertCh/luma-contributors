# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate independent float64 radius, Gaussian field and population z-score expectations."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def generate():
    side = 7
    lattice = [[column, row, 0] for row in range(side) for column in range(side)]
    positions = np.array(lattice + [[3, 3, 8], [3, 3, 2], [3, 3, 0]], dtype=np.float64)
    scales = np.tile([0.65, 0.65, 0.18], (len(positions), 1))
    scales[-1] = [5, 5, 0.55]
    opacities = np.full(len(positions), 0.8)
    opacities[-1] = 0.6
    distances = cdist(positions, positions)
    np.fill_diagonal(distances, np.inf)
    in_radius = distances <= 2.35
    counts = in_radius.sum(axis=1)
    means = np.array([
        np.sort(row[where])[:4].mean() if count else 0
        for row, where, count in zip(distances, in_radius, counts)
    ])
    population = means[counts > 0]
    scores = np.where(counts > 0, (means - population.mean()) / population.std(), 0)

    # The fixture rotations are all identity. Use the covariance of each *source* Gaussian.
    covariances = np.array([np.diag(scale ** 2) for scale in scales])
    delta = positions[:, None, :] - positions[None, :, :]
    quadratic = np.einsum('ijk,jkl,ijl->ij', delta, np.linalg.inv(covariances), delta)
    field = (np.exp(-0.5 * quadratic) * opacities[None, :] * in_radius).sum(axis=1)

    def classify(multiplier):
        isolated = (counts < 1).astype(np.uint32)
        sparse = (scores > multiplier).astype(np.uint32) * 2
        unsupported = (field < 1e-4).astype(np.uint32) * 4
        largest = np.max(scales, axis=1)
        oversized = ((largest > 4) | ((counts > 0) & (largest > 100 * means))) * 8
        faint = (opacities < 0.1).astype(np.uint32) * 16
        needle = (np.sort(scales, axis=1)[:, 1] < 0.2 * largest).astype(np.uint32) * 32
        return (isolated | sparse | unsupported | oversized | faint | needle).tolist()

    reasons = classify(3)
    replay_reasons = classify(10)
    assert reasons == [0] * (side * side) + [5, 2, 8]
    assert replay_reasons == [0] * (side * side) + [5, 0, 8]
    return {
        'side': side,
        'mean': population.mean(),
        'standardDeviation': population.std(),
        'scores': scores.tolist(),
        'reasons': reasons,
        'replayReasons': replay_reasons
    }


if __name__ == '__main__':
    path = Path(__file__).with_name('gpu-splat-outlier-detection-oracle.json')
    path.write_text(json.dumps(generate(), indent=2) + '\n', encoding='utf-8')
