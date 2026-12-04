# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Optional external verification of the hand-derived TypeScript fixture.

Uses scikit-learn full SVD and spopt SKATER with a squared Euclidean dissimilarity.
Both region solvers compare all eligible tree cuts for a two-region request. The
two rows of cells are separated by whichever vertical edge the MST retained.
Requires an external Python environment with scikit-learn, libpysal and spopt.
"""

import numpy as np
from libpysal.weights import W
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from spopt.region.skater import SpanningForest


def squared_euclidean(left, right=None):
    return euclidean_distances(left, right, squared=True)


def check_tree_cut(scores, neighborhood_ids, rook_neighbors, expected_groups, expected_ssd):
    weights = W(rook_neighbors, id_order=list(range(len(neighborhood_ids))))
    forest = SpanningForest(dissimilarity=squared_euclidean).fit(
        2, weights, data=scores, quorum=2, islands="ignore"
    )
    labels = forest.current_labels_
    groups = sorted(tuple(sorted(neighborhood_ids[labels == label])) for label in np.unique(labels))
    if groups != expected_groups:
        raise ValueError(f"Unexpected spopt groups {groups}")
    np.testing.assert_allclose(forest.score(scores), expected_ssd, atol=1e-12)


def main():
    neighborhood_ids = np.array(["Alder", "Birch", "Cedar", "Dock", "Elm", "Forge"])
    indicators = np.array([
        [100, 96, 27, 7], [70, 102, 30, 7], [100, 96, 33, 7],
        [0, 84, 27, 7], [30, 78, 30, 7], [0, 84, 33, 7],
    ])
    rook_neighbors = {
        0: [1, 3], 1: [0, 2, 4], 2: [1, 5],
        3: [0, 4], 4: [1, 3, 5], 5: [2, 4],
    }
    standardized = StandardScaler().fit_transform(indicators)
    np.testing.assert_array_equal(standardized[:, 3], np.zeros(6))
    model = PCA(n_components=2, svd_solver="full")
    scores = model.fit_transform(standardized)
    np.testing.assert_allclose(model.components_.T @ model.components_, [
        [0.5, 0.5, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0],
    ], atol=1e-12)
    np.testing.assert_allclose(model.explained_variance_, [32 / 15, 6 / 5], atol=1e-12)
    np.testing.assert_allclose(model.explained_variance_ratio_, [16 / 27, 1 / 3], atol=1e-12)
    expected_scores = np.column_stack((
        [4 / 3] * 3 + [-4 / 3] * 3, (indicators[:, 2] - 30) / np.sqrt(6)
    ))
    np.testing.assert_allclose(scores @ scores.T, expected_scores @ expected_scores.T, atol=1e-12)
    check_tree_cut(
        scores, neighborhood_ids, rook_neighbors,
        [("Alder", "Birch", "Cedar"), ("Dock", "Elm", "Forge")], 6,
    )
    interleaved_path = {0: [3], 1: [3, 4], 2: [4, 5], 3: [0, 1], 4: [1, 2], 5: [2]}
    check_tree_cut(
        scores, neighborhood_ids, interleaved_path,
        [("Alder", "Birch", "Dock"), ("Cedar", "Elm", "Forge")], 310 / 27,
    )

    near_constant = (1 + np.arange(6) * 1e-8).reshape(-1, 1)
    np.testing.assert_array_equal(near_constant.astype(np.float32), np.ones((6, 1)))
    expected = (np.arange(6) - 2.5) / np.sqrt(35 / 12)
    np.testing.assert_allclose(StandardScaler().fit_transform(near_constant).ravel(), expected, atol=3e-8)
    centered_upload = (near_constant - near_constant[0]).astype(np.float32)
    np.testing.assert_allclose(
        StandardScaler().fit_transform(centered_upload).ravel(), expected, atol=3e-7
    )


if __name__ == "__main__":
    main()
