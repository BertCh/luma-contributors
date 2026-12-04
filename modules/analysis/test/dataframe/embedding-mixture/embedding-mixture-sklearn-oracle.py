# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Offline parity check for the closed form used by Vitest, with scikit-learn 1.7.2.

Requires an environment with NumPy and scikit-learn. The repository and its Vitest
projects require neither package. Run this file directly to check the reference.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture


def check_diagonal_mixture():
    embeddings = np.array(
        [[-1, -2], [-1, 2], [0, 0], [1, -2], [1, 2], [99, -101], [np.nan, 3]],
        dtype=np.float64,
    )
    mask = np.array([3, 1, 1, 1, 1, 0, 1], dtype=np.uint32)
    eligible = embeddings[(mask != 0) & np.isfinite(embeddings).all(axis=1)]
    regularization = 0.125
    initial_weights = np.array([0.5, 0.5])
    initial_means = np.array([[-1.0, 0.0], [1.0, 0.0]])
    initial_variance = np.array([[1.0, 2.0], [1.0, 2.0]])

    # Reverse the input model intentionally, then align fitted columns using the first mean.
    reverse = np.array([1, 0])
    model = GaussianMixture(
        n_components=2,
        covariance_type="diag",
        weights_init=initial_weights[reverse],
        means_init=initial_means[reverse],
        precisions_init=1.0 / initial_variance[reverse],
        reg_covar=regularization,
        max_iter=1,
        tol=0,
        n_init=1,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(eligible)
    np.testing.assert_equal((model.n_iter_, model.converged_), (1, False))
    order = np.argsort(model.means_[:, 0])
    np.testing.assert_array_equal(order, reverse)

    # Same hand-derived symmetric moments and final E step as getOverlappingMixtureClosedForm.
    dominant = 1.0 / (1.0 + np.exp(-2.0))
    mean = (4.0 * dominant - 2.0) / 2.5
    first_variance = 0.8 - mean**2 + regularization
    second_variance = 3.2 + regularization
    final_dominant = 1.0 / (1.0 + np.exp(-2.0 * mean / first_variance))
    base = -np.log(2.0 * np.pi * np.sqrt(first_variance * second_variance))
    flank = base - 2.0 / second_variance + np.log(
        (np.exp(-((1.0 - mean) ** 2) / (2.0 * first_variance))
         + np.exp(-((1.0 + mean) ** 2) / (2.0 * first_variance))) / 2.0
    )
    origin = base - mean**2 / (2.0 * first_variance)
    responsibilities = model.predict_proba(eligible)[:, order]
    np.testing.assert_allclose(
        responsibilities,
        [[final_dominant, 1.0 - final_dominant]] * 2
        + [[0.5, 0.5]]
        + [[1.0 - final_dominant, final_dominant]] * 2,
        atol=1e-12,
        rtol=0,
    )
    # The origin is tied. Its two probabilities above check the tie independently of
    # scikit-learn's component-order tie breaking.
    aligned_labels = np.argsort(order)[model.predict(eligible)]
    np.testing.assert_array_equal(aligned_labels[[0, 1, 3, 4]], [0, 0, 1, 1])
    np.testing.assert_allclose(model.weights_[order], [0.5, 0.5], atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.means_[order], [[-mean, 0], [mean, 0]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        model.covariances_[order], [[first_variance, second_variance]] * 2, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        model.score_samples(eligible).sum(), 4.0 * flank + origin, atol=1e-12, rtol=0
    )


if __name__ == "__main__":
    check_diagonal_mixture()
    print("Diagonal GaussianMixture matches the one-update closed form")
