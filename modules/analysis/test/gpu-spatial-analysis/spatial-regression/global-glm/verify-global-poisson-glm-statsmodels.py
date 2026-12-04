# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Optional offline verification of the hand-derived TypeScript fixtures with statsmodels.

Use a Python environment with NumPy and statsmodels. The normal Node and GPU specs
use the committed analytical fixtures and have no Python dependency.
"""

import numpy as np
import statsmodels.api as sm


def fit_poisson(response, predictors, exposure):
    design = np.column_stack((np.ones(len(response)), predictors))
    offset = np.log(np.asarray(exposure, dtype=np.float64)).astype(np.float32)
    result = sm.GLM(
        response, design, family=sm.families.Poisson(), offset=offset.astype(np.float64)
    ).fit(tol=1e-12)
    np.testing.assert_equal(result.converged, True)
    return design, result


def main():
    # Explicitly select the 8 admitted rows. The TypeScript fixture also has
    # two masked rows and three malformed rows with no contribution to this fit.
    predictors = np.repeat([[0, 0], [1, 0], [0, 1], [1, 1]], 2, axis=0)
    design, result = fit_poisson(
        [0, 8, 7, 5, 2, 4, 3, 9], predictors, [1, 3, 2, 1, 1, 5, 2, 4]
    )
    np.testing.assert_equal(np.linalg.matrix_rank(design), 3)
    np.testing.assert_allclose(result.params, np.log([2, 2, 0.5]), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(result.fittedvalues, [2, 6, 8, 4, 1, 5, 4, 8], rtol=1e-6)

    _, result = fit_poisson([0, 1, 8], np.empty((3, 0)), [1, 2, 3])
    np.testing.assert_allclose(result.params, [np.log(1.5)], rtol=1e-6)
    np.testing.assert_allclose(result.fittedvalues, [1.5, 3, 4.5], rtol=1e-6)

    predictor = np.arange(4)
    duplicate_columns = np.column_stack((predictor, 2 * predictor))
    counts = np.array([2, 4, 3, 8])
    exposure = [1, 2, 3, 4]
    design, result = fit_poisson(counts, duplicate_columns, exposure)
    np.testing.assert_equal(np.linalg.matrix_rank(design), 2)
    reduced_design, reduced_result = fit_poisson(counts, predictor[:, None], exposure)
    np.testing.assert_equal(np.linalg.matrix_rank(reduced_design), 2)
    np.testing.assert_allclose(result.fittedvalues, reduced_result.fittedvalues, rtol=1e-8)
    np.testing.assert_allclose(reduced_design.T @ (counts - result.fittedvalues), 0, atol=1e-8)


if __name__ == '__main__':
    main()
