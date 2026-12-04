# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Offline SciPy check of the hand-derived fixtures in tin-grid-oracle.ts."""

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay


def main():
    # Apply Delaunay's first-row convention before Qhull sees duplicates.
    sites = np.array([[0, 0], [0, 0], [4, 0], [0, 4], [3, 3]])
    _, first_rows = np.unique(sites, return_index=True, axis=0)
    first_rows.sort()
    triangulation = Delaunay(sites[first_rows])
    assert {tuple(sorted(first_rows[simplex])) for simplex in triangulation.simplices} == {
        (0, 2, 4), (0, 3, 4)
    }

    column, row = np.meshgrid(np.arange(6), np.arange(4, -2, -1))
    inside = (column >= 0) & (row >= 0) & (3 * row + column <= 12) & (3 * column + row <= 12)
    plane = 2 * column - 3 * row + 7
    piecewise = np.where(column >= row, 2 * (column - row), 3 * (row - column))
    for values, expected in [
        ([7, 999, 15, -5, 4], plane),
        ([0, 999, 8, 12, 0], piecewise),
    ]:
        actual = LinearNDInterpolator(triangulation, np.asarray(values)[first_rows])(column, row)
        np.testing.assert_array_equal(np.isfinite(actual), inside)
        np.testing.assert_allclose(actual, np.where(inside, expected, np.nan), rtol=0, atol=1e-12)

    # The malformed rows have no SciPy simplex; compare their surviving triangle's support.
    retained = [0, 2, 4]
    retained_inside = inside & (column >= row)
    actual = LinearNDInterpolator(sites[retained], [0, 8, 0])(column, row)
    np.testing.assert_array_equal(np.isfinite(actual), retained_inside)
    np.testing.assert_allclose(actual, np.where(retained_inside, piecewise, np.nan), rtol=0, atol=1e-12)


if __name__ == '__main__':
    main()
