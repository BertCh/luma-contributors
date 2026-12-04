# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Standalone cross-check for the fixed TS fixtures. Requires h3-py and libpysal.

The ordinary Vitest specs use the repository's existing h3-js dev dependency.
"""

from unittest import TestCase, main

from h3 import cell_to_boundary, grid_disk, grid_distance, is_pentagon
from libpysal.weights import Rook
from shapely.geometry import Polygon

PENTAGON = "837e00fffffffff"
ISLAND = "832834fffffffff"
FIRST_BORDER = "837e02fffffffff"
SECOND_BORDER = "837e04fffffffff"
BORDER = [SECOND_BORDER, ISLAND, PENTAGON, FIRST_BORDER]
SHUFFLED_DISK = [
    "837e06fffffffff", ISLAND, PENTAGON, FIRST_BORDER, "837e05fffffffff",
    SECOND_BORDER, "837e03fffffffff",
]


def h3_rows(cells, radius):
    disks = [set(grid_disk(cell, radius)) for cell in cells]
    return [
        [destination for destination, cell in enumerate(cells)
         if destination != origin and cell in disk]
        for origin, disk in enumerate(disks)
    ]


def polygon_weights(cells):
    # H3 can return slightly different float64 vertices for the same shared edge.
    polygons = [
        Polygon([(round(longitude, 10), round(latitude, 10))
                 for latitude, longitude in cell_to_boundary(cell)])
        for cell in cells
    ]
    return Rook.from_iterable(polygons, silence_warnings=True)


class TestCellWeightsReference(TestCase):
    def test_rook_matches_h3_on_shuffled_and_border_fixtures(self):
        self.assertTrue(is_pentagon(PENTAGON))
        self.assertEqual(set(grid_disk(PENTAGON, 1)), set(SHUFFLED_DISK) - {ISLAND})
        for cells in (BORDER, SHUFFLED_DISK, SHUFFLED_DISK[::-1]):
            weights = polygon_weights(cells)
            self.assertEqual(
                [sorted(weights.neighbors[row]) for row in range(len(cells))],
                h3_rows(cells, 1),
            )

    def test_row_standardization_includes_an_empty_island(self):
        self.assertEqual(h3_rows(BORDER, 1), [[2], [], [0, 3], [2]])
        border = polygon_weights(BORDER)
        border.transform = "r"
        self.assertEqual(
            [border.weights[row] for row in range(len(BORDER))],
            [[1.0], [], [0.5, 0.5], [1.0]],
        )

    def test_h3_disk_can_traverse_an_unlisted_cell(self):
        missing_bridge = [SECOND_BORDER, ISLAND, FIRST_BORDER]
        self.assertEqual(h3_rows(missing_bridge, 1), [[], [], []])
        self.assertEqual(h3_rows(missing_bridge, 2), [[2], [], [0]])

    def test_h3_radius_eight_boundary(self):
        origin, eighth, ninth = "83f363fffffffff", "83f325fffffffff", "83f324fffffffff"
        self.assertEqual(grid_distance(origin, eighth), 8)
        self.assertEqual(grid_distance(origin, ninth), 9)
        self.assertEqual(h3_rows([origin, eighth, ninth], 8), [[1], [0, 2], [1]])


if __name__ == "__main__":
    main()
