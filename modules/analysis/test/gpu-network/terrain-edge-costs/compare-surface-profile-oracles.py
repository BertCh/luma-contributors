# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Optional external comparison for the original ramp. It only uses in-memory datasets.

Run with Shapely >= 2, GEOS >= 3.10, rasterio, OSMnx and their ordinary dependencies.
This script is independent of the Node and headless test suites.
"""

import json
from itertools import pairwise
from math import dist, sqrt

import networkx
import numpy
import osmnx
import shapely
from rasterio.io import MemoryFile
from rasterio.sample import sample_gen
from rasterio.transform import from_origin


def sample_profile(dataset, line):
    coordinates = list(shapely.segmentize(line, 1).coords)
    elevations = [float(sample[0]) for sample in sample_gen(dataset, coordinates)]
    positions_3d = [(east, north, height) for (east, north), height in zip(coordinates, elevations)]
    return {
        "coordinates": coordinates,
        "elevations": elevations,
        "length3D": sum(dist(start, end) for start, end in pairwise(positions_3d)),
    }


def compare_oracles():
    start = (0.5, 0.5)
    end = (4.5, 0.5)
    upper_left = (0.5, 2.5)
    upper_right = (2.5, 2.5)
    lower_right = (2.5, 0.5)
    ring = shapely.Polygon([start, lower_right, upper_right, upper_left]).exterior
    raster = numpy.array([
        [0.25, 0.5, 0.75, 1, 1.25],
        [0.125, 0.375, 0.625, 0.875, 1.125],
        [0, 0.25, 0.5, 0.75, 1],
    ], dtype="float64")
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=5, height=3, count=1, dtype=raster.dtype,
            transform=from_origin(0, 3, 1, 1),
        ) as dataset:
            dataset.write(raster, 1)
            forward = sample_profile(dataset, shapely.LineString([start, end]))
            reverse = sample_profile(dataset, shapely.LineString([end, start]))
            turn = sample_profile(dataset, shapely.LineString([upper_left, upper_right, upper_left]))
            closed = sample_profile(dataset, ring)

    numpy.testing.assert_array_equal(forward["coordinates"], [
        (0.5, 0.5), (1.5, 0.5), (2.5, 0.5), (3.5, 0.5), (4.5, 0.5),
    ])
    numpy.testing.assert_array_equal(forward["elevations"], [0, 0.25, 0.5, 0.75, 1])
    numpy.testing.assert_array_equal(reverse["elevations"], [1, 0.75, 0.5, 0.25, 0])
    numpy.testing.assert_array_equal(turn["elevations"], [0.25, 0.5, 0.75, 0.5, 0.25])
    numpy.testing.assert_array_equal(closed["elevations"], [
        0, 0.25, 0.5, 0.625, 0.75, 0.5, 0.25, 0.125, 0,
    ])
    numpy.testing.assert_allclose(
        [forward["length3D"], reverse["length3D"], turn["length3D"], closed["length3D"]],
        [sqrt(17), sqrt(17), sqrt(17), sqrt(17) + sqrt(65) / 2],
        rtol=1e-14,
    )

    network = networkx.MultiDiGraph()
    network.add_node(0, elevation=forward["elevations"][0])
    network.add_node(1, elevation=forward["elevations"][-1])
    network.add_edge(0, 1, key=0, length=dist(start, end))
    network.add_edge(1, 0, key=0, length=dist(start, end))
    network = osmnx.elevation.add_edge_grades(network)
    grades = [float(network.edges[0, 1, 0]["grade"]), float(network.edges[1, 0, 0]["grade"])]
    numpy.testing.assert_array_equal(grades, [0.25, -0.25])

    # The GPU ring has implicit closure. Shapely repeats the first coordinate.
    closed["coordinates"].pop()
    closed["elevations"].pop()
    return {"forward": forward, "reverse": reverse, "turn": turn, "ring": closed, "grades": grades}


if __name__ == "__main__":
    print(json.dumps(compare_oracles(), indent=2))
