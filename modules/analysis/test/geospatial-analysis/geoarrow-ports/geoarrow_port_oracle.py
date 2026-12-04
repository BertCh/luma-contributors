# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Independent pyarrow and GeoPandas oracle for the TypeScript multipolygon fixture.

Use --ipc FILE, or --ipc - for stdin, to check the materializer's IPC stream. Use
--check-fixture to check the original PyArrow slices against Shapely WKT values.
"""

import argparse
import json
import sys

import geopandas
import pyarrow
from shapely import from_wkt


ORIGIN = (2**35, -(2**36))
CRS = "EPSG:3857"
SOURCE_ROWS = [42, 43, 44, 45]
EXPECTED_WKT = [
    "MULTIPOLYGON (((0 0, 8 0, 8 8, 0 8, 0 0), (2 2, 2 6, 6 6, 6 2, 2 2)), "
    "((12 0, 14 0, 12 2, 12 0)))",
    "MULTIPOLYGON EMPTY",
    None,
    "MULTIPOLYGON (((-6 0, -4 0, -6 2, -6 0)))",
]


def absolute_ring(points):
    return [[ORIGIN[0] + first, ORIGIN[1] + second] for first, second in points]


def make_reference_table():
    coordinate = pyarrow.list_(pyarrow.field("xy", pyarrow.float64(), nullable=False), 2)
    ring = pyarrow.list_(pyarrow.field("vertices", coordinate, nullable=False))
    polygon = pyarrow.list_(pyarrow.field("rings", ring, nullable=False))
    multipolygon = pyarrow.list_(pyarrow.field("polygons", polygon, nullable=False))

    first = [
        [
            absolute_ring([(0, 0), (8, 0), (8, 8), (0, 8), (0, 0)]),
            absolute_ring([(2, 2), (2, 6), (6, 6), (6, 2), (2, 2)]),
        ],
        [absolute_ring([(12, 0), (14, 0), (12, 2), (12, 0)])],
    ]
    last = [[absolute_ring([(-6, 0), (-4, 0), (-6, 2), (-6, 0)])]]
    pad = [[absolute_ring([(40, 0), (41, 0), (40, 1), (40, 0)])]]
    chunks = [
        pyarrow.array([pad, first, [], pad], type=multipolygon).slice(1, 2),
        pyarrow.array([pad, None, last, pad], type=multipolygon).slice(1, 2),
    ]
    field = pyarrow.field(
        "geometry",
        multipolygon,
        metadata={
            "ARROW:extension:name": "geoarrow.multipolygon",
            "ARROW:extension:metadata": json.dumps(
                {"crs": CRS, "crs_type": "authority_code", "epoch": 2020}
            ),
        },
    )
    return pyarrow.Table.from_arrays(
        [pyarrow.chunked_array(chunks), pyarrow.array(SOURCE_ROWS, type=pyarrow.uint32())],
        schema=pyarrow.schema([field, pyarrow.field("sourceFeatureRows", pyarrow.uint32())]),
    )


def check_round_trip(table, reference):
    table.validate(full=True)
    if table.column("geometry").to_pylist() != reference.column("geometry").to_pylist():
        raise ValueError("PyArrow geometry differs in topology, order, coordinates or validity")
    if table.column("sourceFeatureRows").to_pylist() != SOURCE_ROWS:
        raise ValueError("GeoArrow lineage does not match the four original source rows")
    geometry = geopandas.GeoDataFrame.from_arrow(table).geometry
    if geometry.crs.to_epsg() != 3857:
        raise ValueError("GeoPandas did not retain EPSG:3857")
    translated = geometry.translate(xoff=-ORIGIN[0], yoff=-ORIGIN[1])
    for index, (actual, wkt) in enumerate(zip(translated, EXPECTED_WKT)):
        if wkt is None:
            if actual is not None:
                raise ValueError(f"Expected a null geometry in row {index}")
        elif actual is None or not actual.equals_exact(from_wkt(wkt), tolerance=0):
            raise ValueError(f"Geometry differs from independent WKT for row {index}")
    if geometry.is_empty.tolist() != [False, True, False, False]:
        raise ValueError("GeoPandas did not distinguish a valid empty from a null")


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    mode = arguments.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ipc", help="Arrow IPC stream emitted by the materializer, or '-' for stdin")
    mode.add_argument("--check-fixture", action="store_true", help="Check only the Python fixture")
    options = arguments.parse_args()
    reference = make_reference_table()
    if options.check_fixture:
        check_round_trip(reference, reference)
    else:
        source = sys.stdin.buffer if options.ipc == "-" else options.ipc
        with pyarrow.ipc.open_stream(source) as reader:
            check_round_trip(reader.read_all(), reference)
