# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Verify the GPU test's identical projected polygon and reference with exactextract 0.3.0.

Requires exactextract==0.3.0 and numpy. Run from any directory with Python 3.
The committed float32 vertices are the ones uploaded by the GPU spec. Neither
reader reconstructs the geometry or projects it independently.
"""

import json
from math import isclose
from pathlib import Path

import numpy as np
from exactextract import exact_extract
from exactextract.raster import NumPyRasterSource


fixture = json.loads(Path(__file__).with_name("projected-h3-fixture.json").read_text())
width, height = fixture["width"], fixture["height"]
column_step, _, left, _, row_step, top = fixture["affine"]
pixel_area = abs(column_step * row_step)
values = np.array(fixture["values"], dtype=np.float32).reshape(height, width)
mask = np.array(fixture["validity"], dtype=bool).reshape(height, width)
vertices = fixture["vertices"]
feature = {
    "type": "Feature",
    "geometry": {"type": "Polygon", "coordinates": [vertices + [vertices[0]]]},
    "properties": {},
}


def extract(raster_values, operations):
    raster = NumPyRasterSource(
        raster_values, left, top + row_step * height, left + column_step * width, top, nodata=np.nan
    )
    return exact_extract(raster, [feature], operations)[0]["properties"]


observed = extract(np.where(mask, values, np.nan), ["mean", "count"])
covered = extract(np.ones_like(values), ["count"])
results = {
    "mean": observed["mean"],
    "validArea": observed["count"] * pixel_area,
    "coveredArea": covered["count"] * pixel_area,
}
# exactextract 0.3.0 stores each intersection fraction as float32 and accumulates in
# double precision. Budget one float32 ulp per fraction for rounding the coverage
# and a small double-precision allowance for the final accumulation.
expected = fixture["expected"]
fractions = (np.asarray(expected["areas"]) / pixel_area).reshape(height, width)
fraction_error = np.spacing(fractions.astype(np.float32)).astype(np.float64)
valid_fraction_error = fraction_error[mask]
minimum_weight = np.sum(fractions[mask]) - np.sum(valid_fraction_error)
tolerances = {
    "mean": np.dot(np.abs(values[mask].astype(np.float64) - expected["mean"]), valid_fraction_error) / minimum_weight,
    "validArea": pixel_area * np.sum(valid_fraction_error),
    "coveredArea": pixel_area * np.sum(fraction_error),
}
for field, result in results.items():
    reference = expected[field]
    accumulation_error = 32 * np.finfo(np.float64).eps * max(abs(reference), 1)
    tolerance = tolerances[field] + accumulation_error
    if not isclose(result, reference, rel_tol=0, abs_tol=tolerance):
        raise ValueError(
            f"{field}: exactextract returned {result}; fixture expected {reference} ± {tolerance}"
        )

print(json.dumps(results, indent=2))
