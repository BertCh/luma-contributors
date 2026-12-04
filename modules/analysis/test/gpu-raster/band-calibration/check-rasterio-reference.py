# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Verify the synthetic fixtures offline with Rasterio and NumPy.

Rasterio reads native pixels and metadata from a small in-memory GeoTIFF.
The independent application validity flags are intersected with native nodata.
https://sentiwiki.copernicus.eu/web/s2-products
https://rasterio.readthedocs.io/en/stable/topics/masks.html
"""

import json
from pathlib import Path

import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin


def read_reference(case, width, height):
    encoding = case["encoding"]
    sentinel = encoding["kind"] == "sentinel-2-l2a-dn"
    nodata = 0 if sentinel else case.get("noDataValue")
    raw = np.asarray(case["samples"], dtype=case["format"]).reshape(height, width)
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=width,
            height=height,
            count=1,
            dtype=raw.dtype.name,
            transform=from_origin(500000, 4100000, 10, 10),
            nodata=nodata,
        ) as dataset:
            dataset.write(raw, 1)
            if encoding["kind"] == "asset-scale-offset":
                dataset.scales = (case["scale"],)
                dataset.offsets = (case["offset"],)
        with memory.open() as dataset:
            native_samples = dataset.read(1).ravel()
            valid = np.isfinite(native_samples)
            if np.issubdtype(native_samples.dtype, np.floating):
                # GDAL's implicit float nodata mask uses an approximate comparison. The
                # contributor compares the native float32 value exactly, even one ULP away.
                if dataset.nodata is not None:
                    valid &= native_samples != native_samples.dtype.type(dataset.nodata)
            else:
                valid &= dataset.read_masks(1).ravel() != 0
            valid &= np.asarray(case["sourceValidity"]) != 0
            samples = native_samples[valid].astype(np.float64)
            if sentinel:
                baseline = tuple(map(int, encoding["processingBaseline"].split(".")))
                boa_add_offset = -1000 if baseline >= (4, 0) else 0
                calibrated = (samples + boa_add_offset) / 10000
            else:
                calibrated = samples * dataset.scales[0] + dataset.offsets[0]
    reflectance = np.full(width * height, np.nan, dtype=np.float32)
    with np.errstate(over="ignore"):
        published = calibrated.astype(np.float32)
    valid_locations = np.flatnonzero(valid)
    representable = np.isfinite(published)
    reflectance[valid_locations[representable]] = published[representable]
    valid[valid_locations[~representable]] = False
    return reflectance, valid


if __name__ == "__main__":
    fixtures = json.loads(Path(__file__).with_name("band-calibration-fixtures.json").read_text())
    for fixture in fixtures["cases"]:
        actual, validity = read_reference(fixture, fixtures["width"], fixtures["height"])
        expected = np.asarray(fixture["expected"], dtype=np.float32)
        np.testing.assert_array_equal(validity, np.isfinite(expected), err_msg=fixture["name"])
        np.testing.assert_array_equal(actual, expected, err_msg=fixture["name"])
        print(fixture["name"], "matches Rasterio/NumPy")
