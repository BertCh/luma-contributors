# luma.gl contributors
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Check the shared original fixture with in-memory GDAL reads (GDAL >= 3.11)."""

import json
from pathlib import Path

import numpy as np
from osgeo import gdal, osr


def resample(values, horizontal_factor, vertical_factor, source_transform, algorithm):
    """Pad with nodata to keep exact factor-sized footprints at the right/bottom."""
    height, width = values.shape
    target_width = (width + horizontal_factor - 1) // horizontal_factor
    target_height = (height + vertical_factor - 1) // vertical_factor
    padded_width = target_width * horizontal_factor
    padded_height = target_height * vertical_factor
    nodata = -99999
    continuous = algorithm == "average"
    source_type = gdal.GDT_Float64 if continuous else gdal.GDT_Int32
    source = gdal.GetDriverByName("MEM").Create(
        "", padded_width, padded_height, 1, source_type
    )
    spatial_reference = osr.SpatialReference()
    spatial_reference.ImportFromEPSG(3857)
    source.SetSpatialRef(spatial_reference)
    source.SetGeoTransform(source_transform)
    origin_x, pixel_width, row_rotation, origin_y, column_rotation, pixel_height = source_transform
    np.testing.assert_equal((row_rotation, column_rotation), (0, 0))
    padded = np.full(
        (padded_height, padded_width), nodata, dtype=np.float64 if continuous else np.int32
    )
    padded[:height, :width] = np.where(np.isfinite(values), values, nodata)
    band = source.GetRasterBand(1)
    band.SetNoDataValue(nodata)
    band.WriteArray(padded)
    target = gdal.Warp(
        "",
        source,
        format="MEM",
        resampleAlg=algorithm,
        outputBounds=(
            origin_x,
            origin_y + padded_height * pixel_height,
            origin_x + padded_width * pixel_width,
            origin_y,
        ),
        width=target_width,
        height=target_height,
        srcNodata=nodata,
        dstNodata=nodata,
        warpOptions=["MODE_TIES=MIN"] if not continuous else [],
    )
    actual = target.GetRasterBand(1).ReadAsArray().astype(np.float64)
    return np.where(actual == nodata, np.nan, actual), target.GetGeoTransform()


def restore_base(case, width, height):
    values = np.asarray(case["input"], dtype=np.float64)
    valid = (
        np.asarray(case["validity"], dtype=bool)
        & np.isfinite(values)
        & (values != case["noDataValue"])
    )
    calibrated = values * case.get("scale", 1) + case.get("offset", 0)
    return np.where(valid, calibrated, np.nan).reshape(height, width)


def check(fixture, key, algorithm):
    case = fixture[key]
    base = restore_base(case, fixture["width"], fixture["height"])
    expected_transforms = fixture["gdalGeoTransforms"]
    base_transform = expected_transforms[0]
    previous = base
    transform = base_transform
    horizontal_factor = 1
    vertical_factor = 1
    for level, expected in enumerate(case["expected"]):
        if level > 0:
            previous_height, previous_width = previous.shape
            horizontal_step = 2 if previous_width > 1 else 1
            vertical_step = 2 if previous_height > 1 else 1
            horizontal_factor *= horizontal_step
            vertical_factor *= vertical_step
            if algorithm == "average":
                previous, transform = resample(
                    base, horizontal_factor, vertical_factor, base_transform, algorithm
                )
            else:
                previous, transform = resample(
                    previous, horizontal_step, vertical_step, transform, algorithm
                )
        np.testing.assert_equal(
            previous.shape, tuple(fixture["levelShapes"][level]), err_msg=f"{key} level {level} shape"
        )
        np.testing.assert_allclose(
            transform, expected_transforms[level], rtol=0, atol=1e-10,
            err_msg=f"{key} level {level} geotransform",
        )
        np.testing.assert_allclose(
            previous.ravel(), np.asarray(expected, dtype=np.float64), rtol=0, atol=1e-10,
            err_msg=f"{key} level {level}",
        )


def main():
    gdal.UseExceptions()
    if int(gdal.VersionInfo()) < 3110000:
        raise RuntimeError("The mode tie oracle requires GDAL 3.11 or newer")
    fixture = json.loads(Path(__file__).with_name("raster-export-fixtures.json").read_text())
    check(fixture, "continuous", "average")
    check(fixture, "categorical", "mode")
    print("Continuous and categorical reference pyramids agree with GDAL reads.")


if __name__ == "__main__":
    main()
