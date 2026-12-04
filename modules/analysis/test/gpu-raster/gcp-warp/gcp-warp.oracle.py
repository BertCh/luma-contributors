# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Optional GDAL check of the hand-derived sheared fixture. Requires osgeo bindings."""

import math
import struct

from osgeo import gdal, osr


def main():
    gdal.UseExceptions()
    ground_origin_x = 400_000_000
    ground_origin_y = 500_000_000
    reference = osr.SpatialReference()
    reference.SetLocalCS("Synthetic ground")
    reference.SetLinearUnits("metre", 1)
    ground_crs = reference.ExportToWkt()
    source = gdal.GetDriverByName("MEM").Create("", 5, 4, 1, gdal.GDT_Float32)
    values = [
        100 + 3 * column + 11 * row + 2 * column * row
        for row in range(4)
        for column in range(5)
    ]
    source.GetRasterBand(1).WriteRaster(0, 0, 5, 4, struct.pack("=20f", *values))
    source.SetGCPs(
        [
            gdal.GCP(ground_origin_x + 2 * column + row,
                     ground_origin_y - column - 2 * row, 0, column, row)
            for column, row in [(0, 0), (4, 0), (0, 4), (4, 4)]
        ],
        ground_crs,
    )

    transform = gdal.Transformer(source, None, ["SRC_METHOD=GCP_POLYNOMIAL", "MAX_GCP_ORDER=1"])
    success, (ground_x, ground_y, _) = transform.TransformPoint(False, 2.5, 1.5)
    withheld = (ground_origin_x + 6.5, ground_origin_y - 5.5)
    if not success or not all(
        math.isclose(actual, expected, abs_tol=1e-6, rel_tol=0)
        for actual, expected in zip((ground_x, ground_y), withheld)
    ):
        raise ValueError(f"Order-one withheld control mismatch: {(ground_x, ground_y)}")

    warped = gdal.Warp(
        "", source, format="MEM", polynomialOrder=1, errorThreshold=0,
        dstSRS=ground_crs, resampleAlg="near", width=3, height=2,
        outputBounds=(ground_origin_x + 4.75, ground_origin_y - 7.5,
                      ground_origin_x + 9.25, ground_origin_y - 4.5),
    )
    nearest = struct.unpack("=6f", warped.GetRasterBand(1).ReadRaster(0, 0, 3, 2))
    if nearest != (116, 121, 109, 129, 136, 126):
        raise ValueError(f"Order-one nearest warp mismatch: {nearest}")
    print(gdal.VersionInfo("--version"), "withheld:", (ground_x, ground_y), "nearest:", nearest)


if __name__ == "__main__":
    main()
