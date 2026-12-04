# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Independently verify the embedded original TIFF fixtures with GDAL Python bindings."""

import base64
import json
import math
from pathlib import Path
import re

from osgeo import gdal


def verify_window(dataset, expected):
    window = expected['window']
    left, top, _, _ = window
    origin_x, column_scale, row_shear, origin_y, column_shear, row_scale = dataset.GetGeoTransform()
    translated_x = origin_x + left * column_scale + top * row_shear
    translated_y = origin_y + left * column_shear + top * row_scale
    assert [column_scale, row_shear, translated_x, column_shear, row_scale, translated_y] == expected['affine']
    assert [translated_x + (column_scale + row_shear) / 2,
            translated_y + (column_shear + row_scale) / 2] == expected['firstCenter']
    for output_index, gdal_band_number in enumerate(expected['bands']):
        band = dataset.GetRasterBand(gdal_band_number)
        assert band.ReadAsArray(*window).ravel().tolist() == expected['values'][output_index]
        validity = (band.GetMaskBand().ReadAsArray(*window).ravel() != 0).tolist()
        assert validity == expected['validity'][output_index]


def verify_overview(dataset, expected):
    overview = dataset.GetRasterBand(expected['band']).GetOverview(expected['level'] - 1)
    assert [overview.XSize, overview.YSize] == expected['size']
    assert overview.ReadAsArray().ravel().tolist() == expected['values']
    assert (overview.GetMaskBand().ReadAsArray().ravel() != 0).tolist() == expected['validity']
    origin_x, column_scale, row_shear, origin_y, column_shear, row_scale = dataset.GetGeoTransform()
    column_ratio = dataset.RasterXSize / overview.XSize
    row_ratio = dataset.RasterYSize / overview.YSize
    affine = [column_scale * column_ratio, row_shear * row_ratio, origin_x,
              column_shear * column_ratio, row_scale * row_ratio, origin_y]
    assert affine == expected['affine']
    assert [origin_x + (affine[0] + affine[1]) / 2,
            origin_y + (affine[3] + affine[4]) / 2] == expected['firstCenter']
    assert [math.hypot(affine[0], affine[3]), math.hypot(affine[1], affine[4])] == expected['nativeResolution']


def main():
    gdal.UseExceptions()
    fixture = Path(__file__).with_name('raster-window-tiff.ts').read_text(encoding='utf-8')
    oracle = json.loads(Path(__file__).with_name('raster-window-gdal.json').read_text(encoding='utf-8'))
    for symbol, window_name in (('AREA_TIFF', 'area'), ('POINT_TIFF', 'point')):
        expression = re.search(rf'export const {symbol} =([^;]+);', fixture).group(1)
        data = base64.b64decode(''.join(re.findall(r"'([^']+)'", expression)))
        path = f'/vsimem/contributors-{symbol}.tif'
        gdal.FileFromMemBuffer(path, data)
        dataset = None
        try:
            dataset = gdal.Open(path)
            expected = oracle[window_name]
            assert dataset.GetSpatialRef().GetAuthorityCode(None) == oracle['authorityCode']
            assert dataset.GetMetadataItem('AREA_OR_POINT') == expected['registration']
            calibration = oracle['calibration']
            calibrated_band = dataset.GetRasterBand(calibration['band'])
            assert calibrated_band.GetScale() == calibration['scale']
            assert calibrated_band.GetOffset() == calibration['offset']
            verify_window(dataset, expected)
            if window_name == 'area':
                verify_overview(dataset, oracle['overview'])
        finally:
            dataset = None
            gdal.Unlink(path)


if __name__ == '__main__':
    main()
