// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DatasetInfo} from '../dataset-types';

export default {
  id: 'ndvi-timeseries',
  title: 'Greenville NDVI time series 2017-2024 (Sentinel-2)',
  description:
    '16 cloud-screened summer NDVI mosaics from pinned Earth Search items at 200 m across the full Dixie Fire burn region and its recovery.',
  license: 'Copernicus Sentinel data: free, full and open',
  attribution:
    'Contains modified Copernicus Sentinel data 2017–2024, served by Element 84 Earth Search',
  sourceUrl: 'https://registry.opendata.aws/sentinel-2-l2a-cogs/',
  approxBytes: 282_000_000,
  bbox: [-121.59765, 39.80499, -120.1071, 40.84026]
} satisfies DatasetInfo;
