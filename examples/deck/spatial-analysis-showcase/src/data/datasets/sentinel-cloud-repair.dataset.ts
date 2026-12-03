// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DatasetInfo} from '../dataset-types';

export default {
  id: 'sentinel-cloud-repair',
  title: 'Sentinel-2 cloud-repair pairs: Pilbara and Colorado Plateau',
  description:
    'Two 41 km Sentinel-2 Level-2A views of cloud fields over the Pilbara and Colorado Plateau, shown at 20 m per pixel. The browser reads Earth Search GeoTIFF overviews and derives cloud and shadow masks for a 40 m repair grid over the same area.',
  license: 'Copernicus Sentinel data legal notice; free, full and open access with attribution',
  attribution: 'Contains modified Copernicus Sentinel data (2026)',
  sourceUrl: 'https://element84.com/earth-search/',
  approxBytes: 101_000_000,
  bbox: [-110.6015488215963, -22.252928552653138, 118.55577491277359, 36.745904151504256]
} satisfies DatasetInfo;
