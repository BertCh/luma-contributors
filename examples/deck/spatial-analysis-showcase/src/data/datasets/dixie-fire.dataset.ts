// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DatasetInfo} from '../dataset-types';

export default {
  id: 'dixie-fire',
  title: 'Dixie Fire before/after, Greenville CA (Sentinel-2, WorldCover, DEM)',
  description:
    'Live Sentinel-2 reflectance and scene classification, ESA WorldCover 2021 and AWS terrain across the full Dixie burn region on a 200 m UTM grid.',
  license:
    'Copernicus Sentinel data: free, full and open; ESA WorldCover: CC BY 4.0; terrain: AWS Terrain Tiles',
  attribution:
    'Contains modified Copernicus Sentinel data 2021 from Element 84 Earth Search. © ESA WorldCover project 2021 via Microsoft Planetary Computer. Terrain from AWS Terrain Tiles / USGS 3DEP.',
  sourceUrl: 'https://registry.opendata.aws/sentinel-2-l2a-cogs/',
  approxBytes: 62_000_000,
  bbox: [-121.59765, 39.80499, -120.1071, 40.84026]
} satisfies DatasetInfo;
