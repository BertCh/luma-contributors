// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DatasetInfo} from '../dataset-types';

export default {
  id: 'dixie-spectral',
  title: 'Dixie Fire six-band spectral evidence (Sentinel-2, 60 m)',
  description:
    'Live 60 m Earth Search mosaics span the full Dixie burn region on July 13 and September 21, 2021. Six reflectance bands and land masks support a native-sample Greenville focus.',
  license: 'Copernicus Sentinel data: free, full and open',
  attribution: 'Contains modified Copernicus Sentinel data 2021, served by Element 84 Earth Search',
  sourceUrl: 'https://registry.opendata.aws/sentinel-2-l2a-cogs/',
  approxBytes: 343_000_000,
  bbox: [-121.59741, 39.80516, -120.10661, 40.84062]
} satisfies DatasetInfo;
