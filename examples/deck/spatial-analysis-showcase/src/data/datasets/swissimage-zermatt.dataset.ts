// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DatasetInfo} from '../dataset-types';

export default {
  id: 'swissimage-zermatt',
  title: 'Zermatt orthophotos, 2018 and 2024 (SWISSIMAGE)',
  description:
    'Two natural-colour SWISSIMAGE orthophotos covering the upper Zermatt valley and the Matterhorn. The browser mosaics each year at 2048 × 2048 from swisstopo tiles.',
  license: 'swisstopo Open Government Data (OGD), free use with attribution',
  attribution: '© swisstopo',
  sourceUrl: 'https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10',
  approxBytes: 2_820_000,
  bbox: [7.62451171875, 45.951149686691394, 7.80029296875, 46.07323062540836]
} satisfies DatasetInfo;
