// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {defineScene} from '../scene';
import type {SentinelL2AOptions} from './sentinel-l2a.display';

export default defineScene<SentinelL2AOptions>({
  id: 'sentinel-l2a',
  title: 'Sentinel-2 surface reflectance',
  chapter: 'raster',
  order: 31,
  summary:
    'Clear pixels from four Sentinel-2 acquisitions form a 10 m vegetation and burn-ratio mosaic near the Dixie Fire.',
  contributors: [
    'GPURasterWindow',
    'GPURasterBandCalibration',
    'addRasterStackAlignmentRecipe',
    'GPURasterNDVI',
    'GPURasterNBR',
    'GPURasterMedoidComposite',
    'GPURasterMosaic'
  ],
  datasets: [],
  initialView: {longitude: -120.996, latitude: 40.18, zoom: 14.5, bearing: 0, pitch: 0},
  furniture: {scaleBar: true},
  options: [
    {
      kind: 'select',
      id: 'product',
      label: 'Mosaic layer',
      default: 'vegetation',
      apply: 'param',
      options: [
        {value: 'vegetation', label: 'NDVI'},
        {value: 'burnRatio', label: 'Normalized burn ratio'},
        {value: 'sourceIndex', label: 'Winning window'}
      ]
    },
    {kind: 'button', id: 'copyRecord', label: 'Copy computation record'}
  ],
  readouts: [
    {id: 'coverage', label: 'Valid 10 m cells'},
    {id: 'fallback', label: 'Cells from east window', format: 'integer'},
    {id: 'recorded', label: 'Computation record', hood: true},
    {id: 'inputSource', label: 'Source'}
  ],
  legends: state =>
    state.product === 'sourceIndex'
      ? [
          {
            kind: 'categories',
            title: 'Winning window',
            entries: [
              {label: 'West window', color: [43, 141, 170], shape: 'swatch'},
              {label: 'East window', color: [222, 131, 62], shape: 'swatch'}
            ]
          }
        ]
      : [],
  story: [
    {
      id: 'surface-reflectance',
      title: 'Screen clouds before interpolation',
      textAlternative:
        'A crop near the Dixie Fire shows vegetation contrast in a 10 metre raster. Transparent areas have no complete clear observation.',
      body: 'Red and near-infrared arrive at 10 m. Shortwave infrared and the scene classification arrive at 20 m. Coastal aerosol reflectance arrives at 60 m and is retained for audit. Only SCL labels 4, 5 and 6 pass the mask. Masking on the native grids prevents cloud values from bleeding into adjacent clear cells during resampling.',
      controls: ['product'],
      readouts: ['coverage']
    },
    {
      id: 'provenance',
      title: 'Follow the mosaic seam',
      textAlternative:
        'Blue marks cells from the west temporal composite, and orange marks cells from the east composite. Clear cells in the west take priority in the overlap.',
      body: 'Each window chooses the observed NDVI and burn-ratio pair closest to its other clear observations. The mosaic uses the first valid window in the overlap. Use **Copy computation record** to inspect asset URLs, native windows, effective calibration and graph nodes. Contains modified Copernicus Sentinel data (2021–2023), served by Element 84 Earth Search.',
      options: {product: 'sourceIndex'},
      controls: ['product', 'copyRecord'],
      readouts: ['fallback', 'recorded', 'inputSource']
    }
  ],
  async create(context) {
    const {createSentinelL2AScene} = await import('./index');
    return createSentinelL2AScene(context);
  }
});
