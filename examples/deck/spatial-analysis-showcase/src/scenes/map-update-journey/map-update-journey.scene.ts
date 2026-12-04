// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';

export type MapUpdateSceneOptions = {view: 'imagery' | 'mask' | 'update'};

export const MAP_UPDATE_COLORS = {
  unobserved: [163, 121, 178],
  building: [42, 128, 116],
  background: [223, 227, 231],
  extra: [29, 128, 108, 185],
  matched: [63, 109, 159, 155],
  survey: [195, 84, 47]
} as const;

export default defineScene<MapUpdateSceneOptions>({
  id: 'map-update-journey',
  title: 'Building footprints from imagery',
  chapter: 'raster',
  order: 22,
  summary:
    'Classify a tiled image, compare extracted building footprints with a survey, and export the update.',
  contributors: [
    'GPURasterWindow',
    'GPUTiledInference',
    'GPURasterMaskPolygons',
    'GPURasterMaskPolygonSimplification',
    'GPUFootprintRegularization',
    'GPUPredictionReconciliation',
    'GPUClassificationAgreement'
  ],
  datasets: [],
  initialView: {longitude: 0.000108, latitude: -0.000072, zoom: 20},
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {
    scaleBar: {units: 'metric'},
    credit: 'Original generated image and survey footprints, vis.gl contributors',
    caveat: 'The generated scene uses a brightness threshold. Benchmark accuracy is unmeasured.'
  },
  options: [
    {
      kind: 'select',
      id: 'view',
      label: 'View',
      apply: 'param',
      default: 'update',
      options: [
        {value: 'imagery', label: 'Imagery'},
        {value: 'mask', label: 'Building mask'},
        {value: 'update', label: 'Footprints and survey'}
      ]
    },
    {kind: 'button', id: 'download', label: 'Download GeoParquet'}
  ],
  readouts: [
    {id: 'matches', label: 'Footprints'},
    {id: 'confusion', label: 'Building pixels'},
    {id: 'agreement', label: 'Overall pixel agreement'},
    {id: 'insufficient-coverage', label: 'Unmatched with incomplete imagery'}
  ],
  legends: ({view}) =>
    view === 'update'
      ? [
          {
            kind: 'categories',
            title: 'Footprints',
            entries: [
              {value: 0, label: 'Matched prediction', color: MAP_UPDATE_COLORS.matched},
              {value: 1, label: 'Extra prediction', color: MAP_UPDATE_COLORS.extra},
              {value: 2, label: 'Survey outline', color: MAP_UPDATE_COLORS.survey}
            ]
          }
        ]
      : [
          {
            kind: 'categories',
            title: view === 'mask' ? 'Building mask' : 'Imagery',
            entries: [
              ...(view === 'mask'
                ? [
                    {value: 0, label: 'Background', color: MAP_UPDATE_COLORS.background},
                    {value: 1, label: 'Building', color: MAP_UPDATE_COLORS.building}
                  ]
                : []),
              {value: 2, label: 'No valid observation', color: MAP_UPDATE_COLORS.unobserved}
            ]
          }
        ],
  story: [
    {
      id: 'observe',
      title: 'Inspect the image',
      textAlternative:
        'Three bright roofs sit among darker background cells on the generated image.',
      body: 'Each pixel is a calibrated brightness sample. Violet marks invalid samples, including one above a surveyed roof.',
      options: {view: 'imagery'},
      controls: ['view']
    },
    {
      id: 'classify',
      title: 'Classify the image in overlapping tiles',
      textAlternative:
        'Two of the three bright roofs cross tile boundaries. Two violet cells have no valid observations.',
      body: 'The supplied brightness threshold labels three roofs. The agreement report excludes the two violet cells with no valid observation.',
      options: {view: 'mask'},
      controls: ['view'],
      readouts: ['confusion', 'agreement']
    },
    {
      id: 'compare',
      title: 'Review the footprint changes',
      textAlternative:
        'Survey outlines match two predictions. One roof is shifted, one is new, and one survey location is empty.',
      body: 'Orange lines are the survey. Two predictions match and the southwestern footprint is extra. A missing observation inside the northeastern survey outline leaves that unmatched footprint unassessed.',
      options: {view: 'update'},
      controls: ['view'],
      readouts: ['matches', 'insufficient-coverage']
    },
    {
      id: 'export',
      title: 'Export the footprint update',
      textAlternative:
        'The download contains three polygons and the survey identities of both matches.',
      body: 'Download the new geometries with matched survey IDs and change flags. The file also carries input attribution and the computation identity.',
      options: {view: 'update'},
      controls: ['download'],
      readouts: ['matches']
    }
  ],
  create: async context => {
    const {createMapUpdateJourneyScene} = await import('./map-update-journey.display');
    return createMapUpdateJourneyScene(context);
  }
});
