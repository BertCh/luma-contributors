// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  defineLensScenario,
  TABLE_LENS_RUNGS
} from '../../../computation-lenses/define-lens-scenarios';
import {
  RASTER_RECONSTRUCTION_ERROR_DATASET,
  RASTER_RECONSTRUCTION_ERROR_SCENARIO_ID,
  RASTER_RECONSTRUCTION_ERROR_TITLE
} from './reconstruction-error-metadata';

defineLensScenario({
  id: RASTER_RECONSTRUCTION_ERROR_SCENARIO_ID,
  element: 'GPURepresentationErrorReport',
  title: RASTER_RECONSTRUCTION_ERROR_TITLE,
  rungs: TABLE_LENS_RUNGS,
  dataset: RASTER_RECONSTRUCTION_ERROR_DATASET,
  example: {
    path: '../gpu-raster/computation-pack/reconstruction-error/reconstruction-error.example.ts'
  },
  presentation: {
    primaryOutputCaptureId:
      'gpu-raster-representation-error-report-snapshots-neuralReconstruction-0'
  },
  load: () => import('./reconstruction-error.run')
});
