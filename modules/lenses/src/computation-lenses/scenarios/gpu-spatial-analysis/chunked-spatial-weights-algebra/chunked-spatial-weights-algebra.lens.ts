// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {defineLensScenario, TABLE_LENS_RUNGS} from '../../../define-lens-scenarios';

export const CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID =
  'gpu-spatial-analysis.chunked-spatial-weights-algebra';

export const CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_DATASET = {
  id: 'synthetic-five-row-spatial-weights/2',
  source: 'Synthetic directed weights authored for this example',
  licence: 'MIT'
};

defineLensScenario({
  id: CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID,
  element: 'GPUChunkedSpatialWeightsAlgebra',
  title: 'Mask the same spatial weights in two chunks and one CSR',
  rungs: TABLE_LENS_RUNGS,
  dataset: CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_DATASET,
  example: {
    path: 'scenarios/gpu-spatial-analysis/chunked-spatial-weights-algebra/chunked-spatial-weights-algebra.example.ts'
  },
  presentation: {
    primaryOutputCaptureId: `${CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID}-snapshots-chunk1Weights-0`
  },
  async load() {
    const {run, describeStructure} = await import('./chunked-spatial-weights-algebra.run');
    return {run: device => run(device), describeStructure};
  }
});
