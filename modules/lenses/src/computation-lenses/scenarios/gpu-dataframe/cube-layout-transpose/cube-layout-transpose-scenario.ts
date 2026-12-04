// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createLensScenarioDescriptor, FORMULA_LENS_RUNGS} from '../../../define-lens-scenarios';
import {registerLensScenario} from '../../../registry';

export const CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID = 'gpu-dataframe.cube-layout-transpose';
export const CUBE_LAYOUT_TRANSPOSE_DATASET_VERSION = 'synthetic-quay-counts-v1';
export const QUAY_CELL_NAMES: Readonly<Record<number, string>> = {
  701: 'North Quay',
  205: 'South Quay'
};
export const QUAY_PERIOD_NAMES: Readonly<Record<number, string>> = {
  90: 'Dawn',
  40: 'Midday',
  70: 'Dusk'
};

export const CUBE_LAYOUT_TRANSPOSE_SCENARIO = createLensScenarioDescriptor({
  id: CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID,
  element: 'GPUCubeLayoutTranspose',
  title: 'From counts by cell to counts by period',
  dataset: {
    id: CUBE_LAYOUT_TRANSPOSE_DATASET_VERSION,
    source:
      'Repository-authored counts for two quay cells and three periods, with one missing count.',
    licence: 'MIT'
  },
  example: {
    path: 'scenarios/gpu-dataframe/cube-layout-transpose/cube-layout-transpose.example.ts'
  },
  rungs: FORMULA_LENS_RUNGS,
  presentation: {
    primaryOutputCaptureId: `${CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID}-snapshots-periodMajorValues-0`
  },
  load: () => import('./cube-layout-transpose.run')
});

export function registerCubeLayoutTransposeScenario(): () => void {
  return registerLensScenario(CUBE_LAYOUT_TRANSPOSE_SCENARIO);
}
