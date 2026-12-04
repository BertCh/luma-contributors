// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createLensScenarioDescriptor, TABLE_LENS_RUNGS} from '../../define-lens-scenarios';
import {
  POINT_CLOUD_SURFACES_DATASET,
  POINT_CLOUD_SURFACES_ELEMENT,
  POINT_CLOUD_SURFACES_SCENARIO_ID
} from './pack';

export const POINT_CLOUD_SURFACES_SCENARIO = createLensScenarioDescriptor({
  id: POINT_CLOUD_SURFACES_SCENARIO_ID,
  element: POINT_CLOUD_SURFACES_ELEMENT,
  title: 'Terrain and canopy from classified points',
  dataset: POINT_CLOUD_SURFACES_DATASET,
  rungs: TABLE_LENS_RUNGS,
  presentation: {
    primaryOutputCaptureId: `${POINT_CLOUD_SURFACES_SCENARIO_ID}-snapshots-canopy-0`
  },
  load: () => import('./point-cloud-surfaces-operation.run')
});
