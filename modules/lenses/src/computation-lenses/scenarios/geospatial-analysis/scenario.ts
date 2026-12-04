// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createLensScenarioDescriptor, TABLE_LENS_RUNGS} from '../../define-lens-scenarios';
import {
  DATUM_GRID_DATASET,
  DATUM_GRID_TRANSFORM_ELEMENT,
  DATUM_GRID_TRANSFORM_SCENARIO_ID
} from './pack';

export const DATUM_GRID_TRANSFORM_SCENARIO = createLensScenarioDescriptor({
  id: DATUM_GRID_TRANSFORM_SCENARIO_ID,
  element: DATUM_GRID_TRANSFORM_ELEMENT,
  title: 'A forward datum shift at the grid edge',
  dataset: DATUM_GRID_DATASET,
  rungs: TABLE_LENS_RUNGS,
  presentation: {
    primaryOutputCaptureId: `${DATUM_GRID_TRANSFORM_SCENARIO_ID}-snapshots-transformedPositions-0`
  },
  load: () => import('./datum-grid-transform.run')
});
