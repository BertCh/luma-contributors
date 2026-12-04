// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createLensScenarioDescriptor, FORMULA_LENS_RUNGS} from '../../../define-lens-scenarios';
import {CROSSING_DATASET} from './crossing-fixture';

export const CROSSING_ENCOUNTER_SCENARIO_ID =
  'gpu-spatial-analysis.trajectory-closest-approach.synthetic-crossing';
export const CROSSING_RECURSION_SCENARIO_ID = 'gpu-spatial-analysis.trajectory-recursions';
const EXAMPLE_DIRECTORY = 'scenarios/gpu-spatial-analysis/trajectory-intervals';

export const CROSSING_ENCOUNTER_SCENARIO = createLensScenarioDescriptor({
  id: CROSSING_ENCOUNTER_SCENARIO_ID,
  element: 'GPUTrajectoryClosestApproach',
  title: 'Two encounters between the same pair of tracks',
  dataset: CROSSING_DATASET,
  example: {path: `${EXAMPLE_DIRECTORY}/crossing-encounters.example.ts`},
  rungs: FORMULA_LENS_RUNGS,
  presentation: {primaryOutputCaptureId: `${CROSSING_ENCOUNTER_SCENARIO_ID}-snapshots-durations-0`},
  load: async () => (await import('./trajectory-intervals.run')).crossingEncounters
});

export const CROSSING_RECURSION_SCENARIO = createLensScenarioDescriptor({
  id: CROSSING_RECURSION_SCENARIO_ID,
  element: 'GPUTrajectoryRecursions',
  title: 'Time inside a disc and the first exit after each fix',
  dataset: CROSSING_DATASET,
  example: {path: `${EXAMPLE_DIRECTORY}/crossing-recursions.example.ts`},
  rungs: FORMULA_LENS_RUNGS,
  presentation: {
    primaryOutputCaptureId: `${CROSSING_RECURSION_SCENARIO_ID}-snapshots-residenceTimes-0`
  },
  load: async () => (await import('./trajectory-intervals.run')).crossingRecursions
});
