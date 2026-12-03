// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {registerDefaultViewPack} from '../../../computation-views/registry/default-registry';
import {registerLensScenarios, TABLE_LENS_RUNGS} from '../../define-lens-scenarios';
import {getSplatViewPack} from './pack';
import {
  SPLAT_COLLISION_DATASET,
  SPLAT_COLLISION_QUERY_SCENARIO_ID,
  SPLAT_MAST_DATASET,
  SPLAT_RELIGHT_SCENARIO_ID,
  SPLAT_TRAINING_DATASET,
  SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
  SPLAT_TRAINING_STEP_SCENARIO_ID,
  SPLAT_WALKABLE_DATASET,
  SPLAT_WALKABLE_SURFACE_SCENARIO_ID
} from './scenario-ids';

registerDefaultViewPack(getSplatViewPack());

registerLensScenarios({rungs: TABLE_LENS_RUNGS}, [
  {
    id: SPLAT_RELIGHT_SCENARIO_ID,
    element: 'GPUSplatRelight',
    title: 'Sun and sky on the synthetic summit mast',
    dataset: SPLAT_MAST_DATASET,
    presentation: {primaryOutputCaptureId: `${SPLAT_RELIGHT_SCENARIO_ID}-snapshots-relitColors-0`},
    load: () => import('./splat-relight.run')
  },
  {
    id: SPLAT_WALKABLE_SURFACE_SCENARIO_ID,
    element: 'GPUSplatWalkableSurface',
    title: 'A floor with blocked headroom',
    dataset: SPLAT_WALKABLE_DATASET,
    presentation: {
      primaryOutputCaptureId: `${SPLAT_WALKABLE_SURFACE_SCENARIO_ID}-snapshots-slowness-0`
    },
    load: () => import('./splat-walkable-surface.run')
  },
  {
    id: SPLAT_TRAINING_STEP_SCENARIO_ID,
    element: 'GPUSplatTrainingStep',
    title: 'One Adam update for a two-layer pixel',
    dataset: SPLAT_TRAINING_DATASET,
    presentation: {primaryOutputCaptureId: `${SPLAT_TRAINING_STEP_SCENARIO_ID}-snapshots-loss-0`},
    load: () => import('./splat-training-step.run')
  },
  {
    id: SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
    element: 'GPUSplatTrainingStep',
    title: 'A resumed training update refused after tile overflow',
    dataset: SPLAT_TRAINING_DATASET,
    presentation: {
      primaryOutputCaptureId: `${SPLAT_TRAINING_REFUSAL_SCENARIO_ID}-snapshots-candidateOverflow-0`
    },
    load: async () => ({run: (await import('./splat-training-step.run')).runRefusal})
  },
  {
    id: SPLAT_COLLISION_QUERY_SCENARIO_ID,
    element: 'GPUSplatCollisionQuery',
    title: 'Overlap, exact touch and contact tolerance at two sigma',
    dataset: SPLAT_COLLISION_DATASET,
    presentation: {
      primaryOutputCaptureId: `${SPLAT_COLLISION_QUERY_SCENARIO_ID}-snapshots-nearestMargin-0`
    },
    load: () => import('./splat-collision-query.run')
  }
]);

export {getSplatViewPack, SPLAT_COMPUTATION_PACK_ID} from './pack';
export {
  SPLAT_COLLISION_QUERY_SCENARIO_ID,
  SPLAT_RELIGHT_SCENARIO_ID,
  SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
  SPLAT_TRAINING_STEP_SCENARIO_ID,
  SPLAT_WALKABLE_SURFACE_SCENARIO_ID
} from './scenario-ids';
