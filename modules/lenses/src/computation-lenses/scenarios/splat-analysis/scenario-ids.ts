// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const SPLAT_RELIGHT_SCENARIO_ID = 'splat-analysis.splat-relight';
export const SPLAT_WALKABLE_SURFACE_SCENARIO_ID = 'splat-analysis.splat-walkable-surface';
export const SPLAT_TRAINING_STEP_SCENARIO_ID = 'splat-analysis.splat-training-step';
export const SPLAT_TRAINING_REFUSAL_SCENARIO_ID =
  'splat-analysis.splat-training-step.candidate-overflow';
export const SPLAT_COLLISION_QUERY_SCENARIO_ID = 'splat-analysis.splat-collision-query';

export const SPLAT_MAST_DATASET = {
  id: 'synthetic-mountain-mast-splat-rows',
  licence: 'MIT',
  source:
    'First four levels of the south-west summit mast strut from the repository synthetic mountain survey, rebased to the strut foot. Lighting visibility and material normals are supplied fixture inputs.'
};

export const SPLAT_WALKABLE_DATASET = {
  id: 'synthetic-splat-headroom-strip',
  licence: 'MIT',
  source: 'Repository-authored three-column floor with an overhead obstacle in the east column.'
};

export const SPLAT_TRAINING_DATASET = {
  id: 'synthetic-projected-splat-training-pixel',
  licence: 'MIT',
  source:
    'Repository-authored one-pixel target with two overlapping projected Gaussian layers. The refusal fixture includes synthetic resumed optimizer state.'
};

export const SPLAT_COLLISION_DATASET = {
  id: 'synthetic-splat-contact-poses',
  licence: 'MIT',
  source:
    'Repository-authored two-sphere scene with overlap, exact tangency, positive margin within contact tolerance, separation and an invalid pose.'
};
