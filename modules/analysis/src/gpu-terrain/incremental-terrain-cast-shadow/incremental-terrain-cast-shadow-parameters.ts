// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

export const INCREMENTAL_TERRAIN_CAST_SHADOW_ID = 'incremental-terrain-cast-shadow';
export const INCREMENTAL_TERRAIN_CAST_SHADOW_OPERATION = 'GPUIncrementalTerrainCastShadow';

/** Number of uint32 words in the edited elevation's half-open pixel rectangle. */
export const GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_EDIT_LENGTH = 4;

/** Caps the number of elevation samples visited by one dirty cell. */
export const GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_MAXIMUM_RADIUS = 256;

// First five words are the dirty-region seed rectangle and first stage. The rest are shared
// between planning and the cell shader, so both use exactly the same discrete traversal.
export const SHADOW_PLAN_DIRTY_WORD_COUNT = 5;
export const SHADOW_PLAN_WORDS = {
  xMajor: 5,
  slopeFixed: 6,
  travelSign: 7,
  maximumMajorSteps: 8,
  groundStep: 9,
  referenceCurvature: 10
} as const;
export const SHADOW_PLAN_WORD_COUNT = SHADOW_PLAN_WORDS.referenceCurvature + 1;
