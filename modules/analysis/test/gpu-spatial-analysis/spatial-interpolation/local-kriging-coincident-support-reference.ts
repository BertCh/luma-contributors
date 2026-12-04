// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const SUPPORT_COORDINATE = Math.fround(0.7);
const COORDINATE_STEP = 2 ** -24;
// Consecutive binary32 words 0x3f333333 and 0x3f333332.
const LOWER_COORDINATE = SUPPORT_COORDINATE - COORDINATE_STEP;
export const TIGHT_KRIGING_SEARCH_RADIUS = 1e-8;

type CoincidentSupportCase = {
  name: string;
  center: readonly [number, number];
  positions: number[];
  observations: number[];
  supports: number[];
  admitted: boolean;
};

export const COINCIDENT_SUPPORT_CASES: readonly CoincidentSupportCase[] = [
  {
    name: 'singleton with weight 13',
    center: [SUPPORT_COORDINATE, 0],
    positions: [SUPPORT_COORDINATE, 0],
    observations: [7, 0, 0, 1],
    supports: [SUPPORT_COORDINATE, 0, 13, 0],
    admitted: true
  },
  {
    name: 'weights 3 and 4 coincide after a zero-weight row',
    center: [0, SUPPORT_COORDINATE],
    positions: [0, SUPPORT_COORDINATE],
    observations: [7, 0, 0, 1],
    supports: [2, -3, 0, 0, 0, SUPPORT_COORDINATE, 3, 0, 0, SUPPORT_COORDINATE, 4, 0],
    admitted: true
  },
  {
    name: 'all nine grid candidates precede the hit at the legacy center',
    center: [SUPPORT_COORDINATE, 0],
    // The nine distractors are 2e-8 from the rounded center, outside the legacy radius and
    // closer to that center than the exact sample (2^-24 away). The normal tie-margin test
    // would certify the full list as-is and miss the exact sample.
    positions: [
      ...Array.from({length: 9}, () => [LOWER_COORDINATE, 2e-8]).flat(),
      SUPPORT_COORDINATE,
      0
    ],
    observations: [...Array.from({length: 9}, () => [23, 0, 0, 1]).flat(), 7, 0, 0, 1],
    supports: [SUPPORT_COORDINATE, 0, 13, 0],
    admitted: true
  },
  {
    name: 'sample at the rounded center alone lies outside the radius',
    center: [SUPPORT_COORDINATE, 0],
    positions: [LOWER_COORDINATE, 0],
    observations: [23, 0, 0, 1],
    supports: [SUPPORT_COORDINATE, 0, 13, 0],
    admitted: false
  }
];

/** Closed form for these unit-sill, zero-mean scenes with an exact noiseless hit or an empty ball. */
export function predictCoincidentSupportOnCPU(scene: CoincidentSupportCase) {
  // Positive weights at one position reduce the quadrature to a point. The point covariance
  // and the exact sample's cross-covariance are both 1. An empty ball uses the unit-variance prior.
  const radius = Math.fround(TIGHT_KRIGING_SEARCH_RADIUS);
  for (let row = 0; row < scene.positions.length / 2; row++) {
    const distance = Math.hypot(
      Math.fround(scene.positions[row * 2]) - scene.center[0],
      Math.fround(scene.positions[row * 2 + 1]) - scene.center[1]
    );
    if (distance <= radius) {
      return {values: [scene.observations[row * 4], 0, 1, 1], status: 0, weights: [1]};
    }
  }
  return {values: [0, 1, 1, 0], status: 0, weights: [0]};
}

export const COINCIDENT_RANKING_SCENE = {
  positions: [SUPPORT_COORDINATE, 0, SUPPORT_COORDINATE, COORDINATE_STEP / 2],
  observations: [7, 0, 0, 1, 23, 0, 0, 1],
  supports: [SUPPORT_COORDINATE, 0, 13, 0],
  searchRadius: (17 / 16) * COORDINATE_STEP,
  neighborCount: 1,
  mode: 'ordinary' as const
};

export const COINCIDENT_AFFINE_SCENE = {
  positions: [
    SUPPORT_COORDINATE,
    0,
    SUPPORT_COORDINATE + COORDINATE_STEP,
    0,
    SUPPORT_COORDINATE,
    COORDINATE_STEP
  ],
  observations: [0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1],
  supports: [SUPPORT_COORDINATE, 0, 13, 0],
  searchRadius: 1.25 * COORDINATE_STEP,
  neighborCount: 3,
  mode: 'universal' as const
};

export const COINCIDENT_GRID_BOUNDARY_SCENE = {
  // The exact-center list holds row 0 and eight rows 1.2 steps away. The final row is
  // sqrt(1 + 0.9^2) steps from the exact center, but only 0.9 steps from the legacy center.
  positions: [
    SUPPORT_COORDINATE,
    0,
    ...Array.from({length: 8}, () => [SUPPORT_COORDINATE, 1.2 * COORDINATE_STEP]).flat(),
    LOWER_COORDINATE,
    0.9 * COORDINATE_STEP
  ],
  observations: [...Array.from({length: 9}, () => [7, 0, 0, 1]).flat(), 23, 0, 0, 1],
  supports: [SUPPORT_COORDINATE, 0, 13, 0],
  searchRadius: 2 * COORDINATE_STEP
};

export const COINCIDENT_OMITTED_ADMISSION_SCENE = {
  // Row 1 wins by legacy distance (half a step). The grid omits row 9, which is 1.35 steps
  // from the legacy center and sqrt(1 + 1.35^2) steps from the common position. Its admission
  // changes beyond the search radius and the retained prefix, so row 0 wins after recovery.
  positions: [
    SUPPORT_COORDINATE,
    0,
    LOWER_COORDINATE,
    0.5 * COORDINATE_STEP,
    ...Array.from({length: 7}, () => [SUPPORT_COORDINATE, 1.625 * COORDINATE_STEP]).flat(),
    LOWER_COORDINATE,
    1.35 * COORDINATE_STEP
  ],
  observations: [7, 0, 0, 1, 23, 0, 0, 1, ...Array.from({length: 8}, () => [31, 0, 0, 1]).flat()],
  supports: [SUPPORT_COORDINATE, 0, 13, 0],
  searchRadius: 1.4 * COORDINATE_STEP
};

const SMALL_COORDINATE = SUPPORT_COORDINATE * 2 ** -60;
const SMALL_COORDINATE_STEP = 2 ** -84;

export const COINCIDENT_TINY_RADIUS_SCENES = [
  {
    name: 'exact hit with an unchanged centroid',
    positions: [1, 1],
    observations: [7, 0, 0, 1],
    supports: [1, 1, 1, 0],
    searchRadius: 2 ** -63
  },
  {
    name: 'exact hit outside a full underflowed grid list',
    // The nine lower rows tie the exact row in float32 squared distance: (4 * 2^-84)^2 = 2^-164.
    positions: [
      ...Array.from({length: 9}, () => [SMALL_COORDINATE - 4 * SMALL_COORDINATE_STEP, 0]).flat(),
      SMALL_COORDINATE,
      0
    ],
    observations: [...Array.from({length: 9}, () => [23, 0, 0, 1]).flat(), 7, 0, 0, 1],
    supports: [SMALL_COORDINATE, 0, 13, 0],
    searchRadius: SMALL_COORDINATE_STEP / 4
  },
  {
    name: 'nonzero subnormal separation on the radius',
    // Row 0 is outside the closed ball. Row 1 is one subnormal step from the support.
    positions: [2 ** -148, 0, 2 ** -149, 0],
    observations: [23, 0, 0, 1, 7, 0, 0, 1],
    supports: [0, 0, 1, 0],
    searchRadius: 2 ** -149
  }
];
