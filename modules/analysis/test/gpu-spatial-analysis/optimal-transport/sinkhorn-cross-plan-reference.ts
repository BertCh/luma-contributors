// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUSinkhornDivergenceParameterValues} from '../../../src/gpu-spatial-analysis/optimal-transport/sinkhorn-divergence-parameters';
import type {SinkhornDivergenceOperationProps} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence-operation';

export function makeCrossPlanProps() {
  return {
    id: 'sinkhorn-cross-plan',
    grid: {width: 2, height: 1, affine: [2, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    source: 'source',
    target: 'target',
    parameters: 'solver-parameters',
    maximumIterations: 2,
    transportRadius: 1,
    output: {
      divergence: 'divergence',
      components: 'components',
      marginalError: 'marginal-error',
      crossPlan: {
        sourceLogMass: 'source-log-mass',
        targetLogMass: 'target-log-mass',
        sourcePotential: 'source-potential',
        targetPotential: 'target-potential',
        epsilon: 'live-epsilon'
      },
      status: {
        converged: 'converged',
        iterationLimitReached: 'limit',
        iterationCount: 'iterations',
        invalidCount: 'invalid-inputs',
        approximation: 'solver-approximation'
      }
    }
  } satisfies SinkhornDivergenceOperationProps;
}

export const MASKED_LOG = Math.fround(-1e30);

/** Both marginals are uniform. Symmetry and row mass 1/2 fix the four weights. */
export function uniformCrossPlanReference(epsilon: number): number[] {
  // The squared distance between the pixel centers is four. Equal dual potentials within each
  // marginal cancel in the off-diagonal/diagonal ratio exp(-4/epsilon).
  const ratio = Math.exp(-4 / epsilon);
  const diagonal = 0.5 / (1 + ratio);
  const offDiagonal = ratio * diagonal;
  return [diagonal, offDiagonal, offDiagonal, diagonal];
}

/** After one fixed-epsilon iteration, a uniform source gives a constant target potential. */
export function provisionalCrossPlanReference(epsilon: number) {
  const ratio = Math.exp(-4 / epsilon);
  // The second half-update normalizes each row of b_j K_ij to the source marginal of 1/2.
  const firstRowSum = 0.75 + 0.25 * ratio;
  const secondRowSum = 0.75 * ratio + 0.25;
  const atomMass = [
    (0.5 * 0.75) / firstRowSum,
    (0.5 * 0.25 * ratio) / firstRowSum,
    (0.5 * 0.75 * ratio) / secondRowSum,
    (0.5 * 0.25) / secondRowSum
  ];
  const targetResidual =
    Math.abs(atomMass[0] + atomMass[2] - 0.75) + Math.abs(atomMass[1] + atomMass[3] - 0.25);
  return {atomMass, targetResidual};
}

const SOLVER_SETTINGS = {cellWidth: 2, cellHeight: 1, epsilon: 1};
const CONSTANT_PARAMETERS = getGPUSinkhornDivergenceParameterValues(SOLVER_SETTINGS);

export const CROSS_PLAN_FRAMES = [
  {
    name: 'converged split',
    source: Float32Array.of(2, 2),
    target: Float32Array.of(3, 3),
    parameters: CONSTANT_PARAMETERS,
    liveEpsilon: 1,
    converged: 1,
    limited: 0,
    invalidCount: 0,
    complete: 1,
    atomMass: uniformCrossPlanReference(1),
    sourceRows: [0, 0, 1, 1],
    targetRows: [0, 1, 0, 1],
    positions: [1, -0.5, 2, -0.5, 2, -0.5, 3, -0.5]
  },
  {
    name: 'budget-limited split',
    source: Float32Array.of(2, 2),
    target: Float32Array.of(3, 3),
    parameters: getGPUSinkhornDivergenceParameterValues({
      ...SOLVER_SETTINGS,
      epsilonStart: 8,
      scalingFactor: 0.5
    }),
    // The two target updates use 8 and 4. The final source update uses 2.
    liveEpsilon: 2,
    converged: 0,
    limited: 1,
    invalidCount: 0,
    complete: 0,
    atomMass: uniformCrossPlanReference(2),
    sourceRows: [0, 0, 1, 1],
    targetRows: [0, 1, 0, 1],
    positions: [1, -0.5, 2, -0.5, 2, -0.5, 3, -0.5]
  },
  {
    name: 'empty source',
    source: Float32Array.of(0, 0),
    target: Float32Array.of(3, 3),
    parameters: CONSTANT_PARAMETERS,
    liveEpsilon: NaN,
    converged: 0,
    limited: 0,
    invalidCount: 0,
    complete: 0,
    atomMass: [],
    sourceRows: [],
    targetRows: [],
    positions: []
  },
  {
    name: 'replayed point masses',
    source: Float32Array.of(0, 8),
    target: Float32Array.of(6, 0),
    parameters: CONSTANT_PARAMETERS,
    liveEpsilon: 1,
    converged: 1,
    limited: 0,
    invalidCount: 0,
    complete: 1,
    atomMass: [1],
    sourceRows: [1],
    targetRows: [0],
    positions: [2, -0.5]
  },
  {
    name: 'replayed point masses with invalid input',
    source: Float32Array.of(-1, 8),
    target: Float32Array.of(6, 0),
    parameters: CONSTANT_PARAMETERS,
    liveEpsilon: 1,
    converged: 1,
    limited: 0,
    invalidCount: 1,
    complete: 0,
    atomMass: [1],
    sourceRows: [1],
    targetRows: [0],
    positions: [2, -0.5]
  }
];

export const PROVISIONAL_FRAME = {
  ...CROSS_PLAN_FRAMES[1],
  name: 'asymmetric budget exit',
  target: Float32Array.of(3, 1),
  parameters: getGPUSinkhornDivergenceParameterValues({...SOLVER_SETTINGS, epsilon: 2}),
  ...provisionalCrossPlanReference(2)
};
