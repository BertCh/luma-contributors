// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Position = readonly [number, number];

export type MutualInformationDesign = {
  observations: readonly Position[];
  candidates: readonly Position[];
  targets: readonly Position[];
  measurementErrorVariance: number;
  maximumIterations: number;
  model?: 'spherical' | 'gaussian';
  nugget?: number;
};

export const REDUNDANT_AND_INDEPENDENT_DESIGN: MutualInformationDesign = {
  observations: [[0.5, 0]],
  candidates: [
    [0, 0],
    [0, 0],
    [4.0625, 0],
    [4.125, 0],
    [10, 0]
  ],
  targets: [
    [0, 0],
    [4, 0]
  ],
  measurementErrorVariance: 1,
  maximumIterations: 5
};

export const CORRELATED_TARGETS_DESIGN: MutualInformationDesign = {
  observations: [
    [0.25, 0],
    [0.5, 0]
  ],
  candidates: [
    [0.125, 0],
    [0.5, 0],
    [0.75, 0],
    [1, 0],
    [3, 0]
  ],
  targets: [
    [0, 0],
    [0.5, 0],
    [0.5, 0]
  ],
  measurementErrorVariance: 0.5,
  nugget: 0.25,
  maximumIterations: 3
};

export const DIFFERENT_OBJECTIVE_DESIGN: MutualInformationDesign = {
  observations: [
    [0, 0],
    [0, 0]
  ],
  candidates: [
    [0, 0],
    [4.25, 0]
  ],
  targets: [
    [0, 0],
    [4, 0]
  ],
  measurementErrorVariance: 1,
  maximumIterations: 1
};

export const NOISELESS_FINITE_DESIGN: MutualInformationDesign = {
  observations: [[0.5, 0]],
  candidates: [
    [0.125, 0],
    [0.125, 0],
    [4.25, 0],
    [10, 0]
  ],
  targets: [
    [0, 0],
    [4, 0]
  ],
  measurementErrorVariance: 0,
  maximumIterations: 4
};

export const EXACT_REVELATION_DESIGN: MutualInformationDesign = {
  observations: [
    [4, 0],
    [4, 0]
  ],
  candidates: [
    [0, 0],
    [0, 0],
    [4, 0],
    [10, 0]
  ],
  targets: [
    [0, 0],
    [0, 0],
    [4, 0]
  ],
  measurementErrorVariance: 0,
  maximumIterations: 4
};

export const PLANAR_REVELATION_DESIGN: MutualInformationDesign = {
  observations: [],
  candidates: [
    [0, 0],
    [0, 4.25]
  ],
  targets: [
    [0, 0],
    [0, 4]
  ],
  measurementErrorVariance: 0,
  maximumIterations: 2
};

export function makeKnownTargetDesign(
  candidateDistance: number,
  reverse: boolean
): MutualInformationDesign {
  return {
    observations: reverse
      ? [
          [0, 0],
          [1, 0]
        ]
      : [
          [1, 0],
          [0, 0]
        ],
    candidates: [[candidateDistance, 0]],
    targets: [[0, 0]],
    measurementErrorVariance: 0,
    maximumIterations: 1
  };
}

export function makeWeakGaussianDesign(candidateDistance: number): MutualInformationDesign {
  return {
    observations: [],
    candidates: [[candidateDistance, 0]],
    targets: [[0, 0]],
    measurementErrorVariance: 0,
    maximumIterations: 1,
    model: 'gaussian'
  };
}

export const SMALL_PIVOT_DESIGN: MutualInformationDesign = {
  observations: [[0, 0]],
  candidates: [[2 ** -12, 0]],
  targets: [[0.25, 0]],
  measurementErrorVariance: 0,
  maximumIterations: 1,
  model: 'gaussian'
};

type Variable = {position: Position; measurement: boolean};

/** Dense float64 determinant using Gaussian elimination with partial row pivoting. */
function logDeterminant(input: readonly Variable[], design: MutualInformationDesign): number {
  const matrix = input.map(({position: first}, row) =>
    Float64Array.from(input, ({position: second, measurement}, column) => {
      const distance = Math.hypot(first[0] - second[0], first[1] - second[1]);
      const latentCorrelation =
        design.model === 'gaussian'
          ? Math.exp(-3 * distance ** 2)
          : distance < 1
            ? 1 - 1.5 * distance + 0.5 * distance ** 3
            : 0;
      return (
        latentCorrelation +
        (distance === 0 ? (design.nugget ?? 0) : 0) +
        (row === column && measurement ? design.measurementErrorVariance : 0)
      );
    })
  );
  let total = 0;
  for (let column = 0; column < matrix.length; column++) {
    let pivotRow = column;
    for (let row = column + 1; row < matrix.length; row++) {
      if (Math.abs(matrix[row][column]) > Math.abs(matrix[pivotRow][column])) {
        pivotRow = row;
      }
    }
    [matrix[column], matrix[pivotRow]] = [matrix[pivotRow], matrix[column]];
    const pivot = matrix[column][column];
    if (pivot === 0) {
      throw new Error('The determinant fixture must be nonsingular');
    }
    total += Math.log(Math.abs(pivot));
    for (let row = column + 1; row < matrix.length; row++) {
      const multiplier = matrix[row][column] / pivot;
      for (let entry = column + 1; entry < matrix.length; entry++) {
        matrix[row][entry] -= multiplier * matrix[column][entry];
      }
    }
  }
  return total;
}

/** Refactors joint covariances for every trial set, independently of the Schur update path. */
export function refactorMutualInformationDesign(design: MutualInformationDesign) {
  const existing: Variable[] = design.observations.map(position => ({position, measurement: true}));
  const targets: Variable[] = [];
  for (const position of design.targets) {
    if (
      !targets.some(
        targetVariable =>
          targetVariable.position[0] === position[0] && targetVariable.position[1] === position[1]
      )
    ) {
      targets.push({position, measurement: false});
    }
  }
  const existingDeterminant = logDeterminant(existing, design);
  const conditionedDeterminant = logDeterminant([...existing, ...targets], design);
  function information(selectedRows: number[]): number {
    const observed = [
      ...existing,
      ...selectedRows.map(row => ({position: design.candidates[row], measurement: true}))
    ];
    return (
      0.5 *
      (logDeterminant(observed, design) -
        existingDeterminant -
        (logDeterminant([...observed, ...targets], design) - conditionedDeterminant))
    );
  }

  const selectedRows: number[] = [];
  const selectedGains: number[] = [];
  let initialGains: number[] = [];
  let accumulatedGain = 0;
  for (let iteration = 0; iteration <= design.maximumIterations; iteration++) {
    const gains = design.candidates.map((_, candidate) => {
      if (selectedRows.includes(candidate)) {
        return 0;
      }
      const position = design.candidates[candidate];
      if (
        design.measurementErrorVariance === 0 &&
        selectedRows.some(row => {
          const selected = design.candidates[row];
          return selected[0] === position[0] && selected[1] === position[1];
        })
      ) {
        return 0;
      }
      // A spherical candidate disconnected from every variable in the trial set
      // contributes an independent determinant factor. Its gain is exactly zero.
      if (
        design.model !== 'gaussian' &&
        [
          ...design.observations,
          ...targets.map(variable => variable.position),
          ...selectedRows.map(row => design.candidates[row])
        ].every(other => Math.hypot(position[0] - other[0], position[1] - other[1]) >= 1)
      ) {
        return 0;
      }
      return Math.max(0, information([...selectedRows, candidate]) - accumulatedGain);
    });
    if (iteration === 0) {
      initialGains = gains;
    }
    let bestGain = 0;
    let selectedRow = -1;
    for (const [candidate, gain] of gains.entries()) {
      if (gain > bestGain) {
        bestGain = gain;
        selectedRow = candidate;
      }
    }
    if (selectedRow === -1 || iteration === design.maximumIterations) {
      return {initialGains, selectedRows, selectedGains, converged: selectedRow === -1};
    }
    selectedRows.push(selectedRow);
    selectedGains.push(bestGain);
    accumulatedGain = information(selectedRows);
  }
  throw new Error('The determinant fixture exceeded its pick budget');
}
