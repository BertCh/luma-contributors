// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUSpatialDifferenceInDifferencesParameterValues} from '../../../src/gpu-spatial-analysis/synthetic-control/spatial-causal-parameters';

export const INTERFERENCE_PANEL_OPTIONS = {
  unitCount: 6,
  periodCount: 4,
  preTreatmentPeriodCount: 2
};

type Edge = readonly [neighbor: number, weight: number];
type Network = readonly (readonly Edge[])[];
const BASELINE_NETWORK: Network = [
  [],
  [[3, 1]],
  [
    [0, 9],
    [3, 0.5],
    [4, 1.5]
  ],
  [],
  [[3, 1]],
  [[4, 2]]
];

export function createInterferenceFixture() {
  const changes = [2, 6, 10, 7, 11, 15];
  return {
    panel: {
      outcomes: Float32Array.from(
        changes.flatMap((change, unit) => {
          const baseline = 100 + 10 * unit;
          return [baseline - 1, baseline + 1, baseline + change - 2, baseline + change + 2];
        })
      ),
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues(),
      treatment: Uint32Array.of(0, 0, 0, 1, 1, 1),
      clusterIds: Uint32Array.of(0, 1, 2, 0, 1, 2)
    },
    configurations: [
      {
        network: BASELINE_NETWORK,
        strength: 1,
        exposure: [0, 1, 2, 0, 1, 2],
        supportCounts: [1, 2, 1, 2],
        coefficients: [2, 5, 4]
      },
      {
        network: [[[3, 1]], ...BASELINE_NETWORK.slice(1)] satisfies Network,
        strength: 1,
        exposure: [1, 1, 2, 0, 1, 2],
        supportCounts: [0, 3, 1, 2],
        // Within-group exposure cross-product is 12 and the sum of squares is 8/3.
        coefficients: [0, 6.5, 4.5]
      },
      {
        network: BASELINE_NETWORK,
        strength: 2,
        exposure: [0, 2, 4, 0, 2, 4],
        supportCounts: [1, 2, 1, 2],
        coefficients: [2, 5, 2]
      },
      {
        network: BASELINE_NETWORK,
        strength: 1e-6,
        exposure: Array.from(Float32Array.of(0, 1e-6, 2e-6, 0, 1e-6, 2e-6)),
        supportCounts: [1, 2, 1, 2],
        coefficients: [2, 5, 4e6]
      },
      {
        // Every control is fully exposed. Exposure is exactly one minus treatment.
        network: [[[3, 1]], [[3, 1]], [[4, 1]], [], [], []] satisfies Network,
        strength: 1,
        exposure: [1, 1, 1, 0, 0, 0],
        supportCounts: [0, 3, 3, 0],
        coefficients: [NaN, NaN, NaN]
      },
      {
        network: BASELINE_NETWORK,
        strength: 0,
        exposure: [0, 0, 0, 0, 0, 0],
        supportCounts: [3, 0, 3, 0],
        coefficients: [NaN, NaN, NaN]
      },
      {
        network: BASELINE_NETWORK,
        strength: 1,
        inputIncomplete: true,
        exposure: [NaN, NaN, NaN, NaN, NaN, NaN],
        supportCounts: [0, 0, 0, 0],
        coefficients: [NaN, NaN, NaN]
      }
    ]
  };
}

export function encodeInterferenceNetwork(network: Network, strength: number) {
  const offsets = [0];
  const neighbors: number[] = [];
  const weights: number[] = [];
  for (const edges of network) {
    for (const [neighbor, weight] of edges) {
      neighbors.push(neighbor);
      weights.push(strength * weight);
    }
    offsets.push(neighbors.length);
  }
  return {
    offsets: Uint32Array.from(offsets),
    neighbors: Uint32Array.from(neighbors),
    weights: Float32Array.from(weights)
  };
}

function solveNormalEquation(gram: number[][], rightHandSide: number[]): number[] | undefined {
  const augmented = gram.map((row, index) => [...row, rightHandSide[index]]);
  for (let column = 0; column < 3; column++) {
    let pivot = column;
    for (let row = column + 1; row < 3; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (augmented[pivot][column] === 0) return undefined;
    [augmented[pivot], augmented[column]] = [augmented[column], augmented[pivot]];
    const divisor = augmented[column][column];
    augmented[column] = augmented[column].map(value => value / divisor);
    for (let row = 0; row < 3; row++) {
      if (row === column) continue;
      const multiplier = augmented[row][column];
      augmented[row] = augmented[row].map(
        (value, index) => value - multiplier * augmented[column][index]
      );
    }
  }
  return augmented.map(row => row[3]);
}

function hasExposureRank(
  normalizedExposure: number[],
  treatment: Uint32Array,
  relativeRankTolerance: number
): boolean {
  let withinGroupSquare = 0;
  for (const group of [0, 1]) {
    const doses = normalizedExposure.filter((_, unit) => treatment[unit] === group);
    if (doses.length === 0) return false;
    // Sum of squared pairwise differences divided by group size equals the
    // sum of squared deviations from the group mean.
    for (let left = 0; left < doses.length; left++) {
      for (let right = left + 1; right < doses.length; right++) {
        withinGroupSquare += (doses[left] - doses[right]) ** 2 / doses.length;
      }
    }
  }
  return Math.sqrt(withinGroupSquare / normalizedExposure.length) > relativeRankTolerance;
}

/** Dense design and normal equations with pivoting, independent of CSR and group centering. */
export function recomputeInterferenceFit(
  panel: ReturnType<typeof createInterferenceFixture>['panel'],
  configuration: ReturnType<typeof createInterferenceFixture>['configurations'][number]
) {
  const {outcomes, parameters, treatment, clusterIds} = panel;
  const {unitCount} = INTERFERENCE_PANEL_OPTIONS;
  const missing = [NaN, NaN, NaN];
  const inputIncomplete = Number(Boolean(configuration.inputIncomplete));
  if (inputIncomplete) {
    return {
      exposure: Array<number>(unitCount).fill(NaN),
      coefficients: missing,
      standardErrors: missing,
      supportCounts: configuration.supportCounts,
      clusterCount: [0],
      validity: [0],
      complete: [0],
      invalidCount: [0],
      inputIncomplete: [1]
    };
  }
  const exposure = configuration.network.map(edges =>
    edges.reduce(
      (sum, [neighbor, weight]) =>
        sum + Math.fround(configuration.strength * weight) * treatment[neighbor],
      0
    )
  );
  const exposureScale = Math.max(...exposure) || 1;
  const normalizedExposure = exposure.map(dose => dose / exposureScale);
  const design = normalizedExposure.map((dose, unit) => [1, treatment[unit], dose]);
  const changes = design.map((_, unit) => {
    const [early, late, first, last] = outcomes.subarray(4 * unit, 4 * unit + 4);
    return (first + last) / 2 - (early + late) / 2;
  });
  const cross = (values: number[]) =>
    [0, 1, 2].map(column => design.reduce((sum, row, unit) => sum + row[column] * values[unit], 0));
  const gram = [0, 1, 2].map(column => cross(design.map(row => row[column])));
  const coefficients = hasExposureRank(normalizedExposure, treatment, parameters[0])
    ? solveNormalEquation(gram, cross(changes))
    : undefined;
  const restoreUnits = (values: number[]) => [values[0], values[1], values[2] / exposureScale];
  const clusters = new Set(clusterIds);
  let standardErrors = missing;
  if (coefficients && clusters.size > 1) {
    const residuals = design.map(
      (row, unit) =>
        changes[unit] - row.reduce((fit, value, column) => fit + value * coefficients[column], 0)
    );
    const squares = [0, 0, 0];
    for (const label of clusters) {
      const score = cross(residuals.map((value, unit) => (clusterIds[unit] === label ? value : 0)));
      const influence = solveNormalEquation(gram, score)!;
      for (let column = 0; column < 3; column++) squares[column] += influence[column] ** 2;
    }
    const correction = ((clusters.size / (clusters.size - 1)) * (unitCount - 1)) / (unitCount - 3);
    standardErrors = restoreUnits(squares.map(square => Math.sqrt(correction * square)));
  }
  return {
    exposure,
    coefficients: coefficients ? restoreUnits(coefficients) : missing,
    standardErrors,
    supportCounts: configuration.supportCounts,
    clusterCount: [clusters.size],
    validity: [Number(Boolean(coefficients))],
    complete: [Number(Boolean(coefficients) && clusters.size > 1)],
    invalidCount: [0],
    inputIncomplete: [0]
  };
}
