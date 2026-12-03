// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSparseFacilityLocationObjective} from '../../../src/gpu-spatial-analysis/sparse-facility-location/gpu-sparse-facility-location';

const NO_CANDIDATE = 0xffffffff;

export type FacilityScene = {
  candidates: Float32Array;
  demands: Float32Array;
  weights: Float32Array;
  cutoff: number;
  facilityBudget: number;
};

export function makeScene(
  candidates: number[],
  demands: number[],
  weights: number[],
  cutoff: number,
  facilityBudget: number
): FacilityScene {
  return {
    candidates: Float32Array.from(candidates.flatMap(position => [position, 0])),
    demands: Float32Array.from(demands.flatMap(position => [position, 0])),
    weights: Float32Array.from(weights),
    cutoff,
    facilityBudget
  };
}

export const TIE_SCENE = makeScene([0, 2, 10], [1, 12], [5, 9], 1, 2);
export const COVERAGE_PLANTED_SCENE = makeScene(
  [0, 6, 14, 16, 18, 19, 29, 31],
  [5, 6, 7, 9, 10, 15, 16, 21, 27, 31],
  [2, 1, 1, 7, 4, 6, 2, 6, 5, 7],
  5,
  3
);
export const MEDIAN_PLANTED_SCENE = makeScene(
  [4, 9, 10, 12, 17, 18, 19, 20],
  [1, 2, 8, 11, 16, 17, 25, 28, 30, 31],
  [3, 1, 3, 5, 5, 7, 3, 7, 1, 2],
  5,
  3
);
export const RESTART_SCENE = makeScene(
  [4, 7, 14, 17, 18, 20, 25, 30],
  [1, 8, 11, 14, 19, 21, 23, 25, 28, 30],
  [2, 2, 1, 6, 5, 4, 7, 3, 2, 1],
  4,
  3
);

type CoverageEdge = {demand: number; distance: number};

export function buildCoverage(scene: FacilityScene) {
  const rows: CoverageEdge[][] = [];
  for (let candidate = 0; candidate < scene.candidates.length / 2; candidate++) {
    const edges: CoverageEdge[] = [];
    for (let demand = 0; demand < scene.demands.length / 2; demand++) {
      const distance = Math.hypot(
        scene.candidates[candidate * 2] - scene.demands[demand * 2],
        scene.candidates[candidate * 2 + 1] - scene.demands[demand * 2 + 1]
      );
      if (distance <= scene.cutoff) edges.push({demand, distance});
    }
    rows.push(edges);
  }
  return rows;
}

export function flattenCoverage(rows: CoverageEdge[][], weights: Float32Array) {
  const offsets = [0];
  const demandRows: number[] = [];
  const distances: number[] = [];
  const edgeWeights: number[] = [];
  for (const row of rows) {
    for (const edge of row) {
      demandRows.push(edge.demand);
      distances.push(edge.distance);
      edgeWeights.push(weights[edge.demand]);
    }
    offsets.push(demandRows.length);
  }
  return {offsets, demandRows, distances, edgeWeights};
}

function evaluate(
  selected: readonly number[],
  rows: CoverageEdge[][],
  weights: Float32Array,
  objective: GPUSparseFacilityLocationObjective
) {
  const assignedCosts = Array<number>(weights.length).fill(Infinity);
  const assignments = Array<number>(weights.length).fill(NO_CANDIDATE);
  for (const candidate of selected) {
    for (const {demand, distance} of rows[candidate]) {
      if (
        distance < assignedCosts[demand] ||
        (distance === assignedCosts[demand] && candidate < assignments[demand])
      ) {
        assignedCosts[demand] = distance;
        assignments[demand] = candidate;
      }
    }
  }
  let coveredWeight = 0;
  let weightedDistance = 0;
  for (const [demand, distance] of assignedCosts.entries()) {
    if (distance !== Infinity) {
      coveredWeight += weights[demand];
      weightedDistance += weights[demand] * distance;
    }
  }
  return {
    selected,
    assignments,
    assignedCosts,
    coveredWeight,
    objective: objective === 'p-median' ? weightedDistance : coveredWeight
  };
}

type FacilityResult = ReturnType<typeof evaluate>;

function improves(
  trial: FacilityResult,
  current: FacilityResult,
  objective: GPUSparseFacilityLocationObjective
): boolean {
  return (
    trial.coveredWeight > current.coveredWeight ||
    (objective === 'p-median' &&
      trial.coveredWeight === current.coveredWeight &&
      trial.objective < current.objective)
  );
}

/** Exhaustive exact small-instance oracle. Equal optima keep the first lexicographic combination. */
export function exactFacilitySolution(
  scene: FacilityScene,
  objective: GPUSparseFacilityLocationObjective
): FacilityResult {
  const rows = buildCoverage(scene);
  let winner: FacilityResult | undefined;
  const enumerate = (selected: number[], first: number) => {
    if (selected.length === scene.facilityBudget) {
      const trial = evaluate(selected, rows, scene.weights, objective);
      if (!winner || improves(trial, winner, objective)) winner = trial;
      return;
    }
    for (
      let candidate = first;
      candidate <= rows.length - (scene.facilityBudget - selected.length);
      candidate++
    ) {
      enumerate([...selected, candidate], candidate + 1);
    }
  };
  enumerate([], 0);
  return winner!;
}

/** Directly recomputes each complete trial solution in float64, independently of sparse swap gains. */
export function localFacilitySolution(
  scene: FacilityScene,
  objective: GPUSparseFacilityLocationObjective,
  maximumIterations: number,
  startCount = 1,
  seed = 0
) {
  const rows = buildCoverage(scene);
  let winner: FacilityResult | undefined;
  let iterationCount = 0;
  let iterationLimitReached = false;
  for (let start = 0; start < startCount; start++) {
    const selected =
      start === 0
        ? []
        : [
            ((seed % rows.length) + Math.floor(((start - 1) * rows.length) / (startCount - 1))) %
              rows.length
          ];
    let current = evaluate(selected, rows, scene.weights, objective);
    while (current.selected.length < scene.facilityBudget) {
      let next: FacilityResult | undefined;
      for (let addition = 0; addition < rows.length; addition++) {
        if (current.selected.includes(addition)) continue;
        const trial = evaluate(
          [...current.selected, addition].sort((left, right) => left - right),
          rows,
          scene.weights,
          objective
        );
        if (!next || improves(trial, next, objective)) next = trial;
      }
      current = next!;
    }
    let converged = scene.facilityBudget === rows.length;
    for (let round = 0; round < maximumIterations && !converged; round++) {
      let next: FacilityResult | undefined;
      for (const removal of current.selected) {
        for (let addition = 0; addition < rows.length; addition++) {
          if (current.selected.includes(addition)) continue;
          const trial = evaluate(
            [...current.selected.filter(row => row !== removal), addition].sort(
              (left, right) => left - right
            ),
            rows,
            scene.weights,
            objective
          );
          if (improves(trial, next ?? current, objective)) next = trial;
        }
      }
      if (next) {
        current = next;
        iterationCount++;
      } else {
        converged = true;
      }
    }
    iterationLimitReached ||= !converged;
    if (!winner || improves(current, winner, objective)) winner = current;
  }
  return {...winner!, iterationCount, iterationLimitReached, converged: !iterationLimitReached};
}

export function measureFacilityGap(
  scene: FacilityScene,
  objective: GPUSparseFacilityLocationObjective,
  selected: readonly number[],
  exact = exactFacilitySolution(scene, objective)
) {
  const result = evaluate(selected, buildCoverage(scene), scene.weights, objective);
  return {
    coveredWeightGap: exact.coveredWeight - result.coveredWeight,
    weightedDistanceGap:
      objective === 'p-median' && result.coveredWeight === exact.coveredWeight
        ? result.objective - exact.objective
        : undefined
  };
}

export const SWAP_TIE_SCENE: FacilityScene = {
  candidates: Float32Array.of(5, 6, 6, 2, 3, 4, 7, 2, 4, 7, 2, 2, 2, 5, 2, 1),
  demands: Float32Array.of(2, 7, 7, 1, 1, 2, 6, 1, 0, 4, 6, 2, 4, 0, 7, 5, 4, 5, 2, 1),
  weights: Float32Array.of(1, 3, 1, 4, 1, 4, 4, 1, 4, 4),
  cutoff: 3,
  facilityBudget: 3
};

// A large unreachable weight must not turn a real loss in served weight into a tie.
export const REACH_LOSS_SCENE = makeScene([0, 10], [1, 20], [1, 2 ** 21], 1, 1);

// These coverage lists are identical. Serial float32 sums used to create a false swap profit.
export const IDENTICAL_COVERAGE_SCENE = makeScene(
  [0, 0],
  Array<number>(32).fill(0),
  [2 ** 24, ...Array<number>(31).fill(3)],
  1,
  1
);

export const GRID_HALO_SCENE = makeScene([-0.017578125], [0.970703125], [7], 0.99, 1);
export const TINY_DISTANCE_SCENE = makeScene([0, 2 ** -80], [2 ** -80], [1], 1, 1);
export const ALL_SERVED_MEDIAN_SCENE = makeScene([0, 4, 10], [0, 3, 10], [1, 2, 1], 10, 1);
