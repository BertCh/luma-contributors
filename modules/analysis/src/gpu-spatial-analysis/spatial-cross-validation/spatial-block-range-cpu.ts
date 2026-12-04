// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';
import {
  getSpatialBlockPolygonsOnCPU,
  type CPUSpatialBlockPolygonResult,
  type SpatialBlockPolygonCell
} from './spatial-block-polygon-cpu';
import {
  RANGE_KS_TAIL_DENOMINATOR,
  RANGE_STATE_LENGTH,
  RANGE_STATE_WORD,
  type SpatialBlockRangeSearchParameters
} from './spatial-block-range-parameters';

const MISSING_FOLD = 0xffffffff;
const MINIMUM_NORMAL_DISTANCE = 2 ** -126;

type DistributionStep = {
  distance: number;
  difference: number;
  pooledCount: number;
};

/** Merge sorted samples, consuming all equal observations before visiting a CDF boundary. */
function getDistributionSteps(first: Float64Array, second: Float64Array): DistributionStep[] {
  const steps: DistributionStep[] = [];
  let firstCount = 0;
  let secondCount = 0;
  while (firstCount < first.length || secondCount < second.length) {
    const distance = Math.min(first[firstCount] ?? Infinity, second[secondCount] ?? Infinity);
    while (first[firstCount] === distance) firstCount++;
    while (second[secondCount] === distance) secondCount++;
    steps.push({
      distance,
      difference: firstCount * second.length - secondCount * first.length,
      pooledCount: firstCount + secondCount
    });
  }
  return steps;
}

/**
 * Probability under uniform pooled relabeling that the one-sided ECDF difference reaches the
 * observed difference. Each path through the pooled ranks is one labeling. Count paths with
 * and without a crossing, testing the difference only at the end of each complete tie group.
 */
function getKSTail(
  steps: readonly DistributionStep[],
  firstLength: number,
  secondLength: number,
  observed: number
): {pValue: number; useFallback: boolean} {
  if (observed === 0) return {pValue: 1, useFallback: true};
  const below = Array<bigint>(firstLength + 1).fill(0n);
  const crossed = Array<bigint>(firstLength + 1).fill(0n);
  below[0] = 1n;
  let rank = 0;
  for (const {pooledCount} of steps) {
    while (rank < pooledCount) {
      rank++;
      for (
        let first = Math.min(firstLength, rank);
        first >= Math.max(0, rank - secondLength);
        first--
      ) {
        const second = rank - first;
        below[first] = (first > 0 ? below[first - 1] : 0n) + (second > 0 ? below[first] : 0n);
        crossed[first] = (first > 0 ? crossed[first - 1] : 0n) + (second > 0 ? crossed[first] : 0n);
        if (rank === pooledCount && first * secondLength - second * firstLength >= observed) {
          crossed[first] += below[first];
          below[first] = 0n;
        }
      }
    }
  }
  const tail = crossed[firstLength];
  const total = tail + below[firstLength];
  // Convert the high 53 bits separately so enormous CPU counts never become Inf / Inf.
  const tailShift = Math.max(0, tail.toString(2).length - 53);
  const totalShift = Math.max(0, total.toString(2).length - 53);
  const pValue =
    (Number(tail >> BigInt(tailShift)) / Number(total >> BigInt(totalShift))) *
    2 ** (tailShift - totalShift);
  return {pValue, useFallback: tail * BigInt(RANGE_KS_TAIL_DENOMINATOR) >= total};
}

function getRangeFolds(
  offsets: Float64Array,
  range: number,
  foldCount: number,
  maximumFoldSize: number
): {folds: Uint32Array; blocks: Map<string, SpatialBlockPolygonCell>} | undefined {
  const blocks = new Map<string, SpatialBlockPolygonCell>();
  for (let sample = 0; sample < offsets.length / 2; sample++) {
    const column = Math.floor(offsets[2 * sample] / range);
    const row = Math.floor(offsets[2 * sample + 1] / range);
    const key = `${column},${row}`;
    let block = blocks.get(key);
    if (!block) {
      block = {column, row, members: []};
      blocks.set(key, block);
    }
    block.members.push(sample);
  }
  if (blocks.size < foldCount) return undefined;
  const ordered = [...blocks.values()].sort(
    (first, second) =>
      second.members.length - first.members.length ||
      first.column - second.column ||
      first.row - second.row
  );
  const folds = new Uint32Array(offsets.length / 2);
  const loads = new Uint32Array(foldCount);
  for (const {members} of ordered) {
    let lightest = 0;
    for (let fold = 1; fold < foldCount; fold++) {
      if (loads[fold] < loads[lightest]) lightest = fold;
    }
    loads[lightest] += members.length;
    if (loads[lightest] > maximumFoldSize) return undefined;
    for (const member of members) folds[member] = lightest;
  }
  return {folds, blocks};
}

/**
 * Float64 reference-tier twin of the range stage. Both forms use float32 parameter bounds and
 * the same search schedule. CPU supports larger shapes and double-precision cell ordinates.
 * Near grid edges, distance ties or objective ties, float32 GPU arithmetic can change the
 * partition or the observed KS statistic. Both compare exact permutation counts at the threshold.
 */
export function getSpatialBlockRangeFoldsOnCPU(
  positions: Float32Array,
  predictionPositions: Float32Array,
  usable: readonly boolean[],
  foldCount: number,
  parameters: SpatialBlockRangeSearchParameters | undefined,
  polygonCapacity?: number
): {folds: Uint32Array; state: Float64Array; polygons?: CPUSpatialBlockPolygonResult} {
  const rowCount = positions.length / 2;
  const predictionCount = predictionPositions.length / 2;
  const result = {
    folds: new Uint32Array(rowCount).fill(MISSING_FOLD),
    state: new Float64Array(RANGE_STATE_LENGTH)
  };
  const {state} = result;
  state[RANGE_STATE_WORD.objective] = state[RANGE_STATE_WORD.range] = NaN;
  state[RANGE_STATE_WORD.ksStatistic] = state[RANGE_STATE_WORD.ksPValue] = NaN;
  state[RANGE_STATE_WORD.outcome] = 1;
  const origin: [number, number] = [0, 0];
  let bestCells: Map<string, SpatialBlockPolygonCell> | undefined;
  const finish = () =>
    polygonCapacity === undefined
      ? result
      : {
          ...result,
          polygons: getSpatialBlockPolygonsOnCPU(
            polygonCapacity,
            state[RANGE_STATE_WORD.outcome] === 0,
            state[RANGE_STATE_WORD.range],
            origin,
            positions,
            result.folds,
            bestCells?.values() ?? []
          )
        };
  if (!parameters || usable.some(value => !value) || !predictionPositions.every(Number.isFinite)) {
    return finish();
  }

  const distances = new Float64Array(rowCount * rowCount);
  const leaveOneOut = new Float64Array(rowCount).fill(Infinity);
  const predictions = new Float64Array(predictionCount).fill(Infinity);
  for (let query = 0; query < rowCount + predictionCount; query++) {
    const queryPositions = query < rowCount ? positions : predictionPositions;
    const queryRow = query < rowCount ? query : query - rowCount;
    for (let sample = 0; sample < rowCount; sample++) {
      if (query === sample) continue;
      const distance = Math.hypot(
        queryPositions[2 * queryRow] - positions[2 * sample],
        queryPositions[2 * queryRow + 1] - positions[2 * sample + 1]
      );
      if (
        !Number.isFinite(Math.fround(distance)) ||
        (distance > 0 && distance < MINIMUM_NORMAL_DISTANCE)
      ) {
        return finish();
      }
      if (query < rowCount) {
        distances[query * rowCount + sample] = distance;
        leaveOneOut[query] = Math.min(leaveOneOut[query], distance);
      } else {
        predictions[queryRow] = Math.min(predictions[queryRow], distance);
      }
    }
  }

  predictions.sort();
  const steps = getDistributionSteps(leaveOneOut.sort(), predictions);
  const observed = steps.reduce((maximum, step) => Math.max(maximum, step.difference), 0);
  const {pValue, useFallback} = getKSTail(steps, rowCount, predictionCount, observed);
  state[RANGE_STATE_WORD.ksStatistic] = observed / (rowCount * predictionCount);
  state[RANGE_STATE_WORD.ksPValue] = pValue;
  const score = (folds: Uint32Array) => {
    const nearest = Float64Array.from(folds, (fold, row) => {
      let distance = Infinity;
      for (let other = 0; other < rowCount; other++) {
        if (folds[other] !== fold) distance = Math.min(distance, distances[row * rowCount + other]);
      }
      return distance;
    });
    const comparison = getDistributionSteps(nearest.sort(), predictions);
    let objective = 0;
    for (let step = 1; step < comparison.length; step++) {
      const previous = comparison[step - 1];
      const fraction = Math.abs(previous.difference) / (rowCount * predictionCount);
      objective += fraction * (comparison[step].distance - previous.distance);
    }
    return objective;
  };

  const {minimumRange, maximumRange, rangeTolerance, maximumIterations, maximumFoldSize, seed} =
    parameters;
  state[RANGE_STATE_WORD.outcome] = 2;
  // No partition can respect the cap if the most even allocation already exceeds it.
  if (Math.ceil(rowCount / foldCount) > maximumFoldSize) return finish();
  if (useFallback) {
    const order = Array.from({length: rowCount}, (_, row) => ({
      row,
      key: getPhilox4x32(
        [row, 0, 0, 0],
        [seed, PHILOX_PURPOSES.spatialCrossValidationBlockOrder.id]
      )[0]
    }));
    order.sort((first, second) => first.key - second.key || first.row - second.row);
    for (const [rank, {row}] of order.entries()) result.folds[row] = rank % foldCount;
    state[RANGE_STATE_WORD.outcome] = 0;
    state[RANGE_STATE_WORD.objective] = score(result.folds);
    state[RANGE_STATE_WORD.converged] = 1;
    return finish();
  }

  const offsets = new Float64Array(positions.length);
  for (let component = 0; component < 2; component++) {
    let minimum = Infinity;
    for (let row = 0; row < rowCount; row++) {
      minimum = Math.min(minimum, positions[2 * row + component]);
    }
    origin[component] = minimum;
    for (let row = 0; row < rowCount; row++) {
      const offset = positions[2 * row + component] - minimum;
      if (offset / minimumRange > Number.MAX_SAFE_INTEGER) {
        state[RANGE_STATE_WORD.outcome] = 1;
        return finish();
      }
      offsets[2 * row + component] = offset;
    }
  }

  const span = Math.fround(maximumRange - minimumRange);
  let best = Infinity;
  let bestRange = Infinity;
  const evaluate = (range: number) => {
    state[RANGE_STATE_WORD.iterationCount]++;
    const candidate = getRangeFolds(offsets, range, foldCount, maximumFoldSize);
    if (!candidate) return;
    const objective = score(candidate.folds);
    if (objective < best || (objective === best && range < bestRange)) {
      best = objective;
      bestRange = range;
      result.folds.set(candidate.folds);
      if (polygonCapacity !== undefined) bestCells = candidate.blocks;
    }
  };
  evaluate(minimumRange);
  if (span > 0) evaluate(maximumRange);
  let intervalCount = 1;
  let interval = 0;
  while (
    span / intervalCount > rangeTolerance &&
    state[RANGE_STATE_WORD.iterationCount] < maximumIterations
  ) {
    const fraction = (2 * interval + 1) / (2 * intervalCount);
    // Dyadic fractions are exact; round the product and sum like the parameter arithmetic.
    evaluate(Math.min(maximumRange, Math.fround(minimumRange + Math.fround(span * fraction))));
    interval++;
    if (interval === intervalCount) {
      intervalCount *= 2;
      interval = 0;
    }
  }
  const converged = span / intervalCount <= rangeTolerance;
  state[RANGE_STATE_WORD.converged] = Number(converged);
  state[RANGE_STATE_WORD.iterationLimitReached] = Number(!converged);
  state[RANGE_STATE_WORD.approximation] = Number(span > 0);
  if (best < Infinity) {
    state[RANGE_STATE_WORD.outcome] = 0;
    state[RANGE_STATE_WORD.objective] = best;
    state[RANGE_STATE_WORD.range] = bestRange;
  }
  return finish();
}
