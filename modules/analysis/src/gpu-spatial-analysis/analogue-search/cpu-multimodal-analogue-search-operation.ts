// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {computeCentralAngle, computeLongitudeDelta} from '../../analysis-core/kernels/cpu-geodesic';
import {validateViewLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  resolveAnalogueSearchOperationPorts,
  resolveAnalogueSearchOperationShape,
  type MultimodalAnalogueSearchOperationProps
} from './analogue-search-operation-ports';
import {MINIMUM_NORMAL_FLOAT32} from './analogue-search-parameters';

/** Packed input rows. Layouts match the graph ports, with two scalars per position. */
export type CPUMultimodalAnalogueSearchInput = {
  values: Float32Array;
  queryIds: Uint32Array;
  blockMask?: Uint32Array;
  mask?: Uint32Array;
  regionMask?: Uint32Array;
  positions?: Float32Array;
  parameters: Float32Array;
};

/** Fixed dimensions and settings for standalone CPU analogue search. */
export type CPUMultimodalAnalogueSearchOptions = Pick<
  MultimodalAnalogueSearchOperationProps,
  | 'id'
  | 'rowCount'
  | 'queryCount'
  | 'blocks'
  | 'spatialContext'
  | 'resultCapacity'
  | 'maximumPairCount'
>;

/** Fixed-capacity query-major results and per-block explanations. */
export type CPUMultimodalAnalogueSearchResult = {
  topIds: Uint32Array;
  distances: Float32Array;
  validity: Uint32Array;
  counts: Uint32Array;
  contributions: Float32Array;
  status: {complete: Uint32Array};
};

type SearchShape = ReturnType<typeof resolveAnalogueSearchOperationShape>;

const MISSING_BLOCK = 0;
const PRESENT_BLOCK = 1;
const ZERO_EMBEDDING = 2;
const MISSING_ROW_ID = 0xffffffff;
const DEGREES_TO_RADIANS = Math.PI / 180;

type PreparedBlock = {
  firstColumn: number;
  columnCount: number;
  rowState: Uint8Array;
} & (
  | {metric: 'cosine'; normalizedValues: Float64Array}
  | {metric: 'euclidean'; deviations: Float64Array}
);

/**
 * Exhaustively ranks candidates and returns the same packed columns as the GPU search.
 *
 * What differs from the GPU contributor:
 * - Uses float64 for feature preparation, scores, explanations and the radius comparison.
 *   Ranking uses the rounded float32 output score. Equal score keys rank by ascending source
 *   row in both forms. Near a score tie or a radius boundary, float32 intermediate rounding
 *   on the GPU can change ranks or eligibility. Compare well-conditioned outputs with an
 *   absolute tolerance (2e-5 at the scale of the parity fixtures).
 * - Float32 score and contribution publication rounds magnitudes at or below 2^-150 to zero.
 * - Float64 retains float32 subnormal features and avoids the GPU's Euclidean squared-norm
 *   underflow. Only malformed controls or a positive radius without positions clear
 *   `status.complete` on the CPU.
 * - Keeps the radius followed by one weight per block, uint32 packed lengths, and the caller's
 *   explicit pair budget. Drops GPU work limits including the eight-block cap. The scan still
 *   visits all pairs and sorts one query's candidates at a time.
 *
 * @throws If an argument length disagrees with the declared dimensions.
 */
export function computeMultimodalAnalogueSearchOnCPU(
  input: CPUMultimodalAnalogueSearchInput,
  options: CPUMultimodalAnalogueSearchOptions
): CPUMultimodalAnalogueSearchResult {
  return searchPreparedShape(input, resolveAnalogueSearchOperationShape(options, 'cpu'));
}

function searchPreparedShape(
  input: CPUMultimodalAnalogueSearchInput,
  shape: SearchShape
): CPUMultimodalAnalogueSearchResult {
  const {values, queryIds, blockMask, mask, regionMask, positions, parameters} = input;
  const {
    id,
    rowCount,
    queryCount,
    columnCount: totalColumnCount,
    blocks,
    resultCapacity,
    resultLength,
    contributionLength,
    sphereRadius
  } = shape;
  const blockCount = blocks.length;
  validateViewLength(id, 'values', values, shape.valueLength);
  validateViewLength(id, 'queryIds', queryIds, queryCount);
  if (blockMask !== undefined) {
    validateViewLength(id, 'blockMask', blockMask, rowCount * blockCount);
  }
  if (mask !== undefined) validateViewLength(id, 'mask', mask, rowCount);
  if (regionMask !== undefined) validateViewLength(id, 'regionMask', regionMask, shape.pairCount);
  if (positions !== undefined) validateViewLength(id, 'positions', positions, rowCount * 2);
  validateViewLength(id, 'parameters', parameters, shape.parameterLength);

  const result: CPUMultimodalAnalogueSearchResult = {
    topIds: new Uint32Array(resultLength).fill(MISSING_ROW_ID),
    distances: new Float32Array(resultLength).fill(NaN),
    validity: new Uint32Array(resultLength),
    counts: new Uint32Array(queryCount),
    contributions: new Float32Array(contributionLength).fill(NaN),
    status: {complete: new Uint32Array(1)}
  };
  const radius = parameters[0];
  if (
    (radius > 0 && positions === undefined) ||
    !parameters.every(
      value => value === 0 || (Number.isFinite(value) && value >= MINIMUM_NORMAL_FLOAT32)
    )
  ) {
    return result;
  }
  result.status.complete[0] = 1;
  const weights = parameters.subarray(1);
  if (weights.every(weight => weight === 0)) return result;

  let nextColumn = 0;
  const preparedBlocks = blocks.map(({columnCount, metric}, blockIndex) => {
    const firstColumn = nextColumn;
    nextColumn += columnCount;
    if (weights[blockIndex] === 0) return undefined;
    return prepareBlock(shape, values, blockMask, blockIndex, {columnCount, firstColumn, metric});
  });
  const weightedTerms = new Float64Array(blockCount);
  const scorePair = (queryRow: number, candidate: number) => {
    let weightSum = 0;
    let weightedDistance = 0;
    for (let blockIndex = 0; blockIndex < blockCount; blockIndex++) {
      weightedTerms[blockIndex] = NaN;
      const block = preparedBlocks[blockIndex];
      if (!block || !block.rowState[queryRow] || !block.rowState[candidate]) continue;
      const weight = weights[blockIndex];
      const term = weight * getBlockDistance(values, totalColumnCount, block, queryRow, candidate);
      weightedTerms[blockIndex] = term;
      weightSum += weight;
      weightedDistance += term;
    }
    return {weightSum, distance: weightedDistance / weightSum};
  };

  for (const [query, queryRow] of queryIds.entries()) {
    if (queryRow >= rowCount) continue;
    const candidates: {row: number; distance: number}[] = [];
    for (let row = 0; row < rowCount; row++) {
      if (
        queryRow === row ||
        mask?.[row] === 0 ||
        regionMask?.[query * rowCount + row] === 0 ||
        (radius > 0 &&
          positions &&
          !isOutsideRadius(positions, queryRow, row, sphereRadius, radius))
      ) {
        continue;
      }
      const {weightSum, distance} = scorePair(queryRow, row);
      if (weightSum > 0) candidates.push({row, distance: Math.fround(distance)});
    }
    candidates.sort((left, right) => left.distance - right.distance || left.row - right.row);
    const count = Math.min(resultCapacity, candidates.length);
    result.counts[query] = count;
    for (let rank = 0; rank < count; rank++) {
      const {row, distance} = candidates[rank];
      const slot = query * resultCapacity + rank;
      result.topIds[slot] = row;
      result.distances[slot] = distance;
      result.validity[slot] = 1;
      const {weightSum} = scorePair(queryRow, row);
      for (let blockIndex = 0; blockIndex < blockCount; blockIndex++) {
        result.contributions[slot * blockCount + blockIndex] =
          weightedTerms[blockIndex] / weightSum;
      }
    }
  }
  return result;
}

function prepareBlock(
  shape: SearchShape,
  values: Float32Array,
  blockMask: Uint32Array | undefined,
  blockIndex: number,
  layout: {columnCount: number; firstColumn: number; metric: PreparedBlock['metric']}
): PreparedBlock {
  const {rowCount, columnCount: totalColumnCount, blocks} = shape;
  const {columnCount, firstColumn, metric} = layout;
  const rowState = new Uint8Array(rowCount);
  // One entry for each feature in a cosine block, or running column moments for Euclidean.
  const normalizedValues =
    metric === 'cosine' ? new Float64Array(rowCount * columnCount) : undefined;
  const means = new Float64Array(columnCount);
  const deviations = new Float64Array(columnCount);
  let presentCount = 0;
  for (let row = 0; row < rowCount; row++) {
    if (blockMask?.[row * blocks.length + blockIndex] === 0) continue;
    const start = row * totalColumnCount + firstColumn;
    let scale = 0;
    let state = PRESENT_BLOCK;
    for (let column = 0; column < columnCount; column++) {
      const value = values[start + column];
      if (!Number.isFinite(value)) {
        state = MISSING_BLOCK;
        break;
      }
      if (normalizedValues) scale = Math.max(scale, Math.abs(value));
    }
    if (state === MISSING_BLOCK) continue;
    rowState[row] = state;
    if (normalizedValues) {
      if (scale === 0) {
        rowState[row] = ZERO_EMBEDDING;
        continue;
      }
      let squaredNorm = 0;
      for (let column = 0; column < columnCount; column++) {
        squaredNorm += (values[start + column] / scale) ** 2;
      }
      const norm = Math.sqrt(squaredNorm);
      for (let column = 0; column < columnCount; column++) {
        normalizedValues[row * columnCount + column] = values[start + column] / scale / norm;
      }
    } else {
      presentCount++;
      for (let column = 0; column < columnCount; column++) {
        const value = values[start + column];
        const difference = value - means[column];
        means[column] += difference / presentCount;
        deviations[column] += difference * (value - means[column]);
      }
    }
  }
  if (normalizedValues) {
    return {metric: 'cosine', firstColumn, columnCount, rowState, normalizedValues};
  }
  // These are Welford's centered sums. Use the population divisor for every complete block.
  for (let column = 0; column < columnCount; column++) {
    deviations[column] = Math.sqrt(deviations[column] / Math.max(1, presentCount));
  }
  return {metric: 'euclidean', firstColumn, columnCount, rowState, deviations};
}

function getBlockDistance(
  values: Float32Array,
  totalColumnCount: number,
  block: PreparedBlock,
  firstRow: number,
  secondRow: number
): number {
  const {columnCount, firstColumn} = block;
  let squaredDistance = 0;
  if (block.metric === 'cosine') {
    const firstState = block.rowState[firstRow];
    const secondState = block.rowState[secondRow];
    if (firstState === ZERO_EMBEDDING || secondState === ZERO_EMBEDDING) {
      return firstState === secondState ? 0 : 1;
    }
    const firstStart = firstRow * columnCount;
    const secondStart = secondRow * columnCount;
    for (let column = 0; column < columnCount; column++) {
      const difference =
        block.normalizedValues[firstStart + column] - block.normalizedValues[secondStart + column];
      squaredDistance += difference * difference;
    }
    // Half the squared chord length equals one minus the dot product of the unit vectors.
    return Math.min(2, 0.5 * squaredDistance);
  }
  const firstStart = firstRow * totalColumnCount + firstColumn;
  const secondStart = secondRow * totalColumnCount + firstColumn;
  for (let column = 0; column < columnCount; column++) {
    const deviation = block.deviations[column];
    if (deviation > 0) {
      const difference = (values[firstStart + column] - values[secondStart + column]) / deviation;
      squaredDistance += difference * difference;
    }
  }
  return Math.sqrt(squaredDistance);
}

function isOutsideRadius(
  positions: Float32Array,
  firstRow: number,
  secondRow: number,
  sphereRadius: number | undefined,
  radius: number
): boolean {
  const firstX = positions[firstRow * 2];
  const firstY = positions[firstRow * 2 + 1];
  const secondX = positions[secondRow * 2];
  const secondY = positions[secondRow * 2 + 1];
  if (
    !Number.isFinite(firstX) ||
    !Number.isFinite(firstY) ||
    !Number.isFinite(secondX) ||
    !Number.isFinite(secondY) ||
    (sphereRadius !== undefined && (Math.abs(firstY) > 90 || Math.abs(secondY) > 90))
  ) {
    return false;
  }
  if (sphereRadius === undefined) return Math.hypot(secondX - firstX, secondY - firstY) > radius;
  const longitudeDeltaRadians = computeLongitudeDelta(firstX, secondX) * DEGREES_TO_RADIANS;
  return sphereRadius * computeCentralAngle(longitudeDeltaRadians, firstY, secondY) > radius;
}

/**
 * Reference-tier CPU operation for the same named ports as the GPU analogue search.
 * Keeps the packed layouts and caller's exhaustive pair budget, with larger CPU-only shapes
 * available beyond the GPU scratch and work ceilings. Only input contents vary between runs.
 */
export class CPUMultimodalAnalogueSearchOperation extends CPUAnalysisOperation {
  constructor(props: MultimodalAnalogueSearchOperationProps) {
    const {shape, inputs, outputs} = resolveAnalogueSearchOperationPorts(props, 'cpu');
    const {id} = shape;
    const outputEntries = Object.entries(outputs);
    validateOperationGraphNames(
      id,
      inputs,
      Object.fromEntries(outputEntries.map(([port, output]) => [port, output.value]))
    );
    super({
      id,
      inputs,
      outputs: Object.fromEntries(
        outputEntries.map(([, {value, format, length}]) => [
          value,
          {type: 'vector', format, length}
        ])
      ),
      execute({inputs: inputRows}) {
        const result = searchPreparedShape(
          {
            values: getCPUOperationFloat32Rows(id, inputRows, 'values'),
            queryIds: getCPUOperationUint32Rows(id, inputRows, 'queryIds'),
            blockMask:
              inputs.blockMask === undefined
                ? undefined
                : getCPUOperationUint32Rows(id, inputRows, 'blockMask'),
            mask:
              inputs.mask === undefined
                ? undefined
                : getCPUOperationUint32Rows(id, inputRows, 'mask'),
            regionMask:
              inputs.regionMask === undefined
                ? undefined
                : getCPUOperationUint32Rows(id, inputRows, 'regionMask'),
            positions:
              inputs.positions === undefined
                ? undefined
                : getCPUOperationFloat32Rows(id, inputRows, 'positions', 'float32x2'),
            parameters: getCPUOperationFloat32Rows(id, inputRows, 'parameters')
          },
          shape
        );
        return {
          [outputs.topIds.value]: result.topIds,
          [outputs.distances.value]: result.distances,
          [outputs.validity.value]: result.validity,
          [outputs.counts.value]: result.counts,
          [outputs.contributions.value]: result.contributions,
          [outputs.complete.value]: result.status.complete
        };
      }
    });
  }
}
