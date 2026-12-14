// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSegmentedReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GEODESIC_WGSL} from '../geometry-measures/geodesic-wgsl';
import {MINIMUM_NORMAL_FLOAT32} from './analogue-search-parameters';
import type {
  GPUMultimodalAnalogueSearchBlock,
  GPUMultimodalAnalogueSearchProps
} from './gpu-multimodal-analogue-search';

export const ANALOGUE_SEARCH_OPERATION = 'GPUMultimodalAnalogueSearch';

export type AnalogueSearchShape = {
  rowCount: number;
  queryCount: number;
  pairCount: number;
  columnCount: number;
  blocks: readonly (GPUMultimodalAnalogueSearchBlock & {
    firstColumn: number;
    endColumn: number;
    firstStandardizedColumn: number;
  })[];
  standardizedColumns: readonly {column: number; block: number}[];
  sphereRadius?: number;
};

const read = getWGSLKernelBinding;
const write = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view, 'read_write');

type AddAnalogueKernel = (
  name: string,
  invocationCount: number,
  bindings: WGSLKernelBinding[],
  declarations: string,
  body: string
) => void;

function getUint32ArrayLiteral(values: readonly number[]): string {
  return `array<u32, ${values.length}>(${values.map(value => `${value}u`).join(', ')})`;
}

export function getAnalogueSearchNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUMultimodalAnalogueSearchProps,
  shape: AnalogueSearchShape
): GPUCommandNode<Parameters>[] {
  const {rowCount, queryCount, pairCount, columnCount, blocks, standardizedColumns} = shape;
  const {queryIds, positions, parameters, mask, regionMask, blockMask, resultCapacity, output} =
    props;
  const blockCount = blocks.length;
  const blockLayout = /* wgsl */ `
const ROW_COUNT: u32 = ${rowCount}u;
const COLUMN_COUNT: u32 = ${columnCount}u;
const BLOCK_COUNT: u32 = ${blockCount}u;
const BLOCK_STARTS = ${getUint32ArrayLiteral(blocks.map(block => block.firstColumn))};
const BLOCK_ENDS = ${getUint32ArrayLiteral(blocks.map(block => block.endColumn))};
const BLOCK_IS_COSINE = ${getUint32ArrayLiteral(blocks.map(block => (block.metric === 'cosine' ? 1 : 0)))};
`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const addKernel: AddAnalogueKernel = (name, invocationCount, bindings, declarations, body) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: ANALOGUE_SEARCH_OPERATION,
        variant: name,
        invocationCount,
        bindings,
        declarations,
        body
      })
    );
  };
  const createWords = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);

  const blockValidity = createWords('block-validity', 'uint32', rowCount * blockCount);
  const preparedValues = createWords('prepared-values', 'float32', rowCount * columnCount);
  addKernel(
    'prepare-blocks',
    rowCount * blockCount,
    [
      read('featureValues', props.values),
      ...(blockMask ? [read('blockMask', blockMask)] : []),
      write('blockValidity', blockValidity),
      write('preparedValues', preparedValues)
    ],
    blockLayout + IS_FINITE_VALUE_WGSL + SCALED_QUOTIENT_WGSL,
    /* wgsl */ `
  let row = index % ROW_COUNT;
  let blockIndex = index / ROW_COUNT;
  let firstColumn = BLOCK_STARTS[blockIndex];
  let endColumn = BLOCK_ENDS[blockIndex];
  let rowStart = row * COLUMN_COUNT;
  let isCosine = BLOCK_IS_COSINE[blockIndex] != 0u;
  blockValidity[blockValidityOffset + index] = 0u;
  ${blockMask ? 'if (blockMask[blockMaskOffset + row * BLOCK_COUNT + blockIndex] == 0u) { return; }' : ''}
  var maximumMagnitude = 0.0;
  for (var column = firstColumn; column < endColumn; column++) {
    let value = featureValues[featureValuesOffset + rowStart + column];
    if (!isFiniteValue(value)) { return; }
    maximumMagnitude = max(maximumMagnitude, abs(value));
  }
  if (isCosine && maximumMagnitude == 0.0) {
    // No prepared values are needed for zero embeddings.
    blockValidity[blockValidityOffset + index] = 2u;
    return;
  }
  var norm = 1.0;
  if (isCosine) {
    var sumOfSquares = 0.0;
    for (var column = firstColumn; column < endColumn; column++) {
      let value = featureValues[featureValuesOffset + rowStart + column];
      let scaled = getScaledQuotient(value, maximumMagnitude, 1.0, 0);
      sumOfSquares += scaled * scaled;
    }
    norm = sqrt(sumOfSquares);
  }
  for (var column = firstColumn; column < endColumn; column++) {
    var value = featureValues[featureValuesOffset + rowStart + column];
    if (isCosine) { value = getScaledQuotient(value, maximumMagnitude, norm, 0); }
    preparedValues[preparedValuesOffset + rowStart + column] = value;
  }
  blockValidity[blockValidityOffset + index] = 1u;
`
  );

  const columnStatistics = standardizedColumns.length
    ? addColumnStatistics(graph, id, shape, preparedValues, blockValidity, addKernel, nodes)
    : undefined;

  const checkWeights = blocks
    .map(
      (_, block) =>
        `  usable = usable && isUsableParameter(parameters[parametersOffset + ${block + 1}u]);`
    )
    .join('\n');
  addKernel(
    'check-parameters',
    1,
    [read('parameters', parameters), write('completeStatus', output.status.complete)],
    /* wgsl */ `
const MINIMUM_NORMAL: f32 = ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT32)};
${IS_FINITE_VALUE_WGSL}
fn isUsableParameter(value: f32) -> bool {
  let isZero = (bitcast<u32>(value) & 0x7fffffffu) == 0u;
  return isZero || (isFiniteValue(value) && value >= MINIMUM_NORMAL);
}`,
    /* wgsl */ `
  let radius = parameters[parametersOffset];
  var usable = isUsableParameter(radius)${positions ? '' : ' && radius == 0.0'};
${checkWeights}
  completeStatus[completeStatusOffset] = select(0u, 1u, usable);
`
  );

  const pairScores = createWords('pair-scores', 'uint32', pairCount);
  const pairIds = createWords('pair-ids', 'uint32', pairCount);
  // The filter seeds each score word with zero for eligible pairs and the missing key otherwise.
  addKernel(
    'filter-pairs',
    pairCount,
    [
      read('queries', queryIds),
      read('completeStatus', output.status.complete),
      ...(mask ? [read('candidateMask', mask)] : []),
      ...(regionMask ? [read('regionMask', regionMask)] : []),
      ...(positions ? [read('positions', positions), read('parameters', parameters)] : []),
      write('pairScores', pairScores),
      write('pairIds', pairIds)
    ],
    `const ROW_COUNT: u32 = ${rowCount}u;
${positions ? getSpatialFilterWGSL(shape.sphereRadius) : ''}`,
    /* wgsl */ `
  pairIds[pairIdsOffset + index] = index;
  pairScores[pairScoresOffset + index] = 0xffffffffu;
  if (completeStatus[completeStatusOffset] == 0u) { return; }
  let candidate = index % ROW_COUNT;
  let queryRow = queries[queriesOffset + index / ROW_COUNT];
  if (queryRow >= ROW_COUNT || queryRow == candidate) { return; }
  ${mask ? 'if (candidateMask[candidateMaskOffset + candidate] == 0u) { return; }' : ''}
  ${regionMask ? 'if (regionMask[regionMaskOffset + index] == 0u) { return; }' : ''}
  ${
    positions
      ? /* wgsl */ `
  let radius = parameters[parametersOffset];
  if (radius > 0.0 && !isOutsideRadius(queryRow, candidate, radius)) { return; }`
      : ''
  }
  pairScores[pairScoresOffset + index] = 0u;
`
  );

  const scoreBindings = [
    read('preparedValues', preparedValues),
    read('blockValidity', blockValidity),
    read('parameters', parameters),
    ...(columnStatistics ? [read('columnStatistics', columnStatistics)] : [])
  ];
  const scoring = blockLayout + getScoreWGSL(shape);
  addKernel(
    'score-pairs',
    pairCount,
    [
      ...scoreBindings,
      read('queries', queryIds),
      write('pairScores', pairScores),
      ...(columnStatistics
        ? [getWGSLKernelBinding('completeStatus', output.status.complete, 'atomic')]
        : [])
    ],
    scoring,
    /* wgsl */ `
  let scoreIndex = pairScoresOffset + index;
  if (pairScores[scoreIndex] == MISSING_ID) { return; }
  pairScores[scoreIndex] = MISSING_ID;
  let candidate = index % ROW_COUNT;
  let queryRow = queries[queriesOffset + index / ROW_COUNT];
  let weights = getWeightNormalization(queryRow, candidate);
  if (weights.x == 0.0) { return; }
  var distance = 0.0;
  ${columnStatistics ? 'var normUnderflow = false;' : ''}
  for (var blockIndex = 0u; blockIndex < BLOCK_COUNT; blockIndex++) {
    let weight = getSharedWeight(queryRow, candidate, blockIndex);
    if (weight > 0.0) {
      let contribution = getContribution(queryRow, candidate, blockIndex, weight, weights);
      distance += contribution.value;
      ${columnStatistics ? 'normUnderflow = normUnderflow || contribution.normUnderflow;' : ''}
    }
  }
  ${
    columnStatistics
      ? /* wgsl */ `
  if (normUnderflow) { atomicStore(&completeStatus[completeStatusOffset], 0u); }`
      : ''
  }
  if (isFiniteValue(distance)) {
    // Non-negative floats order by their bits. Clear the sign of zero for a single tie key.
    pairScores[scoreIndex] = bitcast<u32>(distance) & 0x7fffffffu;
  }
`
  );

  const sortedScores = createWords('sorted-scores', 'uint32', pairCount);
  const sortedPairs = createWords('sorted-pairs', 'uint32', pairCount);
  nodes.push(
    ...new GPUSort({
      id: `${id}-sort-by-score`,
      keys: pairScores,
      values: pairIds,
      outputKeys: sortedScores,
      outputValues: sortedPairs
    }).getCommandNodes(graph)
  );

  let queryMajorPairs = sortedPairs;
  if (queryCount > 1) {
    const queryKeys = createWords('query-keys', 'uint32', pairCount);
    queryMajorPairs = createWords('query-major-pairs', 'uint32', pairCount);
    addKernel(
      'get-query-keys',
      pairCount,
      [read('sortedPairs', sortedPairs), write('queryKeys', queryKeys)],
      `const ROW_COUNT: u32 = ${rowCount}u;`,
      'queryKeys[queryKeysOffset + index] = sortedPairs[sortedPairsOffset + index] / ROW_COUNT;'
    );
    // The second stable sort keeps distance and source row order inside every query.
    nodes.push(
      ...new GPUSort({
        id: `${id}-group-by-query`,
        keys: queryKeys,
        values: sortedPairs,
        outputKeys: sortedScores,
        outputValues: queryMajorPairs,
        keyBits: Math.ceil(Math.log2(queryCount))
      }).getCommandNodes(graph)
    );
  }

  const slotCount = queryCount * resultCapacity;
  const resultLayout = /* wgsl */ `const RESULT_CAPACITY: u32 = ${resultCapacity}u;`;
  addKernel(
    'publish-results',
    slotCount,
    [
      read('queryMajorPairs', queryMajorPairs),
      read('pairScores', pairScores),
      write('topIds', output.topIds),
      write('distances', output.distances),
      write('resultValidity', output.validity),
      write('counts', output.counts)
    ],
    /* wgsl */ `
const ROW_COUNT: u32 = ${rowCount}u;
const MISSING_ID: u32 = 0xffffffffu;
${resultLayout}
${GET_NAN_WGSL}
fn getScoreKey(position: u32) -> u32 {
  let pairIndex = queryMajorPairs[queryMajorPairsOffset + position];
  return pairScores[pairScoresOffset + pairIndex];
}`,
    /* wgsl */ `
  let query = index / RESULT_CAPACITY;
  let rank = index % RESULT_CAPACITY;
  let position = query * ROW_COUNT + rank;
  let pairIndex = queryMajorPairs[queryMajorPairsOffset + position];
  let key = pairScores[pairScoresOffset + pairIndex];
  let valid = key != MISSING_ID;
  topIds[topIdsOffset + index] = select(MISSING_ID, pairIndex % ROW_COUNT, valid);
  distances[distancesOffset + index] = select(getNaN(), bitcast<f32>(key), valid);
  resultValidity[resultValidityOffset + index] = select(0u, 1u, valid);
  // A single invocation owns the count: rank zero if empty, otherwise the last filled rank.
  if (!valid) {
    if (rank == 0u) { counts[countsOffset + query] = 0u; }
  } else if (rank + 1u == RESULT_CAPACITY || getScoreKey(position + 1u) == MISSING_ID) {
    counts[countsOffset + query] = rank + 1u;
  }
`
  );
  addKernel(
    'explain-results',
    slotCount,
    [
      ...scoreBindings,
      read('queries', queryIds),
      read('topIds', output.topIds),
      write('contributions', output.contributions)
    ],
    scoring + resultLayout + GET_NAN_WGSL,
    /* wgsl */ `
  let candidate = topIds[topIdsOffset + index];
  let queryRow = queries[queriesOffset + index / RESULT_CAPACITY];
  var weights = vec2f(0.0);
  if (candidate != MISSING_ID) { weights = getWeightNormalization(queryRow, candidate); }
  for (var blockIndex = 0u; blockIndex < BLOCK_COUNT; blockIndex++) {
    var contribution = getNaN();
    if (candidate != MISSING_ID) {
      let weight = getSharedWeight(queryRow, candidate, blockIndex);
      if (weight > 0.0) { contribution = getContribution(queryRow, candidate, blockIndex, weight, weights).value; }
    }
    contributions[contributionsOffset + index * BLOCK_COUNT + blockIndex] = contribution;
  }
`
  );
  return nodes;
}

function getSpatialFilterWGSL(sphereRadius: number | undefined): string {
  const isPlanar = sphereRadius === undefined;
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${isPlanar ? SCALED_PLANAR_DISTANCE_WGSL : GEODESIC_WGSL}
fn getPosition(row: u32) -> vec2f {
  let start = positionsOffset + row * 2u;
  return vec2f(positions[start], positions[start + 1u]);
}
fn isOutsideRadius(queryRow: u32, candidate: u32, radius: f32) -> bool {
  let first = getPosition(queryRow);
  let second = getPosition(candidate);
  if (!isFiniteValue(first.x) || !isFiniteValue(first.y) ||
      !isFiniteValue(second.x) || !isFiniteValue(second.y)) { return false; }
  ${
    isPlanar
      ? /* wgsl */ `
  let distance = getPlanarDistanceVectorLength(getPlanarDistanceVector(first, second));
  let limit = getPlanarDistanceValue(radius, 0);
  if (distance.significand == 0.0) { return false; }
  return distance.exponent > limit.exponent ||
    (distance.exponent == limit.exponent && distance.significand > limit.significand);
`
      : /* wgsl */ `
  if (abs(first.y) > 90.0 || abs(second.y) > 90.0) { return false; }
  return geodesicHaversineDistance(first, second, ${getWGSLFloatLiteral(sphereRadius)}) > radius;
`
  }
}
`;
}

function getScoreWGSL({blocks, standardizedColumns}: AnalogueSearchShape): string {
  return /* wgsl */ `
const MISSING_ID: u32 = 0xffffffffu;
struct BlockDistance {
  value: f32,
  normUnderflow: bool,
}
${SCALED_QUOTIENT_WGSL}
${IS_FINITE_VALUE_WGSL}
${
  standardizedColumns.length
    ? /* wgsl */ `
// Float32 bits of 2^-63, the square root of the smallest normal float32.
const MINIMUM_NORMAL_SQUARE_ROOT_BITS: u32 = 0x20000000u;
const BLOCK_STAT_STARTS = ${getUint32ArrayLiteral(blocks.map(block => block.firstStandardizedColumn))};
fn getStandardizedDifference(first: f32, second: f32, column: u32) -> f32 {
  let statisticsStart = columnStatisticsOffset + column * 2u;
  let scale = columnStatistics[statisticsStart];
  let deviation = columnStatistics[statisticsStart + 1u];
  if (deviation == 0.0) { return 0.0; }
  // Same-sign subtraction is safe even if the original values are near the float32 limit.
  if ((first < 0.0) == (second < 0.0)) {
    return getScaledQuotient(first - second, scale, deviation, 0);
  }
  let firstScaled = getScaledQuotient(first, scale, 1.0, 0);
  let secondScaled = getScaledQuotient(second, scale, 1.0, 0);
  return (firstScaled - secondScaled) / deviation;
}
`
    : ''
}
fn getBlockValidity(row: u32, blockIndex: u32) -> u32 {
  return blockValidity[blockValidityOffset + blockIndex * ROW_COUNT + row];
}
fn getSharedWeight(firstRow: u32, secondRow: u32, blockIndex: u32) -> f32 {
  let present = getBlockValidity(firstRow, blockIndex) != 0u && getBlockValidity(secondRow, blockIndex) != 0u;
  return select(0.0, parameters[parametersOffset + 1u + blockIndex], present);
}
fn getWeightNormalization(firstRow: u32, secondRow: u32) -> vec2f {
  var maximumWeight = 0.0;
  for (var blockIndex = 0u; blockIndex < BLOCK_COUNT; blockIndex++) {
    maximumWeight = max(maximumWeight, getSharedWeight(firstRow, secondRow, blockIndex));
  }
  var weightSum = 0.0;
  if (maximumWeight > 0.0) {
    for (var blockIndex = 0u; blockIndex < BLOCK_COUNT; blockIndex++) {
      weightSum += getScaledQuotient(getSharedWeight(firstRow, secondRow, blockIndex), maximumWeight, 1.0, 0);
    }
  }
  return vec2f(maximumWeight, weightSum);
}
fn getBlockDistance(firstRow: u32, secondRow: u32, blockIndex: u32) -> BlockDistance {
  let isCosine = BLOCK_IS_COSINE[blockIndex] != 0u;
  let firstValidity = getBlockValidity(firstRow, blockIndex);
  let secondValidity = getBlockValidity(secondRow, blockIndex);
  if (firstValidity == 2u || secondValidity == 2u) {
    return BlockDistance(select(1.0, 0.0, firstValidity == secondValidity), false);
  }
  let firstColumn = BLOCK_STARTS[blockIndex];
  let endColumn = BLOCK_ENDS[blockIndex];
  let firstStart = preparedValuesOffset + firstRow * COLUMN_COUNT;
  let secondStart = preparedValuesOffset + secondRow * COLUMN_COUNT;
  var sumOfSquares = 0.0;
  ${standardizedColumns.length ? 'var largestDifferenceBits = 0u;' : ''}
  for (var column = firstColumn; column < endColumn; column++) {
    let first = preparedValues[firstStart + column];
    let second = preparedValues[secondStart + column];
    ${
      standardizedColumns.length
        ? /* wgsl */ `
    var difference: f32;
    if (!isCosine) {
      let standardizedColumn = BLOCK_STAT_STARTS[blockIndex] + column - firstColumn;
      difference = getStandardizedDifference(first, second, standardizedColumn);
      largestDifferenceBits = max(largestDifferenceBits, bitcast<u32>(difference) & 0x7fffffffu);
    } else {
      difference = first - second;
    }`
        : 'let difference = first - second;'
    }
    sumOfSquares += difference * difference;
  }
  // Half the squared chord distance between unit vectors equals one minus their dot product.
  if (isCosine) { return BlockDistance(min(2.0, 0.5 * sumOfSquares), false); }
  return BlockDistance(
    sqrt(sumOfSquares),
    ${
      standardizedColumns.length
        ? 'largestDifferenceBits != 0u && largestDifferenceBits < MINIMUM_NORMAL_SQUARE_ROOT_BITS'
        : 'false'
    }
  );
}
fn getContribution(firstRow: u32, secondRow: u32, blockIndex: u32, weight: f32, normalization: vec2f) -> BlockDistance {
  let fraction = getScaledQuotient(weight, normalization.x, normalization.y, 0);
  let distance = getBlockDistance(firstRow, secondRow, blockIndex);
  return BlockDistance(fraction * distance.value, distance.normUnderflow);
}
`;
}

function addColumnStatistics<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  shape: AnalogueSearchShape,
  preparedValues: GraphDataView<'float32'>,
  blockValidity: GraphDataView<'uint32'>,
  addKernel: AddAnalogueKernel,
  nodes: GPUCommandNode<Parameters>[]
): GraphDataView<'float32'> {
  const {rowCount, columnCount, blocks, standardizedColumns} = shape;
  const blockCount = blocks.length;
  const statisticCount = standardizedColumns.length;
  const termCount = rowCount * statisticCount;
  const createWords = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const columnOffsets = createWords('column-offsets', 'uint32', statisticCount + 1);
  const blockOffsets = createWords('block-offsets', 'uint32', blockCount + 1);
  addKernel(
    'set-statistic-offsets',
    Math.max(statisticCount, blockCount) + 1,
    [write('columnOffsets', columnOffsets), write('blockOffsets', blockOffsets)],
    '',
    /* wgsl */ `
  let start = index * ${rowCount}u;
  if (index <= ${statisticCount}u) { columnOffsets[columnOffsetsOffset + index] = start; }
  if (index <= ${blockCount}u) { blockOffsets[blockOffsetsOffset + index] = start; }
`
  );
  const blockCounts = createWords('block-counts', 'uint32', blockCount);
  nodes.push(
    ...new GPUSegmentedReduction({
      id: `${id}-count-valid-blocks`,
      input: blockValidity,
      output: blockCounts,
      segmentOffsets: blockOffsets,
      operation: 'sum'
    }).getCommandNodes(graph)
  );

  const minimumTerms = createWords('minimum-terms', 'float32', termCount);
  const maximumTerms = createWords('maximum-terms', 'float32', termCount);
  const minima = createWords('minima', 'float32', statisticCount);
  const maxima = createWords('maxima', 'float32', statisticCount);
  const sums = createWords('sums', 'float32', statisticCount);
  const squaredSums = createWords('squared-sums', 'float32', statisticCount);
  const columnStatistics = createWords('column-statistics', 'float32', statisticCount * 2);
  const statisticsLayout = /* wgsl */ `
const ROW_COUNT: u32 = ${rowCount}u;
const COLUMN_COUNT: u32 = ${columnCount}u;
const SOURCE_COLUMNS = ${getUint32ArrayLiteral(standardizedColumns.map(column => column.column))};
const COLUMN_BLOCKS = ${getUint32ArrayLiteral(standardizedColumns.map(column => column.block))};
`;
  const getUsable = /* wgsl */ `
  let column = index / ROW_COUNT;
  let row = index % ROW_COUNT;
  let blockIndex = COLUMN_BLOCKS[column];
  let usable = blockValidity[blockValidityOffset + blockIndex * ROW_COUNT + row] != 0u;
`;
  const readValue =
    'preparedValues[preparedValuesOffset + row * COLUMN_COUNT + SOURCE_COLUMNS[column]]';
  addKernel(
    'prepare-extrema',
    termCount,
    [
      read('preparedValues', preparedValues),
      read('blockValidity', blockValidity),
      write('minimumTerms', minimumTerms),
      write('maximumTerms', maximumTerms)
    ],
    statisticsLayout,
    /* wgsl */ `
  ${getUsable}
  var minimumValue = 3.402823466e+38;
  var maximumValue = -3.402823466e+38;
  if (usable) {
    minimumValue = ${readValue};
    maximumValue = minimumValue;
  }
  minimumTerms[minimumTermsOffset + index] = minimumValue;
  maximumTerms[maximumTermsOffset + index] = maximumValue;
`
  );

  const reduceColumns = (
    name: string,
    input: GraphDataView<'float32'>,
    output: GraphDataView<'float32'>,
    operation: 'min' | 'max' | 'sum'
  ) => {
    nodes.push(
      ...new GPUSegmentedReduction({
        id: `${id}-${name}`,
        input,
        output,
        segmentOffsets: columnOffsets,
        operation
      }).getCommandNodes(graph)
    );
  };
  reduceColumns('reduce-minimum', minimumTerms, minima, 'min');
  reduceColumns('reduce-maximum', maximumTerms, maxima, 'max');

  // Center about the lower endpoint for same-sign columns; otherwise center about zero so
  // subtracting the origin never overflows. Normalize before reducing the mean and variance.
  const boundsBindings = [read('minima', minima), read('maxima', maxima)];
  const columnRangeWGSL = /* wgsl */ `
fn getColumnRange(column: u32) -> vec2f {
  let lower = minima[minimaOffset + column];
  let upper = maxima[maximaOffset + column];
  let origin = select(0.0, lower, (lower < 0.0) == (upper < 0.0));
  return vec2f(origin, max(abs(lower - origin), abs(upper - origin)));
}
`;
  const normalized = minimumTerms;
  addKernel(
    'normalize-columns',
    termCount,
    [
      read('preparedValues', preparedValues),
      read('blockValidity', blockValidity),
      ...boundsBindings,
      write('normalized', normalized)
    ],
    statisticsLayout + columnRangeWGSL + SCALED_QUOTIENT_WGSL,
    /* wgsl */ `
  ${getUsable}
  var value = 0.0;
  if (usable) {
    let bounds = getColumnRange(column);
    if (bounds.y > 0.0) { value = getScaledQuotient(${readValue} - bounds.x, bounds.y, 1.0, 0); }
  }
  normalized[normalizedOffset + index] = value;
`
  );
  reduceColumns('reduce-column-sum', normalized, sums, 'sum');
  const squaredTerms = maximumTerms;
  addKernel(
    'center-columns',
    termCount,
    [
      read('normalized', normalized),
      read('blockValidity', blockValidity),
      read('blockCounts', blockCounts),
      read('columnSums', sums),
      write('squaredTerms', squaredTerms)
    ],
    statisticsLayout,
    /* wgsl */ `
  ${getUsable}
  var squared = 0.0;
  if (usable) {
    let count = blockCounts[blockCountsOffset + blockIndex];
    let mean = columnSums[columnSumsOffset + column] / f32(count);
    let difference = normalized[normalizedOffset + index] - mean;
    squared = difference * difference;
  }
  squaredTerms[squaredTermsOffset + index] = squared;
`
  );
  reduceColumns('reduce-column-squared-sum', squaredTerms, squaredSums, 'sum');
  addKernel(
    'finish-column-statistics',
    statisticCount,
    [
      ...boundsBindings,
      read('blockCounts', blockCounts),
      read('squaredSums', squaredSums),
      write('columnStatistics', columnStatistics)
    ],
    statisticsLayout + columnRangeWGSL,
    /* wgsl */ `
  let count = blockCounts[blockCountsOffset + COLUMN_BLOCKS[index]];
  let bounds = getColumnRange(index);
  let start = columnStatisticsOffset + index * 2u;
  columnStatistics[start] = bounds.y;
  columnStatistics[start + 1u] = sqrt(squaredSums[squaredSumsOffset + index] / f32(max(count, 1u)));
`
  );
  return columnStatistics;
}
