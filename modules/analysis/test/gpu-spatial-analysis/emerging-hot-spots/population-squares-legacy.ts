// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COMPENSATED_SUM_WGSL} from '../../../src/analysis-core/kernels/compensated-sum-wgsl';
import {SPATIAL_AUTOCORRELATION_FLOAT_WGSL} from '../../../src/gpu-spatial-analysis/spatial-autocorrelation/spatial-autocorrelation-kernels';
import {SPATIAL_STATISTICS_COUNTS_WGSL} from '../../../src/gpu-spatial-analysis/spatial-weights/spatial-statistics-counts-wgsl';

/** Pre-change population kernels from 0cc93f6c5, specialized to the 3-cell, 4-slice replay. */
export function getLegacyPopulationReductions(weighted: boolean) {
  const cubeDeclarations = /* wgsl */ `
const GRID_WIDTH: u32 = ${weighted ? 1 : 3}u;
const GRID_HEIGHT: u32 = 1u;
const CELL_COUNT: u32 = 3u;
const SLICE_COUNT: u32 = 4u;
const BIN_COUNT: u32 = 12u;
const BIN_BLOCK: u32 = 4096u;
const MAXIMUM_RADIUS: f32 = 0.0;
const SELF_WEIGHT: f32 = 1.0;
${SPATIAL_AUTOCORRELATION_FLOAT_WGSL}
`;
  const compensatedSums = /* wgsl */ `${COMPENSATED_SUM_WGSL}
fn mergeEmergingSums(total: vec2<f32>, partial: vec2<f32>) -> vec2<f32> {
  return addCompensatedValue(addCompensatedValue(total, partial.x), partial.y);
}`;
  const deviationSumZero = weighted ? 'vec2<f32>(0.0)' : '0.0';
  const deviationReduction = /* wgsl */ `
${weighted ? compensatedSums : ''}
var<workgroup> partialSums: array<${weighted ? 'vec2<f32>' : 'f32'}, 256>;`;
  const mergeDeviationLanes = weighted
    ? 'partialSums[localInvocationIndex] = mergeEmergingSums(partialSums[localInvocationIndex], partialSums[localInvocationIndex + stride]);'
    : 'partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];';

  return {
    'block-deviations': {
      bindingNames: ['values', 'statistics', 'centeredValues', 'deviationPartials'],
      declarations: /* wgsl */ `${cubeDeclarations}
fn readValue(bin: u32) -> f32 {
  return f32(values[valuesOffset + bin]);
}

fn isBinValid(bin: u32, cell: u32) -> bool {
  return isFiniteFloat(readValue(bin));
}
${deviationReduction}`,
      body: /* wgsl */ `let blockIndex = index / 256u;
  let isInRange = index < INVOCATION_COUNT;
  let provisionalMean = statistics[statisticsOffset + 1u];
  var sum = ${deviationSumZero};
  if (isInRange) {
    let begin = blockIndex * BIN_BLOCK;
    let end = min(begin + BIN_BLOCK, BIN_COUNT);
    for (var bin = begin + localInvocationIndex; bin < end; bin += 256u) {
      let valid = isBinValid(bin, bin / SLICE_COUNT);
      let deviation = readValue(bin) - provisionalMean;
      centeredValues[centeredValuesOffset + bin] = select(getQuietNaN(bin), deviation, valid);
      let term = select(0.0, deviation, valid);
      ${weighted ? 'sum = addCompensatedValue(sum, term);' : 'sum += term;'}
    }
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      ${mergeDeviationLanes}
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    ${
      weighted
        ? `let destination = deviationPartialsOffset + 2u * blockIndex;
    deviationPartials[destination] = partialSums[0].x;
    deviationPartials[destination + 1u] = partialSums[0].y;`
        : 'deviationPartials[deviationPartialsOffset + blockIndex] = partialSums[0];'
    }
  }`
    },
    'mean-correction': {
      bindingNames: ['deviationPartials', 'statistics', 'residualMean'],
      declarations: /* wgsl */ `${SPATIAL_STATISTICS_COUNTS_WGSL}
const BLOCK_COUNT: u32 = 1u;
${deviationReduction}`,
      body: /* wgsl */ `var sum = ${deviationSumZero};
  for (var blockIndex = localInvocationIndex; blockIndex < BLOCK_COUNT; blockIndex += 256u) {
    ${
      weighted
        ? `let source = deviationPartialsOffset + 2u * blockIndex;
    sum = mergeEmergingSums(sum, vec2<f32>(deviationPartials[source], deviationPartials[source + 1u]));`
        : 'sum += deviationPartials[deviationPartialsOffset + blockIndex];'
    }
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      ${mergeDeviationLanes}
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    let count = (u32(statistics[statisticsOffset + 4u]) << 16u) | u32(statistics[statisticsOffset + 5u]);
    let residual = select(0.0, divideBySpatialCount(${weighted ? 'getCompensated(partialSums[0])' : 'partialSums[0]'}, count), count > 0u);
    statistics[statisticsOffset + 1u] += residual;
    residualMean[residualMeanOffset] = residual;
  }`
    },
    'block-squares': {
      bindingNames: ['centeredValues', 'residualMean', 'squarePartials'],
      declarations: /* wgsl */ `${cubeDeclarations}
fn readDeviation(bin: u32) -> f32 {
  return centeredValues[centeredValuesOffset + bin];
}

fn isBinValid(bin: u32, cell: u32) -> bool {
  return isFiniteFloat(readDeviation(bin));
}

var<workgroup> partialSums: array<f32, 256>;`,
      body: /* wgsl */ `let blockIndex = index / 256u;
  let isInRange = index < INVOCATION_COUNT;
  let residual = residualMean[residualMeanOffset];
  var sum = 0.0;
  if (isInRange) {
    let begin = blockIndex * BIN_BLOCK;
    let end = min(begin + BIN_BLOCK, BIN_COUNT);
    for (var bin = begin + localInvocationIndex; bin < end; bin += 256u) {
      if (isBinValid(bin, bin / SLICE_COUNT)) {
        let centered = readDeviation(bin) - residual;
        sum += centered * centered;
      }
    }
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    squarePartials[squarePartialsOffset + blockIndex] = partialSums[0];
  }`
    },
    deviation: {
      bindingNames: ['squarePartials', 'statistics'],
      declarations: /* wgsl */ `${SPATIAL_STATISTICS_COUNTS_WGSL}
const BLOCK_COUNT: u32 = 1u;
var<workgroup> partialSums: array<f32, 256>;`,
      body: /* wgsl */ `var sum = 0.0;
  for (var blockIndex = localInvocationIndex; blockIndex < BLOCK_COUNT; blockIndex += 256u) {
    sum += squarePartials[squarePartialsOffset + blockIndex];
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    let count = (u32(statistics[statisticsOffset + 4u]) << 16u) | u32(statistics[statisticsOffset + 5u]);
    let variance = select(0.0, divideBySpatialCount(partialSums[0], count), count > 0u);
    statistics[statisticsOffset + 2u] = variance;
    statistics[statisticsOffset + 3u] = sqrt(variance);
  }`
    }
  };
}
