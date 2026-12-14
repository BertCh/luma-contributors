// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {
  GPUWeightedVoronoiFieldMetric,
  GPUWeightedVoronoiFieldProps
} from './gpu-weighted-voronoi-field';
import {
  GPU_WEIGHTED_VORONOI_NONE,
  WEIGHTED_VORONOI_MAXIMUM_COORDINATE,
  WEIGHTED_VORONOI_MAXIMUM_WEIGHT
} from './weighted-voronoi-parameters';
import {getVoronoiScoreWGSL} from './weighted-voronoi-score-wgsl';

export const WEIGHTED_VORONOI_OPERATION = 'GPUWeightedVoronoiField';
const TILE_SIDE = 8;
const TILE_CELL_COUNT = TILE_SIDE * TILE_SIDE;

export function getVoronoiInputBindings(props: GPUWeightedVoronoiFieldProps) {
  // Load the float32 data as bits so subnormal weights survive on devices that flush f32 values.
  return [
    getWGSLKernelBinding('parameters', props.parameters),
    {...getWGSLKernelBinding('seedPositions', props.seedPositions), type: 'u32' as const},
    {...getWGSLKernelBinding('seedWeights', props.seedWeights), type: 'u32' as const}
  ];
}

export function getVoronoiOutputBindings({mask, output}: GPUWeightedVoronoiFieldProps) {
  return [
    ...(mask ? [getWGSLKernelBinding('cellMask', mask)] : []),
    getWGSLKernelBinding('allocation', output.allocation, 'read_write'),
    {...getWGSLKernelBinding('distances', output.distances, 'read_write'), type: 'u32' as const},
    getWGSLKernelBinding('validity', output.validity, 'read_write')
  ];
}

export function getVoronoiGridWGSL({
  grid,
  metric
}: GPUWeightedVoronoiFieldProps & {metric: GPUWeightedVoronoiFieldMetric}): string {
  return /* wgsl */ `
const WIDTH = ${grid.width}u;
const HEIGHT = ${grid.height}u;
const NONE = ${GPU_WEIGHTED_VORONOI_NONE}u;
const CELL_CENTER_SHIFT = ${grid.pixelInterpretation === 'area' ? '0.5' : '0.0'};
const MAXIMUM_COORDINATE = ${getWGSLFloatLiteral(WEIGHTED_VORONOI_MAXIMUM_COORDINATE)};
const MAXIMUM_WEIGHT = ${getWGSLFloatLiteral(WEIGHTED_VORONOI_MAXIMUM_WEIGHT)};
${IS_FINITE_VALUE_WGSL}
struct Seed { positionBits: vec2<u32>, weightBits: u32 }

fn getCellPosition(cell: vec2<u32>) -> vec2<f32> {
  let position = vec2<f32>(cell) + CELL_CENTER_SHIFT;
  let columnAxis = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 3u]);
  let rowAxis = vec2<f32>(parameters[parametersOffset + 1u], parameters[parametersOffset + 4u]);
  let origin = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 5u]);
  return origin + columnAxis * position.x + rowAxis * position.y;
}

fn getSeed(seedIndex: u32) -> Seed {
  let word = seedPositionsOffset + seedIndex * 2u;
  return Seed(vec2<u32>(seedPositions[word], seedPositions[word + 1u]), seedWeights[seedWeightsOffset + seedIndex]);
}

fn isUsableSeed(seed: Seed) -> bool {
  let position = bitcast<vec2<f32>>(seed.positionBits);
  return isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(abs(position) <= vec2<f32>(MAXIMUM_COORDINATE)) &&
    ${
      metric === 'multiplicative'
        ? 'seed.weightBits != 0u && seed.weightBits < 0x7f800000u'
        : '(seed.weightBits & 0x7fffffffu) <= bitcast<u32>(MAXIMUM_WEIGHT)'
    };
}

${getVoronoiScoreWGSL(metric)}

fn isBetter(score: u32, seedIndex: u32, bestScore: u32, bestIndex: u32) -> bool {
  return score < bestScore || (score == bestScore && seedIndex < bestIndex);
}
`;
}

export function getVoronoiOutputWGSL({mask}: GPUWeightedVoronoiFieldProps): string {
  return /* wgsl */ `
fn isIncluded(cellIndex: u32) -> bool {
  return ${mask ? 'cellMask[cellMaskOffset + cellIndex] != 0u' : 'true'};
}

fn writeCell(cellIndex: u32, seedIndex: u32, score: u32) {
  allocation[allocationOffset + cellIndex] = seedIndex;
  if (seedIndex == NONE) {
    distances[distancesOffset + cellIndex] = 0x7fc00000u; // Quiet float32 NaN.
    validity[validityOffset + cellIndex] = 0u;
  } else {
    // Store raw bits so publishing a subnormal score requires no f32 arithmetic.
    distances[distancesOffset + cellIndex] = getScoreOutputBits(score);
    validity[validityOffset + cellIndex] = 1u;
  }
}
`;
}

/**
 * One workgroup per 8×8 tile. Lanes reduce the AABB of the actual float32 cell centers,
 * evaluate seed bounds in parallel, and compact the surviving candidate indices in shared memory.
 * Each included cell evaluates the same surviving list against the original point positions.
 */
export function createExactVoronoiNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUWeightedVoronoiFieldProps & {id: string; metric: GPUWeightedVoronoiFieldMetric}
): GPUCommandNode<Parameters> {
  const {id, grid} = props;
  const tileColumns = Math.ceil(grid.width / TILE_SIDE);
  const tileCount = tileColumns * Math.ceil(grid.height / TILE_SIDE);
  const seedCount = props.seedPositions.length;
  const seedRounds = Math.ceil(seedCount / TILE_CELL_COUNT);

  return createWGSLKernelNode(graph, {
    id: `${id}-exact-tiles`,
    operation: WEIGHTED_VORONOI_OPERATION,
    variant: 'exact-tiles',
    bindings: [...getVoronoiInputBindings(props), ...getVoronoiOutputBindings(props)],
    invocationCount: tileCount * TILE_CELL_COUNT,
    workgroupSize: TILE_CELL_COUNT,
    guardIndex: false,
    declarations: /* wgsl */ `
${getVoronoiGridWGSL(props)}
${getVoronoiOutputWGSL(props)}
const TILE_SIDE = ${TILE_SIDE}u;
const TILE_CELL_COUNT = ${TILE_CELL_COUNT}u;
const TILE_COLUMNS = ${tileColumns}u;
const TILE_COUNT = ${tileCount}u;
const SEED_COUNT = ${seedCount}u;
const SEED_ROUNDS = ${seedRounds}u;
var<workgroup> tileBoxes: array<vec4<f32>, TILE_CELL_COUNT>;
var<workgroup> laneUpperBounds: array<u32, TILE_CELL_COUNT>;
var<workgroup> seedLowerBounds: array<u32, SEED_COUNT>;
var<workgroup> candidateIndices: array<u32, SEED_COUNT>;
var<workgroup> tileCandidateCount: atomic<u32>;

fn getScoreBounds(seed: Seed, boxMinimum: vec2<f32>, boxMaximum: vec2<f32>) -> vec2<u32> {
  let position = bitcast<vec2<f32>>(seed.positionBits);
  let nearDelta = max(max(boxMinimum - position, position - boxMaximum), vec2<f32>(0.0));
  let farDelta = max(abs(boxMinimum - position), abs(boxMaximum - position));
  return getScoreBoundKeys(nearDelta, farDelta, seed.weightBits);
}
`,
    // contract-allow: single-invocation Each lane tests at most 16 bounds and 16 shortlist slots, then each cell scores at most WEIGHTED_VORONOI_MAXIMUM_SEED_COUNT candidates. Each workgroup reduction takes six steps.
    body: /* wgsl */ `
if (workgroupIndex >= TILE_COUNT) { return; }
let tileOrigin = vec2<u32>(workgroupIndex % TILE_COLUMNS, workgroupIndex / TILE_COLUMNS) * TILE_SIDE;
let cell = tileOrigin + vec2<u32>(localInvocationIndex % TILE_SIDE, localInvocationIndex / TILE_SIDE);
let position = getCellPosition(min(cell, vec2<u32>(WIDTH - 1u, HEIGHT - 1u)));
tileBoxes[localInvocationIndex] = vec4<f32>(position, -position);
if (localInvocationIndex == 0u) { atomicStore(&tileCandidateCount, 0u); }
workgroupBarrier();
for (var stride = TILE_CELL_COUNT / 2u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    tileBoxes[localInvocationIndex] = min(tileBoxes[localInvocationIndex], tileBoxes[localInvocationIndex + stride]);
  }
  workgroupBarrier();
}
let box = tileBoxes[0];
var upperBound = NONE;
for (var seedRound = 0u; seedRound < SEED_ROUNDS; seedRound++) {
  let seedIndex = seedRound * TILE_CELL_COUNT + localInvocationIndex;
  if (seedIndex < SEED_COUNT) {
    let seed = getSeed(seedIndex);
    var bounds = vec2<u32>(NONE);
    if (isUsableSeed(seed)) { bounds = getScoreBounds(seed, box.xy, -box.zw); }
    seedLowerBounds[seedIndex] = bounds.x;
    upperBound = min(upperBound, bounds.y);
  }
}
laneUpperBounds[localInvocationIndex] = upperBound;
workgroupBarrier();
for (var stride = TILE_CELL_COUNT / 2u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    laneUpperBounds[localInvocationIndex] = min(laneUpperBounds[localInvocationIndex], laneUpperBounds[localInvocationIndex + stride]);
  }
  workgroupBarrier();
}
let bestUpperBound = laneUpperBounds[0];
for (var seedRound = 0u; seedRound < SEED_ROUNDS; seedRound++) {
  let seedIndex = seedRound * TILE_CELL_COUNT + localInvocationIndex;
  if (seedIndex < SEED_COUNT) {
    let lowerBound = seedLowerBounds[seedIndex];
    if (lowerBound < NONE && lowerBound <= bestUpperBound) {
      let slot = atomicAdd(&tileCandidateCount, 1u);
      candidateIndices[slot] = seedIndex;
    }
  }
}
workgroupBarrier();
if (cell.x >= WIDTH || cell.y >= HEIGHT) { return; }
let cellIndex = cell.y * WIDTH + cell.x;
var bestIndex = NONE;
var bestScore = NONE;
if (isIncluded(cellIndex)) {
  let candidateCount = atomicLoad(&tileCandidateCount);
  for (var candidate = 0u; candidate < candidateCount; candidate++) {
    let seedIndex = candidateIndices[candidate];
    let score = getScoreKey(position, getSeed(seedIndex));
    if (isBetter(score, seedIndex, bestScore, bestIndex)) {
      bestIndex = seedIndex;
      bestScore = score;
    }
  }
}
writeCell(cellIndex, bestIndex, bestScore);
`
  });
}
