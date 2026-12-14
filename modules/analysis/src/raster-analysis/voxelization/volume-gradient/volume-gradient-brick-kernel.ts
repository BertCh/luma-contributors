// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_BITS_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUVolumeGradientBrickBoundsOutput} from './gpu-volume-gradient';
import {
  getVolumeGradientBrickCounts,
  type GPUVolumeGradientGrid
} from './volume-gradient-parameters';

const MINIMUM_BRICK_WORKGROUP_SIZE = 2;
const MAXIMUM_BRICK_WORKGROUP_SIZE = 64;

type VolumeGradientBrickNodeProps = {
  id: string;
  dimensions: GPUVolumeGradientGrid['dimensions'];
  values: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'> | undefined;
  output: GPUVolumeGradientBrickBoundsOutput;
};

/** @internal One workgroup per brick. All bindings refer to caller-owned views. */
export function getVolumeGradientBrickBoundsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, dimensions, values, validity, output}: VolumeGradientBrickNodeProps
): GPUCommandNode<Parameters> {
  const [width, height, depth] = dimensions;
  const [brickWidth, brickHeight, brickDepth] = output.brickSize;
  const [brickColumns, brickRows, brickLayers] = getVolumeGradientBrickCounts(
    dimensions,
    output.brickSize
  );
  const brickCapacity =
    Math.min(width, brickWidth) * Math.min(height, brickHeight) * Math.min(depth, brickDepth);
  // The dispatch planner requires at least two lanes. Each lane processes at most eight samples.
  const workgroupSize = Math.min(
    MAXIMUM_BRICK_WORKGROUP_SIZE,
    Math.max(MINIMUM_BRICK_WORKGROUP_SIZE, 2 ** Math.ceil(Math.log2(brickCapacity)))
  );
  const brickCount = brickColumns * brickRows * brickLayers;
  const sourceValidityCheck = validity
    ? ' && sourceValidity[sourceValidityOffset + sourceRow] != 0u'
    : '';
  return createWGSLKernelNode(graph, {
    id: `${id}-brick-bounds`,
    operation: 'GPUVolumeGradient',
    variant: 'brick-bounds',
    invocationCount: brickCount * workgroupSize,
    workgroupSize,
    guardIndex: false,
    // Interpret packed floats as bits to preserve signed zeros and subnormals on all storage paths.
    bindings: [
      {name: 'field', view: values, type: 'u32', access: 'read'},
      ...(validity ? [getWGSLKernelBinding('sourceValidity', validity)] : []),
      {name: 'minimum', view: output.minimum, type: 'u32', access: 'read_write'},
      {name: 'maximum', view: output.maximum, type: 'u32', access: 'read_write'},
      getWGSLKernelBinding('brickValidity', output.validity, 'read_write')
    ],
    constants: {
      WIDTH: width,
      HEIGHT: height,
      DEPTH: depth,
      BRICK_WIDTH: brickWidth,
      BRICK_HEIGHT: brickHeight,
      BRICK_DEPTH: brickDepth,
      BRICK_COLUMNS: brickColumns,
      BRICK_ROWS: brickRows,
      BRICK_COUNT: brickCount
    },
    declarations: /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override DEPTH: u32;
override BRICK_WIDTH: u32;
override BRICK_HEIGHT: u32;
override BRICK_DEPTH: u32;
override BRICK_COLUMNS: u32;
override BRICK_ROWS: u32;
override BRICK_COUNT: u32;

const BRICK_WORKGROUP_SIZE: u32 = ${workgroupSize}u;
const MISSING_MINIMUM_KEY: u32 = 0xffffffffu;
const MISSING_MAXIMUM_KEY: u32 = 0u;
const MISSING_VALUE_BITS: u32 = 0x7fc00000u;
var<workgroup> boundsByLane: array<vec2u, ${workgroupSize}>;

${IS_FINITE_VALUE_BITS_WGSL}${GET_ORDERED_KEY_FROM_BITS_WGSL}
// Reverse the key mapping in integer storage words to preserve subnormals and signed zeros.
fn decodeBrickExtremumBits(key: u32) -> u32 {
  return select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
}`,
    body: /* wgsl */ `
  // Extra workgroups in a rectangular dispatch return together before the barriers.
  let brickRow = workgroupIndex;
  if (brickRow >= BRICK_COUNT) { return; }
  let brickCoordinate = vec3u(
    brickRow % BRICK_COLUMNS,
    (brickRow / BRICK_COLUMNS) % BRICK_ROWS,
    brickRow / (BRICK_COLUMNS * BRICK_ROWS)
  );
  let brickSize = vec3u(BRICK_WIDTH, BRICK_HEIGHT, BRICK_DEPTH);
  let brickOrigin = brickCoordinate * brickSize;
  let clippedSize = min(brickSize, vec3u(WIDTH, HEIGHT, DEPTH) - brickOrigin);
  let brickSampleCount = clippedSize.x * clippedSize.y * clippedSize.z;
  var minimumKey = MISSING_MINIMUM_KEY;
  var maximumKey = MISSING_MAXIMUM_KEY;
  for (var localRow = localInvocationIndex; localRow < brickSampleCount;
      localRow += BRICK_WORKGROUP_SIZE) {
    let coordinate = brickOrigin + vec3u(
      localRow % clippedSize.x,
      (localRow / clippedSize.x) % clippedSize.y,
      localRow / (clippedSize.x * clippedSize.y)
    );
    let sourceRow = coordinate.x + WIDTH * (coordinate.y + HEIGHT * coordinate.z);
    let valueBits = field[fieldOffset + sourceRow];
    if (isFiniteValueBits(valueBits)${sourceValidityCheck}) {
      let key = getOrderedKeyFromBits(valueBits);
      minimumKey = min(minimumKey, key);
      maximumKey = max(maximumKey, key);
    }
  }
  boundsByLane[localInvocationIndex] = vec2u(minimumKey, maximumKey);
  workgroupBarrier();
  for (var stride = BRICK_WORKGROUP_SIZE / 2u; stride > 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      let lowerLane = boundsByLane[localInvocationIndex];
      let upperLane = boundsByLane[localInvocationIndex + stride];
      boundsByLane[localInvocationIndex] = vec2u(
        min(lowerLane.x, upperLane.x), max(lowerLane.y, upperLane.y)
      );
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    let bounds = boundsByLane[0];
    var minimumBits = MISSING_VALUE_BITS;
    var maximumBits = MISSING_VALUE_BITS;
    let hasValues = bounds.x != MISSING_MINIMUM_KEY;
    if (hasValues) {
      minimumBits = decodeBrickExtremumBits(bounds.x);
      maximumBits = decodeBrickExtremumBits(bounds.y);
    }
    minimum[minimumOffset + brickRow] = minimumBits;
    maximum[maximumOffset + brickRow] = maximumBits;
    brickValidity[brickValidityOffset + brickRow] = select(0u, 1u, hasValues);
  }`
  });
}
