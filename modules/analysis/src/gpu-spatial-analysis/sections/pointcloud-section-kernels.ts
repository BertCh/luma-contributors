// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUPointCloudSectionOutput} from './gpu-pointcloud-section';
import {
  GPU_POINT_CLOUD_SECTION_MAXIMUM_HALF_WIDTH,
  POINT_CLOUD_SECTION_MAXIMUM_COORDINATE,
  POINT_CLOUD_SECTION_MINIMUM_SEGMENT_STEP
} from './pointcloud-section-parameters';

export const POINT_CLOUD_SECTION_OPERATION = 'GPUPointCloudSection';

const COORDINATE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_COORDINATE: f32 = ${getWGSLFloatLiteral(POINT_CLOUD_SECTION_MAXIMUM_COORDINATE)};
fn isUsableCoordinate(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= MAXIMUM_COORDINATE;
}
`;

type SelectionPrefix = {
  flags: GraphDataView<'uint32'>;
  offsets: GraphDataView<'uint32'>;
};

export function createSectionAlignmentCheckNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  alignment: GraphDataView<'float32x2'>,
  invalidAlignment: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-check-alignment`,
    operation: POINT_CLOUD_SECTION_OPERATION,
    variant: 'check-alignment',
    invocationCount: alignment.length,
    bindings: [
      getWGSLKernelBinding('alignment', alignment),
      getWGSLKernelBinding('invalidAlignment', invalidAlignment, 'atomic')
    ],
    declarations: /* wgsl */ `
${COORDINATE_WGSL}
const VERTEX_COUNT: u32 = ${alignment.length}u;
const MINIMUM_SEGMENT_STEP: f32 = ${getWGSLFloatLiteral(POINT_CLOUD_SECTION_MINIMUM_SEGMENT_STEP)};
fn sectionCoordinateWord(value: f32) -> u32 {
  let word = bitcast<u32>(value);
  return select(word, 0u, (word & 0x7fffffffu) == 0u);
}`,
    body: /* wgsl */ `let vertexBase = alignmentOffset + 2u * index;
  if (!isUsableCoordinate(alignment[vertexBase]) || !isUsableCoordinate(alignment[vertexBase + 1u])) {
    atomicStore(&invalidAlignment[invalidAlignmentOffset], 1u);
    return;
  }
  if (index + 1u < VERTEX_COUNT) {
    let first = vec2f(alignment[vertexBase], alignment[vertexBase + 1u]);
    let second = vec2f(alignment[vertexBase + 2u], alignment[vertexBase + 3u]);
    let step = abs(second - first);
    let different = sectionCoordinateWord(first.x) != sectionCoordinateWord(second.x) ||
      sectionCoordinateWord(first.y) != sectionCoordinateWord(second.y);
    // Zero-length legs are allowed. A nonzero leg must have a normal squared length for
    // the shared chainage prefix, rather than collapsing into a zero-length leg.
    if (different && max(step.x, step.y) < MINIMUM_SEGMENT_STEP) {
      atomicStore(&invalidAlignment[invalidAlignmentOffset], 1u);
    }
  }`
  });
}

export function createSectionPrepareAlignmentNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  vertexCount: number,
  parameters: GraphDataView<'float32'>,
  invalidAlignment: GraphDataView<'uint32'>,
  radius: GraphDataView<'float32'>,
  lineOffsets: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-alignment`,
    operation: POINT_CLOUD_SECTION_OPERATION,
    variant: 'prepare-alignment',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('invalidAlignment', invalidAlignment),
      getWGSLKernelBinding('radius', radius, 'read_write'),
      ...(lineOffsets ? [getWGSLKernelBinding('lineOffsets', lineOffsets, 'read_write')] : [])
    ],
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_HALF_WIDTH: f32 = ${getWGSLFloatLiteral(GPU_POINT_CLOUD_SECTION_MAXIMUM_HALF_WIDTH)};`,
    body: /* wgsl */ `let halfWidth = parameters[parametersOffset];
  let usable = invalidAlignment[invalidAlignmentOffset] == 0u &&
    isFiniteValue(halfWidth) && halfWidth >= 0.0 && halfWidth <= MAXIMUM_HALF_WIDTH;
  // A negative search radius yields no candidates in the planar nearest-feature join.
  radius[radiusOffset] = select(-1.0, halfWidth, usable);
  ${
    lineOffsets
      ? `lineOffsets[lineOffsetsOffset] = 0u;
  lineOffsets[lineOffsetsOffset + 1u] = ${vertexCount}u;`
      : ''
  }`
  });
}

export function createSectionQueryNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x3'>,
  mask: GraphDataView<'uint32'> | undefined,
  queryPositions: GraphDataView<'float32x2'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-query-positions`,
    operation: POINT_CLOUD_SECTION_OPERATION,
    variant: 'query-positions',
    invocationCount: positions.length,
    bindings: [
      getWGSLKernelBinding('positions', positions),
      ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
      getWGSLKernelBinding('queryPositions', queryPositions, 'read_write')
    ],
    declarations: COORDINATE_WGSL,
    body: /* wgsl */ `let pointBase = positionsOffset + 3u * index;
  let horizontalX = positions[pointBase];
  let horizontalY = positions[pointBase + 1u];
  let elevation = positions[pointBase + 2u];
  let queryBase = queryPositionsOffset + 2u * index;
  if (${mask ? 'mask[maskOffset + index] != 0u && ' : ''}
      isUsableCoordinate(horizontalX) && isUsableCoordinate(horizontalY) && isFiniteValue(elevation)) {
    queryPositions[queryBase] = horizontalX;
    queryPositions[queryBase + 1u] = horizontalY;
    return;
  }
  // Ineligible points never generate nearest-feature candidates. Keep their source row slots.
  let missing = bitcast<f32>(0x7fc00000u | (index & 0u));
  queryPositions[queryBase] = missing;
  queryPositions[queryBase + 1u] = missing;`
  });
}

export function createSectionCardinalityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPUPointCloudSectionOutput,
  prefix?: SelectionPrefix
): GPUCommandNode<Parameters> {
  const {status} = output;
  return createWGSLKernelNode(graph, {
    id: `${id}-cardinality`,
    operation: POINT_CLOUD_SECTION_OPERATION,
    variant: 'cardinality',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('outputCount', status.count, 'read_write'),
      getWGSLKernelBinding('requiredCount', status.requiredCount, 'read_write'),
      getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
      ...(prefix
        ? [
            getWGSLKernelBinding('flags', prefix.flags),
            getWGSLKernelBinding('offsets', prefix.offsets)
          ]
        : [getWGSLKernelBinding('candidateOverflow', status.candidateOverflow, 'read_write')])
    ],
    declarations: /* wgsl */ `const OUTPUT_CAPACITY: u32 = ${output.ids.length}u;`,
    body: /* wgsl */ `
  ${
    prefix
      ? `let lastRow = ${prefix.flags.length - 1}u;
  let needed = offsets[offsetsOffset + lastRow] + flags[flagsOffset + lastRow];`
      : 'let needed = 0u;\n  candidateOverflow[candidateOverflowOffset] = 0u;'
  }
  outputCount[outputCountOffset] = min(needed, OUTPUT_CAPACITY);
  requiredCount[requiredCountOffset] = needed;
  overflow[overflowOffset] = select(0u, 1u, needed > OUTPUT_CAPACITY);`
  });
}

export function createSectionScatterNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  ids: GraphDataView<'uint32'>,
  {flags, offsets}: SelectionPrefix
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-scatter`,
    operation: POINT_CLOUD_SECTION_OPERATION,
    variant: 'scatter',
    invocationCount: flags.length,
    bindings: [
      getWGSLKernelBinding('flags', flags),
      getWGSLKernelBinding('offsets', offsets),
      getWGSLKernelBinding('ids', ids, 'read_write')
    ],
    declarations: /* wgsl */ `const OUTPUT_CAPACITY: u32 = ${ids.length}u;`,
    body: /* wgsl */ `let row = offsets[offsetsOffset + index];
  if (flags[flagsOffset + index] == 0u || row >= OUTPUT_CAPACITY) { return; }
  ids[idsOffset + row] = index;`
  });
}

export function createSectionGatherNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPUPointCloudSectionOutput,
  input: {
    positions: GraphDataView<'float32x3'>;
    profile: GraphDataView<'float32x2'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-gather`,
    operation: POINT_CLOUD_SECTION_OPERATION,
    variant: 'gather',
    invocationCount: output.ids.length,
    bindings: [
      getWGSLKernelBinding('ids', output.ids),
      getWGSLKernelBinding('outputCount', output.status.count),
      getWGSLKernelBinding('positions', input.positions),
      getWGSLKernelBinding('profile', input.profile),
      getWGSLKernelBinding('chainage', output.chainage, 'read_write'),
      getWGSLKernelBinding('signedOffsets', output.signedOffsets, 'read_write'),
      getWGSLKernelBinding('elevations', output.elevations, 'read_write')
    ],
    body: /* wgsl */ `if (index >= outputCount[outputCountOffset]) { return; }
  let sourceRow = ids[idsOffset + index];
  let profileRow = profileOffset + 2u * sourceRow;
  chainage[chainageOffset + index] = profile[profileRow];
  signedOffsets[signedOffsetsOffset + index] = profile[profileRow + 1u];
  elevations[elevationsOffset + index] = positions[positionsOffset + 3u * sourceRow + 2u];`
  });
}

export function createSectionCompletenessNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  radius: GraphDataView<'float32'>,
  {status, validity}: GPUPointCloudSectionOutput
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-completeness`,
    operation: POINT_CLOUD_SECTION_OPERATION,
    variant: 'completeness',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('radius', radius),
      getWGSLKernelBinding('overflow', status.overflow),
      getWGSLKernelBinding('candidateOverflow', status.candidateOverflow),
      getWGSLKernelBinding('validity', validity, 'read_write'),
      getWGSLKernelBinding('complete', status.complete, 'read_write')
    ],
    body: /* wgsl */ `let usable = radius[radiusOffset] >= 0.0;
  let loss = overflow[overflowOffset] | candidateOverflow[candidateOverflowOffset];
  validity[validityOffset] = select(0u, 1u, usable);
  complete[completeOffset] = select(0u, 1u, usable && loss == 0u);`
  });
}
