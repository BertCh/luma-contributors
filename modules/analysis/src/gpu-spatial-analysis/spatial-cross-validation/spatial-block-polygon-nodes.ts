// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  BLOCK_POLYGON_CELL_OFFSET,
  BLOCK_POLYGON_CELL_STRIDE,
  BLOCK_POLYGON_OFFSET_FIELDS,
  BLOCK_POLYGON_ORIGIN_OFFSET,
  BLOCK_POLYGON_STATUS_FIELDS,
  BLOCK_POLYGON_VERTEX_COUNT,
  MISSING_BLOCK_POLYGON_FOLD,
  type GPUSpatialBlockPolygonOutput
} from './spatial-block-polygon-parameters';
import {RANGE_STATE_WORD} from './spatial-block-range-parameters';

/** Publish the selected census. State guards every read of per-search scratch after early exits. */
export function createSpatialBlockPolygonNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  samplePositions: GraphDataView<'float32x2'>,
  state: GraphDataView<'float32'>,
  scratch: GraphDataView<'uint32'>,
  output: GPUSpatialBlockPolygonOutput
) {
  const rowCount = samplePositions.length;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-internal-range-polygons`,
      operation: 'GPUSpatialCrossValidation',
      variant: 'continuous-range-polygons',
      // contract-allow: single-invocation -- compact the winning census of at most 64 sample rows.
      invocationCount: 1,
      workgroupSize: 2,
      bindings: [
        {name: 'state', view: state, type: 'f32', access: 'read'},
        {name: 'polygonScratch', view: scratch, type: 'u32', access: 'read_write'},
        {name: 'samplePositions', view: samplePositions, type: 'f32', access: 'read'},
        {name: 'positions', view: output.geometry.positions, type: 'f32', access: 'read_write'},
        {
          name: 'sourceFeatureRows',
          view: output.sourceFeatureRows,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'foldIds', view: output.foldIds, type: 'u32', access: 'read_write'}
      ],
      declarations: /* wgsl */ `
${IS_FINITE_BITS_WGSL}
fn writeVertex(vertex: u32, east: f32, north: f32) {
  positions[positionsOffset + 2u * vertex] = east;
  positions[positionsOffset + 2u * vertex + 1u] = north;
}
`,
      body: /* wgsl */ `
let success = state[stateOffset + ${RANGE_STATE_WORD.outcome}u] == 0.0;
let range = state[stateOffset + ${RANGE_STATE_WORD.range}u];
var requiredCount = 0u;
var unresolvedCount = 0u;
if (success && isFiniteBits(range) && range > 0.0) {
  let origin = vec2f(
    bitcast<f32>(polygonScratch[polygonScratchOffset + ${BLOCK_POLYGON_ORIGIN_OFFSET}u]),
    bitcast<f32>(polygonScratch[polygonScratchOffset + ${BLOCK_POLYGON_ORIGIN_OFFSET + 1}u])
  );
  for (var row = 0u; row < ${rowCount}u; row++) {
    let base = polygonScratchOffset + ${BLOCK_POLYGON_CELL_OFFSET}u + ${BLOCK_POLYGON_CELL_STRIDE}u * row;
    let fold = polygonScratch[base + 2u];
    if (fold == ${MISSING_BLOCK_POLYGON_FOLD}u) { continue; }
    let cell = vec2u(polygonScratch[base], polygonScratch[base + 1u]);
    // Using the same lattice expression at both ends makes adjacent cells share an edge.
    let lower = fma(vec2f(cell), vec2f(range), origin);
    let upper = fma(vec2f(cell + vec2u(1u)), vec2f(range), origin);
    if (!isFiniteBits(lower.x) || !isFiniteBits(lower.y) ||
      !isFiniteBits(upper.x) || !isFiniteBits(upper.y) || any(upper <= lower)) {
      unresolvedCount++;
      continue;
    }
    var containsMembers = true;
    // An owner is the first row assigned to its cell. Test the original samples against
    // the exact f32 values that would be written, even when this cell is beyond capacity.
    for (var member = row; member < ${rowCount}u; member++) {
      let ownerOffset = polygonScratchOffset + ${BLOCK_POLYGON_CELL_OFFSET + 3}u +
        ${BLOCK_POLYGON_CELL_STRIDE}u * member;
      if (polygonScratch[ownerOffset] != row) { continue; }
      let positionOffset = samplePositionsOffset + 2u * member;
      let point = vec2f(samplePositions[positionOffset], samplePositions[positionOffset + 1u]);
      if (!all(point >= lower) || !all(point < upper)) {
        containsMembers = false;
        break;
      }
    }
    if (!containsMembers) {
      unresolvedCount++;
      continue;
    }
    let slot = requiredCount;
    requiredCount++;
    if (slot >= ${output.capacity}u) { continue; }
    let vertex = ${BLOCK_POLYGON_VERTEX_COUNT}u * slot;
    writeVertex(vertex, lower.x, lower.y);
    writeVertex(vertex + 1u, upper.x, lower.y);
    writeVertex(vertex + 2u, upper.x, upper.y);
    writeVertex(vertex + 3u, lower.x, upper.y);
    writeVertex(vertex + 4u, lower.x, lower.y);
    sourceFeatureRows[sourceFeatureRowsOffset + slot] = row;
    foldIds[foldIdsOffset + slot] = fold;
  }
}
let count = min(requiredCount, ${output.capacity}u);
for (var slot = count; slot < ${output.capacity}u; slot++) {
  sourceFeatureRows[sourceFeatureRowsOffset + slot] = ${MISSING_BLOCK_POLYGON_FOLD}u;
  foldIds[foldIdsOffset + slot] = ${MISSING_BLOCK_POLYGON_FOLD}u;
}
let overflow = requiredCount > ${output.capacity}u;
${BLOCK_POLYGON_STATUS_FIELDS.map((field, index) => {
  const expressions = {
    count: 'count',
    requiredCount: 'requiredCount',
    overflow: 'u32(overflow)',
    complete: 'u32(success && !overflow && unresolvedCount == 0u)',
    unresolvedCount: 'unresolvedCount'
  } as const;
  return `polygonScratch[polygonScratchOffset + ${index}u] = ${expressions[field]};`;
}).join('\n')}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-internal-range-polygon-offsets`,
      operation: 'GPUSpatialCrossValidation',
      variant: 'continuous-range-polygon-offsets',
      invocationCount: output.capacity + 1,
      bindings: [
        {name: 'polygonScratch', view: scratch, type: 'u32', access: 'read'},
        ...BLOCK_POLYGON_OFFSET_FIELDS.map(field => ({
          name: field,
          view: output.geometry[field],
          type: 'u32' as const,
          access: 'read_write' as const
        }))
      ],
      body: /* wgsl */ `
let liveOffset = min(index, polygonScratch[polygonScratchOffset + ${BLOCK_POLYGON_STATUS_FIELDS.indexOf('count')}u]);
featureOffsets[featureOffsetsOffset + index] = liveOffset;
polygonOffsets[polygonOffsetsOffset + index] = liveOffset;
ringOffsets[ringOffsetsOffset + index] = ${BLOCK_POLYGON_VERTEX_COUNT}u * liveOffset;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-internal-range-polygon-status`,
      operation: 'GPUSpatialCrossValidation',
      variant: 'continuous-range-polygon-status',
      invocationCount: 1,
      workgroupSize: 2,
      bindings: [
        {name: 'polygonScratch', view: scratch, type: 'u32', access: 'read'},
        ...BLOCK_POLYGON_STATUS_FIELDS.map(field => ({
          name: field,
          view: output.status[field],
          type: 'u32' as const,
          access: 'read_write' as const
        }))
      ],
      body: BLOCK_POLYGON_STATUS_FIELDS.map(
        (field, index) =>
          `${field}[${field}Offset] = polygonScratch[polygonScratchOffset + ${index}u];`
      ).join('\n')
    })
  ];
}
