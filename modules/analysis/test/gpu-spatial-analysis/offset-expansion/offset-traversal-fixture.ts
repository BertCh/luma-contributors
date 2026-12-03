// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {OffsetCurveComponentsOperationProps} from '../../../src/gpu-spatial-analysis/geometry-refinement/gpu-offset-curve-components-operation';

// The first offset contributes one fragment. The second, separate offset contributes two.
export const OFFSET_TRAVERSAL_INPUT = {
  original: {
    positions: Float32Array.of(0, 0, 2, 0, 6, 0, 8, 0, 10, 0),
    lineOffsets: Uint32Array.of(0, 2, 5)
  },
  raw: {
    positions: Float32Array.of(0, 1, 2, 1, 6, 1, 8, 1, 10, 1),
    lineOffsets: Uint32Array.of(0, 2, 5)
  }
};

export const OFFSET_TRAVERSAL_OPTIONS = {
  distance: 1,
  tolerance: 0,
  vertexCapacity: 5,
  componentCapacity: 2,
  intersectionCapacity: 8,
  segmentCapacity: 4
};

export const OFFSET_TRAVERSAL_OPERATION_PROPS: OffsetCurveComponentsOperationProps = {
  ...OFFSET_TRAVERSAL_OPTIONS,
  id: 'offset-traversal-test',
  original: {positions: 'originalPositions', lineOffsets: 'originalOffsets'},
  raw: {positions: 'rawPositions', lineOffsets: 'rawOffsets'},
  lineCount: 2,
  output: {
    positions: 'positions',
    components: 'components',
    sourceEdges: 'sourceEdges',
    status: 'status'
  }
};

export const OFFSET_TRAVERSAL_EXPECTED = {
  positions: [0, 1, 2, 1, 6, 1, 8, 1, 10, 1],
  components: [0, 2, 0, 0, 2, 3, 1, 0],
  sourceEdges: [0, 0, 2, 2, 3]
};

// Exhaustion before work, between components, midway through a component, and exact completion.
export const OFFSET_TRAVERSAL_STATUS = [
  [0, 0, 0, 0, 0, 0, 1, 0],
  [0, 0, 1, 2, 0, 0, 1, 0],
  [0, 0, 1, 4, 0, 0, 1, 0],
  [2, 5, 2, 5, 0, 0, 0, 0]
];

// The website setup reserves 512 * (6 * source vertices + 1) fragments. The first whole
// vertex count above the former 65,536-slot batching cutoff is 22 (21 reserves 65,024).
export const REDUCED_RIVER_VERTEX_COUNT = 22;
const RIVER_OFFSET_DISTANCE = 0.09;
export const RIVER_OFFSET_OPTIONS = {
  distance: RIVER_OFFSET_DISTANCE,
  tolerance: RIVER_OFFSET_DISTANCE * 0.01,
  quadSegments: 8,
  rowsPerVertex: 17,
  intersectionCapacity: 256,
  segmentCapacity: 512,
  vertexCapacity: 1024,
  componentCapacity: 128
};

/** Three usable edges separated by duplicate vertices. Successive edge rows differ by the stride. */
export function createOffsetSuccessorFixture(successorStride: number) {
  const rawVertexCount = 2 * successorStride + 2;
  const rawPositions = new Float32Array(rawVertexCount * 2);
  for (let vertex = 0; vertex < rawVertexCount; vertex++) {
    const horizontal = vertex === 0 ? 0 : 2 * Math.ceil(vertex / successorStride);
    rawPositions.set([horizontal, 1], vertex * 2);
  }
  return {
    original: {positions: Float32Array.of(0, 0, 6, 0), lineOffsets: Uint32Array.of(0, 2)},
    raw: {positions: rawPositions, lineOffsets: Uint32Array.of(0, rawVertexCount)}
  };
}
