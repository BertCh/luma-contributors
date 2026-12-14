// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ANALYSIS_GRID_COORDINATE_WGSL} from '../../analysis-core/kernels/analysis-grid';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUFloat32Positions} from '@luma.gl/graph/gpu-geospatial';
import {
  isGraphVectorView,
  validateCapacity
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getRadiusMaskNodes, GPURegionMask} from './gpu-region-mask';
import type {
  GPURegionPolygon,
  GPURegionRadius,
  GPURegionRectangle,
  GPURegionStatisticsGridIndex
} from './region-statistics-types';
import {getBoundsReductionNodes} from '../../analysis-core/graph-support/bounds-reduction';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

const OPERATION = 'GPURegionStatistics';

/** Views produced by {@link getGridCandidateNodes}, all of length `capacity`. @internal */
export type GridCandidates<Parameters> = {
  /** Query, gather, and exact-predicate nodes in execution order. */
  nodes: GPUCommandNode<Parameters>[];
  /** Candidate slot count. */
  capacity: number;
  /** Candidate source rows, valid for slots below `min(count, capacity)`. */
  rows: GraphDataView<'uint32'>;
  /** One-row unclamped candidate count. */
  count: GraphDataView<'uint32'>;
  /** Candidate positions, quiet NaN in unused slots. */
  positions: GraphDataView<'float32x2'>;
  /** Candidate values, NaN in unused slots. Present only with source values. */
  values?: GraphDataView<'float32'>;
  /** Exact predicate result per candidate slot, 0 in unused slots. */
  mask: GraphDataView<'uint32'>;
  /** One-row flag, 1 when the candidate set may be incomplete. Written by `statusNode`. */
  candidateFlag: GraphDataView<'uint32'>;
  /** Writes `counts[2]` and `candidateFlag`. Run it after `counts` is cleared. */
  getStatusNode: (counts: GraphDataView<'uint32'>) => GPUCommandNode<Parameters>;
};

/**
 * Gathers candidate rows from a grid index and evaluates the same exact predicate primitive as the
 * brute-force path on the compacted candidate positions.
 *
 * @internal
 */
export function getGridCandidateNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    region: GPURegionRectangle | GPURegionRadius | GPURegionPolygon;
    positions: GPUFloat32Positions;
    values?: GraphDataView<'float32'>;
    spatialIndex: GPURegionStatisticsGridIndex;
    rowCount: number;
    regionOverflow: GraphDataView<'uint32'>;
  }
): GridCandidates<Parameters> {
  const {id, region: selection, spatialIndex, rowCount, regionOverflow} = props;
  const positions = props.positions as GraphDataView<'float32x2'>;
  const capacity = Math.min(spatialIndex.candidateCapacity, rowCount);
  const nodes: GPUCommandNode<Parameters>[] = [];

  // Step 1: query view.
  let query: GraphDataView<'float32'>;
  let kind: 'bounds' | 'radius';
  if (selection.kind === 'rectangle') {
    query = selection.bounds;
    kind = 'bounds';
  } else if (selection.kind === 'radius') {
    query = selection.circle;
    kind = 'radius';
  } else {
    query = createTransientView(graph, `${id}-polygon-bounds`, 'float32', 4);
    kind = 'bounds';
    const vertexCapacity = selection.vertices.length;
    const reducedBounds = createTransientView(graph, `${id}-reduced-bounds`, 'float32', 4);
    nodes.push(
      // Two virtual points encode each vertex's box without per-vertex scratch. Finite vertices
      // contribute the same point twice. Any nonfinite active vertex contributes both extremes,
      // extending the query to the full finite range. Inactive vertices contribute nothing.
      ...getBoundsReductionNodes(graph, {
        id: `${id}-polygon-vertex`,
        operation: OPERATION,
        variant: 'polygon-vertex-bounds',
        bindings: [
          {name: 'vertices', view: selection.vertices, type: 'f32', access: 'read'},
          {name: 'vertexCount', view: selection.vertexCount, type: 'u32', access: 'read'}
        ],
        itemCount: vertexCapacity * 2,
        output: reducedBounds,
        declarations: `${IS_FINITE_VALUE_WGSL}
fn readItem(item: u32) -> vec4f {
  let activeCount = min(vertexCount[vertexCountOffset], ${vertexCapacity}u);
  let vertexIndex = item / 2u;
  if (vertexIndex >= activeCount) { return vec4f(0.0); }
  let vertex = vec2f(vertices[verticesOffset + vertexIndex * 2u], vertices[verticesOffset + vertexIndex * 2u + 1u]);
  if (isFiniteValue(vertex.x) && isFiniteValue(vertex.y)) { return vec4f(vertex, 1.0, 0.0); }
  let extreme = select(-FLOAT32_MAXIMUM, FLOAT32_MAXIMUM, (item & 1u) != 0u);
  return vec4f(extreme, extreme, 1.0, 0.0);
}`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-polygon-bounds-kernel`,
        operation: OPERATION,
        variant: 'polygon-bounds',
        bindings: [
          {name: 'reducedBounds', view: reducedBounds, type: 'f32', access: 'read'},
          {name: 'vertexCount', view: selection.vertexCount, type: 'u32', access: 'read'},
          {name: 'bounds', view: query, type: 'f32', access: 'read_write'}
        ],
        invocationCount: 4,
        body: `let activeCount = min(vertexCount[vertexCountOffset], ${vertexCapacity}u);
  let quietNaN = bitcast<f32>(0x7fc00000u | (index & 0u));
  bounds[boundsOffset + index] = select(quietNaN, reducedBounds[reducedBoundsOffset + index], activeCount >= 3u);`
      })
    );
  }

  // Step 2: candidate rows from cell ranges. Cells [cx0..cx1] of one grid row are contiguous in
  // `cellOffsets`, so their objects form one contiguous range of `objectIds`. The candidate set is
  // the union of at most `height` such ranges, enumerated through a prefix sum over grid rows.
  const {index} = spatialIndex;
  const [width, height] = index.gridSize;
  const [domainMinX, domainMinY, domainMaxX, domainMaxY] = index.bounds;
  const rows = createTransientView(graph, `${id}-candidate-rows`, 'uint32', capacity);
  const count = createTransientView(graph, `${id}-candidate-count`, 'uint32', 1);
  const queryOverflow = createTransientView(
    graph,
    `${id}-internal-candidate-overflow`,
    'uint32',
    1
  );
  const rangeStart = createTransientView(graph, `${id}-range-start`, 'uint32', height);
  const rangeLength = createTransientView(graph, `${id}-range-length`, 'uint32', height + 1);
  const rangePrefix = createTransientView(graph, `${id}-range-prefix`, 'uint32', height + 1);
  const isRadius = kind === 'radius';
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-cell-ranges`,
      operation: OPERATION,
      variant: 'grid-cell-ranges',
      bindings: [
        {
          name: 'cellOffsets',
          view: index.cellOffsets as GraphDataView<'uint32'>,
          type: 'u32',
          access: 'read'
        },
        {name: 'query', view: query, type: 'f32', access: 'read'},
        {name: 'rangeStart', view: rangeStart, type: 'u32', access: 'read_write'},
        {name: 'rangeLength', view: rangeLength, type: 'u32', access: 'read_write'}
      ],
      invocationCount: height + 1,
      declarations: `const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const DOMAIN_MIN: vec2f = vec2f(${getWGSLFloatLiteral(domainMinX)}, ${getWGSLFloatLiteral(domainMinY)});
const DOMAIN_MAX: vec2f = vec2f(${getWGSLFloatLiteral(domainMaxX)}, ${getWGSLFloatLiteral(domainMaxY)});
${IS_FINITE_VALUE_WGSL}
// Same cell mapping as GPUGridIndex.
${ANALYSIS_GRID_COORDINATE_WGSL}`,
      // Invalid, empty, or non-overlapping queries produce zero ranges. The cell rectangle is
      // widened by one cell per side to absorb f32 rounding differences from the binning pass; it
      // only adds candidates, which the exact predicate rejects.
      body: `${
        isRadius
          ? `let center = vec2f(query[queryOffset], query[queryOffset + 1u]);
  let radius = query[queryOffset + 2u];
  let valid = isFiniteValue(center.x) && isFiniteValue(center.y) && isFiniteValue(radius) && radius >= 0.0;
  let queryMin = center - vec2f(radius);
  let queryMax = center + vec2f(radius);`
          : `let queryMin = vec2f(query[queryOffset], query[queryOffset + 1u]);
  let queryMax = vec2f(query[queryOffset + 2u], query[queryOffset + 3u]);
  let valid = isFiniteValue(queryMin.x) && isFiniteValue(queryMin.y) &&
    isFiniteValue(queryMax.x) && isFiniteValue(queryMax.y) && all(queryMin <= queryMax);`
      }
  let overlaps = valid && all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX);
  let clampedMin = max(queryMin, DOMAIN_MIN);
  let clampedMax = min(queryMax, DOMAIN_MAX);
  var columnLow = 0u;
  var columnHigh = 0u;
  var rowLow = 0u;
  var rowHigh = 0u;
  if (overlaps) {
    columnLow = getAnalysisGridCoordinate(clampedMin.x, DOMAIN_MIN.x, DOMAIN_MAX.x, WIDTH);
    columnHigh = getAnalysisGridCoordinate(clampedMax.x, DOMAIN_MIN.x, DOMAIN_MAX.x, WIDTH);
    rowLow = getAnalysisGridCoordinate(clampedMin.y, DOMAIN_MIN.y, DOMAIN_MAX.y, HEIGHT);
    rowHigh = getAnalysisGridCoordinate(clampedMax.y, DOMAIN_MIN.y, DOMAIN_MAX.y, HEIGHT);
    columnLow = columnLow - min(columnLow, 1u);
    rowLow = rowLow - min(rowLow, 1u);
    columnHigh = min(columnHigh + 1u, WIDTH - 1u);
    rowHigh = min(rowHigh + 1u, HEIGHT - 1u);
  }
  var start = 0u;
  var length = 0u;
  if (index < HEIGHT && overlaps && index >= rowLow && index <= rowHigh) {
    start = cellOffsets[cellOffsetsOffset + index * WIDTH + columnLow];
    let end = cellOffsets[cellOffsetsOffset + index * WIDTH + columnHigh + 1u];
    length = select(0u, end - start, end > start);
  }
  if (index < HEIGHT) { rangeStart[rangeStartOffset + index] = start; }
  rangeLength[rangeLengthOffset + index] = length;`
    }),
    ...new GPUScan({
      id: `${id}-range-scan`,
      input: rangeLength,
      output: rangePrefix,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-candidate-total`,
      operation: OPERATION,
      variant: 'grid-candidate-total',
      invocationCount: 1,
      bindings: [
        {name: 'rangePrefix', view: rangePrefix, type: 'u32', access: 'read'},
        {name: 'indexOverflow', view: index.overflow, type: 'u32', access: 'read'},
        {name: 'candidateCount', view: count, type: 'u32', access: 'read_write'},
        {name: 'candidateOverflow', view: queryOverflow, type: 'u32', access: 'read_write'}
      ],
      body: `let total = rangePrefix[rangePrefixOffset + ${height}u];
  candidateCount[candidateCountOffset] = total;
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, total > ${capacity}u || indexOverflow[indexOverflowOffset] != 0u);`
    })
  );
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-cell-gather`,
      operation: OPERATION,
      variant: 'grid-cell-gather',
      bindings: [
        {
          name: 'objectIds',
          view: index.objectIds as GraphDataView<'uint32'>,
          type: 'u32',
          access: 'read'
        },
        {name: 'rangeStart', view: rangeStart, type: 'u32', access: 'read'},
        {name: 'rangePrefix', view: rangePrefix, type: 'u32', access: 'read'},
        {name: 'candidateCount', view: count, type: 'u32', access: 'read'},
        {name: 'candidateRows', view: rows, type: 'u32', access: 'read_write'}
      ],
      invocationCount: capacity,
      declarations: `const HEIGHT: u32 = ${height}u;
const CAPACITY: u32 = ${capacity}u;
const OBJECT_COUNT: u32 = ${index.objectIds.length}u;`,
      // Slot k belongs to the grid row r with rangePrefix[r] <= k < rangePrefix[r + 1].
      body: `let storedCount = min(candidateCount[candidateCountOffset], CAPACITY);
  var row = 0xffffffffu;
  if (index < storedCount) {
    var low = 0u;
    var high = HEIGHT + 1u;
    loop {
      if (low >= high) { break; }
      let middle = low + (high - low) / 2u;
      if (rangePrefix[rangePrefixOffset + middle] <= index) { low = middle + 1u; } else { high = middle; }
    }
    let gridRow = low - 1u;
    let objectIndex = rangeStart[rangeStartOffset + gridRow] + index - rangePrefix[rangePrefixOffset + gridRow];
    if (objectIndex < OBJECT_COUNT) { row = objectIds[objectIdsOffset + objectIndex]; }
  }
  candidateRows[candidateRowsOffset + index] = row;`
    })
  );

  // Step 3: gather.
  const candidatePositions = createTransientView(
    graph,
    `${id}-candidate-positions`,
    'float32x2',
    capacity
  );
  const candidateValues = props.values
    ? createTransientView(graph, `${id}-candidate-values`, 'float32', capacity)
    : undefined;
  const gatherBindings = [
    {name: 'positions', view: positions, type: 'f32', access: 'read'},
    ...(props.values
      ? [{name: 'values', view: props.values, type: 'f32', access: 'read'} as const]
      : []),
    {name: 'candidateRows', view: rows, type: 'u32', access: 'read'},
    {name: 'candidateCount', view: count, type: 'u32', access: 'read'},
    {name: 'candidatePositions', view: candidatePositions, type: 'f32', access: 'read_write'},
    ...(candidateValues
      ? [
          {
            name: 'candidateValues',
            view: candidateValues,
            type: 'f32',
            access: 'read_write'
          } as const
        ]
      : [])
  ] as const;
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-gather`,
      operation: OPERATION,
      variant: 'grid-gather',
      bindings: gatherBindings,
      invocationCount: capacity,
      declarations: `const ROW_COUNT: u32 = ${rowCount}u;
const CAPACITY: u32 = ${capacity}u;`,
      body: `let storedCount = min(candidateCount[candidateCountOffset], CAPACITY);
  // A runtime expression keeps the quiet-NaN bit pattern out of const evaluation.
  let quietNaN = bitcast<f32>(0x7fc00000u | (index & 0u));
  var position = vec2f(quietNaN);
  var value = quietNaN;
  if (index < storedCount) {
    let row = candidateRows[candidateRowsOffset + index];
    if (row < ROW_COUNT) {
      position = vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
      ${props.values ? 'value = values[valuesOffset + row];' : ''}
    }
  }
  candidatePositions[candidatePositionsOffset + index * 2u] = position.x;
  candidatePositions[candidatePositionsOffset + index * 2u + 1u] = position.y;
  ${candidateValues ? 'candidateValues[candidateValuesOffset + index] = value;' : ''}`
    })
  );

  // Step 4: the brute-force predicate primitive, over the candidate slots only.
  const mask = createTransientView(graph, `${id}-candidate-mask`, 'uint32', capacity);
  if (selection.kind !== 'radius') {
    nodes.push(
      ...new GPURegionMask({
        id: `${id}-${selection.kind === 'polygon' ? 'region' : 'filter'}`,
        positions: candidatePositions,
        region: selection,
        output: {mask, status: {overflow: regionOverflow}}
      }).getCommandNodes(graph)
    );
  } else {
    nodes.push(
      ...getRadiusMaskNodes(graph, `${id}-filter`, candidatePositions, query, mask, regionOverflow)
    );
  }

  const candidateFlag = createTransientView(graph, `${id}-candidate-flag`, 'uint32', 1);
  return {
    nodes,
    capacity,
    rows,
    count,
    positions: candidatePositions,
    values: candidateValues,
    mask,
    candidateFlag,
    getStatusNode: counts =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-candidate-status`,
        operation: OPERATION,
        variant: 'grid-status',
        bindings: [
          {name: 'candidateCount', view: count, type: 'u32', access: 'read'},
          {name: 'candidateOverflow', view: queryOverflow, type: 'u32', access: 'read'},
          {name: 'indexCount', view: spatialIndex.index.count, type: 'u32', access: 'read'},
          {name: 'counts', view: counts, type: 'u32', access: 'read_write'},
          {name: 'candidateFlag', view: candidateFlag, type: 'u32', access: 'read_write'}
        ],
        invocationCount: 1,
        declarations: `const ROW_COUNT: u32 = ${rowCount}u;
const CAPACITY: u32 = ${capacity}u;`,
        body: `let truncated = candidateOverflow[candidateOverflowOffset] != 0u ||
    candidateCount[candidateCountOffset] > CAPACITY ||
    indexCount[indexCountOffset] < ROW_COUNT;
  counts[countsOffset + 2u] = select(0u, 1u, truncated);
  candidateFlag[candidateFlagOffset] = select(0u, 1u, truncated);`
      })
  };
}

/** Builds the node that scatters the candidate mask back to a source-aligned mask. @internal */
export function getGridMaskScatterNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    candidates: GridCandidates<Parameters>;
    mask: GraphDataView<'uint32'>;
    rowCount: number;
  }
): GPUCommandNode<Parameters> {
  const {candidates} = props;
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'grid-scatter',
    bindings: [
      {name: 'candidateRows', view: candidates.rows, type: 'u32', access: 'read'},
      {name: 'candidateCount', view: candidates.count, type: 'u32', access: 'read'},
      {name: 'candidateMask', view: candidates.mask, type: 'u32', access: 'read'},
      {name: 'mask', view: props.mask, type: 'u32', access: 'read_write'}
    ],
    invocationCount: candidates.capacity,
    declarations: `const ROW_COUNT: u32 = ${props.rowCount}u;
const CAPACITY: u32 = ${candidates.capacity}u;`,
    // Each candidate row appears once in the index, so no two invocations write the same word.
    body: `let storedCount = min(candidateCount[candidateCountOffset], CAPACITY);
  if (index < storedCount && candidateMask[candidateMaskOffset + index] != 0u) {
    let row = candidateRows[candidateRowsOffset + index];
    if (row < ROW_COUNT) { mask[maskOffset + row] = 1u; }
  }`
  });
}

/** Throws unless every spatial-index restriction holds. @internal */
export function validateGridIndexProps(
  id: string,
  props: {
    region: {kind: string; screenTransform?: unknown};
    positions?: unknown;
    values?: unknown;
    sourceIds?: unknown;
    spatialIndex: GPURegionStatisticsGridIndex;
  }
): void {
  const {region: selection, spatialIndex} = props;
  if (
    selection.kind !== 'rectangle' &&
    selection.kind !== 'radius' &&
    selection.kind !== 'polygon'
  ) {
    throw new Error(`${id} spatialIndex supports rectangle, radius and polygon regions`);
  }
  if (selection.screenTransform) {
    throw new Error(`${id} spatialIndex rejects screenTransform`);
  }
  for (const [name, view] of [
    ['positions', props.positions],
    ['values', props.values],
    ['sourceIds', props.sourceIds]
  ] as const) {
    if (isGraphVectorView(view)) {
      throw new Error(`${id} spatialIndex requires packed (non-vector) ${name}`);
    }
  }
  if (spatialIndex.kind !== 'grid') {
    throw new Error(`${id} spatialIndex.kind must be 'grid'`);
  }
  const {index, candidateCapacity} = spatialIndex;
  if (isGraphVectorView(index.cellOffsets) || isGraphVectorView(index.objectIds)) {
    throw new Error(`${id} spatialIndex.index requires packed storage`);
  }
  if (index.gridSize.length !== 2 || index.bounds.length !== 4) {
    throw new Error(`${id} spatialIndex.index must be two-dimensional`);
  }
  validateCapacity(id, 'spatialIndex.candidateCapacity', candidateCapacity);
}
