// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createTiledWGSLKernelNodes} from '../../analysis-core/kernels/wgsl-kernel-tiles';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GEODESIC_WGSL} from '../geometry-measures/geodesic-wgsl';
import {createIslandAttachmentFallbackNodes} from './island-attachment-fallback';

/** At most 128 queries per dispatch, each with 8,192 candidates and one carried winner. */
export const GEOGRAPHIC_ISLAND_ATTACHMENT_QUERY_BATCH_SIZE = 128;
/** At most 32 new candidates per lane of a 256-lane workgroup. */
export const GEOGRAPHIC_ISLAND_ATTACHMENT_REPRESENTATIVE_BATCH_SIZE = 8192;
/** At most nine cells and 32 representatives per cell in each bounded grid query. */
export const GEOGRAPHIC_ISLAND_ATTACHMENT_CELL_CAPACITY = 32;
/** At most 589,824 angle evaluations in each candidate dispatch. */
export const GEOGRAPHIC_ISLAND_ATTACHMENT_GRID_TILE_SIZE = 2048;

const GEOGRAPHIC_REPRESENTATIVE_WGSL = `${IS_FINITE_BITS_WGSL}
fn isGeographicIslandRepresentative(position: vec2f) -> bool {
  return isFiniteBits(position.x) && isFiniteBits(position.y) &&
    abs(position.x) <= 180.0 && abs(position.y) <= 90.0;
}`;

const GEOGRAPHIC_NEAREST_WGSL = `${GEOGRAPHIC_REPRESENTATIVE_WGSL}
${GEODESIC_WGSL}
const NO_ATTACHMENT: u32 = 0xffffffffu;
fn isCloserDifference(difference: vec2f, bestDifference: vec2f, isFirst: bool) -> bool {
  return isFirst || difference.x < bestDifference.x;
}`;

/** Seeds usable grid queries in a periodic 3×3 neighborhood, then resolves every unproven scan. */
export function createGeographicIslandAttachmentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    positions: GraphDataView<'float32x2'>;
    offsets: GraphDataView<'uint32'>;
    attachment: GraphDataView<'uint32'>;
    winningDistances?: GraphDataView<'float32'>;
    uncertainCount?: GraphDataView<'uint32'>;
    gridColumns?: number;
  }
): GPUCommandNode<Parameters>[] {
  const {id, positions, offsets, attachment, winningDistances, uncertainCount, gridColumns} = props;
  const rowCount = positions.length;
  const pending = createTransientView(graph, `${id}-geographic-pending`, 'uint32', rowCount);
  const nearest = createTransientView(graph, `${id}-geographic-nearest`, 'uint32', rowCount);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const gridBindings = gridColumns
    ? getGeographicIslandGrid(graph, id, positions, gridColumns, nodes)
    : undefined;
  const readPosition = (row: string) =>
    `vec2f(positions[positionsOffset + 2u * ${row}], positions[positionsOffset + 2u * ${row} + 1u])`;
  const writeWinningAngle = winningDistances
    ? '\n  if (bestRow != NO_ATTACHMENT) { winningDistances[winningDistancesOffset + index] = bestAngle; }'
    : '';
  nodes.push(
    ...createTiledWGSLKernelNodes(
      graph,
      {
        id: `${id}-geographic-seed`,
        operation: 'GPUIslandAttachment',
        invocationCount: rowCount,
        bindings: [
          {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'pending', view: pending, type: 'u32', access: 'read_write'},
          {name: 'nearest', view: nearest, type: 'u32', access: 'read_write'},
          ...(gridBindings
            ? ([
                {name: 'cellKeys', view: gridBindings.cellKeys, type: 'u32', access: 'read'},
                {name: 'cellOffsets', view: gridBindings.cellOffsets, type: 'u32', access: 'read'},
                {name: 'sortedRows', view: gridBindings.sortedRows, type: 'u32', access: 'read'}
              ] as const)
            : []),
          ...(gridBindings && winningDistances
            ? ([
                {
                  name: 'winningDistances',
                  view: winningDistances,
                  type: 'f32',
                  access: 'read_write'
                }
              ] as const)
            : [])
        ],
        declarations: gridColumns
          ? `${GEOGRAPHIC_NEAREST_WGSL}
const GRID_COLUMNS: i32 = ${gridColumns};
const CELL_CAPACITY: u32 = ${GEOGRAPHIC_ISLAND_ATTACHMENT_CELL_CAPACITY}u;
const CELL_WIDTH: f32 = 360.0 / f32(GRID_COLUMNS);
const CELL_HEIGHT: f32 = 180.0 / f32(GRID_COLUMNS);
const CELL_SLACK_DEGREES: f32 = 0.001;`
          : `${GEOGRAPHIC_REPRESENTATIVE_WGSL}
const NO_ATTACHMENT: u32 = 0xffffffffu;`,
        body: `nearest[nearestOffset + index] = NO_ATTACHMENT;
pending[pendingOffset + index] = 0u;
let position = ${readPosition('index')};
if (offsets[offsetsOffset + index] != offsets[offsetsOffset + index + 1u] ||
    !isGeographicIslandRepresentative(position)) { return; }
${
  gridBindings
    ? `let centerCell = cellKeys[cellKeysOffset + index];
let centerColumn = i32(centerCell) % GRID_COLUMNS;
let centerRow = i32(centerCell) / GRID_COLUMNS;
let westReach = min(1, GRID_COLUMNS / 2);
let eastReach = min(1, GRID_COLUMNS - 1 - GRID_COLUMNS / 2);
let firstRow = max(0, centerRow - 1);
let lastRow = min(GRID_COLUMNS - 1, centerRow + 1);
var bestRow = NO_ATTACHMENT;
var bestAngle = 4.0;
for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
  let cellRow = centerRow + rowOffset;
  if (cellRow < firstRow || cellRow > lastRow) { continue; }
  for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
    if (columnOffset < -westReach || columnOffset > eastReach) { continue; }
    let cellColumn = (centerColumn + columnOffset + GRID_COLUMNS) % GRID_COLUMNS;
    let cell = u32(cellRow * GRID_COLUMNS + cellColumn);
    let begin = cellOffsets[cellOffsetsOffset + cell];
    let count = cellOffsets[cellOffsetsOffset + cell + 1u] - begin;
    if (count > CELL_CAPACITY) {
      pending[pendingOffset + index] = 1u;
      return;
    }
    for (var candidateSlot = 0u; candidateSlot < CELL_CAPACITY; candidateSlot++) {
      if (candidateSlot >= count) { break; }
      let other = sortedRows[sortedRowsOffset + begin + candidateSlot];
      if (other == index) { continue; }
      let candidate = ${readPosition('other')};
      let angle = geodesicCentralAngle(position, candidate);
      if (angle < bestAngle || (angle == bestAngle && other < bestRow)) {
        bestAngle = angle;
        bestRow = other;
      }
    }
  }
}
let allRows = firstRow == 0 && lastRow == GRID_COLUMNS - 1;
let allColumns = westReach + eastReach + 1 == GRID_COLUMNS;
if (allRows && allColumns) {
  nearest[nearestOffset + index] = bestRow;${writeWinningAngle}
  return;
}
var latitudeBound = 4.0;
if (firstRow > 0) {
  let southEdge = -90.0 + f32(firstRow) * CELL_HEIGHT;
  latitudeBound = min(latitudeBound, radians(max(0.0, position.y - southEdge - CELL_SLACK_DEGREES)));
}
if (lastRow < GRID_COLUMNS - 1) {
  let northEdge = -90.0 + f32(lastRow + 1) * CELL_HEIGHT;
  latitudeBound = min(latitudeBound, radians(max(0.0, northEdge - position.y - CELL_SLACK_DEGREES)));
}
var longitudeBound = 4.0;
if (!allColumns) {
  // Unwrap the visited arc about the query. The nearest part of its complement
  // is at one of these two edges, even when the arc crosses the seam.
  let westEdge = -180.0 + f32(centerColumn - westReach) * CELL_WIDTH;
  let eastEdge = -180.0 + f32(centerColumn + eastReach + 1) * CELL_WIDTH;
  let clearance = min(position.x - westEdge, eastEdge - position.x);
  let longitudeGap = radians(clamp(clearance - CELL_SLACK_DEGREES, 0.0, 90.0));
  // For a longitude gap delta <= 90°, maximizing the dot product over the
  // other latitude gives sqrt(1 - cos(latitude)^2 * sin(delta)^2).
  // Beyond 90° the dot product is bounded by abs(sin(latitude)) at the nearer pole.
  longitudeBound = asin(clamp(geodesicCosLatitude(position.y) * sin(longitudeGap), 0.0, 1.0));
}
let outsideBound = min(latitudeBound, longitudeBound) * 0.9998779296875;
if (bestAngle < outsideBound) {
  nearest[nearestOffset + index] = bestRow;${writeWinningAngle}
} else {
  pending[pendingOffset + index] = 1u;
}`
    : 'pending[pendingOffset + index] = 1u;'
}`
      },
      gridColumns ? GEOGRAPHIC_ISLAND_ATTACHMENT_GRID_TILE_SIZE : undefined
    ),
    ...createIslandAttachmentFallbackNodes(graph, {
      id,
      positions,
      unresolved: pending,
      attachment: nearest,
      winningDistances,
      uncertainCount: gridColumns ? uncertainCount : undefined,
      nearestDeclarations: GEOGRAPHIC_NEAREST_WGSL,
      geographic: true,
      queryBatchSize: GEOGRAPHIC_ISLAND_ATTACHMENT_QUERY_BATCH_SIZE,
      representativeBatchSize: GEOGRAPHIC_ISLAND_ATTACHMENT_REPRESENTATIVE_BATCH_SIZE
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-nearest`,
      operation: 'GPUIslandAttachment',
      invocationCount: rowCount,
      bindings: [
        {name: 'nearest', view: nearest, type: 'u32', access: 'read'},
        {name: 'attachment', view: attachment, type: 'u32', access: 'read_write'}
      ],
      body: 'attachment[attachmentOffset + index] = nearest[nearestOffset + index];'
    })
  );
  return nodes;
}

function getGeographicIslandGrid<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'>,
  columns: number,
  nodes: GPUCommandNode<Parameters>[]
) {
  const rowCount = positions.length;
  const cellCount = columns * columns;
  const cellKeys = createTransientView(graph, `${id}-geographic-cell-keys`, 'uint32', rowCount);
  const rowIds = createTransientView(graph, `${id}-geographic-row-ids`, 'uint32', rowCount);
  const grid = createPointNeighborGridIndexNodes(graph, {
    id: `${id}-geographic-grid`,
    cellKeys,
    sourceRows: rowIds,
    rowCount,
    cellCount
  });
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-geographic-keys`,
      operation: 'GPUIslandAttachment',
      invocationCount: rowCount,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'cellKeys', view: cellKeys, type: 'u32', access: 'read_write'},
        {name: 'rowIds', view: rowIds, type: 'u32', access: 'read_write'}
      ],
      declarations: `${GEOGRAPHIC_REPRESENTATIVE_WGSL}
const GRID_COLUMNS: u32 = ${columns}u;
const CELL_COUNT: u32 = ${cellCount}u;`,
      body: `let position = vec2f(positions[positionsOffset + 2u * index],
                     positions[positionsOffset + 2u * index + 1u]);
var cell = CELL_COUNT;
if (isGeographicIslandRepresentative(position)) {
  let unit = (position + vec2f(180.0, 90.0)) / vec2f(360.0, 180.0);
  let coordinate = min(vec2u(unit * f32(GRID_COLUMNS)), vec2u(GRID_COLUMNS - 1u));
  cell = coordinate.y * GRID_COLUMNS + coordinate.x;
}
cellKeys[cellKeysOffset + index] = cell;
rowIds[rowIdsOffset + index] = index;`
    }),
    ...grid.nodes
  );
  return {cellKeys, cellOffsets: grid.cellOffsets, sortedRows: grid.sortedRows};
}
