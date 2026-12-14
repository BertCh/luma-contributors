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
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GEODESIC_WGSL} from '../geometry-measures/geodesic-wgsl';
import {POINT_NEIGHBOR_GRID_UNIT_POSITION_WGSL} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {
  SPATIAL_CLUSTERING_MINIMUM_PLANAR_EPSILON,
  SPATIAL_CLUSTERING_MAXIMUM_PLANAR_EPSILON
} from './spatial-clustering-parameters';

const OPERATION = 'GPUDBSCAN';

/** Views shared by every kernel that walks the cell grid. @internal */
export type SpatialClusteringGridViews = {
  /**
   * Valid points copied into grid-cell order: slot `s` holds the position of row
   * `sortedRows[s]`, so neighbor scans read consecutive slots (coalesced) instead of scattered rows.
   */
  cellPositions: GraphDataView<'float32x2'>;
  parameters: GraphDataView<'float32'>;
  sortedRows: GraphDataView<'uint32'>;
  /** One-row count of valid points: the prefix of `sortedRows` that holds rows. */
  gridCount: GraphDataView<'uint32'>;
  /** `cellCount + 1` exclusive offsets from `GPUGridIndex` over the full `COLUMNS x ROWS` lattice. */
  cellOffsets: GraphDataView<'uint32'>;
  /**
   * Relative times in grid-cell order (slot `s` is row `sortedRows[s]`). Present only for
   * space-time clustering (ST-DBSCAN): a neighbor must also satisfy `|dt| <= timeEpsilon`.
   */
  cellTimes?: GraphDataView<'float32'>;
};

/**
 * WGSL shared by every spatial-clustering kernel: the lattice derivation, validity test, and cell
 * lookup. Kernels that include it must bind `positions` and `parameters` as `array<f32>`.
 *
 * Each encoding derives the active lattice from the per-frame bounds and epsilon so every cell is
 * at least epsilon wide (with a 2^-10 relative margin against rounding), which makes the 3x3 cell
 * neighborhood of a point always contain all of its epsilon-neighbors.
 * Planar epsilon is in [2^-63, 2^63], inclusive, so its square is normal and two
 * epsilon-sized squared components remain finite. Raw parameters outside this range
 * make the planar lattice invalid, matching the parameter packer's rejection.
 *
 * With `geographicRadius` the positions are longitude/latitude degrees and epsilon is a
 * great-circle distance in the units of the radius. The neighbor test is the haversine term
 * against `sin^2(epsilon / (2 R))`; the minimum cell height is `epsilon / R` of latitude and the
 * minimum cell width is `2 asin(sin(epsilon / (2 R)) / cos(maxAbsLatitude))` of longitude (360
 * degrees when that ratio nears 1, so close to a pole one column spans the extent). Both are
 * exact bounds for any two points inside the bounds, so the 3x3 walk stays exact. The walk wraps
 * at the antimeridian: besides the 3x3 cells of a point it scans the columns within one cell
 * width of the point's images at `x - 360` and `x + 360` (see `getNeighborLoopWGSL`), so points
 * on the two sides of +-180 are neighbors exactly when their great-circle distance says so, as
 * in `GPUOPTICS` through `GPUNeighborSearch`.
 *
 * @internal
 */
export function getSpatialClusteringSharedWGSL(
  columns: number,
  rows: number,
  geographicRadius?: number,
  temporal: boolean = false
): string {
  const geographic = geographicRadius !== undefined;
  const radiusLiteral = geographic ? String(Math.fround(geographicRadius)) : '1';
  const withinEpsilonBody = geographic
    ? `return geodesicHaversineTerm(vec2<f32>(ax, ay), vec2<f32>(bx, by)) <= lattice.epsilonSquared;`
    : `let deltaX = bx - ax;
  let deltaY = by - ay;
  return deltaX * deltaX + deltaY * deltaY <= lattice.epsilonSquared;`;
  return /* wgsl */ `
${geographic ? GEODESIC_WGSL : ''}
const GEOGRAPHIC: bool = ${geographic};
const SPHERE_RADIUS: f32 = ${/[.e]/.test(radiusLiteral) ? radiusLiteral : `${radiusLiteral}.0`};
const DEGREES_PER_RADIAN: f32 = 57.2957795130823;
const RADIANS_PER_DEGREE: f32 = 0.0174532925199433;
const COLUMNS: u32 = ${columns}u;
const ROWS: u32 = ${rows}u;
const NOISE: u32 = 0xffffffffu;
const CELL_MARGIN: f32 = 1.0009765625;

struct Lattice {
  valid: bool,
  minimumX: f32,
  minimumY: f32,
  maximumX: f32,
  maximumY: f32,
  cellWidth: f32,
  cellHeight: f32,
  columns: u32,
  rows: u32,
  epsilonSquared: f32,
  minimumSamples: u32${temporal ? ',\n  timeEpsilon: f32' : ''}
}

${IS_FINITE_FLOAT_WGSL}

fn readLattice() -> Lattice {
  var lattice: Lattice;
  lattice.cellWidth = 1.0;
  lattice.cellHeight = 1.0;
  lattice.columns = 1u;
  lattice.rows = 1u;
  lattice.epsilonSquared = 0.0;
  lattice.minimumSamples = 1u;${temporal ? '\n  lattice.timeEpsilon = 0.0;\n  let timeEpsilon = parameters[parametersOffset + 6u];' : ''}
  let minimumX = parameters[parametersOffset];
  let minimumY = parameters[parametersOffset + 1u];
  let maximumX = parameters[parametersOffset + 2u];
  let maximumY = parameters[parametersOffset + 3u];
  let epsilon = parameters[parametersOffset + 4u];
  let minimumSamplesValue = parameters[parametersOffset + 5u];
  let width = maximumX - minimumX;
  let height = maximumY - minimumY;
  // Planar: neighbors satisfy dx^2 + dy^2 <= epsilon^2, so a cell must be epsilon wide. Geographic:
  // the haversine term of neighbors is at most sin^2(epsilon / (2 R)).
  var epsilonSquared = epsilon * epsilon;
  var cellStepX = epsilon * CELL_MARGIN;
  var cellStepY = cellStepX;
  var inRange = epsilon >= ${getWGSLFloatLiteral(SPATIAL_CLUSTERING_MINIMUM_PLANAR_EPSILON)} && epsilon <= ${getWGSLFloatLiteral(SPATIAL_CLUSTERING_MAXIMUM_PLANAR_EPSILON)};
  if (GEOGRAPHIC) {
    let halfAngle = 0.5 * epsilon / SPHERE_RADIUS;
    let sinHalf = sin(halfAngle);
    epsilonSquared = sinHalf * sinHalf;
    cellStepY = 2.0 * halfAngle * DEGREES_PER_RADIAN * CELL_MARGIN;
    let cosLatitude = cos(max(abs(minimumY), abs(maximumY)) * RADIANS_PER_DEGREE);
    let ratio = sinHalf / max(cosLatitude, 1e-6);
    cellStepX = select(2.0 * asin(ratio) * DEGREES_PER_RADIAN * CELL_MARGIN, 360.0, ratio >= 0.99);
    inRange = minimumX >= -180.0 && maximumX <= 180.0 && minimumY >= -90.0 && maximumY <= 90.0 &&
      halfAngle < 1.5707963;
  }
  lattice.valid = inRange &&
    isFiniteFloat(minimumX) && isFiniteFloat(minimumY) && isFiniteFloat(maximumX) &&
    isFiniteFloat(maximumY) && isFiniteFloat(epsilon) && isFiniteFloat(minimumSamplesValue) &&
    isFiniteFloat(width) && isFiniteFloat(height) && isFiniteFloat(epsilonSquared) &&
    isFiniteFloat(cellStepX) && isFiniteFloat(cellStepY) && epsilon > 0.0 && width >= 0.0 &&
    height >= 0.0${temporal ? ' &&\n    isFiniteFloat(timeEpsilon) && timeEpsilon > 0.0' : ''};
  if (!lattice.valid) {
    return lattice;
  }
  lattice.minimumX = minimumX;
  lattice.minimumY = minimumY;
  lattice.maximumX = maximumX;
  lattice.maximumY = maximumY;
  lattice.cellWidth = max(width / f32(COLUMNS), cellStepX);
  lattice.cellHeight = max(height / f32(ROWS), cellStepY);
  lattice.columns = min(COLUMNS - 1u, u32(floor(width / lattice.cellWidth))) + 1u;
  lattice.rows = min(ROWS - 1u, u32(floor(height / lattice.cellHeight))) + 1u;
  lattice.epsilonSquared = epsilonSquared;
  lattice.minimumSamples = u32(max(minimumSamplesValue, 0.0));${temporal ? '\n  lattice.timeEpsilon = timeEpsilon;' : ''}
  return lattice;
}
${
  temporal
    ? `
// Time filter of ST-DBSCAN: two points are related only when their relative times differ by at
// most the temporal epsilon. A non-finite time compares false, so such a point has no neighbor,
// not even itself, and ends as noise.
fn isWithinTime(lattice: Lattice, ta: f32, tb: f32) -> bool {
  return abs(tb - ta) <= lattice.timeEpsilon;
}
`
    : ''
}
fn isWithinEpsilon(lattice: Lattice, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
  ${withinEpsilonBody}
}

fn isPointValid(lattice: Lattice, x: f32, y: f32) -> bool {
  return lattice.valid && isFiniteFloat(x) && isFiniteFloat(y) &&
    x >= lattice.minimumX && x <= lattice.maximumX &&
    y >= lattice.minimumY && y <= lattice.maximumY;
}

fn getCellColumn(lattice: Lattice, x: f32) -> u32 {
  return min(u32(floor((x - lattice.minimumX) / lattice.cellWidth)), lattice.columns - 1u);
}

fn getCellRow(lattice: Lattice, y: f32) -> u32 {
  return min(u32(floor((y - lattice.minimumY) / lattice.cellHeight)), lattice.rows - 1u);
}
`;
}

/**
 * WGSL statements that visit every valid point within epsilon of `(x, y)` (the point itself
 * included) through the 3x3 cell neighborhood and run `action` with `slot` (cell-order slot) and
 * `neighbor` (row index) in scope. Positions are read from the cell-ordered copy, so the points of
 * one cell are consecutive words. Requires bindings `cellPositions`, `sortedRows`, `cellOffsets`
 * and a `lattice` local. `keepGoing` is an extra loop condition that lets the caller stop early.
 */
function getNeighborLoopWGSL(
  action: string,
  keepGoing: string = 'true',
  temporal: boolean = false
): string {
  // Scans the points of cell (cellRow, cellColumn).
  const cellScan = `let cell = cellRow * COLUMNS + cellColumn;
      let start = cellOffsets[cellOffsetsOffset + cell];
      let end = cellOffsets[cellOffsetsOffset + cell + 1u];
      for (var slot = start; slot < end && ${keepGoing}; slot++) {
        if (isWithinEpsilon(lattice, x, y, cellPositions[cellPositionsOffset + slot * 2u],
            cellPositions[cellPositionsOffset + slot * 2u + 1u])${temporal ? ' &&\n            isWithinTime(lattice, time, cellTimes[cellTimesOffset + slot])' : ''}) {
          let neighbor = sortedRows[sortedRowsOffset + slot];
          ${action}
        }
      }`;
  return /* wgsl */ `
  let column = getCellColumn(lattice, x);
  let row = getCellRow(lattice, y);
  let firstColumn = max(column, 1u) - 1u;
  let lastColumn = min(column + 1u, lattice.columns - 1u);
  let firstRow = max(row, 1u) - 1u;
  let lastRow = min(row + 1u, lattice.rows - 1u);
  for (var cellRow = firstRow; cellRow <= lastRow && ${keepGoing}; cellRow++) {
    for (var cellColumn = firstColumn; cellColumn <= lastColumn && ${keepGoing}; cellColumn++) {
      ${cellScan}
    }
  }
  if (GEOGRAPHIC) {
    // Longitude is periodic: a neighbor across +-180 lies within one cell width of the point's
    // image at x - 360 or x + 360. Each image that reaches the bounds adds the columns its
    // interval covers, less the columns already scanned, so no point is visited twice. The slack
    // covers the rounding of x +- 360; a wider interval only adds candidates, which the haversine
    // test (periodic in longitude by itself) still decides.
    let imageSlack = 360.0 * 0x1p-20;
    var otherFirst = 1u;
    var otherLast = 0u;
    for (var wrapSide = 0u; wrapSide < 2u && ${keepGoing}; wrapSide++) {
      let image = x + select(-360.0, 360.0, wrapSide == 1u);
      let imageLow = image - lattice.cellWidth - imageSlack;
      let imageHigh = image + lattice.cellWidth + imageSlack;
      if (imageHigh < lattice.minimumX || imageLow > lattice.maximumX) {
        continue;
      }
      let wrappedFirst = getCellColumn(lattice, max(imageLow, lattice.minimumX));
      let wrappedLast = getCellColumn(lattice, min(imageHigh, lattice.maximumX));
      for (var cellRow = firstRow; cellRow <= lastRow && ${keepGoing}; cellRow++) {
        for (var cellColumn = wrappedFirst; cellColumn <= wrappedLast && ${keepGoing}; cellColumn++) {
          if ((cellColumn >= firstColumn && cellColumn <= lastColumn) ||
              (cellColumn >= otherFirst && cellColumn <= otherLast)) {
            continue;
          }
          ${cellScan}
        }
      }
      otherFirst = wrappedFirst;
      otherLast = wrappedLast;
    }
  }`;
}

/**
 * Maps the thread to a point: threads walk the valid points in grid-cell order (the order of
 * `sortedRows`), so neighboring threads search neighboring cells whatever the input order. Defines
 * `point`, the row the thread owns, and its position `x`, `y` from the cell-ordered copy (slot
 * `index`); surplus threads (excluded points) return. Results are written by row, so they do not
 * depend on the mapping.
 */
const THREAD_TO_POINT_WGSL = `if (index >= gridCount[gridCountOffset]) {
    return;
  }
  let point = sortedRows[sortedRowsOffset + index];
  let x = cellPositions[cellPositionsOffset + index * 2u];
  let y = cellPositions[cellPositionsOffset + index * 2u + 1u];`;

/** {@link THREAD_TO_POINT_WGSL} plus `time`, the point's relative time from the cell-ordered copy. */
function getThreadToPointWGSL(temporal: boolean): string {
  return temporal
    ? `${THREAD_TO_POINT_WGSL}
  let time = cellTimes[cellTimesOffset + index];`
    : THREAD_TO_POINT_WGSL;
}

function getGridBindings(views: SpatialClusteringGridViews): WGSLKernelBinding[] {
  const cellTimes: WGSLKernelBinding[] = views.cellTimes
    ? [{name: 'cellTimes', view: views.cellTimes, type: 'f32', access: 'read'}]
    : [];
  return [
    {name: 'cellPositions', view: views.cellPositions, type: 'f32', access: 'read'},
    {name: 'parameters', view: views.parameters, type: 'f32', access: 'read'},
    {name: 'sortedRows', view: views.sortedRows, type: 'u32', access: 'read'},
    {name: 'cellOffsets', view: views.cellOffsets, type: 'u32', access: 'read'},
    {name: 'gridCount', view: views.gridCount, type: 'u32', access: 'read'},
    ...cellTimes
  ];
}

/**
 * Writes every valid point normalized onto the unit grid domain and NaN for excluded ones, which
 * `GPUGridIndex` ignores. Also writes the
 * identity row IDs used when compacting. @internal
 */
export function createSpatialClusteringGridPositionsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    positions: GraphDataView<'float32x2'>;
    parameters: GraphDataView<'float32'>;
    gridSize: readonly [number, number];
    /** Sphere radius when positions are longitude/latitude degrees; omitted for planar. */
    geographicRadius?: number;
    gridPositions: GraphDataView<'float32x2'>;
    rowIds: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'grid-positions',
    bindings: [
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
      {name: 'gridPositions', view: props.gridPositions, type: 'f32', access: 'read_write'},
      {name: 'rowIds', view: props.rowIds, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.positions.length,
    declarations: `${getSpatialClusteringSharedWGSL(
      props.gridSize[0],
      props.gridSize[1],
      props.geographicRadius
    )}
${POINT_NEIGHBOR_GRID_UNIT_POSITION_WGSL}`,
    body: `let lattice = readLattice();
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let valid = isPointValid(lattice, x, y);
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  let unit = getGridUnitPosition(lattice, x, y);
  gridPositions[gridPositionsOffset + index * 2u] = select(invalid, unit.x, valid);
  gridPositions[gridPositionsOffset + index * 2u + 1u] = select(invalid, unit.y, valid);
  rowIds[rowIdsOffset + index] = index;`
  });
}

/**
 * Gathers per-row values into grid-cell order: `cellValues[slot] = values[sortedRows[slot]]` for
 * every slot below `gridCount` (`componentCount` words per row). Neighbor scans then read the
 * points of one cell from consecutive words (coalesced) instead of scattered rows. Slots at and
 * after `gridCount` are never read and are left untouched. The copy is bitwise, so results do not
 * change. @internal
 */
export function createSpatialClusteringCellGatherNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    variant: 'cell-positions' | 'cell-core-flags' | 'cell-times';
    values: GraphDataView<'float32x2'> | GraphDataView<'uint32'> | GraphDataView<'float32'>;
    sortedRows: GraphDataView<'uint32'>;
    gridCount: GraphDataView<'uint32'>;
    cellValues: GraphDataView<'float32x2'> | GraphDataView<'uint32'> | GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const isPositions = props.variant === 'cell-positions';
  const type = props.variant === 'cell-core-flags' ? 'u32' : 'f32';
  const copy = isPositions
    ? `cellValues[cellValuesOffset + index * 2u] = values[valuesOffset + row * 2u];
  cellValues[cellValuesOffset + index * 2u + 1u] = values[valuesOffset + row * 2u + 1u];`
    : 'cellValues[cellValuesOffset + index] = values[valuesOffset + row];';
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: props.variant,
    bindings: [
      {name: 'values', view: props.values, type, access: 'read'},
      {name: 'sortedRows', view: props.sortedRows, type: 'u32', access: 'read'},
      {name: 'gridCount', view: props.gridCount, type: 'u32', access: 'read'},
      {name: 'cellValues', view: props.cellValues, type, access: 'read_write'}
    ],
    invocationCount: props.sortedRows.length,
    body: `if (index >= gridCount[gridCountOffset]) {
    return;
  }
  let row = sortedRows[sortedRowsOffset + index];
  ${copy}`
  });
}

/**
 * Writes the core flag of every point: valid and at least `minimumSamples` neighbors. With
 * `boxCounts`, a point whose dense box already holds `minimumSamples` points is core without a
 * neighbor scan (every point of a box is within epsilon of every other). @internal
 */
export function createSpatialClusteringCoreNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SpatialClusteringGridViews & {
    id: string;
    gridSize: readonly [number, number];
    /** Sphere radius when positions are longitude/latitude degrees; omitted for planar. */
    geographicRadius?: number;
    coreFlags: GraphDataView<'uint32'>;
    boxCounts?: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const {boxCounts} = props;
  const temporal = Boolean(props.cellTimes);
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: `${boxCounts ? 'core-dense-box' : 'core'}${temporal ? '-time' : ''}`,
    bindings: [
      ...getGridBindings(props),
      {name: 'coreFlags', view: props.coreFlags, type: 'u32', access: 'read_write'},
      ...(boxCounts
        ? [{name: 'boxCounts', view: boxCounts, type: 'u32' as const, access: 'read' as const}]
        : [])
    ],
    invocationCount: props.cellPositions.length,
    declarations: getSpatialClusteringSharedWGSL(
      props.gridSize[0],
      props.gridSize[1],
      props.geographicRadius,
      temporal
    ),
    body: `${getThreadToPointWGSL(temporal)}
  let lattice = readLattice();
  var isCore = 0u;
  if (isPointValid(lattice, x, y)) {
    ${
      boxCounts
        ? `if (boxCounts[boxCountsOffset + point] >= lattice.minimumSamples) {
      isCore = 1u;
    } else {`
        : '{'
    }
      var neighborCount = 0u;
      ${getNeighborLoopWGSL('neighborCount++;', 'neighborCount < lattice.minimumSamples', temporal)}
      isCore = select(0u, 1u, neighborCount >= lattice.minimumSamples);
    }
  }
  coreFlags[coreFlagsOffset + point] = isCore;`
  });
}

/**
 * Writes the dense-box key `(boxX, boxY)` of every valid point, a virtual grid with side
 * `0.7 * epsilon` (diagonal `0.99 * epsilon`), or the invalid key `(0xffffffff, 0xffffffff)` for
 * excluded points and for points whose box index would exceed 2^16 (where the f32 quotient could
 * misplace a point by a noticeable fraction of a box). @internal
 */
export function createSpatialClusteringBoxKeysNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    positions: GraphDataView<'float32x2'>;
    parameters: GraphDataView<'float32'>;
    gridSize: readonly [number, number];
    /** Sphere radius when positions are longitude/latitude degrees; omitted for planar. */
    geographicRadius?: number;
    boxHigh: GraphDataView<'uint32'>;
    boxLow: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'box-keys',
    bindings: [
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
      {name: 'boxHigh', view: props.boxHigh, type: 'u32', access: 'read_write'},
      {name: 'boxLow', view: props.boxLow, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.positions.length,
    declarations: `${getSpatialClusteringSharedWGSL(props.gridSize[0], props.gridSize[1], props.geographicRadius)}
const BOX_SIDE_FACTOR: f32 = 0.7;
const MAXIMUM_BOX_INDEX: f32 = 65536.0;`,
    body: `let lattice = readLattice();
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  var high = 0xffffffffu;
  var low = 0xffffffffu;
  if (isPointValid(lattice, x, y)) {
    let side = parameters[parametersOffset + 4u] * BOX_SIDE_FACTOR;
    let boxX = floor((x - lattice.minimumX) / side);
    let boxY = floor((y - lattice.minimumY) / side);
    if (boxX >= 0.0 && boxX < MAXIMUM_BOX_INDEX && boxY >= 0.0 && boxY < MAXIMUM_BOX_INDEX) {
      high = u32(boxX);
      low = u32(boxY);
    }
  }
  boxHigh[boxHighOffset + index] = high;
  boxLow[boxLowOffset + index] = low;`
  });
}

/**
 * Writes, per point, the number of points in its dense box (0 for points without a box). Runs over
 * the sorted box order of `getKeyPairSortNodes` and `getKeyGroupNodes`. @internal
 */
export function createSpatialClusteringBoxCountsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    sortedItems: GraphDataView<'uint32'>;
    groupIndex: GraphDataView<'uint32'>;
    groupStarts: GraphDataView<'uint32'>;
    boxHigh: GraphDataView<'uint32'>;
    boxCounts: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'box-counts',
    bindings: [
      {name: 'sortedItems', view: props.sortedItems, type: 'u32', access: 'read'},
      {name: 'groupIndex', view: props.groupIndex, type: 'u32', access: 'read'},
      {name: 'groupStarts', view: props.groupStarts, type: 'u32', access: 'read'},
      {name: 'boxHigh', view: props.boxHigh, type: 'u32', access: 'read'},
      {name: 'boxCounts', view: props.boxCounts, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.sortedItems.length,
    body: `let item = sortedItems[sortedItemsOffset + index];
  let group = groupIndex[groupIndexOffset + index] - 1u;
  let count = groupStarts[groupStartsOffset + group + 1u] - groupStarts[groupStartsOffset + group];
  boxCounts[boxCountsOffset + item] = select(0u, count, boxHigh[boxHighOffset + item] != 0xffffffffu);`
  });
}

/** Sets `parents[i] = i`. @internal */
export function createSpatialClusteringParentsInitNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {id: string; parents: GraphDataView<'uint32'>}
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'parents-init',
    bindings: [{name: 'parents', view: props.parents, type: 'u32', access: 'read_write'}],
    invocationCount: props.parents.length,
    body: 'parents[parentsOffset + index] = index;'
  });
}

/**
 * Lock-free union-find over core points. Every core point unites with its core neighbors of
 * smaller row. A root is only ever hooked under a smaller root, so the final root of each
 * component is its smallest core row.
 *
 * @internal
 */
export function createSpatialClusteringUnionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SpatialClusteringGridViews & {
    id: string;
    gridSize: readonly [number, number];
    /** Sphere radius when positions are longitude/latitude degrees; omitted for planar. */
    geographicRadius?: number;
    /** Core flags in cell order (slot `s` is row `sortedRows[s]`). */
    cellCoreFlags: GraphDataView<'uint32'>;
    parents: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const temporal = Boolean(props.cellTimes);
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: temporal ? 'union-time' : 'union',
    bindings: [
      ...getGridBindings(props),
      {name: 'cellCoreFlags', view: props.cellCoreFlags, type: 'u32', access: 'read'},
      {name: 'parents', view: props.parents, type: 'atomic<u32>', access: 'read_write'}
    ],
    invocationCount: props.cellPositions.length,
    declarations: `${getSpatialClusteringSharedWGSL(props.gridSize[0], props.gridSize[1], props.geographicRadius, temporal)}
// Path halving: a visited node is a non-root forever, so any ancestor is a valid parent for it.
fn findRoot(start: u32) -> u32 {
  var current = start;
  loop {
    let parent = atomicLoad(&parents[parentsOffset + current]);
    if (parent == current) {
      return current;
    }
    let grandparent = atomicLoad(&parents[parentsOffset + parent]);
    if (grandparent != parent) {
      atomicStore(&parents[parentsOffset + current], grandparent);
    }
    current = parent;
  }
}

// Hooks the larger root under the smaller one; retries with fresh roots when another invocation
// hooked the larger root first (or the weak compare-exchange failed spuriously).
fn unite(first: u32, second: u32) {
  var a = findRoot(first);
  var b = findRoot(second);
  loop {
    if (a == b) {
      return;
    }
    let low = min(a, b);
    let high = max(a, b);
    let result = atomicCompareExchangeWeak(&parents[parentsOffset + high], high, low);
    if (result.exchanged) {
      return;
    }
    a = findRoot(low);
    b = findRoot(high);
  }
}`,
    body: `${getThreadToPointWGSL(temporal)}
  if (cellCoreFlags[cellCoreFlagsOffset + index] == 0u) {
    return;
  }
  let lattice = readLattice();
  ${getNeighborLoopWGSL(
    `if (neighbor < point && cellCoreFlags[cellCoreFlagsOffset + slot] != 0u) {
            unite(point, neighbor);
          }`,
    'true',
    temporal
  )}`
  });
}

/** Writes each core point's final union-find root and NOISE for every other point. @internal */
export function createSpatialClusteringResolveNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    coreFlags: GraphDataView<'uint32'>;
    parents: GraphDataView<'uint32'>;
    rootLabels: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'resolve',
    bindings: [
      {name: 'coreFlags', view: props.coreFlags, type: 'u32', access: 'read'},
      {name: 'parents', view: props.parents, type: 'u32', access: 'read'},
      {name: 'rootLabels', view: props.rootLabels, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.rootLabels.length,
    body: `var root = 0xffffffffu;
  if (coreFlags[coreFlagsOffset + index] != 0u) {
    root = index;
    loop {
      let parent = parents[parentsOffset + root];
      if (parent == root) {
        break;
      }
      root = parent;
    }
  }
  rootLabels[rootLabelsOffset + index] = root;`
  });
}

/**
 * Assigns every valid non-core point the smallest root among its core neighbors, or NOISE. Reads
 * only core entries of `rootLabels` and writes only its own non-core entry, so it is race free.
 *
 * @internal
 */
export function createSpatialClusteringBorderNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SpatialClusteringGridViews & {
    id: string;
    gridSize: readonly [number, number];
    /** Sphere radius when positions are longitude/latitude degrees; omitted for planar. */
    geographicRadius?: number;
    /** Core flags in cell order (slot `s` is row `sortedRows[s]`). */
    cellCoreFlags: GraphDataView<'uint32'>;
    rootLabels: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const temporal = Boolean(props.cellTimes);
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: temporal ? 'border-time' : 'border',
    bindings: [
      ...getGridBindings(props),
      {name: 'cellCoreFlags', view: props.cellCoreFlags, type: 'u32', access: 'read'},
      {name: 'rootLabels', view: props.rootLabels, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.cellPositions.length,
    declarations: getSpatialClusteringSharedWGSL(
      props.gridSize[0],
      props.gridSize[1],
      props.geographicRadius,
      temporal
    ),
    body: `${getThreadToPointWGSL(temporal)}
  if (cellCoreFlags[cellCoreFlagsOffset + index] != 0u) {
    return;
  }
  let lattice = readLattice();
  if (!isPointValid(lattice, x, y)) {
    return;
  }
  var bestRoot = NOISE;
  ${getNeighborLoopWGSL(
    `if (cellCoreFlags[cellCoreFlagsOffset + slot] != 0u) {
            bestRoot = min(bestRoot, rootLabels[rootLabelsOffset + neighbor]);
          }`,
    'true',
    temporal
  )}
  rootLabels[rootLabelsOffset + point] = bestRoot;`
  });
}

/** Writes `rootFlags[i] = 1` when point `i` is core and the root of its own cluster. @internal */
export function createSpatialClusteringRootFlagsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    coreFlags: GraphDataView<'uint32'>;
    rootLabels: GraphDataView<'uint32'>;
    rootFlags: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'root-flags',
    bindings: [
      {name: 'coreFlags', view: props.coreFlags, type: 'u32', access: 'read'},
      {name: 'rootLabels', view: props.rootLabels, type: 'u32', access: 'read'},
      {name: 'rootFlags', view: props.rootFlags, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.rootLabels.length,
    body: `let isRoot = coreFlags[coreFlagsOffset + index] != 0u &&
    rootLabels[rootLabelsOffset + index] == index;
  rootFlags[rootFlagsOffset + index] = select(0u, 1u, isRoot);`
  });
}

/** Writes compact labels and, when requested, the member coordinate columns. @internal */
export function createSpatialClusteringLabelsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    positions: GraphDataView<'float32x2'>;
    rootLabels: GraphDataView<'uint32'>;
    clusterOffsets: GraphDataView<'uint32'>;
    labels: GraphDataView<'uint32'>;
    memberXs?: GraphDataView<'float32'>;
    memberYs?: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'rootLabels', view: props.rootLabels, type: 'u32', access: 'read'},
    {name: 'clusterOffsets', view: props.clusterOffsets, type: 'u32', access: 'read'},
    {name: 'labels', view: props.labels, type: 'u32', access: 'read_write'}
  ];
  const columns = props.memberXs && props.memberYs;
  if (props.memberXs && props.memberYs) {
    bindings.push(
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      {name: 'memberXs', view: props.memberXs, type: 'f32', access: 'read_write'},
      {name: 'memberYs', view: props.memberYs, type: 'f32', access: 'read_write'}
    );
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'labels',
    bindings,
    invocationCount: props.rootLabels.length,
    body: `let root = rootLabels[rootLabelsOffset + index];
  labels[labelsOffset + index] = select(clusterOffsets[clusterOffsetsOffset + min(root, INVOCATION_COUNT - 1u)], 0xffffffffu, root == 0xffffffffu);
  ${
    columns
      ? `memberXs[memberXsOffset + index] = positions[positionsOffset + index * 2u];
  memberYs[memberYsOffset + index] = positions[positionsOffset + index * 2u + 1u];`
      : ''
  }`
  });
}

/** Divides coordinate sums by member counts; empty clusters get `(0, 0)`. @internal */
export function createSpatialClusteringCentroidsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    sizes: GraphDataView<'uint32'>;
    sumsX: GraphDataView<'float32'>;
    sumsY: GraphDataView<'float32'>;
    centroids: GraphDataView<'float32x2'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'centroids',
    bindings: [
      {name: 'sizes', view: props.sizes, type: 'u32', access: 'read'},
      {name: 'sumsX', view: props.sumsX, type: 'f32', access: 'read'},
      {name: 'sumsY', view: props.sumsY, type: 'f32', access: 'read'},
      {name: 'centroids', view: props.centroids, type: 'f32', access: 'read_write'}
    ],
    invocationCount: props.sizes.length,
    body: `let size = sizes[sizesOffset + index];
  let divisor = f32(max(size, 1u));
  centroids[centroidsOffset + index * 2u] = select(0.0, sumsX[sumsXOffset + index] / divisor, size > 0u);
  centroids[centroidsOffset + index * 2u + 1u] = select(0.0, sumsY[sumsYOffset + index] / divisor, size > 0u);`
  });
}
