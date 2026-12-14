// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateRequirement,
  validateGraphOutputsDisjointFromInputs,
  validateWritableBuffersDisjointFromReadOnly,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUPackedGeometryPort,
  GPUPolygonGeometryPort
} from '../../analysis-core/contracts/index';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';

import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {snapshotCellConstruction} from '../cell-indexing/cell-construction-snapshot';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';

const OPERATION = 'GPUGridGenerator';

/** Number of float32 elements in a {@link GPUGridGenerator} parameter buffer. */
export const GPU_GRID_GENERATOR_PARAMETER_LENGTH = 4;

/**
 * Kind of grid produced by {@link GPUGridGenerator}.
 *
 * - `'square'`: `columns x rows` rectangles, 4 vertices each.
 * - `'hex'`: `columns x rows` hexagons, 6 vertices each; pointy-top unless
 *   {@link GPUGridGeneratorProps.hexOrientation} is `'flat'`.
 * - `'triangle'`: `columns x rows` strips of alternating up and down triangles, `2 * columns` per
 *   row, 3 vertices each.
 * - `'point'`: `columns x rows` points at the centers of the square cells, no polygon vertices.
 */
export type GPUGridType = 'square' | 'hex' | 'triangle' | 'point';

/** CPU settings of the per-frame parameters of {@link GPUGridGenerator}. */
export type GPUGridGeneratorSettings = {
  /** X of the lower-left corner of the grid. */
  minX: number;
  /** Y of the lower-left corner of the grid. */
  minY: number;
  /**
   * Cell width. For `'hex'` it is the distance between opposite flat sides of a hexagon (the
   * horizontal width when pointy-top, the vertical height when flat-topped; GeoPandas
   * `make_grid(cell_size)`); for `'triangle'` the base of one triangle.
   */
  cellWidth: number;
  /**
   * Cell height. Ignored by `'hex'` (a regular hexagon's pitch follows from `cellWidth`); for
   * `'triangle'` it is the height of one strip (use `cellWidth * sqrt(3) / 2` for equilateral).
   */
  cellHeight: number;
};

/**
 * Packs {@link GPUGridGeneratorSettings} into the 4-element float32 layout
 * `[minX, minY, cellWidth, cellHeight]`. Write the result into a `GPUParameterBuffer` between
 * encodings to pan or zoom the grid without recompiling.
 *
 * @param settings Settings to encode.
 * @param target Optional destination of at least 4 elements.
 * @throws If a value is not finite, a cell size is not positive, or `target` is too short.
 */
export function getGPUGridGeneratorParameterValues(
  settings: GPUGridGeneratorSettings,
  target: Float32Array = new Float32Array(GPU_GRID_GENERATOR_PARAMETER_LENGTH)
): Float32Array {
  if (target.length < GPU_GRID_GENERATOR_PARAMETER_LENGTH) {
    throw new Error(
      `Grid generator target must hold ${GPU_GRID_GENERATOR_PARAMETER_LENGTH} elements`
    );
  }
  const {minX, minY, cellWidth, cellHeight} = settings;
  for (const value of [minX, minY, cellWidth, cellHeight]) {
    if (!Number.isFinite(Math.fround(value))) {
      throw new Error('Grid generator settings must be finite');
    }
  }
  if (Math.fround(cellWidth) <= 0 || Math.fround(cellHeight) <= 0) {
    throw new Error('Grid generator cellWidth and cellHeight must be positive');
  }
  target.set([minX, minY, cellWidth, cellHeight]);
  return target;
}

function validateGridSizingType(
  id: string,
  gridType: string,
  accepted: readonly GPUGridType[]
): void {
  validateRequirement(
    id,
    accepted.includes(gridType as GPUGridType),
    `gridType must be ${accepted.join(' or ')}; received ${String(gridType)}`
  );
}

/** Number of polygon vertices (or points) per cell of a grid type. */
export function getGPUGridVerticesPerCell(gridType: GPUGridType): number {
  validateGridSizingType('getGPUGridVerticesPerCell', gridType, [
    'square',
    'hex',
    'triangle',
    'point'
  ]);
  switch (gridType) {
    case 'square':
      return 4;
    case 'hex':
      return 6;
    case 'triangle':
      return 3;
    case 'point':
      return 0;
    default:
      throw new Error(`Unknown grid type ${String(gridType)}`);
  }
}

/** Number of cells (polygons or points) a grid of `columns x rows` holds. */
export function getGPUGridCellCount(gridType: GPUGridType, columns: number, rows: number): number {
  validateGridSizingType('getGPUGridCellCount', gridType, ['square', 'hex', 'triangle', 'point']);
  return columns * rows * (gridType === 'triangle' ? 2 : 1);
}

/** Largest integer whose float32 conversion is exact. */
const FLOAT32_EXACT_INTEGER_MAXIMUM = 2 ** 24;
/** Maximum cells per axis for square/point center output: half-cell indices stay exact in f32. */
export const MAXIMUM_GPU_GRID_CENTER_AXIS_CELL_COUNT = 2 ** 23;

/**
 * Largest `columns` and `rows` whose lattice indices the kernels convert to float32 exactly
 * (`f32(i)` is exact only for `i <= 2^24`). Square vertices use `column + 1` and `row + 1`;
 * square/point centers additionally require exact half-integers, hence at most 2^23 cells per axis.
 * triangle grids use half-width steps up to `2 * columns + 2`; pointy hexagons use
 * `2 * column + 3` and `3 * row + 4` half-cell lattice indices (flat hexagons swap the axes).
 * Larger grids would repeat cell positions silently.
 */
function getGridIndexMaximums(
  gridType: GPUGridType,
  isFlatHex: boolean,
  hasCenters: boolean
): {columns: number; rows: number} {
  const exact = FLOAT32_EXACT_INTEGER_MAXIMUM;
  switch (gridType) {
    case 'triangle':
      return {columns: exact / 2 - 1, rows: exact};
    case 'hex': {
      const alongColumns = Math.floor((exact - 1) / 2);
      const alongRows = Math.floor((exact - 1) / 3);
      return isFlatHex
        ? {columns: alongRows, rows: alongColumns}
        : {columns: alongColumns, rows: alongRows};
    }
    default:
      return hasCenters || gridType === 'point'
        ? {
            columns: MAXIMUM_GPU_GRID_CENTER_AXIS_CELL_COUNT,
            rows: MAXIMUM_GPU_GRID_CENTER_AXIS_CELL_COUNT
          }
        : {columns: exact, rows: exact};
  }
}

/** Number of unique vertices in a square or hexagonal grid, including its boundary. */
export function getGPUGridCornerCount(
  gridType: 'square' | 'hex',
  columns: number,
  rows: number
): number {
  validateGridSizingType('getGPUGridCornerCount', gridType, ['square', 'hex']);
  return gridType === 'square' ? (columns + 1) * (rows + 1) : 2 * (columns * rows + columns + rows);
}

/** Caller-owned outputs of {@link GPUGridGenerator}. */
export type GPUGridGeneratorOutput = {
  /**
   * Polygon vertices, `cellCount * verticesPerCell` rows, counter-clockwise, cell `c` owning rows
   * `[c * verticesPerCell, (c + 1) * verticesPerCell)`. Required for polygon grids unless
   * `corners` is supplied.
   */
  positions?: GraphDataView<'float32x2'>;
  /** Cell centers (vertex mean for triangles), `cellCount` rows. Required for `'point'` grids. */
  centers?: GraphDataView<'float32x2'>;
  /**
   * Unique square or hexagonal grid vertices, `getGPUGridCornerCount(...)` rows. Square corners
   * are row-major. Hex corners follow first encounter in pointy cell/ring order; flat hexagons
   * transpose that traversal (columns first). Shared vertices occur once, including the boundary.
   * This implements GeoPandas `make_grid(feature_type='corners')` for the fixed grid block.
   */
  corners?: GraphDataView<'float32x2'>;
  /** Optional boundary-inclusive extent mask per corner. Requires `corners` and `extent`. */
  cornerIntersects?: GraphDataView<'uint32'>;
  /**
   * Optional `uint32` per cell, `cellCount` rows: 1 when the cell intersects
   * {@link GPUGridGeneratorProps.extent} (boundary contact counts), else 0. Point grids test the
   * center point. Requires `extent`.
   */
  intersects?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPUGridGenerator}.
 *
 * Per-frame (no recompile): the contents of `parameters` (origin and cell size). Compile-time:
 * `gridType`, `columns`, `rows`, `hexOrientation`, the extent descriptor and view identities.
 * Extent data is also read from the captured views on every submission.
 */
export type GPUGridGeneratorProps = {
  /** Prefix for generated node IDs. Defaults to `'grid-generator'`. */
  id?: string;
  /** Kind of grid. */
  gridType: GPUGridType;
  /**
   * Cells per row (compile time). At most 8,388,608 for point grids and square grids with centers;
   * square output without centers allows 2^24. At most 2^23 - 1 for triangle
   * grids, 8,388,607 for pointy and 5,592,405 for flat hexagons: lattice indices must convert to
   * float32 exactly.
   */
  columns: number;
  /**
   * Number of rows (compile time). At most 8,388,608 for point grids and square grids with centers;
   * square output without centers and triangle grids allow 2^24. At most 5,592,405
   * for pointy and 8,388,607 for flat hexagons.
   */
  rows: number;
  /**
   * Hexagon orientation for `gridType: 'hex'`. Defaults to `'pointy'` (a corner points up, odd rows
   * shift right by half a cell). `'flat'` (GeoPandas `flat_topped=True`) puts a flat side on top,
   * stacks cells vertically at `cellWidth` pitch, lays columns out at `1.5 * circumradius`, and
   * shifts odd columns up by half a cell. Compile time.
   */
  hexOrientation?: 'pointy' | 'flat';
  /**
   * Planar only (default): the lattice is Euclidean in position units, so a longitude/latitude
   * context throws; project first or use a discrete global grid (`GPUPointToCell`).
   */
  spatialContext?: GPUSpatialContext;
  /**
   * Polygon geometry the optional cell and corner intersection masks are computed against, the
   * `intersect=True` filter of GeoPandas `make_grid`. Compile time.
   *
   * The four-level layout is validated, but the test combines all rings with the even-odd rule, so
   * holes and multi-polygons work as long as the rings do not cross (for valid polygons this equals
   * the shell/hole rule). A ring may repeat its first vertex or not; it is closed implicitly.
   */
  extent?: GPUPackedGeometryPort<GPUPolygonGeometryPort>;
  /** Per-frame packed float32 view written with {@link getGPUGridGeneratorParameterValues}. */
  parameters: GraphDataView<'float32'>;
  /** Output geometry. */
  output: GPUGridGeneratorOutput;
};

/**
 * Generates square, hexagon, triangle and point grids from an origin and a cell size (turf
 * `squareGrid`, `hexGrid`, `triangleGrid`, `pointGrid`; QGIS "Create grid"; GeoPandas `make_grid`),
 * the "fishnet then join" half of areal aggregation.
 *
 * The cell count is fixed at compile time, so output sizes are known up front and there is no
 * overflow. The grid origin and cell size are read per frame, so the same compiled graph can pan
 * and zoom a view-filling grid; choose `columns` and `rows` for the largest view you will cover.
 * One invocation per cell; no atomics; deterministic and bitwise reproducible. The generator does
 * not clip to an extent: hexagon and triangle grids have ragged right edges (odd rows are shifted
 * by half a cell), and the grid covers `columns * cellWidth` by roughly `rows * rowPitch`.
 *
 * Layouts (`w` = cellWidth, `h` = cellHeight, row `r`, column `c`):
 * - square: cell `(c, r)` spans `[minX + c * w, minX + (c + 1) * w] x [minY + r * h, minY + (r + 1) * h]`.
 * - hex: pointy-top, circumradius `w / sqrt(3)`, row pitch `1.5 * circumradius`, odd rows shifted
 *   by `w / 2`. With `hexOrientation: 'flat'`: column pitch `1.5 * circumradius`, row pitch `w`,
 *   odd columns shifted up by `w / 2`, first corner at angle 0.
 * - triangle: strip `r` covers `[minY + r * h, minY + (r + 1) * h]`; triangle `2c` points up and
 *   `2c + 1` points down; odd rows are shifted by `w / 2` so the lattice has no T-junctions.
 * - point: cell centers of the square grid.
 *
 * Every polygon vertex is computed from its integer lattice coordinates (the expression the
 * `corners` output uses), so neighbouring cells share bit-identical vertices: a seam point is in
 * exactly the cells whose closed boundaries contain it, with no 1-ulp cracks or overlaps.
 *
 * Intersect mask: with `extent` and `output.intersects`, a second kernel tests every cell against
 * the extent polygon with the exact orientation predicate (segment contact, cell corner inside the
 * extent, or extent inside the cell), one thread per cell scanning the extent edges whose boxes meet the
 * cell box, after an extent bounding-box early-out, so a cell far from the extent costs O(1) and the
 * worst case is `cellCount * extentEdges`. It is a filter flag, not a compaction: select cells with the mask (for
 * example `GPUCompaction`) to get the `make_grid(intersect=True)` subset in grid order. Cell
 * corners are f32 (hexagon corners use `sin` and `cos`), so cells that only touch the extent within
 * f32 rounding can differ from an f64 reference.
 *
 * Unique corners: square and hex grids optionally emit `output.corners`, using integer lattice
 * ownership to avoid repeated shared vertices. Polygon positions can be omitted for corners-only
 * generation. `output.cornerIntersects` tests these points directly against `extent`, including
 * its boundary, independently of the per-cell mask. Masks do not compact either output.
 *
 * Precision: f32 from the f32 origin and size; coordinates far from the origin lose absolute
 * precision like any f32 positions (use tile-local coordinates for fine grids). Lattice indices
 * are converted to f32, so `columns` and `rows` are limited at construction to the sizes whose
 * indices stay exact (see {@link GPUGridGeneratorProps.columns}). Square grids requesting centers,
 * and all point grids, allow at most 8,388,608 cells per axis so half-cell indices stay exact.
 * Square output without centers retains the 16,777,216-cell integer-lattice limit per axis.
 * These index limits do not guarantee distinct coordinates for arbitrary dynamic origins and sizes.
 */
export class GPUGridGenerator implements GPUCommandNodeProducer {
  /** Host admission plan; square/point center requests require exact half-cell indices. */
  static getMaximumAxisCellCounts(settings: {
    id?: string;
    gridType: GPUGridType;
    hexOrientation?: 'pointy' | 'flat';
    centers?: boolean;
  }): {columns: number; rows: number} {
    const id = settings.id ?? 'grid-generator';
    validateRequirement(
      id,
      ['square', 'hex', 'triangle', 'point'].includes(settings.gridType),
      `gridType must be 'square', 'hex', 'triangle' or 'point'; received ${String(settings.gridType)}`
    );
    validateRequirement(
      id,
      settings.hexOrientation === undefined ||
        settings.hexOrientation === 'pointy' ||
        settings.hexOrientation === 'flat',
      `hexOrientation must be 'pointy' or 'flat'; received ${String(settings.hexOrientation)}`
    );
    validateRequirement(
      id,
      settings.hexOrientation !== 'flat' || settings.gridType === 'hex',
      `hexOrientation 'flat' needs gridType 'hex'; received ${settings.gridType}`
    );
    return getGridIndexMaximums(
      settings.gridType,
      settings.hexOrientation === 'flat',
      settings.centers ?? false
    );
  }

  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUGridGeneratorProps;
  /** Resolved spatial context (planar only). */
  readonly spatialContext: GPUSpatialContext;
  /** Number of output cells. */
  readonly cellCount: number;
  /** Vertices per polygon cell (0 for points). */
  readonly verticesPerCell: number;
  /** Unique square/hexagonal corner count; zero for triangle and point grids. */
  readonly cornerCount: number;

  constructor(props: GPUGridGeneratorProps) {
    props = snapshotCellConstruction(props, [
      'id',
      'gridType',
      'columns',
      'rows',
      'hexOrientation',
      'spatialContext',
      [
        'extent',
        ['kind', 'positions', 'featureOffsets', 'polygonOffsets', 'ringOffsets', 'sourceIds']
      ],
      'parameters',
      ['output', ['positions', 'centers', 'corners', 'cornerIntersects', 'intersects']]
    ]);
    this.id = props.id ?? 'grid-generator';
    this.props = props;
    const {id} = this;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext);
    // The kernels place vertices with f32 lattice indices, exact only up to 2^24.
    const maximum = GPUGridGenerator.getMaximumAxisCellCounts({
      id,
      gridType: props.gridType,
      hexOrientation: props.hexOrientation,
      centers: Boolean(props.output.centers)
    });
    if (props.gridType === 'point' || (props.gridType === 'square' && props.output.centers)) {
      for (const axis of ['columns', 'rows'] as const) {
        validateRequirement(
          id,
          props[axis] <= MAXIMUM_GPU_GRID_CENTER_AXIS_CELL_COUNT,
          `${axis} for square/point centers must be at most ${MAXIMUM_GPU_GRID_CENTER_AXIS_CELL_COUNT}; received ${props[axis]}; split the grid into tiles, or use square output without centers for integer corners`
        );
      }
    }
    validateCapacity(id, 'columns', props.columns, 1, maximum.columns);
    validateCapacity(id, 'rows', props.rows, 1, maximum.rows);
    this.verticesPerCell = getGPUGridVerticesPerCell(props.gridType);
    this.cellCount = getGPUGridCellCount(props.gridType, props.columns, props.rows);
    this.cornerCount =
      props.gridType === 'square' || props.gridType === 'hex'
        ? getGPUGridCornerCount(props.gridType, props.columns, props.rows)
        : 0;
    if (this.cellCount * Math.max(this.verticesPerCell, 1) > 0x7fffffff) {
      throw new Error(`${id} grid is too large`);
    }
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    if (props.parameters.length < GPU_GRID_GENERATOR_PARAMETER_LENGTH) {
      throw new Error(
        `${id} parameters must hold ${GPU_GRID_GENERATOR_PARAMETER_LENGTH} float32 values`
      );
    }
    const {positions, centers, corners, cornerIntersects} = props.output;
    if (corners) {
      validateSinglePackedView(corners, ['float32x2'], `${id} output.corners`);
      if (
        !this.cornerCount ||
        this.cornerCount > 0x7fffffff ||
        corners.length !== this.cornerCount
      ) {
        throw new Error(`${id} output.corners needs a correctly sized square or hex grid`);
      }
    }
    if (cornerIntersects) {
      validateSinglePackedView(cornerIntersects, ['uint32'], `${id} output.cornerIntersects`);
      if (!corners || cornerIntersects.length !== this.cornerCount) {
        throw new Error(`${id} output.cornerIntersects needs one row per output corner`);
      }
    }
    if (props.gridType === 'point') {
      if (!centers) {
        throw new Error(`${id} point grids need output.centers`);
      }
      if (positions) {
        throw new Error(`${id} point grids have no output.positions`);
      }
    } else if (!positions && !corners) {
      throw new Error(`${id} ${props.gridType} grids need output.positions`);
    }
    if (positions) {
      validateSinglePackedView(positions, ['float32x2'], `${id} output.positions`);
      if (positions.length !== this.cellCount * this.verticesPerCell) {
        throw new Error(
          `${id} output.positions must hold ${this.cellCount * this.verticesPerCell} rows`
        );
      }
    }
    if (centers) {
      validateSinglePackedView(centers, ['float32x2'], `${id} output.centers`);
      if (centers.length !== this.cellCount) {
        throw new Error(`${id} output.centers must hold ${this.cellCount} rows`);
      }
    }
    const {intersects} = props.output;
    const {extent} = props;
    if (Boolean(intersects || cornerIntersects) !== Boolean(extent)) {
      throw new Error(`${id} extent needs an intersection output and vice versa`);
    }
    if (extent) {
      if (intersects) {
        validateSinglePackedView(intersects, ['uint32'], `${id} output.intersects`);
      }
      validateSinglePackedView(extent.positions, ['float32x2'], `${id} extent.positions`);
      validateSinglePackedView(extent.featureOffsets, ['uint32'], `${id} extent.featureOffsets`);
      validateSinglePackedView(extent.polygonOffsets, ['uint32'], `${id} extent.polygonOffsets`);
      validateSinglePackedView(extent.ringOffsets, ['uint32'], `${id} extent.ringOffsets`);
      if (intersects && intersects.length !== this.cellCount) {
        throw new Error(`${id} output.intersects must hold ${this.cellCount} rows`);
      }
      if (extent.ringOffsets.length < 2) {
        throw new Error(`${id} extent.ringOffsets needs at least one ring`);
      }
      if (intersects && (props.gridType === 'point' ? !centers : !positions)) {
        throw new Error(`${id} output.intersects needs the cell geometry output`);
      }
    }
    const outputViews = {
      'output.positions': positions,
      'output.centers': centers,
      'output.corners': corners,
      'output.intersects': intersects,
      'output.cornerIntersects': cornerIntersects
    };
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    validateDisjointWritableViews(id, {'output.positions': positions, 'output.centers': centers});
    // Each mask dispatch binds its cell geometry read-only and the mask writable. WebGPU checks
    // those usages per whole buffer, so disjoint byte ranges of one buffer are still rejected.
    if (intersects) {
      const geometry =
        props.gridType === 'point' ? {'output.centers': centers} : {'output.positions': positions};
      validateDisjointWritableViews(id, {...geometry, 'output.intersects': intersects});
      validateWritableBuffersDisjointFromReadOnly(id, {'output.intersects': intersects}, geometry);
    }
    if (cornerIntersects) {
      validateDisjointWritableViews(id, {
        'output.corners': corners,
        'output.cornerIntersects': cornerIntersects
      });
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {'output.cornerIntersects': cornerIntersects},
        {'output.corners': corners}
      );
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      parameters: props.parameters,
      'extent.positions': extent?.positions,
      'extent.featureOffsets': extent?.featureOffsets,
      'extent.polygonOffsets': extent?.polygonOffsets,
      'extent.ringOffsets': extent?.ringOffsets
    });
  }

  /** Returns generation nodes and any requested extent-mask nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id} = this;
    const {positions, centers, corners, cornerIntersects} = props.output;
    const {intersects} = props.output;
    const {extent} = props;
    validateGraphChunkBindingRanges(graph, id, {
      parameters: props.parameters,
      positions,
      centers,
      corners,
      cornerIntersects,
      intersects,
      extentPositions: intersects || cornerIntersects ? extent?.positions : undefined,
      extentRingOffsets: intersects || cornerIntersects ? extent?.ringOffsets : undefined
    });
    if (extent && (intersects || cornerIntersects))
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'extent bounds scratch',
        16,
        'use a device supporting four storage words'
      );
    const isFlatHex = props.gridType === 'hex' && props.hexOrientation === 'flat';
    const bindings: WGSLKernelBinding[] = [
      {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'}
    ];
    if (positions) {
      bindings.push({name: 'positionsOut', view: positions, type: 'f32', access: 'read_write'});
    }
    if (centers) {
      bindings.push({name: 'centersOut', view: centers, type: 'f32', access: 'read_write'});
    }
    const nodes: GPUCommandNode<Parameters>[] = [];
    if (positions || centers) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-generate`,
          operation: OPERATION,
          variant: isFlatHex ? 'hex-flat' : props.gridType,
          bindings,
          invocationCount: this.cellCount,
          declarations: `const COLUMNS: u32 = ${props.columns}u;
const SQRT3: f32 = 1.7320508;
const CELLS_PER_ROW: u32 = ${props.gridType === 'triangle' ? 2 * props.columns : props.columns}u;
${GRID_LATTICE_WGSL}
${props.gridType === 'triangle' ? GRID_TRIANGLE_MEAN_WGSL : ''}
${props.gridType === 'hex' && centers ? GRID_HEX_CENTER_WGSL : ''}
${props.gridType === 'hex' && positions ? getHexLatticeVertexWGSL(isFlatHex) : ''}

${positions ? 'fn writeVertex(cell: u32, slot: u32, p: vec2<f32>) {\n  let base = positionsOutOffset + 2u * (cell * ' + this.verticesPerCell + 'u + slot);\n  positionsOut[base] = p.x;\n  positionsOut[base + 1u] = p.y;\n}' : ''}`,
          body: `let origin = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let w = parameters[parametersOffset + 2u];
  let h = parameters[parametersOffset + 3u];
  let row = index / CELLS_PER_ROW;
  let column = index % CELLS_PER_ROW;
  var center = vec2<f32>(0.0);
${getGridBody(props.gridType, Boolean(positions), Boolean(centers), isFlatHex)}
  ${centers ? 'centersOut[centersOutOffset + 2u * index] = center.x;\n  centersOut[centersOutOffset + 2u * index + 1u] = center.y;' : ''}`
        })
      );
    }
    if (corners) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-corners`,
          operation: OPERATION,
          variant: isFlatHex ? 'corners-hex-flat' : `corners-${props.gridType}`,
          bindings: [
            {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
            {name: 'cornersOut', view: corners, type: 'f32', access: 'read_write'}
          ],
          invocationCount: this.cornerCount,
          declarations: `const COLUMNS: u32 = ${isFlatHex ? props.rows : props.columns}u;
${GRID_LATTICE_WGSL}
${props.gridType === 'square' ? '' : getHexLatticeVertexWGSL(isFlatHex)}`,
          body: `let origin = vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let width = parameters[parametersOffset + 2u];
  let height = parameters[parametersOffset + 3u];
  ${getCornerBody(props.gridType === 'square', isFlatHex)}
  cornersOut[cornersOutOffset + 2u * index] = corner.x;
  cornersOut[cornersOutOffset + 2u * index + 1u] = corner.y;`
        })
      );
    }
    // Ordered-key bounding box of the finite extent vertices: cells outside it skip every edge scan.
    let extentBounds: GraphDataView<'uint32'> | undefined;
    if (extent && (intersects || cornerIntersects)) {
      extentBounds = createTransientView(graph, `${id}-extent-bounds`, 'uint32', 4);
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-extent-bounds-initialize`,
          operation: OPERATION,
          variant: 'extent-bounds-initialize',
          bindings: [{name: 'bounds', view: extentBounds, type: 'u32', access: 'read_write'}],
          invocationCount: 1,
          body: 'bounds[boundsOffset] = 0xffffffffu; bounds[boundsOffset + 1u] = 0xffffffffu; bounds[boundsOffset + 2u] = 0u; bounds[boundsOffset + 3u] = 0u;'
        }),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-extent-bounds`,
          operation: OPERATION,
          variant: 'extent-bounds',
          bindings: [
            {name: 'extentPositions', view: extent.positions, type: 'f32', access: 'read'},
            {name: 'bounds', view: extentBounds, type: 'atomic<u32>', access: 'read_write'}
          ],
          invocationCount: extent.positions.length,
          declarations: `${IS_FINITE_BITS_WGSL}
${GET_ORDERED_KEY_WGSL}`,
          body: `let point = vec2f(extentPositions[extentPositionsOffset + 2u * index], extentPositions[extentPositionsOffset + 2u * index + 1u]);
  if (isFiniteBits(point.x) && isFiniteBits(point.y)) {
    atomicMin(&bounds[boundsOffset], getOrderedKey(point.x));
    atomicMin(&bounds[boundsOffset + 1u], getOrderedKey(point.y));
    atomicMax(&bounds[boundsOffset + 2u], getOrderedKey(point.x));
    atomicMax(&bounds[boundsOffset + 3u], getOrderedKey(point.y));
  }`
        })
      );
    }
    for (const [mask, geometry, count, isPoint, suffix] of [
      [
        intersects,
        props.gridType === 'point' ? centers : positions,
        this.cellCount,
        props.gridType === 'point',
        'intersects'
      ],
      [cornerIntersects, corners, this.cornerCount, true, 'corner-intersects']
    ] as const) {
      if (!mask || !extent) {
        continue;
      }
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-${suffix}`,
          operation: OPERATION,
          variant: 'intersects',
          bindings: [
            {
              name: 'cellVertices',
              view: geometry as GraphDataView,
              type: 'f32',
              access: 'read'
            },
            {name: 'extentPositions', view: extent.positions, type: 'f32', access: 'read'},
            {name: 'extentRingOffsets', view: extent.ringOffsets, type: 'u32', access: 'read'},
            {name: 'intersectsOut', view: mask, type: 'u32', access: 'read_write'},
            {name: 'extentBounds', view: extentBounds!, type: 'u32', access: 'read'}
          ],
          invocationCount: count,
          declarations: `const VERTICES_PER_CELL: u32 = ${isPoint ? 1 : this.verticesPerCell}u;
const IS_POINT: bool = ${isPoint};
const RING_COUNT: u32 = ${extent.ringOffsets.length - 1}u;
const EXTENT_VERTEX_COUNT: u32 = ${extent.positions.length}u;
${EXACT_ORIENTATION_WGSL}
${DECODE_ORDERED_KEY_WGSL}
${INTERSECT_WGSL}`,
          body: `intersectsOut[intersectsOutOffset + index] = select(0u, 1u, cellIntersectsExtent(index));`
        })
      );
    }
    return nodes;
  }
}

/** Shared by polygon and unique-corner generation, including the large-magnitude path. */
const GRID_LATTICE_WGSL = /* wgsl */ `
fn gridLatticeProductMayOverflow(index: f32, spacing: f32) -> bool {
  let spacingExponent = (bitcast<u32>(spacing) >> 23u) & 255u;
  let indexExponent = (bitcast<u32>(index) >> 23u) & 255u;
  // 381 = 127 + 2 * 127: a product with unbiased exponent sum 127 can overflow.
  return spacingExponent + indexExponent >= 381u;
}

fn gridLatticeCoordinate(origin: f32, index: f32, spacing: f32) -> f32 {
  // Only a large product that can cancel against the origin needs scaled arithmetic.
  if (origin < 0.0 && spacing > 0.0 && gridLatticeProductMayOverflow(index, spacing)) {
    return ldexp(ldexp(origin, -2i) + index * ldexp(spacing, -2i), 2i);
  }
  return origin + index * spacing;
}
`;

/** A component mean that keeps finite vertices finite, even near float32's maximum. */
const GRID_TRIANGLE_MEAN_WGSL = /* wgsl */ `
fn gridTriangleMean(first: f32, second: f32, third: f32) -> f32 {
  let lower = min(first, min(second, third));
  let upper = max(first, max(second, third));
  let magnitude = max(abs(lower), abs(upper));
  let exponent = bitcast<u32>(magnitude) & 0x7f800000u;
  if (exponent >= 0x7e800000u && exponent < 0x7f800000u) {
    let scaledFirst = ldexp(first, -2i);
    let scaledSecond = ldexp(second, -2i);
    let scaledThird = ldexp(third, -2i);
    var mean = (scaledFirst + scaledSecond + scaledThird) / 3.0;
    // Close, same-sign vertices retain local precision by averaging their offsets.
    if (lower >= 0.0 || upper <= 0.0) {
      mean = scaledFirst + ((scaledSecond - scaledFirst) + (scaledThird - scaledFirst)) / 3.0;
    }
    return ldexp(clamp(mean, ldexp(lower, -2i), ldexp(upper, -2i)), 2i);
  }
  return (first + second + third) / 3.0;
}
`;

/** Hex centers in the pointy frame, with the same lattice as the vertices at large magnitudes. */
const GRID_HEX_CENTER_WGSL = /* wgsl */ `
fn gridHexCenter(origin: vec2f, width: f32, column: u32, row: u32) -> vec2f {
  let halfWidth = 0.5 * width;
  let circumradius = width / SQRT3;
  let stagger = row & 1u;
  let columnIndex = f32(2u * column + 1u + stagger);
  let rowIndex = f32(3u * row + 2u);
  let rowSpacing = halfWidth / SQRT3;
  var along: f32;
  var across: f32;
  if (origin.x < 0.0 && gridLatticeProductMayOverflow(columnIndex, halfWidth)) {
    along = gridLatticeCoordinate(origin.x, columnIndex, halfWidth);
  } else {
    along = origin.x + (halfWidth + f32(column) * width + select(0.0, halfWidth, stagger != 0u));
  }
  if (origin.y < 0.0 && gridLatticeProductMayOverflow(rowIndex, rowSpacing)) {
    across = gridLatticeCoordinate(origin.y, rowIndex, rowSpacing);
  } else {
    across = origin.y + (circumradius + f32(row) * 1.5 * circumradius);
  }
  return vec2f(along, across);
}
`;

/** Enumerates shared vertices by integer lattice ownership, without float hashing. @internal */
function getCornerBody(isSquare: boolean, isFlatHex: boolean): string {
  if (isSquare) {
    return `let corner = vec2f(
    gridLatticeCoordinate(origin.x, f32(index % (COLUMNS + 1u)), width),
    gridLatticeCoordinate(origin.y, f32(index / (COLUMNS + 1u)), height));`;
  }
  return `var row = 0u;
  var column = 0u;
  var slot = index;
  let firstRowCount = 4u * COLUMNS + 2u;
  if (index < firstRowCount) {
    if (index >= 6u) {
      column = 1u + (index - 6u) / 4u;
      slot = (index - 6u) % 4u;
      slot = select(slot, slot + 2u, slot >= 2u);
    }
  } else {
    let rowCount = 2u * COLUMNS + 2u;
    row = 1u + (index - firstRowCount) / rowCount;
    let local = (index - firstRowCount) % rowCount;
    let firstCellCount = select(4u, 3u, (row & 1u) == 1u);
    slot = local;
    if (local >= firstCellCount) {
      column = 1u + (local - firstCellCount) / 2u;
      slot = (local - firstCellCount) % 2u;
    }
    // The right boundary of an odd row adds the bottom-right vertex of its final cell.
    if ((row & 1u) == 1u && local == rowCount - 1u) {
      column = COLUMNS - 1u;
      slot = 5u;
    }
  }
  let corner = hexLatticeVertex(origin, width, column, row, slot);`;
}

/**
 * WGSL for a hexagon vertex on the integer half-cell lattice that the corner output also uses. Every
 * cell polygon computes its vertices from this one expression, so cells sharing a vertex write
 * bit-identical coordinates (a per-cell `center + R * (cos, sin)` left 1-ulp cracks and overlaps).
 * `latticeColumn`/`latticeRow` are in the pointy-top frame; flat-top hexagons swap the axes.
 * @internal
 */
function getHexLatticeVertexWGSL(isFlatHex: boolean): string {
  return /* wgsl */ `fn hexLatticeVertex(origin: vec2f, width: f32, latticeColumn: u32, latticeRow: u32, slot: u32) -> vec2f {
  let horizontal = array<i32, 6>(1, 0, -1, -1, 0, 1);
  let vertical = array<i32, 6>(1, 2, 1, -1, -2, -1);
  let lattice = vec2f(f32(2u * latticeColumn + (latticeRow & 1u)) + f32(horizontal[slot]) + 1.0,
    f32(3u * latticeRow) + f32(vertical[slot]) + 2.0);
  let spacing = vec2f(0.5 * width, 0.5 * width / 1.7320508)${isFlatHex ? '.yx' : ''};
  let indices = lattice${isFlatHex ? '.yx' : ''};
  return vec2f(gridLatticeCoordinate(origin.x, indices.x, spacing.x),
    gridLatticeCoordinate(origin.y, indices.y, spacing.y));
}`;
}

/** WGSL that tests one convex counter-clockwise cell against even-odd extent rings. @internal */
const INTERSECT_WGSL = /* wgsl */ `
fn cellVertex(cell: u32, slot: u32) -> vec2f {
  let base = cellVerticesOffset + 2u * (cell * VERTICES_PER_CELL + slot);
  return vec2f(cellVertices[base], cellVertices[base + 1u]);
}
fn extentVertex(vertex: u32) -> vec2f {
  let base = extentPositionsOffset + 2u * vertex;
  return vec2f(extentPositions[base], extentPositions[base + 1u]);
}
fn ringStart(ring: u32) -> u32 { return extentRingOffsets[extentRingOffsetsOffset + ring]; }
fn ringEnd(ring: u32) -> u32 {
  return min(extentRingOffsets[extentRingOffsetsOffset + ring + 1u], EXTENT_VERTEX_COUNT);
}
// Second vertex of the edge leaving 'vertex' in its ring (the ring closes implicitly).
fn nextVertex(vertex: u32, first: u32, last: u32) -> u32 {
  return select(vertex + 1u, first, vertex + 1u >= last);
}
fn insideBox(a: vec2f, b: vec2f, c: vec2f) -> bool {
  return c.x >= min(a.x, b.x) && c.x <= max(a.x, b.x) && c.y >= min(a.y, b.y) && c.y <= max(a.y, b.y);
}
// True when the closed segments p1p2 and q1q2 share a point.
fn segmentsTouch(p1: vec2f, p2: vec2f, q1: vec2f, q2: vec2f) -> bool {
  let o1 = orientSign(p1, p2, q1);
  let o2 = orientSign(p1, p2, q2);
  let o3 = orientSign(q1, q2, p1);
  let o4 = orientSign(q1, q2, p2);
  if (o1 == 2 || o2 == 2 || o3 == 2 || o4 == 2) { return false; }
  if (o1 != o2 && o3 != o4) { return true; }
  if (o1 == 0 && insideBox(p1, p2, q1)) { return true; }
  if (o2 == 0 && insideBox(p1, p2, q2)) { return true; }
  if (o3 == 0 && insideBox(q1, q2, p1)) { return true; }
  if (o4 == 0 && insideBox(q1, q2, p2)) { return true; }
  return false;
}
// Even-odd containment of 'point' in the extent rings; boundary counts as inside.
fn extentContains(point: vec2f) -> bool {
  var isInside = false;
  for (var ring = 0u; ring < RING_COUNT; ring++) {
    let first = ringStart(ring);
    let last = ringEnd(ring);
    for (var vertex = first; vertex < last; vertex++) {
      let a = extentVertex(vertex);
      let b = extentVertex(nextVertex(vertex, first, last));
      let side = orientSign(a, b, point);
      if (side == 2) { continue; }
      if (side == 0 && insideBox(a, b, point)) { return true; }
      if (a.y <= point.y && b.y > point.y && side > 0) { isInside = !isInside; }
      if (b.y <= point.y && a.y > point.y && side < 0) { isInside = !isInside; }
    }
  }
  return isInside;
}
// Convex counter-clockwise cell contains 'point' (boundary included).
fn cellContains(cell: u32, point: vec2f) -> bool {
  for (var slot = 0u; slot < VERTICES_PER_CELL; slot++) {
    let side = orientSign(cellVertex(cell, slot), cellVertex(cell, (slot + 1u) % VERTICES_PER_CELL), point);
    if (side < 0 || side == 2) { return false; }
  }
  return true;
}
// The extent bounding box rejects most cells of a view-filling grid before any edge is read. A
// bounds word that was never written decodes to NaN, which fails every comparison and rejects
// nothing.
fn missesExtentBounds(low: vec2f, high: vec2f) -> bool {
  let extentLow = vec2f(decodeOrderedKey(extentBounds[extentBoundsOffset]), decodeOrderedKey(extentBounds[extentBoundsOffset + 1u]));
  let extentHigh = vec2f(decodeOrderedKey(extentBounds[extentBoundsOffset + 2u]), decodeOrderedKey(extentBounds[extentBoundsOffset + 3u]));
  return high.x < extentLow.x || low.x > extentHigh.x || high.y < extentLow.y || low.y > extentHigh.y;
}
fn cellIntersectsExtent(cell: u32) -> bool {
  if (IS_POINT) {
    let point = cellVertex(cell, 0u);
    if (missesExtentBounds(point, point)) { return false; }
    return extentContains(point);
  }
  var low = cellVertex(cell, 0u);
  var high = low;
  for (var slot = 1u; slot < VERTICES_PER_CELL; slot++) {
    let corner = cellVertex(cell, slot);
    low = min(low, corner);
    high = max(high, corner);
  }
  if (missesExtentBounds(low, high)) { return false; }
  // Contact test: an extent edge whose box misses the cell box cannot touch the cell, so only the
  // few edges near the cell pay for exact predicates.
  for (var ring = 0u; ring < RING_COUNT; ring++) {
    let first = ringStart(ring);
    let last = ringEnd(ring);
    for (var vertex = first; vertex < last; vertex++) {
      let q1 = extentVertex(vertex);
      let q2 = extentVertex(nextVertex(vertex, first, last));
      if (max(q1.x, q2.x) < low.x || min(q1.x, q2.x) > high.x ||
          max(q1.y, q2.y) < low.y || min(q1.y, q2.y) > high.y) {
        continue;
      }
      for (var slot = 0u; slot < VERTICES_PER_CELL; slot++) {
        if (segmentsTouch(cellVertex(cell, slot), cellVertex(cell, (slot + 1u) % VERTICES_PER_CELL), q1, q2)) {
          return true;
        }
      }
    }
  }
  // No contact, so the cell outline lies wholly inside or wholly outside the extent (it never
  // crosses the boundary): one corner decides, instead of one containment scan per corner.
  if (extentContains(cellVertex(cell, 0u))) { return true; }
  // No contact: a ring is either wholly inside the cell or wholly outside it.
  for (var ring = 0u; ring < RING_COUNT; ring++) {
    if (ringEnd(ring) > ringStart(ring) && cellContains(cell, extentVertex(ringStart(ring)))) {
      return true;
    }
  }
  return false;
}`;

/** WGSL statements that compute `center` and write vertices for one grid type. @internal */
function getGridBody(
  gridType: GPUGridType,
  writeVertices: boolean,
  writeCenters: boolean,
  isFlatHex: boolean
): string {
  const write = (source: string) => (writeVertices ? source : '');
  switch (gridType) {
    case 'square':
    case 'point': {
      const body = `let lower = vec2f(gridLatticeCoordinate(origin.x, f32(column), w),
    gridLatticeCoordinate(origin.y, f32(row), h));
  center = lower + 0.5 * vec2<f32>(w, h);`;
      return gridType === 'point'
        ? body
        : `${body}
  ${write(`// Every vertex from the lattice expression (as the corner output), so neighbours share bits.
  let upper = vec2f(gridLatticeCoordinate(origin.x, f32(column + 1u), w),
    gridLatticeCoordinate(origin.y, f32(row + 1u), h));
  writeVertex(index, 0u, lower);
  writeVertex(index, 1u, vec2<f32>(upper.x, lower.y));
  writeVertex(index, 2u, upper);
  writeVertex(index, 3u, vec2<f32>(lower.x, upper.y));`)}`;
    }
    case 'hex':
      if (isFlatHex) {
        return `${writeCenters ? 'center = gridHexCenter(origin.yx, w, row, column).yx;' : ''}
  ${write(`for (var corner = 0u; corner < 6u; corner++) {
    // Flat top: first corner at angle 0, counter-clockwise. Pointy-frame slot (7 - corner) % 6 is
    // that corner after the axis swap.
    writeVertex(index, corner, hexLatticeVertex(origin, w, row, column, (7u - corner) % 6u));
  }`)}`;
      }
      return `${writeCenters ? 'center = gridHexCenter(origin, w, column, row);' : ''}
  ${write(`for (var corner = 0u; corner < 6u; corner++) {
    // Pointy top: first corner at 30 degrees, counter-clockwise.
    writeVertex(index, corner, hexLatticeVertex(origin, w, column, row, corner));
  }`)}`;
    case 'triangle':
      // Vertices on an integer half-width lattice (odd rows start one half step right), so cells
      // that share a vertex compute it from the same expression and write the same bits.
      return `let pairIndex = column / 2u;
  let half = 0.5 * w;
  let step = 2u * pairIndex + (row & 1u);
  let y0 = gridLatticeCoordinate(origin.y, f32(row), h);
  let y1 = gridLatticeCoordinate(origin.y, f32(row + 1u), h);
  var a: vec2<f32>;
  var b: vec2<f32>;
  var c: vec2<f32>;
  if ((column & 1u) == 0u) {
    a = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step), half), y0);
    b = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 2u), half), y0);
    c = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 1u), half), y1);
  } else {
    a = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 2u), half), y0);
    b = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 3u), half), y1);
    c = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 1u), half), y1);
  }
  center = vec2f(gridTriangleMean(a.x, b.x, c.x), gridTriangleMean(a.y, b.y, c.y));
  ${write(`writeVertex(index, 0u, a);
  writeVertex(index, 1u, b);
  writeVertex(index, 2u, c);`)}`;
    default:
      throw new Error(`Unknown grid type ${String(gridType)}`);
  }
}
