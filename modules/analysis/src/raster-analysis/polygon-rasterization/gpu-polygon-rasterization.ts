// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureContributorProps,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  GPU_LINEAR_EDGE_MODELS,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/index';
import {createSaturatedScanTotalNodes} from '../../analysis-core/kernels/scan-total';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateOption,
  validateSinglePackedView,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterParameters
} from '../raster-band-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getOffsetRangeSearchSource,
  GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH,
  GPU_POLYGON_RASTERIZATION_NO_ZONE,
  POLYGON_RASTER_EXTENT_WGSL
} from './polygon-rasterization-parameters';

const OPERATION = 'GPUPolygonRasterization';
const NO_EDGE = '0xffffffffu';
/** Float32 represents every half-integer cell center on an axis of at most this length. */
const MAXIMUM_LOCAL_GRID_AXIS_LENGTH = 2 ** 23;

/** Checks the grid dimensions for half-cell addressing in the raster-local emitter. @internal */
export function validatePolygonRasterizationLocalGrid(
  id: string,
  grid: Pick<GPURasterMetadata, 'width' | 'height'>
): void {
  validateMaximumCount(id, 'grid.width', grid.width, MAXIMUM_LOCAL_GRID_AXIS_LENGTH);
  validateMaximumCount(id, 'grid.height', grid.height, MAXIMUM_LOCAL_GRID_AXIS_LENGTH);
}

/**
 * One-row status words of {@link GPUPolygonRasterization}, rewritten on every encoding.
 */
export type GPUPolygonRasterizationStatus = {
  /**
   * One-row flag: 1 when the crossings exceed `crossingCapacity`. The zone raster is then left at
   * `GPU_POLYGON_RASTERIZATION_NO_ZONE` everywhere rather than partially filled; `boundary` is
   * still complete.
   */
  overflow: GraphDataView<'uint32'>;
  /** Optional one-row unclamped crossing count, for sizing `crossingCapacity`. */
  crossingCount?: GraphDataView<'uint32'>;
};

/** Caller-owned outputs of {@link GPUPolygonRasterization}, rewritten on every encoding. */
export type GPUPolygonRasterizationOutput = {
  /**
   * Packed row-major zone raster, `grid.width * grid.height` rows. Each cell holds the smallest
   * feature row whose polygon contains the cell center, or `GPU_POLYGON_RASTERIZATION_NO_ZONE`.
   */
  zones: GraphDataView<'uint32'>;
  /**
   * Optional `grid.width * grid.height` flags, 1 where any polygon edge touches the closed cell
   * (conservatively), otherwise 0. Cells without the flag are entirely inside or outside every
   * polygon, so points in them join exactly like their cell center.
   */
  boundary?: GraphDataView<'uint32'>;
  /** One-row status words. */
  status: GPUPolygonRasterizationStatus;
};

/**
 * Properties for {@link GPUPolygonRasterization}.
 *
 * Per-frame (no recompile): the contents of `parameters` and of every polygon buffer. Topology
 * (needs a new graph): the `grid` size, `intersectionCoordinates`, `crossingCapacity`, every
 * view length, whether `output.boundary` and `output.status.crossingCount` are present, and
 * `spatialContext`.
 */
export type GPUPolygonRasterizationProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'polygon-rasterization'`. */
  id?: string;
  /** Planar by default; longitude/latitude accepts metric 'none' and linear edges. */
  spatialContext?: GPUSpatialContext;
  /** Raster grid: its width and height size the kernels. */
  grid: GPURasterMetadata;
  /**
   * `world` (default) retains existing float32 crossing rounding. `raster-local` interpolates
   * relative to the raster origin to retain the half-cell displacement at projected origins.
   * The raster-local mode accepts at most 2^23 cells on each axis.
   */
  intersectionCoordinates?: 'world' | 'raster-local';
  /**
   * Per-frame raster placement (float32, at least 4 values), for example a `GPUParameterBuffer`
   * filled with `getGPUPolygonRasterizationParameterValues`, which reads the origin, cell size and
   * row direction from the grid.
   */
  parameters: GraphDataView<'float32'>;
  /** Flattened polygon vertices (GeoArrow layout, as `GPUPointInPolygonJoin`). */
  positions: GraphDataView<'float32x2'>;
  /** Feature-to-polygon offsets with `featureCount + 1` entries, first 0. */
  featureOffsets: GraphDataView<'uint32'>;
  /** Polygon-to-ring offsets with a terminal entry. Ring 0 is the shell; others are holes. */
  polygonOffsets: GraphDataView<'uint32'>;
  /** Ring-to-vertex offsets with a terminal entry. Rings close implicitly. */
  ringOffsets: GraphDataView<'uint32'>;
  /**
   * Maximum (edge, raster row) crossings per encoding. A ring crosses each row its interior covers
   * at least twice, so a safe size is about `2 * (rows spanned) * (rings per row)` summed over
   * polygons; read `output.status.crossingCount` to size it. Longitude/latitude grids straddling
   * ±180 can count each edge twice. Compile-time.
   */
  crossingCapacity: number;
  /** Caller-owned outputs. */
  output: GPUPolygonRasterizationOutput;
};

/**
 * Scan-converts polygons into a dense zone-ID raster on the GPU, for raster joins
 * (`GPURasterJoin`) and raster zonal statistics (`GPURasterZonalStatistics`).
 *
 * Semantics:
 * - A cell is covered by a polygon when its center is inside under the even-odd rule over the
 *   polygon's rings (holes subtract; this matches `GPUPairwisePointInPolygon`). Polygons of one
 *   feature are unioned. When features overlap, the smallest feature row wins (`atomicMin`), as in
 *   `GPUPointInPolygonJoin`.
 * - Centers exactly on an edge follow a half-open rule: an edge spans rows with
 *   `min(y0, y1) <= centerY < max(y0, y1)`, and a cell is inside a span when
 *   `leftCrossing <= centerX < rightCrossing`. Two polygons that share an edge therefore never both
 *   claim a cell on it, and no cell between them is lost.
 * - Polygons smaller than a cell cover the cells whose centers they contain, possibly none. Use
 *   the `boundary` flags to find the points they may still contain.
 *
 * Algorithm (compute only, deterministic):
 * 1. One invocation per vertex (edge to the next ring vertex) finds its ring, polygon and feature
 *    by binary search over the offsets, and counts the raster rows whose center line it crosses.
 * 2. An exclusive scan of the counts gives each edge a slot range; edges emit one
 *    `(polygon, row, column)` record per crossed row, where `column` is the first cell whose center
 *    is at or right of the crossing.
 * 3. A stable radix sort orders records by polygon, row and column (one sort when the key fits 32
 *    bits, otherwise two stable passes), and a segmented scan ranks records within each
 *    `(polygon, row)`.
 * 4. Each even-ranked record pairs with the next one into a half-open span of columns, and every
 *    cell of the span takes `atomicMin(zone, featureRow)`.
 * 5. Optionally, one invocation per edge marks every cell the closed edge segment touches.
 *
 * Cost per encoding: O(V log R) for the edge pass (V vertices, R rings), O(C) emission for C
 * crossings, two or so radix sorts over `crossingCapacity` keys, one segmented scan over
 * `crossingCapacity`, and O(covered cells) atomics in the fill, where one invocation fills one
 * span (up to `width` cells). The boundary pass costs O(cells touched by edges + rows spanned).
 * Every sort and scan always runs over the full capacity, so oversizing it costs time.
 *
 * Longitude/latitude contexts use linear edges and per-frame longitude copies shifted by ±360
 * degrees for grids straddling ±180. Prepare crossing or pole rings with
 * `GPULonLatPolygonPreparation` first. Only wrapped input positions are stored.
 *
 * Precision: coordinates and the raster placement are float32. Use raster-local or tile-local coordinates.
 * A non-finite vertex drops its two edges, which can corrupt only the rows of its own polygon.
 */
export class GPUPolygonRasterization implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated coordinate and edge model declaration. */
  readonly spatialContext: GPUSpatialContext;
  /** Validated properties. */
  readonly props: GPUPolygonRasterizationProps;
  /** Number of features, `featureOffsets.length - 1`. */
  readonly featureCount: number;
  /** Number of polygons, `polygonOffsets.length - 1`. */
  readonly polygonCount: number;
  /** Number of rings, `ringOffsets.length - 1`. */
  readonly ringCount: number;
  /** Whether records sort with one combined 32-bit key (otherwise two stable passes). */
  readonly singleSort: boolean;

  private readonly useRasterLocalIntersections: boolean;

  constructor(inputProps: GPUPolygonRasterizationProps) {
    const {id, props} = captureContributorProps(inputProps, 'polygon-rasterization', {
      spatialContext: snapshotConstructionSpatialContext,
      grid: snapshotRasterGrid,
      intersectionCoordinates: true,
      parameters: true,
      positions: true,
      featureOffsets: true,
      polygonOffsets: true,
      ringOffsets: true,
      crossingCapacity: true,
      output: {
        zones: true,
        boundary: true,
        status: (status, contributorId) =>
          captureWritableStatusFields(contributorId, status, ['overflow', 'crossingCount'])
      }
    });
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(this.id, props.spatialContext, {
      coordinateSpaces: ['planar', 'longitude-latitude'],
      metrics: ['none', 'native'],
      edgeModels: GPU_LINEAR_EDGE_MODELS
    });
    this.props = props;
    const {output} = props;
    const cellCount = validateRasterGrid(id, props.grid);
    const {width, height} = props.grid;
    const intersectionCoordinates = props.intersectionCoordinates ?? 'world';
    validateOption(id, 'intersectionCoordinates', intersectionCoordinates, [
      'world',
      'raster-local'
    ]);
    this.useRasterLocalIntersections = intersectionCoordinates === 'raster-local';
    if (this.useRasterLocalIntersections) {
      validatePolygonRasterizationLocalGrid(id, props.grid);
    }
    if (height * (width + 1) > 0xffffffff) {
      throw new Error(`${id} height * (width + 1) must fit in uint32`);
    }
    validateRasterParameters(id, props.parameters, GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH);
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    if (props.positions.length < 1) {
      throw new Error(`${id} positions must not be empty`);
    }
    for (const [name, view] of [
      ['featureOffsets', props.featureOffsets],
      ['polygonOffsets', props.polygonOffsets],
      ['ringOffsets', props.ringOffsets]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      if (view.length < 2) {
        throw new Error(`${id} ${name} requires at least one range and a terminal entry`);
      }
    }
    this.featureCount = props.featureOffsets.length - 1;
    this.polygonCount = props.polygonOffsets.length - 1;
    this.ringCount = props.ringOffsets.length - 1;
    if (this.featureCount >= GPU_POLYGON_RASTERIZATION_NO_ZONE) {
      throw new Error(`${id} feature count must be below the no-zone sentinel`);
    }
    if (
      !Number.isSafeInteger(props.crossingCapacity) ||
      props.crossingCapacity < 2 ||
      props.crossingCapacity >= 0xffffffff
    ) {
      throw new Error(`${id} crossingCapacity must be an integer of at least 2`);
    }
    for (const [name, view, length] of [
      ['zones', output.zones, cellCount],
      ['boundary', output.boundary, cellCount],
      ['status.overflow', output.status.overflow, 1],
      ['status.crossingCount', output.status.crossingCount, 1]
    ] as const) {
      if (!view) {
        continue;
      }
      validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
      if (view.length !== length) {
        throw new Error(`${id} output.${name} must contain ${length} uint32 rows`);
      }
    }
    validateRasterWritableDispatches(
      id,
      getRasterPreflightOutputViews(props),
      getRasterPreflightOutputViews(output),
      [
        {
          inputs: [],
          outputs: getRasterPreflightOutputViews({zones: output.zones, boundary: output.boundary})
        },
        {inputs: [], outputs: getRasterPreflightOutputViews(output.status)},
        // Public inputs may remain bound read-only when a caller result is writable.
        ...getRasterPreflightOutputViews(output).map(view => ({
          inputs: getRasterPreflightOutputViews(props),
          outputs: [view]
        }))
      ]
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      [output.zones, output.boundary, output.status.overflow, output.status.crossingCount],
      [
        props.parameters,
        props.positions,
        props.featureOffsets,
        props.polygonOffsets,
        props.ringOffsets
      ]
    );
    this.singleSort =
      getSortKeyBits(this.polygonCount) + getSortKeyBits(cellCount + height - 1) <= 32;
  }

  /** Returns reset, edge, scan, emit, sort, rank, fill, and optional boundary nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    validateRasterStorageBindings(
      graph,
      this.id,
      [
        storageProps.parameters,
        storageProps.positions,
        storageProps.featureOffsets,
        storageProps.polygonOffsets,
        storageProps.ringOffsets,
        ...getRasterPreflightOutputViews(storageProps.output)
      ],
      {
        'crossing and sort planes': storageProps.crossingCapacity * 4,
        'edge planes':
          storageProps.positions.length *
          (this.spatialContext.coordinateSpace === 'longitude-latitude' ? 3 : 1) *
          4,
        'crossing total': 4
      }
    );

    const {id, props, polygonCount, ringCount, featureCount, singleSort} = this;
    const {parameters: extent, positions: polygonPositions, output} = props;
    const {zones, boundary} = output;
    const {overflow, crossingCount} = output.status;
    const {width, height} = props.grid;
    validateGraphViewsBelongToGraph(id, graph, [
      extent,
      polygonPositions,
      props.featureOffsets,
      props.polygonOffsets,
      props.ringOffsets,
      zones,
      boundary,
      overflow,
      crossingCount
    ]);
    const vertexCount = polygonPositions.length;
    const longitudeLatitude = this.spatialContext.coordinateSpace === 'longitude-latitude';
    const edgeCount = longitudeLatitude ? vertexCount * 3 : vertexCount;
    const vertexIndex = longitudeLatitude ? `index % ${vertexCount}u` : 'index';
    const longitudeShiftSource = longitudeLatitude
      ? `let longitudeShift = f32(i32(index / ${vertexCount}u) - 1) * 360.0;`
      : '';
    const shiftedPosition = (vertex: string) =>
      longitudeLatitude
        ? `loadPosition(${vertex}) + vec2<f32>(longitudeShift, 0.0)`
        : `loadPosition(${vertex})`;
    const capacity = props.crossingCapacity;
    const cellCount = width * height;
    const rowStride = width + 1;
    // Largest valid row-column key is height * (width + 1) - 1; the next value marks unused slots.
    const rowColumnLimit = height * rowStride;
    const rowColumnBits = getSortKeyBits(rowColumnLimit - 1);
    const declarations = `const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const ROW_STRIDE: u32 = ${rowStride}u;
const CAPACITY: u32 = ${capacity}u;
const POLYGON_COUNT: u32 = ${polygonCount}u;
const SINGLE_SORT: bool = ${singleSort};
// Only the single-sort key packs polygons above the row-column bits.
const ROW_COLUMN_BITS: u32 = ${singleSort ? rowColumnBits : 0}u;
const ROW_COLUMN_LIMIT: u32 = ${rowColumnLimit}u;`;
    const nodes: GPUCommandNode<Parameters>[] = [];

    // Records: `primary` / `secondary` are the first sort's keys and values. With one sort the
    // key is `polygon << ROW_COLUMN_BITS | rowColumn` and the value is `rowColumn`; with two sorts
    // the first sort orders `rowColumn` keys carrying `polygon` values.
    const primary = createTransientView(graph, `${id}-primary`, 'uint32', capacity);
    const secondary = createTransientView(graph, `${id}-secondary`, 'uint32', capacity);
    const invalidPrimary = `${singleSort ? polygonCount * 2 ** rowColumnBits : rowColumnLimit}u`;
    const invalidSecondary = singleSort ? '0u' : `${polygonCount}u`;
    const resetBindings: WGSLKernelBinding[] = [
      {name: 'zonesOut', view: zones, type: 'u32', access: 'read_write'},
      {name: 'primary', view: primary, type: 'u32', access: 'read_write'},
      {name: 'secondary', view: secondary, type: 'u32', access: 'read_write'}
    ];
    if (boundary) {
      resetBindings.push({name: 'boundaryOut', view: boundary, type: 'u32', access: 'read_write'});
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-reset`,
        operation: OPERATION,
        variant: 'reset',
        bindings: resetBindings,
        invocationCount: Math.max(cellCount, capacity),
        declarations: `const CELL_COUNT: u32 = ${cellCount}u;
const CAPACITY: u32 = ${capacity}u;`,
        body: `if (index < CELL_COUNT) {
    zonesOut[zonesOutOffset + index] = ${GPU_POLYGON_RASTERIZATION_NO_ZONE}u;
    ${boundary ? 'boundaryOut[boundaryOutOffset + index] = 0u;' : ''}
  }
  if (index < CAPACITY) {
    primary[primaryOffset + index] = ${invalidPrimary};
    secondary[secondaryOffset + index] = ${invalidSecondary};
  }`
      })
    );

    // 1. Per edge: ring, next vertex, polygon, and crossed row count.
    const edgeCounts = createTransientView(graph, `${id}-edge-counts`, 'uint32', edgeCount);
    const edgeNext = createTransientView(graph, `${id}-edge-next`, 'uint32', edgeCount);
    const edgePolygons = createTransientView(graph, `${id}-edge-polygons`, 'uint32', edgeCount);
    const rowRangeSource = `${POLYGON_RASTER_EXTENT_WGSL}
fn getRowThreshold(y: f32, rasterExtent: RasterExtent) -> u32 {
  // Smallest row whose center line is at or above y.
  let row = ceil((y - rasterExtent.origin.y) / rasterExtent.cellSize.y - 0.5);
  return u32(clamp(row, 0.0, f32(HEIGHT)));
}
fn loadPosition(vertex: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
fn isFinitePosition(position: vec2<f32>) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}`;
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-edges`,
        operation: OPERATION,
        variant: longitudeLatitude ? 'edges-longitude-latitude' : 'edges',
        bindings: [
          {name: 'positions', view: polygonPositions, type: 'f32', access: 'read'},
          {name: 'ringOffsets', view: props.ringOffsets, type: 'u32', access: 'read'},
          {name: 'polygonOffsets', view: props.polygonOffsets, type: 'u32', access: 'read'},
          {name: 'featureOffsets', view: props.featureOffsets, type: 'u32', access: 'read'},
          {name: 'extent', view: extent, type: 'f32', access: 'read'},
          {name: 'edgeCounts', view: edgeCounts, type: 'u32', access: 'read_write'},
          {name: 'edgeNext', view: edgeNext, type: 'u32', access: 'read_write'},
          {name: 'edgePolygons', view: edgePolygons, type: 'u32', access: 'read_write'}
        ],
        invocationCount: edgeCount,
        declarations: `${declarations}
${rowRangeSource}
${getOffsetRangeSearchSource('findRing', 'ringOffsets', ringCount)}
${getOffsetRangeSearchSource('findPolygon', 'polygonOffsets', polygonCount)}
${getOffsetRangeSearchSource('findFeature', 'featureOffsets', featureCount)}`,
        body: `var next = ${NO_EDGE};
  var polygon = ${NO_EDGE};
  var count = 0u;
  ${longitudeShiftSource}
  let ring = findRing(${vertexIndex});
  if (ring != ${NO_EDGE}) {
    polygon = findPolygon(ring);
  }
  if (polygon != ${NO_EDGE} && findFeature(polygon) != ${NO_EDGE}) {
    let ringStart = ringOffsets[ringOffsetsOffset + ring];
    let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
    next = select(${vertexIndex} + 1u, ringStart, ${vertexIndex} + 1u >= ringEnd);
    let start = ${shiftedPosition(vertexIndex)};
    let end = ${shiftedPosition('next')};
    let rasterExtent = getRasterExtent();
    if (rasterExtent.valid && isFinitePosition(start) && isFinitePosition(end)) {
      let low = getRowThreshold(min(start.y, end.y), rasterExtent);
      let high = getRowThreshold(max(start.y, end.y), rasterExtent);
      count = high - min(low, high);
      ${
        longitudeLatitude
          ? `// Select longitude strips, retaining off-grid crossings to preserve even-odd parity.
      let gridMaximumX = rasterExtent.origin.x + f32(WIDTH) * rasterExtent.cellSize.x;
      if (gridMaximumX <= longitudeShift - 180.0 || rasterExtent.origin.x >= longitudeShift + 180.0) {
        count = 0u;
        next = ${NO_EDGE};
      }`
          : ''
      }
    } else {
      next = ${NO_EDGE};
    }
  } else {
    polygon = ${NO_EDGE};
  }
  edgeCounts[edgeCountsOffset + index] = count;
  edgeNext[edgeNextOffset + index] = next;
  edgePolygons[edgePolygonsOffset + index] = polygon;`
      })
    );

    // 2. Slot ranges, total, overflow, and emission.
    const edgeOffsets = createTransientView(graph, `${id}-edge-offsets`, 'uint32', edgeCount);
    nodes.push(
      ...new GPUScan({
        id: `${id}-edge-scan`,
        input: edgeCounts,
        output: edgeOffsets,
        mode: 'exclusive'
      }).getCommandNodes(graph)
    );
    const total = createTransientView(graph, `${id}-total`, 'uint32', 1);
    const totalBindings: WGSLKernelBinding[] = [
      {name: 'total', view: total, type: 'u32', access: 'read'},
      {name: 'overflowOut', view: overflow, type: 'u32', access: 'read_write'}
    ];
    if (crossingCount) {
      totalBindings.push({
        name: 'crossingCountOut',
        view: crossingCount,
        type: 'u32',
        access: 'read_write'
      });
    }
    nodes.push(
      ...createSaturatedScanTotalNodes<Parameters>(graph, {
        id: id,
        operation: OPERATION,
        counts: edgeCounts,
        offsets: edgeOffsets,
        rowCount: edgeCount,
        total: total
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        variant: 'publish',
        bindings: totalBindings,
        invocationCount: 1,
        declarations: `const LAST_EDGE: u32 = ${vertexCount - 1}u;
const CAPACITY: u32 = ${capacity}u;`,
        body: `let crossings = total[totalOffset];
  overflowOut[overflowOutOffset] = select(0u, 1u, crossings > CAPACITY);
  ${crossingCount ? 'crossingCountOut[crossingCountOutOffset] = crossings;' : ''}`
      })
    );
    const localIntersections = this.useRasterLocalIntersections;
    const localEdgeSource = localIntersections
      ? /* wgsl */ `
  let lowerOffset = lower - rasterExtent.origin;
  let edgeDelta = upper - lower;`
      : '';
    const intersectionSource = localIntersections
      ? /* wgsl */ `
    let centerOffsetY = (f32(row) + 0.5) * rasterExtent.cellSize.y;
    let t = clamp((centerOffsetY - lowerOffset.y) / edgeDelta.y, 0.0, 1.0);
    let crossingOffsetX = lowerOffset.x + edgeDelta.x * t;
    let column = u32(clamp(ceil(crossingOffsetX / rasterExtent.cellSize.x - 0.5), 0.0, f32(WIDTH)));`
      : /* wgsl */ `
    let centerY = rasterExtent.origin.y + (f32(row) + 0.5) * rasterExtent.cellSize.y;
    let t = clamp((centerY - lower.y) / (upper.y - lower.y), 0.0, 1.0);
    // The cell size is positive. Preserve the rounded world crossing before subtracting origin.
    let signMask = bitcast<u32>(rasterExtent.cellSize.x) & 0x80000000u;
    let crossingX = bitcast<f32>(bitcast<u32>(lower.x + (upper.x - lower.x) * t) ^ signMask);
    let column = u32(clamp(ceil((crossingX - rasterExtent.origin.x) / rasterExtent.cellSize.x - 0.5), 0.0, f32(WIDTH)));`;
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-emit`,
        operation: OPERATION,
        variant: `emit${longitudeLatitude ? '-longitude-latitude' : ''}${localIntersections ? '-raster-local' : ''}`,
        bindings: [
          {name: 'positions', view: polygonPositions, type: 'f32', access: 'read'},
          {name: 'extent', view: extent, type: 'f32', access: 'read'},
          {name: 'total', view: total, type: 'u32', access: 'read'},
          {name: 'edgeNext', view: edgeNext, type: 'u32', access: 'read'},
          {name: 'edgePolygons', view: edgePolygons, type: 'u32', access: 'read'},
          {name: 'edgeOffsets', view: edgeOffsets, type: 'u32', access: 'read'},
          {name: 'primary', view: primary, type: 'u32', access: 'read_write'},
          {name: 'secondary', view: secondary, type: 'u32', access: 'read_write'}
        ],
        invocationCount: edgeCount,
        declarations: `${declarations}
${rowRangeSource}`,
        body: `// The uint32 edge scan may have wrapped. Never write any slots on overflow.
  if (total[totalOffset] > CAPACITY) {
    return;
  }
  let next = edgeNext[edgeNextOffset + index];
  if (next == ${NO_EDGE}) {
    return;
  }
  let polygon = edgePolygons[edgePolygonsOffset + index];
  let rasterExtent = getRasterExtent();
  ${longitudeShiftSource}
  let first = ${shiftedPosition(vertexIndex)};
  let second = ${shiftedPosition('next')};
  // Orient bottom to top so both traversal directions compute bitwise identical crossings.
  let lower = select(second, first, first.y < second.y);
  let upper = select(first, second, first.y < second.y);
  let firstRow = getRowThreshold(lower.y, rasterExtent);
  // Recompute the span length here so the saturated total fits in the eight storage bindings.
  let count = getRowThreshold(upper.y, rasterExtent) - firstRow;${localEdgeSource}
  let base = edgeOffsets[edgeOffsetsOffset + index];
  for (var step = 0u; step < count; step++) {
    let slot = base + step;
    if (slot >= CAPACITY) {
      break;
    }
    let row = firstRow + step;
    // First column whose center is at or right of the crossing.${intersectionSource}
    let rowColumn = row * ROW_STRIDE + column;
    if (SINGLE_SORT) {
      primary[primaryOffset + slot] = (polygon << ROW_COLUMN_BITS) | rowColumn;
      secondary[secondaryOffset + slot] = rowColumn;
    } else {
      primary[primaryOffset + slot] = rowColumn;
      secondary[secondaryOffset + slot] = polygon;
    }
  }`
      })
    );

    // 3. Sort records by (polygon, row, column) and rank them within each (polygon, row).
    const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', capacity);
    const sortedValues = createTransientView(graph, `${id}-sorted-values`, 'uint32', capacity);
    let recordKeys: GraphDataView<'uint32'>;
    let recordRowColumns: GraphDataView<'uint32'>;
    if (singleSort) {
      nodes.push(
        ...new GPUSort({
          id: `${id}-sort`,
          keys: primary,
          values: secondary,
          outputKeys: sortedKeys,
          outputValues: sortedValues,
          keyBits: getSortKeyBits(polygonCount) + rowColumnBits
        }).getCommandNodes(graph)
      );
      recordKeys = sortedKeys;
      recordRowColumns = sortedValues;
    } else {
      const polygonKeys = createTransientView(graph, `${id}-polygon-keys`, 'uint32', capacity);
      const rowColumns = createTransientView(graph, `${id}-row-columns`, 'uint32', capacity);
      nodes.push(
        ...new GPUSort({
          id: `${id}-sort-row-column`,
          keys: primary,
          values: secondary,
          outputKeys: sortedKeys,
          outputValues: sortedValues,
          keyBits: getSortKeyBits(rowColumnLimit)
        }).getCommandNodes(graph),
        // Stable: equal polygons keep their row-column order.
        ...new GPUSort({
          id: `${id}-sort-polygon`,
          keys: sortedValues,
          values: sortedKeys,
          outputKeys: polygonKeys,
          outputValues: rowColumns,
          keyBits: getSortKeyBits(polygonCount)
        }).getCommandNodes(graph)
      );
      recordKeys = polygonKeys;
      recordRowColumns = rowColumns;
    }
    // Record i is valid when its polygon is below POLYGON_COUNT; its segment is (polygon, row).
    const recordSource = `fn getRecordPolygon(record: u32) -> u32 {
  let key = recordKeys[recordKeysOffset + record];
  return select(key, key >> ROW_COLUMN_BITS, SINGLE_SORT);
}
fn getRecordRowColumn(record: u32) -> u32 {
  return recordRowColumns[recordRowColumnsOffset + record];
}`;
    const segmentFlags = createTransientView(graph, `${id}-segment-flags`, 'uint32', capacity);
    const ones = createTransientView(graph, `${id}-ones`, 'uint32', capacity);
    const ranks = createTransientView(graph, `${id}-ranks`, 'uint32', capacity);
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-segments`,
        operation: OPERATION,
        variant: 'segments',
        bindings: [
          {name: 'recordKeys', view: recordKeys, type: 'u32', access: 'read'},
          {name: 'recordRowColumns', view: recordRowColumns, type: 'u32', access: 'read'},
          {name: 'segmentFlags', view: segmentFlags, type: 'u32', access: 'read_write'},
          {name: 'ones', view: ones, type: 'u32', access: 'read_write'}
        ],
        invocationCount: capacity,
        declarations: `${declarations}
${recordSource}`,
        body: `var isHead = index == 0u;
  if (!isHead) {
    isHead = getRecordPolygon(index) != getRecordPolygon(index - 1u) ||
      getRecordRowColumn(index) / ROW_STRIDE != getRecordRowColumn(index - 1u) / ROW_STRIDE;
  }
  segmentFlags[segmentFlagsOffset + index] = select(0u, 1u, isHead);
  ones[onesOffset + index] = 1u;`
      })
    );
    nodes.push(
      ...new GPUScan({
        id: `${id}-rank-scan`,
        input: ones,
        output: ranks,
        mode: 'exclusive',
        segmentFlags
      }).getCommandNodes(graph)
    );

    // 4. Fill spans between even-ranked crossings and their successors.
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-fill`,
        operation: OPERATION,
        variant: 'fill',
        bindings: [
          {name: 'recordKeys', view: recordKeys, type: 'u32', access: 'read'},
          {name: 'recordRowColumns', view: recordRowColumns, type: 'u32', access: 'read'},
          {name: 'ranks', view: ranks, type: 'u32', access: 'read'},
          {name: 'featureOffsets', view: props.featureOffsets, type: 'u32', access: 'read'},
          {name: 'total', view: total, type: 'u32', access: 'read'},
          {name: 'extent', view: extent, type: 'f32', access: 'read'},
          {name: 'zonesOut', view: zones, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: capacity - 1,
        declarations: `${declarations}
${POLYGON_RASTER_EXTENT_WGSL}
${recordSource}
${getOffsetRangeSearchSource('findFeature', 'featureOffsets', featureCount)}`,
        body: `if (total[totalOffset] > CAPACITY || (ranks[ranksOffset + index] & 1u) != 0u) {
    return;
  }
  let polygon = getRecordPolygon(index);
  if (polygon >= POLYGON_COUNT || getRecordPolygon(index + 1u) != polygon) {
    return;
  }
  let start = getRecordRowColumn(index);
  let end = getRecordRowColumn(index + 1u);
  let row = start / ROW_STRIDE;
  if (end / ROW_STRIDE != row) {
    return;
  }
  let feature = findFeature(polygon);
  let rowBase = getStoredRow(row, getRasterExtent()) * WIDTH;
  for (var column = start % ROW_STRIDE; column < end % ROW_STRIDE; column++) {
    atomicMin(&zonesOut[zonesOutOffset + rowBase + column], feature);
  }`
      })
    );

    // 5. Conservative boundary cells: every cell the closed edge segment touches.
    if (boundary) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-boundary`,
          operation: OPERATION,
          variant: longitudeLatitude ? 'boundary-longitude-latitude' : 'boundary',
          bindings: [
            {name: 'positions', view: polygonPositions, type: 'f32', access: 'read'},
            {name: 'extent', view: extent, type: 'f32', access: 'read'},
            {name: 'edgeNext', view: edgeNext, type: 'u32', access: 'read'},
            {name: 'boundaryOut', view: boundary, type: 'atomic<u32>', access: 'read_write'}
          ],
          invocationCount: edgeCount,
          declarations: `${declarations}
${POLYGON_RASTER_EXTENT_WGSL}
// Cell padding that keeps the marking conservative under float32 rounding: a fixed part plus
// about 8 ulps of the largest magnitude involved, in cell units.
const BASE_PADDING: f32 = 1e-3;
const RELATIVE_PADDING: f32 = 1e-6;
fn loadPosition(vertex: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
fn clampCell(value: f32, limit: u32) -> i32 {
  return i32(clamp(floor(value), -1.0, f32(limit)));
}`,
          body: `let next = edgeNext[edgeNextOffset + index];
  if (next == ${NO_EDGE}) {
    return;
  }
  let rasterExtent = getRasterExtent();
  ${longitudeShiftSource}
  let startPosition = ${shiftedPosition(vertexIndex)};
  let endPosition = ${shiftedPosition('next')};
  // Edge in cell units.
  let start = (startPosition - rasterExtent.origin) / rasterExtent.cellSize;
  let end = (endPosition - rasterExtent.origin) / rasterExtent.cellSize;
  let magnitude = (max(abs(startPosition), abs(endPosition)) + abs(rasterExtent.origin)) / rasterExtent.cellSize;
  let padding = BASE_PADDING + RELATIVE_PADDING * max(magnitude.x, magnitude.y);
  let lower = select(end, start, start.y < end.y);
  let upper = select(start, end, start.y < end.y);
  let firstRow = max(clampCell(lower.y - padding, HEIGHT), 0);
  let lastRow = min(clampCell(upper.y + padding, HEIGHT), i32(HEIGHT) - 1);
  for (var row = firstRow; row <= lastRow; row++) {
    // x extent of the segment inside the padded row slab.
    var slabX = vec2<f32>(lower.x, upper.x);
    let deltaY = upper.y - lower.y;
    if (deltaY > 0.0) {
      let t0 = clamp((f32(row) - padding - lower.y) / deltaY, 0.0, 1.0);
      let t1 = clamp((f32(row + 1) + padding - lower.y) / deltaY, 0.0, 1.0);
      slabX = vec2<f32>(lower.x + (upper.x - lower.x) * t0, lower.x + (upper.x - lower.x) * t1);
    }
    let firstColumn = max(clampCell(min(slabX.x, slabX.y) - padding, WIDTH), 0);
    let lastColumn = min(clampCell(max(slabX.x, slabX.y) + padding, WIDTH), i32(WIDTH) - 1);
    for (var column = firstColumn; column <= lastColumn; column++) {
      atomicStore(&boundaryOut[boundaryOutOffset + getStoredRow(u32(row), rasterExtent) * WIDTH + u32(column)], 1u);
    }
  }`
        })
      );
    }
    return nodes;
  }
}
