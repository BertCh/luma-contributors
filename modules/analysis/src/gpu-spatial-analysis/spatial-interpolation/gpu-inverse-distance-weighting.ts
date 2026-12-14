// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

import {snapshotInterpolationConstructionProps} from './interpolation-construction-snapshot';

import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';

import {
  getStorageTopKAccessors,
  createStorageTopKNode
} from '../../analysis-core/kernels/storage-backed-top-k';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {ANALYSIS_GRID_COORDINATE_WGSL} from '../../analysis-core/kernels/analysis-grid';
import {GPUGridIndex} from '@luma.gl/graph/gpu-geospatial';
import {
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  getGPUGridIndexMaximumCellCount,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRectangleScanWGSL,
  getRingScanWGSL,
  getWrappedRectangleScanWGSL
} from './grid-neighbor-scan';
import {createGridCellRowOrderNodes} from '../shared/grid-cell-row-order';
import {validateRasterGrid} from '../../raster-analysis/raster-band-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_INVERSE_DISTANCE_WEIGHTING_PARAMETER_LENGTH,
  getGPUInverseDistanceWeightingParameterValues,
  type GPUInverseDistanceWeightingSettings
} from './spatial-interpolation-parameters';
import {
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL,
  IS_NAN_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import type {GPUSpatialContext} from '../../analysis-core/contracts/index';
import {
  getSeparationWGSL,
  resolveInterpolationSeparation,
  type InterpolationSeparation
} from './separation-wgsl';

const OPERATION = 'GPUInverseDistanceWeighting';
/** Private lists above this size create excessive per-invocation register pressure. */
const PRIVATE_NEIGHBOR_CAPACITY = 64;
/** Per-frame k is float32, which represents every integer through 2^24 exactly. */
const MAXIMUM_NEIGHBOR_CAPACITY = 0x1000000;
/** Raster, tile and grid-index dimensions are WGSL uint32 values. */
const MAXIMUM_DISPATCH_ROWS = 0xffffffff;
/** Bounds and sphere radii are emitted as WGSL f32 constants. */
const MAXIMUM_SHADER_FLOAT = 3.4028234663852886e38;
/** A positive radius must remain nonzero when represented as f32. */
const MINIMUM_SHADER_POSITIVE_FLOAT = 1.401298464324817e-45;
/** Upper bound for the fixed grid-index and radix-sort build passes. */
const INDEX_COMMAND_NODE_ALLOWANCE = 1024;

/** Caller-owned row-major raster outputs of {@link GPUInverseDistanceWeighting}. */
export type GPUInverseDistanceWeightingOutput = {
  /**
   * Interpolated value per output cell, at least `grid.width * grid.height` float32 rows, row
   * `y * grid.width + x` in the grid's row order (row 0 is the grid's first row: the top row of a
   * north-up grid, `minY` when rows advance north). Nodata cells (no exact hit and fewer than `max(minimumNeighborCount, 1)` contributing
   * samples) are NaN, which `GPUTerrainContours` and `GPURasterContours` treat as invalid.
   */
  values: GraphDataView<'float32'>;
  /** Optional number of contributing samples per cell (after the `k` limit), uint32 rows. */
  counts?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPUInverseDistanceWeighting}.
 *
 * Per-frame (no recompile): the contents of `parameters` (search radius, power, neighbor limit,
 * minimum neighbor count) and of every input buffer. Topology (needs a new graph): the `grid`
 * size, sample count, `indexGridSize`, `indexBounds`, `maximumNeighborCount`, and
 * whether `mask` and `output.counts` are present.
 */
export type GPUInverseDistanceWeightingProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'inverse-distance-weighting'`. */
  id?: string;
  /**
   * Coordinate space and metric of `positions`. Omitted means native planar coordinates
   * (Euclidean distances; the search radius is in position units).
   *
   * `{coordinateSpace: 'longitude-latitude', metric: 'great-circle'}` uses haversine distances on
   * a sphere (`sphereRadius`, else the IUGG mean Earth radius): positions are absolute
   * `[longitude, latitude]` degrees, the grid index and output grid stay in degrees, and the
   * search radius is in meters (kilometers with `units: 'kilometers'`). Neighbors and radius tests
   * use the haversine term; f32 absolute lon/lat limits accuracy to about 1 m at Earth scale. The
   * query box is conservative and defaults to clipping at the antimeridian (opt into wrapping with `longitudeSearch: 'wrapped'`), and the nearest-k limit scans
   * the whole box (no early stop). Other longitude/latitude metrics throw.
   */
  spatialContext?: GPUSpatialContext;
  /**
   * Great-circle candidate search: default 'clipped'; 'wrapped' includes both seam sides and
   * polar caps and requires index-bound longitudes within [-180, 180]. Ignored for planar input.
   */
  longitudeSearch?: 'clipped' | 'wrapped';
  /** Packed sample positions in the same units as the grid and search radius. */
  positions: GraphDataView<'float32x2'>;
  /** Packed float32 sample values. NaN values are skipped. */
  values: GraphDataView<'float32'>;
  /** Optional packed `uint32` sample mask; zero skips the sample. */
  mask?: GraphDataView<'uint32'>;
  /** Per-frame float32 view of at least 9 values written with `getGPUInverseDistanceWeightingParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /**
   * Output raster grid: axis-aligned, its width and height size the kernels, and its cell centers
   * are sampled. Pack the matching placement with `getGPUInverseDistanceWeightingParameterValues`.
   */
  grid: GPURasterMetadata;
  /**
   * Dimensions `[columns, rows]` of the internal `GPUGridIndex` over the samples. Aim for a few
   * samples per index cell: the in-cell sort is quadratic in the cell population. At most
   * {@link getGPUGridIndexMaximumCellCount} cells (2^25 - 1 on a default device).
   */
  indexGridSize: readonly [number, number];
  /**
   * Inclusive sample domain `[minX, minY, maxX, maxY]` of the internal grid index. Samples outside
   * it, or with non-finite positions, are ignored.
   */
  indexBounds: readonly [number, number, number, number];
  /**
   * Compile-time capacity of the per-frame nearest-neighbor limit `k`, at most 2^24. Capacities
   * above 64 use storage-backed selection in batches sized to the device binding limit. Zero (default)
   * compiles the radius-only kernel and ignores the per-frame `neighborCount`.
   */
  maximumNeighborCount?: number;
  /**
   * Optional output cells per gather dispatch. Tiles keep global cell indices, so results do not
   * depend on the tile size.
   */
  invocationTileSize?: number;
  /** Caller-owned raster outputs. */
  output: GPUInverseDistanceWeightingOutput;
};

/**
 * Interpolates scattered samples onto a raster with inverse distance weighting, `w = 1 / d^p`
 * (Shepard 1968), or with the optional `'modified-shepard'` taper `w = ((R - d)+ / (R d))^p`
 * (Franke and Nielson 1980), where `R` is the search radius. The taper removes the hard-radius
 * discontinuity: a sample's weight falls to zero at `R` instead of jumping when it enters or
 * leaves the neighborhood. It needs a finite radius, and a sample exactly at `R` has weight zero.
 *
 * Choosing parameters: `power` 2 is the conventional default, higher powers give flatter plateaus
 * around samples and sharper local peaks, and none is validated against your data; compare
 * candidates with leave-one-out error on a CPU subset or use `GPUKriging` cross-validation.
 * `minimumNeighborCount` defaults to 1, so a single distant sample inside the radius paints a
 * constant plateau equal to its value; raise it (3 or more) to turn sparse cells into nodata.
 * Positions are planar (see `spatialContext`), and distances are computed from offsets relative
 * to the grid's minimum corner so large absolute coordinates (UTM northings) do not quantize them.
 *
 *
 * Gather form, one invocation per output cell, so no atomics touch values. Every encoding rebuilds
 * a `GPUGridIndex` over the samples, sorts the sample IDs inside each index cell ascending (the
 * index leaves in-cell order unspecified), and then visits the index rows overlapping the search
 * square in a fixed order: index row, index column, ascending sample row. Samples with
 * `d^2 <= radius^2` contribute. With a per-frame `k > 0`, the `k` nearest contributors are kept by
 * `(d^2, row)`, so equal distances keep the smallest row, and their weights are summed in that
 * order. An exact hit (`d^2 == 0`) returns that sample's value; several exact hits return the one
 * with the smallest row. With `k > 0` the cell walks index cells in rings around its own cell and
 * stops once the `k`-th nearest is closer than the visited block's border, so an unbounded radius
 * costs `O(k)` candidates per cell instead of every sample; the kept set is the same because the
 * `(d^2, row)` order is total. Weights are accumulated in log space with a running maximum
 * (`exp2(log2 w - max)`), so tiny distances and large powers do not overflow f32.
 *
 * Output cell `(x, y)` samples its center `gridStart + (x + 0.5, y + 0.5) * cellSize`, where
 * `gridStart` is the outer corner of cell (0, 0) and `cellSize` is signed, so output rows follow
 * the grid's row order (row 0 at the top of a north-up grid, at `minY` when rows advance north).
 * Nodata is NaN. Results are deterministic for a given device; they match a float64
 * CPU oracle to f32 rounding, not bitwise.
 */
export class GPUInverseDistanceWeighting implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUInverseDistanceWeightingProps;
  /** `grid.width * grid.height`. */
  readonly cellCount: number;
  /** Resolved spatial context; native planar when none was given. */
  readonly spatialContext: GPUSpatialContext;
  private readonly separation: InterpolationSeparation;
  /** Compile-time nearest-neighbor capacity. */
  readonly maximumNeighborCount: number;
  /** Upper bound including grid construction and optional gather tiles. */
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUInverseDistanceWeightingProps) {
    this.id = props.id ?? 'inverse-distance-weighting';
    this.props = props = snapshotInterpolationConstructionProps(
      props,
      [
        'grid',
        'id',
        'indexBounds',
        'indexGridSize',
        'invocationTileSize',
        'mask',
        'maximumNeighborCount',
        'output',
        'parameters',
        'positions',
        'spatialContext',
        'longitudeSearch',
        'values'
      ],
      ['values', 'counts']
    );
    const {id} = this;
    validateRequirement(
      id,
      props.longitudeSearch === undefined ||
        props.longitudeSearch === 'clipped' ||
        props.longitudeSearch === 'wrapped',
      'longitudeSearch must be clipped or wrapped'
    );
    this.separation = resolveInterpolationSeparation(
      id,
      props.spatialContext,
      props.longitudeSearch
    );
    this.spatialContext = this.separation.context;
    if (this.separation.geographic) {
      validateFiniteNumber(
        id,
        'spatialContext.sphereRadius',
        this.separation.sphereRadius,
        MINIMUM_SHADER_POSITIVE_FLOAT,
        MAXIMUM_SHADER_FLOAT
      );
    }
    this.cellCount = validateRasterGrid(id, props.grid);
    validateRequirement(
      id,
      !(props.grid.affine[1] !== 0 || props.grid.affine[3] !== 0),
      `needs an axis-aligned grid`
    );
    for (const [name, size] of [
      ['indexGridSize[0]', props.indexGridSize[0]],
      ['indexGridSize[1]', props.indexGridSize[1]]
    ] as const) {
      validateCapacity(id, name, size, 1, MAXIMUM_DISPATCH_ROWS);
    }
    props.indexBounds.forEach((value, index) =>
      validateFiniteNumber(
        id,
        `indexBounds[${index}]`,
        value,
        -MAXIMUM_SHADER_FLOAT,
        MAXIMUM_SHADER_FLOAT
      )
    );
    const [minX, minY, maxX, maxY] = props.indexBounds;
    validateRequirement(
      id,
      !this.separation.wrappedLongitude || (minX >= -180 && maxX <= 180),
      'longitudeSearch wrapped needs indexBounds longitudes in [-180, 180]'
    );
    validateRequirement(
      id,
      !(
        props.indexBounds.length !== 4 ||
        !props.indexBounds.every(Number.isFinite) ||
        minX > maxX ||
        minY > maxY
      ),
      `indexBounds must be finite and ordered`
    );
    this.maximumNeighborCount = props.maximumNeighborCount ?? 0;
    validateCapacity(
      id,
      'maximumNeighborCount',
      this.maximumNeighborCount,
      0,
      MAXIMUM_NEIGHBOR_CAPACITY
    );
    validateMaximumCount(id, 'grid cells', this.cellCount, MAXIMUM_DISPATCH_ROWS);
    if (props.invocationTileSize !== undefined) {
      validateCapacity(
        id,
        'invocationTileSize',
        props.invocationTileSize,
        1,
        MAXIMUM_DISPATCH_ROWS
      );
    }
    const scratchStride =
      this.maximumNeighborCount > PRIVATE_NEIGHBOR_CAPACITY ? 2 + this.maximumNeighborCount * 2 : 2;
    const scratchRows = Math.max(
      1,
      Math.floor(
        ((props.output.values.buffer.graph as GPUCommandGraph).device.limits
          .maxStorageBufferBindingSize /
          4 -
          1) /
          scratchStride
      )
    );
    this.estimatedCommandNodeCount =
      INDEX_COMMAND_NODE_ALLOWANCE +
      3 *
        Math.ceil(
          this.cellCount / Math.min(props.invocationTileSize ?? this.cellCount, scratchRows)
        ) +
      1;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    validateSinglePackedView(props.values, ['float32'], `${id} values`);
    const sampleCount = props.values.length;
    validateRequirement(id, !(sampleCount < 1), `needs at least one sample`);
    validateRequirement(
      id,
      !(props.positions.length !== sampleCount),
      `positions length must equal values length`
    );
    if (props.mask) {
      validateSinglePackedView(props.mask, ['uint32'], `${id} mask`);
      validateRequirement(
        id,
        !(props.mask.length !== sampleCount),
        `mask length must equal values length`
      );
    }
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      !(props.parameters.length < GPU_INVERSE_DISTANCE_WEIGHTING_PARAMETER_LENGTH),
      `parameters must hold ${GPU_INVERSE_DISTANCE_WEIGHTING_PARAMETER_LENGTH} float32 values`
    );
    validateSinglePackedView(props.output.values, ['float32'], `${id} output.values`);
    validateRequirement(
      id,
      !(props.output.values.length < this.cellCount),
      `output.values must hold grid.width * grid.height rows`
    );
    if (props.output.counts) {
      validateSinglePackedView(props.output.counts, ['uint32'], `${id} output.counts`);
      validateRequirement(
        id,
        !(props.output.counts.length < this.cellCount),
        `output.counts must hold grid.width * grid.height rows`
      );
    }
    validateDisjointWritableViews(id, props.output);
    validateGraphOutputsDisjointFromInputs(
      id,
      [props.output.values, props.output.counts],
      [props.positions, props.values, props.mask, props.parameters]
    );
  }

  /** Returns the grid index build, the in-cell sort, and the per-cell gather, in order. */
  /** Pack settings against this instance's grid dimensions and nearest-neighbor allocation. */
  getParameterValues(
    settings: GPUInverseDistanceWeightingSettings,
    grid: GPURasterMetadata = this.props.grid,
    target?: Float32Array
  ): Float32Array {
    const neighborCount = settings.neighborCount ?? 0;
    validateRequirement(
      this.id,
      grid.width === this.props.grid.width && grid.height === this.props.grid.height,
      `grid width/height must match construction ${this.props.grid.width} x ${this.props.grid.height}; received ${grid.width} x ${grid.height}`
    );
    validateCapacity(this.id, 'neighborCount', neighborCount, 0, this.maximumNeighborCount);
    return getGPUInverseDistanceWeightingParameterValues(settings, grid, target);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount, maximumNeighborCount} = this;
    const {output, grid, indexGridSize, indexBounds} = props;
    const {width, height} = grid;
    validateGraphViewsBelongToGraph(id, graph, [
      props.positions,
      props.values,
      props.mask,
      props.parameters,
      output.values,
      output.counts
    ]);
    validateMaximumCount(
      id,
      'indexGridSize cells',
      indexGridSize[0] * indexGridSize[1],
      getGPUGridIndexMaximumCellCount(graph.device)
    );
    const storageBacked = maximumNeighborCount > PRIVATE_NEIGHBOR_CAPACITY;
    const useScratch = storageBacked || (props.invocationTileSize ?? cellCount) < cellCount;
    // Two result words, then interleaved (row, distance bits); the final word is a tile cursor.
    const scratchStride = storageBacked ? 2 + maximumNeighborCount * 2 : 2;
    const maximumScratchRows = Math.floor(
      (graph.device.limits.maxStorageBufferBindingSize / 4 - 1) / scratchStride
    );
    const tileSize = Math.min(
      props.invocationTileSize ?? cellCount,
      cellCount,
      useScratch ? Math.max(1, maximumScratchRows) : cellCount
    );
    const scratchWords = tileSize * scratchStride + 1;
    validateGraphChunkBindingRanges(graph, id, {
      positions: props.positions,
      values: props.values,
      mask: props.mask,
      parameters: props.parameters,
      outputValues: output.values,
      outputCounts: output.counts
    });
    for (const [name, bytes] of [
      ['cellOffsets', (indexGridSize[0] * indexGridSize[1] + 1) * 4],
      // Grid index and stable row ordering use scalar keys/values and two-word key/value rows.
      ['sample sorting scratch', props.values.length * 8],
      ['top-k scratch', useScratch ? scratchWords * 4 : 0]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce grid cells, sample count or maximumNeighborCount'
      );
    }
    const sampleCount = props.values.length;
    const indexCellCount = indexGridSize[0] * indexGridSize[1];
    const cellOffsets = createTransientView(
      graph,
      `${id}-cell-offsets`,
      'uint32',
      indexCellCount + 1
    );
    const objectIds = createTransientView(graph, `${id}-object-ids`, 'uint32', sampleCount);
    const indexCount = createTransientView(graph, `${id}-index-count`, 'uint32', 1);
    const indexOverflow = createTransientView(graph, `${id}-index-overflow`, 'uint32', 1);
    const nodes: GPUCommandNode<Parameters>[] = [
      ...new GPUGridIndex({
        id: `${id}-index`,
        positions: props.positions,
        gridSize: indexGridSize,
        bounds: indexBounds,
        cellOffsets,
        objectIds,
        count: indexCount,
        overflow: indexOverflow
      }).getCommandNodes(graph)
    ];

    // GPUGridIndex scatters IDs with atomics, so in-cell order varies between runs. A stable sort
    // of the rows by cell restores ascending row order (before any floating-point sum depends on
    // it) in O(rows) work, however many rows share a cell.
    const cellRowOrder = createGridCellRowOrderNodes(graph, {
      id: `${id}-cell-row-order`,
      operation: OPERATION,
      cellOffsets,
      objectIds,
      indexCount,
      rowCount: sampleCount
    });
    nodes.push(...cellRowOrder.nodes);
    const sortedIds = cellRowOrder.sortedRows;

    const scratch = useScratch
      ? createTransientView(graph, `${id}-top-k`, 'uint32', scratchWords)
      : undefined;
    const bindings: WGSLKernelBinding[] = [
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      {name: 'sampleValues', view: props.values, type: 'f32', access: 'read'},
      ...(props.mask
        ? [
            {
              name: 'sampleMask',
              view: props.mask,
              type: 'u32',
              access: 'read'
            } as const
          ]
        : []),
      {name: 'params', view: props.parameters, type: 'f32', access: 'read'},
      {name: 'cellOffsets', view: cellOffsets, type: 'u32', access: 'read'},
      {name: 'sortedIds', view: sortedIds, type: 'u32', access: 'read'},
      ...(scratch
        ? [{name: 'topk', view: scratch, type: 'u32', access: 'read_write'} as const]
        : [
            {
              name: 'valuesOut',
              view: output.values,
              type: 'f32',
              access: 'read_write'
            } as const
          ]),
      ...(!scratch && output.counts
        ? [
            {
              name: 'countsOut',
              view: output.counts,
              type: 'u32',
              access: 'read_write'
            } as const
          ]
        : [])
    ];
    const hasNeighborLimit = maximumNeighborCount > 0;
    const declarations = `const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const INDEX_WIDTH: u32 = ${indexGridSize[0]}u;
const INDEX_HEIGHT: u32 = ${indexGridSize[1]}u;
const MAX_NEIGHBORS: u32 = ${maximumNeighborCount}u;
const DOMAIN_MIN: vec2f = vec2f(${getWGSLFloatLiteral(indexBounds[0])}, ${getWGSLFloatLiteral(indexBounds[1])});
const DOMAIN_MAX: vec2f = vec2f(${getWGSLFloatLiteral(indexBounds[2])}, ${getWGSLFloatLiteral(indexBounds[3])});
${GRID_COORDINATE_WGSL}
${getSeparationWGSL(this.separation)}
${WEIGHT_ACCUMULATOR_WGSL}
const CELL_COUNT: u32 = ${cellCount}u;
const SCRATCH_STRIDE: u32 = ${scratchStride}u;
const CURSOR_WORD: u32 = ${tileSize * scratchStride}u;`;
    const gatherBody = getGatherBody(
      Boolean(props.mask),
      Boolean(output.counts),
      hasNeighborLimit,
      this.separation.geographic,
      Boolean(this.separation.wrappedLongitude),
      storageBacked,
      Boolean(scratch)
    );
    if (scratch) {
      nodes.push(
        createStorageTopKNode(graph, {
          id: `${id}-reset-cursor`,
          operation: OPERATION,
          variant: 'reset-cursor',
          bindings: [{name: 'topk', view: scratch, type: 'u32', access: 'read_write'}],
          invocationCount: 1,
          declarations,
          body: 'topk[topkOffset + CURSOR_WORD] = 0u;'
        })
      );
    }
    for (let tile = 0; tile < Math.ceil(cellCount / tileSize); tile++) {
      nodes.push(
        createStorageTopKNode(graph, {
          id: `${id}-gather-${tile}`,
          operation: OPERATION,
          variant: hasNeighborLimit ? 'gather-nearest' : 'gather-radius',
          bindings,
          invocationCount: Math.min(tileSize, cellCount - tile * tileSize),
          declarations,
          body: scratch
            ? `{ let index = index + topk[topkOffset + CURSOR_WORD];
  if (index >= CELL_COUNT) { return; }
  ${gatherBody}
}`
            : gatherBody
        })
      );
      if (scratch) {
        nodes.push(
          createStorageTopKNode(graph, {
            id: `${id}-publish-${tile}`,
            operation: OPERATION,
            variant: 'publish-storage',
            bindings: [
              {name: 'topk', view: scratch, type: 'u32', access: 'read'},
              {name: 'valuesOut', view: output.values, type: 'f32', access: 'read_write'},
              ...(output.counts
                ? [
                    {
                      name: 'countsOut',
                      view: output.counts,
                      type: 'u32',
                      access: 'read_write'
                    } as const
                  ]
                : [])
            ],
            invocationCount: Math.min(tileSize, cellCount - tile * tileSize),
            declarations,
            body: `let globalRow = topk[topkOffset + CURSOR_WORD] + index;
  if (globalRow >= CELL_COUNT) { return; }
  let base = topkOffset + index * SCRATCH_STRIDE;
  valuesOut[valuesOutOffset + globalRow] = bitcast<f32>(topk[base]);
  ${output.counts ? 'countsOut[countsOutOffset + globalRow] = topk[base + 1u];' : ''}`
          })
        );
      }
      if (scratch && tile + 1 < Math.ceil(cellCount / tileSize)) {
        nodes.push(
          createStorageTopKNode(graph, {
            id: `${id}-advance-${tile}`,
            operation: OPERATION,
            variant: 'advance-cursor',
            bindings: [{name: 'topk', view: scratch, type: 'u32', access: 'read_write'}],
            invocationCount: 1,
            declarations: `const CURSOR_WORD: u32 = ${tileSize * scratchStride}u;
const TILE_SIZE: u32 = ${tileSize}u;`,
            body: 'topk[topkOffset + CURSOR_WORD] += TILE_SIZE;'
          })
        );
      }
    }
    return nodes;
  }
}

/** Same cell mapping as `GPUGridIndex`, plus finiteness and NaN helpers. */
export const GRID_COORDINATE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${IS_NAN_BITS_WGSL}// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${GET_NAN_WGSL}
${ANALYSIS_GRID_COORDINATE_WGSL}`;

/**
 * Log-space weighted mean: weights are `exp2(logWeight - maximumLogWeight)`, rescaled whenever a
 * larger weight arrives, so every stored weight is in `[0, 1]`. An overflowing finite numerator
 * uses power-of-two units until it fits in float32 again.
 */
const WEIGHT_ACCUMULATOR_WGSL = /* wgsl */ `
const IDW_VALUE_UNITS: f32 = ${getWGSLFloatLiteral(2 ** 34)};
const IDW_VALUE_SCALE: f32 = 1.0 / IDW_VALUE_UNITS;
const IDW_SCALED_MAXIMUM: f32 = ${getWGSLFloatLiteral(MAXIMUM_SHADER_FLOAT)} * IDW_VALUE_SCALE;

struct WeightAccumulator {
  maximumLogWeight: f32,
  weightSum: f32,
  weightedSum: f32,
  valueScale: f32,
  isEmpty: bool,
}

fn scaleIDWValue(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  // A bitwise exponent change keeps fast math from moving the scale after an overflowing sum.
  if (exponent > 34u && exponent < 255u) { return bitcast<f32>(bits - (34u << 23u)); }
  return value * IDW_VALUE_SCALE;
}

fn restoreIDWValue(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  if ((bits & 0x7f800000u) != 0u) { return bitcast<f32>(bits + (34u << 23u)); }
  return value * IDW_VALUE_UNITS;
}

fn updateWeightedSum(accumulator: ptr<function, WeightAccumulator>, previousWeight: f32, weight: f32, value: f32) {
  var previousSum = (*accumulator).weightedSum;
  var previousFactor = previousWeight;
  if ((*accumulator).valueScale != 1.0) {
    let reweighted = previousSum * previousWeight;
    // Recover unscaled units before adding the sample if the old contribution fits again.
    // A zero weight must discard a finite previous sum even if restoring it would overflow.
    if (abs(reweighted) <= IDW_SCALED_MAXIMUM) {
      previousSum = restoreIDWValue(reweighted);
      previousFactor = 1.0;
      (*accumulator).valueScale = 1.0;
    }
  }
  var scaledValue = value;
  if ((*accumulator).valueScale != 1.0) {
    scaledValue = scaleIDWValue(value);
  }
  var sum = previousSum * previousFactor + weight * scaledValue;
  if ((*accumulator).valueScale == 1.0 && !isFiniteValue(sum) &&
      isFiniteValue(previousSum) && isFiniteValue(value) && isFiniteValue(previousFactor) && isFiniteValue(weight)) {
    // Each relative weight is at most one and the grid index has fewer than 2^32 rows.
    sum = scaleIDWValue(previousSum) * previousFactor + weight * scaleIDWValue(value);
    (*accumulator).valueScale = IDW_VALUE_SCALE;
  }
  (*accumulator).weightedSum = sum;
}

fn addWeightedSample(accumulator: ptr<function, WeightAccumulator>, power: f32, radius: f32, useTaper: bool, distanceSquared: f32, value: f32) {
  if (distanceSquared == 0.0) {
    return;
  }
  var logWeight = -0.5 * power * log2(distanceSquared);
  if (useTaper) {
    // Franke-Nielson: w = ((R - d) / (R d))^p, zero at and beyond R.
    let distance = sqrt(distanceSquared);
    if (!(distance < radius)) {
      return;
    }
    // Leave a factor of two of headroom for rounding in the overflow guard.
    var logDenominator: f32;
    if (distance > 1.0 && radius > ${getWGSLFloatLiteral(2 ** 127)} / distance) {
      logDenominator = log2(radius) + log2(distance);
    } else {
      logDenominator = log2(radius * distance);
    }
    logWeight = power * (log2(radius - distance) - logDenominator);
  }
  if ((*accumulator).isEmpty) {
    (*accumulator).maximumLogWeight = logWeight;
    (*accumulator).weightSum = 1.0;
    (*accumulator).weightedSum = value;
    (*accumulator).isEmpty = false;
  } else if (logWeight > (*accumulator).maximumLogWeight) {
    let scale = exp2((*accumulator).maximumLogWeight - logWeight);
    (*accumulator).weightSum = (*accumulator).weightSum * scale + 1.0;
    updateWeightedSum(accumulator, scale, 1.0, value);
    (*accumulator).maximumLogWeight = logWeight;
  } else {
    let weight = exp2(logWeight - (*accumulator).maximumLogWeight);
    (*accumulator).weightSum += weight;
    updateWeightedSum(accumulator, 1.0, weight, value);
  }
}`;

function getGatherBody(
  hasMask: boolean,
  hasCounts: boolean,
  hasNeighborLimit: boolean,
  geographic: boolean,
  wrappedLongitude: boolean,
  storageBacked: boolean,
  useScratch: boolean
): string {
  const storageList = getStorageTopKAccessors(
    'topk',
    'topkOffset + scratchIndex * SCRATCH_STRIDE + 2u'
  );
  const readRow = (slot: string) =>
    storageBacked ? storageList.readRow(slot) : `nearRows[${slot}]`;
  const readDistance = (slot: string) =>
    storageBacked ? storageList.readDistance(slot) : `nearDistances[${slot}]`;
  const writeRow = (slot: string, value: string) =>
    storageBacked ? storageList.writeRow(slot, value) : `nearRows[${slot}] = ${value};`;
  const writeDistance = (slot: string, value: string) =>
    storageBacked ? storageList.writeDistance(slot, value) : `nearDistances[${slot}] = ${value};`;
  const nearestDeclarations = hasNeighborLimit
    ? `${storageBacked ? '' : `var nearDistances: array<f32, MAX_NEIGHBORS>;\n  var nearRows: array<u32, MAX_NEIGHBORS>;`}
  var nearCount = 0u;`
    : '';
  const contribute = hasNeighborLimit
    ? `if (neighborLimit == 0u) {
          count += 1u;
          addWeightedSample(&accumulator, power, radius, useTaper, getSquaredMeters(distanceSquared), value);
        } else {
          let last = neighborLimit - 1u;
          let isFull = nearCount >= neighborLimit;
          if (!isFull || distanceSquared < ${readDistance('last')} ||
              (distanceSquared == ${readDistance('last')} && sample < ${readRow('last')})) {
            var position = select(nearCount, last, isFull);
            loop {
              if (position == 0u) { break; }
              let previousDistance = ${readDistance('position - 1u')};
              let previousRow = ${readRow('position - 1u')};
              if (previousDistance < distanceSquared ||
                  (previousDistance == distanceSquared && previousRow < sample)) {
                break;
              }
              ${writeDistance('position', 'previousDistance')}
              ${writeRow('position', 'previousRow')}
              position -= 1u;
            }
            ${writeDistance('position', 'distanceSquared')}
            ${writeRow('position', 'sample')}
            nearCount = min(nearCount + 1u, neighborLimit);
          }
        }`
    : `count += 1u;
        addWeightedSample(&accumulator, power, radius, useTaper, getSquaredMeters(distanceSquared), value);`;
  const nearestFinish = hasNeighborLimit
    ? `if (neighborLimit > 0u) {
    count = nearCount;
    for (var near = 0u; near < nearCount; near++) {
      let row = ${readRow('near')};
      addWeightedSample(&accumulator, power, radius, useTaper, getSquaredMeters(${readDistance('near')}), sampleValues[sampleValuesOffset + row]);
    }
  }`
    : '';
  const visit = `let value = sampleValues[sampleValuesOffset + sample];
        if (isNanBits(value)) {
          continue;
        }
        ${hasMask ? 'if (sampleMask[sampleMaskOffset + sample] == 0u) {\n          continue;\n        }' : ''}
        let position = vec2f(positions[positionsOffset + 2u * sample], positions[positionsOffset + 2u * sample + 1u]);
        let distanceSquared = getSeparationKey(position - origin, localCenter);
        if (!(distanceSquared <= radiusSquared)) {
          continue;
        }
        if (distanceSquared == 0.0 && sample < exactRow) {
          exactRow = sample;
          exactValue = value;
        }
        ${contribute}`;
  return `${useScratch ? 'let scratchIndex = index - topk[topkOffset + CURSOR_WORD];' : ''}
  let column = index % WIDTH;
  let rasterRow = index / WIDTH;
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let radius = params[paramsOffset + 4u];
  let power = params[paramsOffset + 5u];
  let neighborLimitValue = params[paramsOffset + 6u];
  let minimumNeighborValue = params[paramsOffset + 7u];
  let neighborLimit = u32(clamp(select(0.0, neighborLimitValue, isFiniteValue(neighborLimitValue)), 0.0, f32(MAX_NEIGHBORS)));
  let minimumNeighbors = max(u32(clamp(select(1.0, minimumNeighborValue, isFiniteValue(minimumNeighborValue)), 0.0, 4294967040.0)), 1u);
  // Use the same positive offsets for either row order. Computing southward offsets from the
  // opposite corner can round a coincident sample away from zero, averaging duplicate hits and
  // applying the minimum-neighbor gate instead of the exact-hit rule.
  let gridMinimum = min(gridStart, gridEnd);
  let cellSize = abs(gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let sampleColumn = select(column, WIDTH - 1u - column, gridEnd.x < gridStart.x);
  let sampleRow = select(rasterRow, HEIGHT - 1u - rasterRow, gridEnd.y < gridStart.y);
  let cellOffset = (vec2f(f32(sampleColumn), f32(sampleRow)) + vec2f(0.5)) * cellSize;
  let center = gridMinimum + cellOffset;
  // Great-circle distances take absolute lon/lat, so the origin is zero there.
  let origin = ${geographic ? 'vec2f(0.0)' : 'gridMinimum'};
  let localCenter = ${geographic ? 'center' : 'cellOffset'};
  let useTaper = params[paramsOffset + 8u] > 0.5;
  let radiusSquared = getRadiusKey(radius);
  let queryBox = getQueryBox(center, radius);
  let queryMin = queryBox.minimum;
  let queryMax = queryBox.maximum;
  let valid = isFiniteValue(center.x) && isFiniteValue(center.y) && radius >= 0.0 &&
    isFiniteValue(power) && power >= 0.0 && (!useTaper || isFiniteValue(radius)) &&
    all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX);
  var accumulator = WeightAccumulator(0.0, 0.0, 0.0, 1.0, true);
  var count = 0u;
  var exactRow = 0xffffffffu;
  var exactValue = 0.0;
  ${nearestDeclarations}
  if (valid) {
    let clampedMin = max(queryMin, DOMAIN_MIN);
    let clampedMax = min(queryMax, DOMAIN_MAX);
    // Widen by one index cell per side to absorb f32 rounding in the binning pass; the exact
    // distance test rejects the extra candidates.
    var columnLow = getAnalysisGridCoordinate(clampedMin.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH);
    var rowLow = getAnalysisGridCoordinate(clampedMin.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT);
    columnLow = columnLow - min(columnLow, 1u);
    rowLow = rowLow - min(rowLow, 1u);
    let columnHigh = min(getAnalysisGridCoordinate(clampedMax.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH) + 1u, INDEX_WIDTH - 1u);
    let rowHigh = min(getAnalysisGridCoordinate(clampedMax.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT) + 1u, INDEX_HEIGHT - 1u);
    // With a per-frame k, the k nearest are order independent (total order (d^2, row)), so an
    // expanding-ring walk may stop early. Radius-only sums depend on the visiting order, so they
    // keep the fixed sorted row-major sweep.
    ${
      hasNeighborLimit && !geographic
        ? `if (neighborLimit > 0u) {
      ${getRingScanWGSL(visit).replaceAll('nearDistances[neighborLimit - 1u]', readDistance('neighborLimit - 1u'))}
    } else {
      ${getRectangleScanWGSL(visit)}
    }`
        : wrappedLongitude
          ? getWrappedRectangleScanWGSL(visit)
          : getRectangleScanWGSL(visit)
    }
  }
  ${nearestFinish}
  var result = getNaN();
  if (exactRow != 0xffffffffu) {
    result = exactValue;
  } else if (count >= minimumNeighbors && !accumulator.isEmpty) {
    result = accumulator.weightedSum / accumulator.weightSum;
    if (accumulator.valueScale != 1.0 && isFiniteValue(result)) {
      // A weighted mean of finite values cannot exceed the finite input range.
      result = restoreIDWValue(clamp(result, -IDW_SCALED_MAXIMUM, IDW_SCALED_MAXIMUM));
    }
  }
  ${
    useScratch
      ? `let resultBase = topkOffset + scratchIndex * SCRATCH_STRIDE;
  topk[resultBase] = bitcast<u32>(result);
  topk[resultBase + 1u] = count;`
      : `valuesOut[valuesOutOffset + index] = result;
  ${hasCounts ? 'countsOut[countsOutOffset + index] = count;' : ''}`
  }`;
}
