// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureContributorProps} from '../../analysis-core/kernels/construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphTextureView as GraphTextureView
} from '@luma.gl/graph/api';
import {GPURasterBufferToTexture} from '@luma.gl/graph/gpu-raster';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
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
  createDistanceFieldColumnNodes,
  createDistanceFieldFinalizeNode,
  createDistanceFieldJumpFloodNodes,
  createDistanceFieldRowNodes,
  getDistanceFieldBandLayout,
  createDistanceFieldSeedNodes,
  getDistanceFieldJumpFloodSteps
} from './distance-field-kernels';
import {
  GPU_DISTANCE_FIELD_MAXIMUM_DIMENSION,
  GPU_DISTANCE_FIELD_MAXIMUM_REFINEMENT_COUNT,
  GPU_DISTANCE_FIELD_PARAMETER_LENGTH
} from './distance-field-parameters';

/**
 * Distance-field algorithm.
 *
 * - `'exact'`: separable Felzenszwalb-Huttenlocher lower envelopes, exact nearest seed per cell on
 *   isotropic grids (equal cell width and height). With unequal cell sizes the candidate keys are
 *   f32, so envelope crossings and tie order can differ from a brute-force search by one cell near
 *   ties.
 * - `'jump-flood'`: jump flooding, an approximate preview in `ceil(log2(max(width, height)))`
 *   full-grid passes plus refinement passes.
 */
export type GPUDistanceFieldMode = 'exact' | 'jump-flood';

/** Caller-owned results, one row per cell in row-major order. Every view uses its own buffer. */
export type GPUDistanceFieldOutput = {
  /**
   * Ground distance from each cell center to the seed cell found by the selected algorithm,
   * `+Infinity` when it found no seed or its selected seed is beyond `maximumDistance`.
   * Jump flooding is approximate and can miss a nearer seed inside that limit.
   */
  distances: GraphDataView<'float32'>;
  /**
   * Optional ID of the seed found by the selected algorithm (Euclidean allocation / Voronoi
   * zones); ties take the smallest ID. Zero is a valid ID, not background.
   * `GPU_DISTANCE_FIELD_NONE` (0xffffffff) means the algorithm found no seed within
   * `maximumDistance`; approximate jump flooding can miss a nearer seed. This is an ID plane,
   * not a zero/nonzero validity mask.
   */
  allocation?: GraphDataView<'uint32'>;
  /** Optional row-major index of the selected seed cell, or `GPU_DISTANCE_FIELD_NONE`. */
  nearestCells?: GraphDataView<'uint32'>;
  /**
   * Optional mask: `1` when the selected seed lies within `maximumDistance`, otherwise `0`.
   * In approximate jump-flood mode, 0 does not prove there is no seed inside that limit.
   */
  withinDistance?: GraphDataView<'uint32'>;
  /** Optional `r32float` texture copy of `distances` with `width x height` texels. */
  texture?: GraphTextureView<'r32float'>;
};

/**
 * Properties for {@link GPUDistanceField}. Supply point positions with an optional seed mask,
 * or a seed mask alone. Point IDs and the active point count require point positions.
 *
 * Compile-time: `grid` size, `mode`, `jumpFloodRefinementIterationCount`, the seed capacity
 * (`seedPositions.length`), and which optional views exist. Per-frame: the contents of
 * `parameters` (grid origin and cell size, `maximumDistance`), `seedPositions`, `seedIds`, `seedCount`, and
 * `seedMask`.
 */
export type GPUDistanceFieldProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'distance-field'`. */
  id?: string;
  /** Raster grid: its width and height (1 to 32768 cells) size the kernels. */
  grid: GPURasterMetadata;
  /** Per-frame parameters with at least 8 float32 values, see `getGPUDistanceFieldParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /**
   * Optional seed points in ground coordinates relative to the parameters' `localOrigin`. Each
   * point snaps to the cell that contains it; points outside the grid or with non-finite
   * coordinates are ignored. The length is the compile-time seed capacity; contents are per-frame.
   */
  seedPositions?: GraphDataView<'float32x2'>;
  /** Optional seed ID per point row; defaults to the row index. `0xffffffff` disables a row. */
  seedIds?: GraphDataView<'uint32'>;
  /** Optional one-row active point count; rows at or after it are ignored. Per-frame contents. */
  seedCount?: GraphDataView<'uint32'>;
  /**
   * Optional per-cell seed raster. A nonzero value `v` marks a seed with ID `v - 1`: write `1`
   * for a plain mask (every mask seed has ID 0) or `label + 1` for per-zone allocation. Zero is
   * background; 0xffffffff is a seed with ID 0xfffffffe, not an undecided sentinel here.
   * Convert profile peak masks with `value == 1u`, and only submit once their candidate status
   * establishes completeness; directly wiring an unresolved peak mask creates a false seed.
   */
  seedMask?: GraphDataView<'uint32'>;
  /** Algorithm. Compile-time. Defaults to `'exact'`. */
  mode?: GPUDistanceFieldMode;
  /**
   * Exact number of extra jump-flood passes after the step-1 pass: `0`, `1` (JFA+1, default), or
   * `2` (JFA+2). Not a cap: every encoding runs exactly this many.
   */
  jumpFloodRefinementIterationCount?: 0 | 1 | 2;
  /** Caller-owned results. */
  output: GPUDistanceFieldOutput;
} & (
  | {seedPositions: GraphDataView<'float32x2'>; seedMask?: GraphDataView<'uint32'>}
  | {
      seedMask: GraphDataView<'uint32'>;
      seedPositions?: never;
      seedIds?: never;
      seedCount?: never;
    }
);

/**
 * Computes a Euclidean distance transform and nearest-seed allocation (Voronoi zones) on a
 * raster grid, from seed points snapped to cells and/or a seed raster.
 *
 * The exact mode is the separable Felzenszwalb-Huttenlocher transform, banded as in the Parallel
 * Banding Algorithm (Cao, Tang, Mitra and Tan 2010) so every pass has `width * height / 32`-way
 * parallelism instead of one invocation per row or column: banded column scans find the nearest
 * seed row, then banded lower envelopes of those candidates are merged pairwise per row and
 * colored by a banded running maximum. The result is bit-identical to one sequential envelope per
 * row. Candidates are ordered by squared ground distance (exact `u32` integer keys
 * with equal cell sizes, f32 keys otherwise), then by the smaller seed ID, so allocation is
 * deterministic and ties resolve to the smallest ID. `'exact'` is exact on isotropic grids only:
 * anisotropic f32 keys can misorder near-ties by up to a cell. The jump-flood mode is a cheaper
 * approximate preview with the same outputs. Every encoding recomputes from scratch, and
 * rewriting seeds or parameters never recompiles the graph.
 *
 * Distances use grid units (world units of the affine), so degree grids yield degree distances,
 * not meters; ground-meter conversion is a non-goal—use `GPUCostDistance` with
 * `cellSizeMode: 'geographic' | 'web-mercator'` and unit friction for ground-meter distances.
 *
 * Distances are between cell centers; a seed point's position inside its cell is not used.
 * Non-goals: cost-weighted (non-Euclidean) allocation, which `GPUCostDistance` covers, geodesic
 * distances on longitude/latitude grids, and polygon or line seeds (rasterize them into
 * `seedMask`).
 *
 * Precision: seeds snap against edges of the canonical float32 signed step, correcting the
 * reciprocal-based candidate at interior cell boundaries,
 * with `position` and `origin` relative to the `localOrigin` packed into the parameters. Absolute seeds (the default
 * origin `[0, 0]`) are quantized to the float32 ulp, 0.5 m at a UTM northing of 4.6e6 m (2 m at
 * 2e7 m in EPSG:3857), so seeds that close to a cell edge can snap to the neighbouring cell. Set
 * `localOrigin` to the raster or tile corner and upload seeds relative to it; they then keep about
 * `1.2e-7` of their distance from it. Distances and allocations carry no positions, so nothing is
 * added back.
 */
export class GPUDistanceField implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUDistanceFieldProps;
  /** Resolved algorithm. */
  readonly mode: GPUDistanceFieldMode;
  /** Resolved jump-flood refinement pass count. */
  readonly jumpFloodRefinementIterationCount: 0 | 1 | 2;
  /** `width * height`. */
  readonly cellCount: number;

  constructor(inputProps: GPUDistanceFieldProps) {
    const {id, props} = captureContributorProps(inputProps, 'distance-field', {
      grid: snapshotRasterGrid,
      parameters: true,
      seedPositions: true,
      seedIds: true,
      seedCount: true,
      seedMask: true,
      mode: true,
      jumpFloodRefinementIterationCount: true,
      output: {
        distances: true,
        allocation: true,
        nearestCells: true,
        withinDistance: true,
        texture: true
      }
    });
    this.id = id;
    this.props = props;
    this.mode = props.mode ?? 'exact';
    this.jumpFloodRefinementIterationCount = props.jumpFloodRefinementIterationCount ?? 1;
    const {output} = props;
    this.cellCount = validateRasterGrid(id, props.grid);
    const {width, height} = props.grid;
    for (const [name, size] of [
      ['width', width],
      ['height', height]
    ] as const) {
      if (size > GPU_DISTANCE_FIELD_MAXIMUM_DIMENSION) {
        throw new Error(
          `${id} grid ${name} must be an integer from 1 to ${GPU_DISTANCE_FIELD_MAXIMUM_DIMENSION}`
        );
      }
    }
    if (!['exact', 'jump-flood'].includes(this.mode)) {
      throw new Error(`${id} mode must be exact or jump-flood`);
    }
    validateCapacity(
      id,
      'jumpFloodRefinementIterationCount',
      this.jumpFloodRefinementIterationCount,
      0,
      GPU_DISTANCE_FIELD_MAXIMUM_REFINEMENT_COUNT
    );
    validateRasterParameters(id, props.parameters, GPU_DISTANCE_FIELD_PARAMETER_LENGTH);
    if (!props.seedPositions && !props.seedMask) {
      throw new Error(`${id} requires seedPositions or seedMask`);
    }
    if (props.seedPositions) {
      validateSinglePackedView(props.seedPositions, ['float32x2'], `${id} seedPositions`);
    }
    if ((props.seedIds || props.seedCount) && !props.seedPositions) {
      throw new Error(`${id} seedIds and seedCount require seedPositions`);
    }
    for (const [name, view] of [
      ['seedIds', props.seedIds],
      ['seedCount', props.seedCount],
      ['seedMask', props.seedMask],
      ['output.allocation', output.allocation],
      ['output.nearestCells', output.nearestCells],
      ['output.withinDistance', output.withinDistance]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      }
    }
    validateSinglePackedView(output.distances, ['float32'], `${id} output.distances`);
    if (props.seedIds && props.seedIds.length !== props.seedPositions?.length) {
      throw new Error(`${id} seedIds length must equal seedPositions length`);
    }
    if (props.seedCount && props.seedCount.length !== 1) {
      throw new Error(`${id} seedCount must contain exactly one row`);
    }
    for (const [name, view] of [
      ['seedMask', props.seedMask],
      ['output.distances', output.distances],
      ['output.allocation', output.allocation],
      ['output.nearestCells', output.nearestCells],
      ['output.withinDistance', output.withinDistance]
    ] as const) {
      if (view && view.length !== this.cellCount) {
        throw new Error(`${id} ${name} must contain one row per cell`);
      }
    }
    if (
      output.texture &&
      (output.texture.format !== 'r32float' ||
        output.texture.width !== width ||
        output.texture.height !== height)
    ) {
      throw new Error(`${id} output.texture must be r32float with a width x height extent`);
    }
    const outputs = [
      output.distances,
      output.allocation,
      output.nearestCells,
      output.withinDistance
    ];
    validateGraphOutputsDisjointFromInputs(id, outputs, [
      props.parameters,
      props.seedPositions,
      props.seedIds,
      props.seedCount,
      props.seedMask
    ]);
    const outputBuffers = outputs.filter(view => view !== undefined).map(view => view.buffer);
    if (new Set(outputBuffers).size !== outputBuffers.length) {
      throw new Error(`${id} outputs must use separate buffers`);
    }
  }

  /** Returns seed rasterization, exact or jump-flood nearest-seed passes, and finalize nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    const storageBands = getDistanceFieldBandLayout(storageProps.grid);
    validateRasterStorageBindings(
      graph,
      this.id,
      [
        storageProps.parameters,
        storageProps.seedPositions,
        storageProps.seedIds,
        storageProps.seedCount,
        storageProps.seedMask,
        ...getRasterPreflightOutputViews(storageProps.output)
      ],
      {
        'cell planes': this.cellCount * 4,
        'column band seeds and carries':
          this.mode === 'exact' ? 16 * storageBands.columnBandCount * storageProps.grid.width : 0,
        'row block ends':
          this.mode === 'exact' ? 8 * storageBands.rowBandCount * storageProps.grid.height : 0,
        'merge round slot table':
          this.mode === 'exact' && storageBands.mergeRoundCount > 0
            ? (storageBands.mergeRoundCount + 1) * 256
            : 0,
        'jump flood step table':
          this.mode === 'jump-flood'
            ? getDistanceFieldJumpFloodSteps(
                storageProps.grid,
                this.jumpFloodRefinementIterationCount
              ).length * 256
            : 0
      }
    );

    const {id, props, cellCount} = this;
    const {output, parameters: settings} = props;
    const grid = {width: props.grid.width, height: props.grid.height};
    validateGraphViewsBelongToGraph(id, graph, [
      settings,
      props.seedPositions,
      props.seedIds,
      props.seedCount,
      props.seedMask,
      output.distances,
      output.allocation,
      output.nearestCells,
      output.withinDistance
    ]);
    if (output.texture && output.texture.texture.graph !== graph) {
      throw new Error(`${id} views must belong to the target graph`);
    }
    const createScratch = (name: string) =>
      createTransientView(graph, `${id}-${name}`, 'uint32', cellCount);
    const cellSeeds = createScratch('cell-seeds');
    const nodes: GPUCommandNode<Parameters>[] = createDistanceFieldSeedNodes<Parameters>(graph, {
      id,
      grid,
      settings,
      cellSeeds,
      seedMask: props.seedMask,
      seedPositions: props.seedPositions,
      seedIds: props.seedIds,
      seedCount: props.seedCount
    });
    let nearest: {
      cells: GraphDataView<'uint32'>;
      ids: GraphDataView<'uint32'>;
    };
    if (this.mode === 'exact') {
      const columnRows = createScratch('column-rows');
      const columnIds = createScratch('column-ids');
      nearest = {
        cells: createScratch('nearest-cells'),
        ids: createScratch('nearest-ids')
      };
      const bands = getDistanceFieldBandLayout(grid);
      const createBandScratch = (name: string, length: number) =>
        createTransientView(graph, `${id}-${name}`, 'uint32', length);
      nodes.push(
        ...createDistanceFieldColumnNodes<Parameters>(graph, {
          id,
          grid,
          cellSeeds,
          columnRows,
          columnIds,
          scratch: {
            bandSeeds: createBandScratch(
              'column-band-seeds',
              4 * bands.columnBandCount * grid.width
            ),
            bandCarries: createBandScratch(
              'column-band-carries',
              4 * bands.columnBandCount * grid.width
            )
          }
        }),
        ...createDistanceFieldRowNodes<Parameters>(graph, {
          id,
          grid,
          settings,
          columnRows,
          columnIds,
          scratch: {
            entryNext: createScratch('entry-next'),
            entryPrevious: createScratch('entry-previous'),
            entryStarts: createScratch('entry-starts'),
            blockEnds: createBandScratch('block-ends', 2 * bands.rowBandCount * grid.height),
            startMarkers: createScratch('start-markers'),
            bandMarkers: createBandScratch('band-markers', bands.rowBandCount * grid.height)
          },
          nearestCells: nearest.cells,
          nearestIds: nearest.ids
        })
      );
    } else {
      const jumpFlood = createDistanceFieldJumpFloodNodes<Parameters>(graph, {
        id,
        grid,
        settings,
        cellSeeds,
        buffers: [
          {
            cells: createScratch('jump-flood-cells-0'),
            ids: createScratch('jump-flood-ids-0')
          },
          {
            cells: createScratch('jump-flood-cells-1'),
            ids: createScratch('jump-flood-ids-1')
          }
        ],
        refinementIterationCount: this.jumpFloodRefinementIterationCount
      });
      nodes.push(...jumpFlood.nodes);
      nearest = jumpFlood.result;
    }
    nodes.push(
      createDistanceFieldFinalizeNode<Parameters>(graph, {
        id,
        grid,
        settings,
        nearestCells: nearest.cells,
        nearestIds: nearest.ids,
        distances: output.distances,
        allocation: output.allocation,
        nearestCellsOutput: output.nearestCells,
        withinDistance: output.withinDistance
      })
    );
    if (output.texture) {
      const texture = output.texture;
      nodes.push(
        ...captureGraphCommandNodes(graph, () =>
          new GPURasterBufferToTexture({
            id: `${id}-texture`,
            input: {
              id: `${id}-texture-band`,
              format: 'float32',
              storage: {kind: 'buffer', values: output.distances}
            },
            output: texture
          }).addToGraph(graph)
        )
      );
    }
    return nodes;
  }
}
