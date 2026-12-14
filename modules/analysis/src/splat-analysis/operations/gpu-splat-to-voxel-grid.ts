// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getFixedPointMagnitudeUnitExponent,
  validateFixedPointMaximumTermCount
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA, GPU_SPLAT_DEFAULT_SUPPORT_SIGMA} from './splat-limits';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';
import {validateSplatVoxelGrid, type GPUSplatVoxelGrid} from './splat-voxel-grid';
import {
  getSplatVoxelNodes,
  getSplatVoxelScratchStride,
  SPLAT_VOXEL_DIAGNOSTIC_WORDS
} from './splat-voxel-nodes';

const IDENTIFIER = 'gpu-splat-to-voxel-grid';

/** Number of float32 parameter words: grid origin xyz, cell size, support sigma, minimum alpha. */
export const GPU_SPLAT_TO_VOXEL_GRID_PARAMETER_LENGTH = 6;

/** Largest half-width of a splat's voxel walk, limiting one invocation to 17³ candidates. */
export const GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS = 8;

/** Largest scene fitting one packed quaternion binding on a core 128 MiB device. */
export const GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS = 8388608;

/** Numeric frame settings for {@link getGPUSplatToVoxelGridParameterValues}. */
export type GPUSplatToVoxelGridSettings = {
  /** Mahalanobis support radius, default 3. Its squared float32 value must be positive and normal. */
  supportSigma?: number;
  /** Minimum uncapped term counted in a voxel, inclusive. Defaults to 1 / 255. */
  minimumAlpha?: number;
};

/**
 * Encodes grid origin and edge size, support radius and count threshold as six float32 words.
 * Write the result to a GPUParameterBuffer; the contributor's declared grid dimensions stay fixed.
 */
export function getGPUSplatToVoxelGridParameterValues(
  settings: GPUSplatToVoxelGridSettings,
  grid: GPUSplatVoxelGrid
): Float32Array {
  validateSplatVoxelGrid(IDENTIFIER, grid);
  return packSplatVoxelParameters(IDENTIFIER, settings, grid);
}

function packSplatVoxelParameters(
  id: string,
  settings: GPUSplatToVoxelGridSettings,
  grid: GPUSplatVoxelGrid
): Float32Array {
  const supportSigma = Math.fround(settings.supportSigma ?? GPU_SPLAT_DEFAULT_SUPPORT_SIGMA);
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const supportSquared = Math.fround(supportSigma * supportSigma);
  validateRequirement(
    id,
    supportSigma > 0 && supportSquared >= 2 ** -126 && Number.isFinite(supportSquared),
    'supportSigma must be positive with a finite normal float32 square'
  );
  validateFiniteNumber(id, 'minimumAlpha', minimumAlpha, 0, 1);
  return new Float32Array([...grid.origin, grid.cellSize, supportSigma, minimumAlpha]);
}

/**
 * One-row uint32 diagnostics written on every run, with an optional field certificate.
 * candidateOverflow reports candidate loss or invalid live parameters. approximation reports
 * candidate loss from unresolved rows.
 */
export type GPUSplatToVoxelGridStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    'invalidCount' | 'candidateOverflow' | 'approximation' | 'unresolvedCount'
  >
> &
  Pick<GPUBoundedResultStatusPort, 'complete'>;

/** Caller-owned packed voxel fields and diagnostics. At least one field must be supplied. */
export type GPUSplatToVoxelGridOutput = {
  /** Sum of uncapped Gaussian terms, in voxel index order. */
  density?: GraphDataView<'float32'>;
  /** One minus the product of (1 - capped alpha), in voxel index order. */
  occupancy?: GraphDataView<'float32'>;
  /** Number of in-support terms at least minimumAlpha, in voxel index order. */
  count?: GraphDataView<'uint32'>;
  /** Scalar diagnostics for the scene and the bounded scatter. */
  status: GPUSplatToVoxelGridStatus;
};

/** Scene, grid and output bindings for {@link GPUSplatToVoxelGrid}. */
export type GPUSplatToVoxelGridProps = GPUSplatToVoxelGridSettings & {
  /** Optional contributor ID. */
  id?: string;
  /** Packed Gaussian columns and optional row mask. */
  scene: GPUSplatScene;
  /** Fixed dimensions and the initial local Cartesian grid affine, with a normal float32 cell size. */
  grid: GPUSplatVoxelGrid;
  /** Optional runtime grid affine and thresholds from getGPUSplatToVoxelGridParameterValues. */
  parameters?: GraphDataView<'float32'>;
  /** Local Cartesian coordinates; uses the native planar context by default. */
  spatialContext?: GPUSpatialContext;
  /** Maximum distance in cells from a splat centre along each grid axis, default 8. */
  maximumReachCells?: number;
  /** Caller-owned voxel fields and status views. */
  output: GPUSplatToVoxelGridOutput;
};

const SCENE_FIELDS = ['positions', 'scales', 'rotations', 'opacities', 'mask'] as const;
const FIELD_NAMES = ['density', 'occupancy', 'count'] as const;
const STATUS_NAMES = [
  'invalidCount',
  'candidateOverflow',
  'approximation',
  'unresolvedCount',
  'complete'
] as const satisfies readonly (keyof GPUSplatToVoxelGridStatus)[];

/**
 * Samples the Gaussian field at voxel centres in a local Cartesian scene frame. For each in-support
 * splat, its term is `a = opacity * exp(-0.5 * (c - mean)^T inverse(covariance) * (c - mean))`.
 * Density is `sum(a)`. Occupancy is `1 - product(1 - min(0.99, a))`. Count is the number of
 * terms at least `minimumAlpha`. When a positive threshold equals a splat's opacity, only a
 * sample at that splat's centre counts. A voxel with no contributions receives zero.
 *
 * Per-frame: contents of the packed scene columns (including mask), and grid origin, cell size,
 * supportSigma and minimumAlpha through `parameters`. With no parameter view, the graph copies
 * the packed initial values to an internal parameter view each run. Compile-time: id,
 * spatialContext, grid dimensions, maximumReachCells and the identities and shapes of all views.
 *
 * Limits: GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS (8192) keeps centre indices exact in float32.
 * GPU_SPLAT_MAXIMUM_VOXEL_CELLS (33,554,432) bounds a four-byte field to 128 MiB.
 * GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS (8,388,608) bounds one quaternion binding and the per-cell
 * term count. GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS (8) bounds each axis of the serial row footprint.
 * The device must fit the scratch binding (12 bytes per density or occupancy cell, plus 4 bytes
 * per count cell) and each input and output binding.
 *
 * An unmasked invalid row increments invalidCount and contributes nothing. A masked row is skipped
 * before validation. A valid row's support bounding box is clipped to the grid and to
 * maximumReachCells in each direction from its centre. unresolvedCount counts rows whose clipped
 * grid bounding boxes lose candidates, or whose centres cannot be localized in float32. The
 * reach check uses a conservative padded bound for rotated footprints and refines padding for
 * exact axis-aligned footprints.
 * candidateOverflow is 1 when unresolvedCount is nonzero or live parameters are invalid.
 * approximation reports unresolved rows. Optional complete is 1 for a valid parameter frame
 * without candidate loss. Malformed parameter words produce zero fields, including when the
 * scene is empty. Cell size must be positive and normal in float32. invalidCount still counts
 * invalid scene rows. Completeness covers the supplied scene and its mask. Keep the mask
 * producer's own status when qualifying a composed result.
 *
 * Float32 evaluates the Gaussian and returns the fields. Signed 96-bit fixed-point density and
 * log-transmittance sums make the result independent of GPU thread order. For large coordinate
 * offsets, use GPUSplatTransform to bring the scene near a local origin. Highly elongated,
 * rotated splats use compensated displacement and rotation when their displacement is more
 * than 4096 times their narrowest scale and the intermediate products fit the compensated path.
 * The contributor accepts one packed scene in linear coordinates and samples at centres, without
 * voxel-volume integration, rendering, reprojection or chunked scenes.
 */
export class GPUSplatToVoxelGrid implements GPUCommandNodeProducer {
  /** Node and resource ID prefix. */
  readonly id: string;
  /** Effective native spatial context. */
  readonly spatialContext: GPUSpatialContext;
  /** Command count for clear, finish, status, optional scatter and optional parameter upload. */
  readonly estimatedCommandNodeCount: number;

  private readonly scene: GPUSplatScene;
  private readonly dimensions: GPUSplatVoxelGrid['dimensions'];
  private readonly cellCount: number;
  private readonly maximumReachCells: number;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly initialValues: Float32Array;
  private readonly output: GPUSplatToVoxelGridOutput;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly densityUnitExponent: number;
  private readonly occupancyUnitExponent: number;

  /** Validates and snapshots port maps, dimensions and fallback frame values. */
  constructor(props: GPUSplatToVoxelGridProps) {
    const {
      id = IDENTIFIER,
      scene,
      grid,
      parameters,
      spatialContext,
      output,
      maximumReachCells,
      supportSigma,
      minimumAlpha
    } = captureConstructionFields(props, [
      'id',
      'scene',
      'grid',
      'parameters',
      'spatialContext',
      'output',
      'maximumReachCells',
      'supportSigma',
      'minimumAlpha'
    ]);
    this.id = id;
    const reach = maximumReachCells ?? GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS;
    validateCapacity(
      id,
      'maximumReachCells',
      reach,
      1,
      GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS,
      'GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS'
    );
    this.maximumReachCells = reach;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );

    validateRequirement(id, grid != null, 'grid must be given');
    const gridSnapshot = captureConstructionFields(grid, ['origin', 'cellSize', 'dimensions']);
    const capturedGrid: GPUSplatVoxelGrid = {
      ...gridSnapshot,
      origin: gridSnapshot.origin && [...gridSnapshot.origin],
      dimensions: gridSnapshot.dimensions && [...gridSnapshot.dimensions]
    };
    this.cellCount = validateSplatVoxelGrid(id, capturedGrid);
    this.dimensions = capturedGrid.dimensions;
    this.initialValues = packSplatVoxelParameters(id, {supportSigma, minimumAlpha}, capturedGrid);
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_TO_VOXEL_GRID_PARAMETER_LENGTH);
    }
    this.parameters = parameters;

    validateRequirement(id, scene != null, 'scene must be given');
    this.scene = snapshotSplatScene(scene);
    const rowCount = validateSplatScene(id, this.scene);
    validateCapacity(
      id,
      'scene row count',
      rowCount,
      0,
      GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS,
      'GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS'
    );
    // Each row affects a cell at most once. These magnitude and term bounds leave the
    // sign bit and the headroom required by the signed 96-bit accumulator.
    validateFixedPointMaximumTermCount(id, 'scene row count', rowCount);
    this.densityUnitExponent = getFixedPointMagnitudeUnitExponent(1, rowCount);
    // The cap of 0.99 bounds a float32 log-transmittance term to less than 5.
    this.occupancyUnitExponent = getFixedPointMagnitudeUnitExponent(5, rowCount);
    this.estimatedCommandNodeCount = 3 + Number(rowCount > 0) + Number(parameters === undefined);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateRequirement(id, output != null, 'output must be given');
    const fields = captureConstructionFields(output, FIELD_NAMES);
    validateRequirement(
      id,
      FIELD_NAMES.some(name => fields[name] !== undefined),
      'output must give at least one of density, occupancy or count'
    );
    const outputViews: Record<string, GraphDataView> = {};
    for (const name of FIELD_NAMES) {
      const view = fields[name];
      if (view === undefined) continue;
      validateSinglePackedView(
        view,
        [name === 'count' ? 'uint32' : 'float32'],
        `${id} output.${name}`
      );
      validateViewLength(id, `output.${name}`, view, this.cellCount);
      outputViews[`output.${name}`] = view;
    }

    const suppliedStatus = output.status;
    validateSplatWritableStatus(id, suppliedStatus, STATUS_NAMES);
    const status = captureConstructionFields(suppliedStatus, STATUS_NAMES);
    for (const name of STATUS_NAMES) {
      const view = status[name];
      if (name === 'complete' && view === undefined) continue;
      validateRequirement(id, view != null, `output.status.${name} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
      outputViews[`output.status.${name}`] = view;
    }
    this.output = {...fields, status};
    const sceneViews = Object.fromEntries(
      Object.entries(this.scene).map(([name, view]) => [`scene.${name}`, view] as const)
    );
    validateGraphOutputsDisjointFromInputs(id, outputViews, {...sceneViews, parameters});
    validateDisjointWritableViews(id, outputViews);
    this.bindingViews = {
      ...(rowCount > 0
        ? Object.fromEntries(SCENE_FIELDS.map(name => [`scene.${name}`, this.scene[name]] as const))
        : {}),
      parameters,
      ...outputViews
    };
  }

  /** Checks device storage limits before declaring the per-frame passes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, cellCount, output} = this;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.scene));
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    const scratchBytes =
      cellCount * getSplatVoxelScratchStride(output) * Uint32Array.BYTES_PER_ELEMENT;
    for (const [name, bytes] of [
      ['voxel scratch', scratchBytes],
      ['diagnostics scratch', SPLAT_VOXEL_DIAGNOSTIC_WORDS * Uint32Array.BYTES_PER_ELEMENT],
      ...(!this.parameters ? [['parameter scratch', this.initialValues.byteLength] as const] : [])
    ] as const) {
      validateCapacity(
        id,
        `${name} allocation byteLength`,
        bytes,
        0,
        graph.device.limits.maxBufferSize,
        'device maxBufferSize'
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce grid.dimensions or request fewer voxel fields'
      );
    }
    return getSplatVoxelNodes(graph, {
      id,
      cellCount,
      scene: this.scene,
      dimensions: this.dimensions,
      maximumReachCells: this.maximumReachCells,
      parameters: this.parameters,
      initialValues: this.initialValues,
      output,
      densityUnitExponent: this.densityUnitExponent,
      occupancyUnitExponent: this.occupancyUnitExponent
    });
  }
}
