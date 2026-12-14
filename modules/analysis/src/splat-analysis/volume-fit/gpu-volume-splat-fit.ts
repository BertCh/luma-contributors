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
import type {
  GPUApproximationStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSplatScene} from '../operations/splat-scene';
import {
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  type GPUSplatVoxelGrid
} from '../operations/splat-voxel-grid';
import {VOLUME_SPLAT_FIT_WEIGHTS_PER_SPLAT} from './volume-fit-kernels';
import {
  getVolumeSplatFitNodes,
  VOLUME_SPLAT_FIT_FINAL_CHECK_NODES,
  VOLUME_SPLAT_FIT_NODE_ALLOWANCE,
  VOLUME_SPLAT_FIT_NODES_PER_ITERATION,
  type VolumeSplatFitLayout
} from './volume-fit-nodes';
import {
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE,
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS,
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS,
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS,
  GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH,
  GPU_VOLUME_SPLAT_FIT_TILE_SIZE,
  VOLUME_SPLAT_FIT_ID
} from './volume-fit-parameters';

export type GPUVolumeSplatFitStatus = Required<
  GPUIterationStatusPort & GPUInvalidStatusPort & GPUApproximationStatusPort
> & {
  /** One when the frame settings and at least one unmasked density are usable. */
  validity: GPUStatusScalar;
};

export type GPUVolumeSplatFitOutput = {
  /** Fixed-length standard scene columns. The rotation of every row is [1, 0, 0, 0]. */
  splats: Pick<GPUSplatScene, 'positions' | 'scales' | 'rotations' | 'opacities'>;
  /** One row holding the peak usable input density. Multiply each opacity by this value. */
  densityScale: GraphDataView<'float32'>;
  /** Rows are x-fastest 4×4×4 tiles, clipped at the volume boundary. */
  error: {
    maximumAbsoluteError: GraphDataView<'float32'>;
    rootMeanSquaredError: GraphDataView<'float32'>;
    /** Uses the whole-volume peak; exact matches report +Infinity. */
    peakSignalToNoiseRatio: GraphDataView<'float32'>;
    /** Number of usable voxels in each tile. Zero means all three metrics are NaN. */
    validCount: GraphDataView<'uint32'>;
    /** One if a normalized tail may underflow before scaling to density units. All metrics are NaN. */
    precisionLimited: GraphDataView<'uint32'>;
  };
  /** One uint32 row per field. invalidCount excludes voxels masked out by input validity. */
  status: GPUVolumeSplatFitStatus;
};

export type GPUVolumeSplatFitProps = {
  id?: string;
  /** The bounded dense route evaluates the contribution of every splat at every sampled voxel. */
  search: 'exhaustive';
  /** Along x, y, z. Voxels are packed x fastest and sampled at their centres. */
  dimensions: GPUSplatVoxelGrid['dimensions'];
  spatialContext?: GPUSpatialContext;
  volume: {
    /** Nonnegative float32 density; normal values up to the named maximum, or zero. */
    values: GraphDataView<'float32'>;
    /** Nonzero includes the voxel. Zero skips it before checking the density. */
    validity?: GraphDataView<'uint32'>;
  };
  splatCount: number;
  batchSize: number;
  maximumIterations: number;
  /** Float32 view packed with getGPUVolumeSplatFitParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUVolumeSplatFitOutput;
};

const SPLAT_FIELDS = ['positions', 'scales', 'rotations', 'opacities'] as const;
const ERROR_FIELDS = [
  'maximumAbsoluteError',
  'rootMeanSquaredError',
  'peakSignalToNoiseRatio',
  'validCount',
  'precisionLimited'
] as const;
const STATUS_FIELDS = [
  'validity',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'approximation'
] as const;

/** @internal Resolve the coordinate contract shared by standalone and sequence fits. */
export function resolveVolumeSplatFitSpatialContext(
  id: string,
  spatialContext: GPUSpatialContext | undefined
): GPUSpatialContext {
  return resolveGPUSpatialContext(id, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native']
  });
}

/**
 * Fits a fixed budget of axis-aligned 3D Gaussians to scalar density with projected Adam on
 * mean squared error. The field is the sum of unnormalized Gaussians with nonnegative peak
 * amplitudes. Centres stay in the sampled extent, scales in [0.25, 8192] voxels and amplitudes
 * in [0, densityScale]. A seeded density-weighted sample initializes the centres with replacement.
 * Training uses all usable voxels when they fit in the minibatch, otherwise uniformly sampled
 * usable voxels with replacement. Each encoding starts a new fit. Zero iterations publishes
 * the initialization. Loss-plateau stopping applies only to full batches and checks the final
 * projected iterate at the budget. An all-zero usable
 * volume is solved without updates; unusable frames have zero validity, neutral scene rows,
 * zero densityScale and empty error tiles. Approximation is one for usable positive-density fits.
 *
 * Reference tier, at most 64 splats, 2^20 voxels, 256 batch rows and 128 updates. The measured
 * error covers all usable voxels and the published float32 geometry, including partial edge
 * tiles. Tiles with a potentially underflowed normalized tail have unavailable error metrics.
 * Compile-time: search, dimensions, spatialContext, splatCount, batchSize, maximumIterations,
 * id and view identities, shapes and presence. Per-frame: volume values and validity, origin,
 * cellSize, initialSigma, learningRate, tolerance and seed via parameters.
 */
export class GPUVolumeSplatFit implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly plan: ReturnType<typeof prepareVolumeSplatFit>;

  constructor(inputProps: GPUVolumeSplatFitProps) {
    this.plan = prepareVolumeSplatFit(inputProps);
    this.id = this.plan.id;
    this.spatialContext = this.plan.props.spatialContext;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateVolumeSplatFitGraph(graph, this.plan);
    const {id, props, layout} = this.plan;
    return getVolumeSplatFitNodes(graph, id, props, layout);
  }
}

/** @internal Validate and snapshot the shared single-frame fit contract. */
export function prepareVolumeSplatFit(inputProps: GPUVolumeSplatFitProps) {
  const captured = captureConstructionFields(inputProps, [
    'id',
    'search',
    'dimensions',
    'spatialContext',
    'volume',
    'splatCount',
    'batchSize',
    'maximumIterations',
    'parameters',
    'output'
  ]);
  const id = captured.id ?? VOLUME_SPLAT_FIT_ID;
  validateRequirement(id, captured.search === 'exhaustive', "search must be 'exhaustive'");
  const spatialContext = resolveVolumeSplatFitSpatialContext(id, captured.spatialContext);

  validateRequirement(
    id,
    Array.isArray(captured.dimensions) && captured.dimensions.length === 3,
    'dimensions must have 3 axes'
  );
  const dimensions = Object.freeze([
    captured.dimensions[0],
    captured.dimensions[1],
    captured.dimensions[2]
  ] as const);
  for (const [axis, dimension] of dimensions.entries()) {
    validateCapacity(
      id,
      `dimensions[${axis}]`,
      dimension,
      1,
      GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
      'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'
    );
  }
  const [columns, rows, layers] = dimensions;
  const voxelCount = columns * rows * layers;
  validateCapacity(
    id,
    'dimensions voxel count',
    voxelCount,
    1,
    GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS,
    'GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS'
  );

  const {splatCount, batchSize, maximumIterations, parameters} = captured;
  validateCapacity(
    id,
    'splatCount',
    splatCount,
    1,
    GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS,
    'GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS'
  );
  validateCapacity(
    id,
    'batchSize',
    batchSize,
    1,
    GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE,
    'GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE'
  );
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS,
    'GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS'
  );
  const estimatedCommandNodeCount =
    VOLUME_SPLAT_FIT_NODE_ALLOWANCE +
    maximumIterations * VOLUME_SPLAT_FIT_NODES_PER_ITERATION +
    (maximumIterations > 0 ? VOLUME_SPLAT_FIT_FINAL_CHECK_NODES : 0);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);

  validateRequirement(
    id,
    captured.volume != null && typeof captured.volume === 'object',
    'volume must be given as an object'
  );
  const volume = captureConstructionFields(captured.volume, ['values', 'validity']);
  validateRequirement(
    id,
    captured.output != null && typeof captured.output === 'object',
    'output must be given as an object'
  );
  const outputFields = captureConstructionFields(captured.output, [
    'splats',
    'densityScale',
    'error',
    'status'
  ]);
  validateRequirement(
    id,
    outputFields.splats != null && typeof outputFields.splats === 'object',
    'output.splats must be given as an object'
  );
  validateRequirement(
    id,
    outputFields.error != null && typeof outputFields.error === 'object',
    'output.error must be given as an object'
  );
  validateRequirement(
    id,
    outputFields.status !== null && typeof outputFields.status === 'object',
    'output.status must be an object'
  );
  const output = Object.freeze({
    splats: captureConstructionFields(outputFields.splats, SPLAT_FIELDS),
    densityScale: outputFields.densityScale,
    error: captureConstructionFields(outputFields.error, ERROR_FIELDS),
    status: captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS)
  });

  const tileColumns = Math.ceil(columns / GPU_VOLUME_SPLAT_FIT_TILE_SIZE);
  const tileRows = Math.ceil(rows / GPU_VOLUME_SPLAT_FIT_TILE_SIZE);
  const tileCount = tileColumns * tileRows * Math.ceil(layers / GPU_VOLUME_SPLAT_FIT_TILE_SIZE);
  const outputLayouts = [
    ['output.splats.positions', output.splats.positions, 'float32x3', splatCount],
    ['output.splats.scales', output.splats.scales, 'float32x3', splatCount],
    ['output.splats.rotations', output.splats.rotations, 'float32x4', splatCount],
    ['output.splats.opacities', output.splats.opacities, 'float32', splatCount],
    ['output.densityScale', output.densityScale, 'float32', 1],
    ...ERROR_FIELDS.map(
      name =>
        [
          `output.error.${name}`,
          output.error[name],
          name === 'validCount' || name === 'precisionLimited' ? 'uint32' : 'float32',
          tileCount
        ] as const
    ),
    ...STATUS_FIELDS.map(
      name => [`output.status.${name}`, output.status[name], 'uint32', 1] as const
    )
  ] as const;
  for (const [name, view, format, length] of [
    ['volume.values', volume.values, 'float32', voxelCount],
    ...(volume.validity === undefined
      ? []
      : [['volume.validity', volume.validity, 'uint32', voxelCount] as const]),
    ['parameters', parameters, 'float32', GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH],
    ...outputLayouts
  ] as const) {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    validateViewLength(id, name, view, length);
  }

  const inputs = {'volume.values': volume.values, 'volume.validity': volume.validity, parameters};
  const outputs = Object.fromEntries(outputLayouts.map(([name, view]) => [name, view]));
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs);
  validateWritableBuffersDisjointFromReadOnly(
    id,
    Object.fromEntries(SPLAT_FIELDS.map(name => [`output.splats.${name}`, output.splats[name]])),
    {'output.status.validity': output.status.validity}
  );
  const layout: VolumeSplatFitLayout = {
    voxelCount,
    tileCount,
    tileColumns,
    tileRows,
    weightCount: splatCount * VOLUME_SPLAT_FIT_WEIGHTS_PER_SPLAT,
    batchCount: Math.min(batchSize, voxelCount)
  };
  const props = Object.freeze({
    ...captured,
    dimensions,
    spatialContext,
    volume,
    output
  });
  return {id, props, layout, inputs, outputs, estimatedCommandNodeCount};
}

/** @internal Preflight one shared fit before the caller declares its graph nodes. */
export function validateVolumeSplatFitGraph<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, layout, inputs, outputs}: ReturnType<typeof prepareVolumeSplatFit>
): void {
  validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
  for (const [name, wordCount] of [
    ['voxel scratch', layout.voxelCount],
    ['batch terms scratch', layout.batchCount * (layout.weightCount + 1)],
    ['packed importance prefix scratch', 2 * layout.voxelCount]
  ] as const) {
    const byteLength = wordCount * Float32Array.BYTES_PER_ELEMENT;
    validateCapacity(
      id,
      `${name} byteLength`,
      byteLength,
      0,
      graph.device.limits.maxBufferSize,
      'device maxBufferSize'
    );
    validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, 'reduce the fit size');
  }
}
