// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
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
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {
  REGISTRATION_PYRAMID_PAIR_NODE_COUNT,
  REGISTRATION_PYRAMID_RADIUS
} from '../similarity-registration/registration-pyramid-nodes';
import {
  DENSE_DISPLACEMENT_MOMENT_WORD_COUNT,
  DENSE_DISPLACEMENT_OPERATION,
  DENSE_DISPLACEMENT_PARAMETER_COUNT,
  DENSE_DISPLACEMENT_WORKGROUP_SIZE,
  MAXIMUM_DENSE_DISPLACEMENT_CELL_COUNT,
  MAXIMUM_DENSE_DISPLACEMENT_DIMENSION,
  MAXIMUM_DENSE_DISPLACEMENT_ITERATIONS,
  MAXIMUM_DENSE_DISPLACEMENT_PYRAMID_LEVELS,
  MAXIMUM_DENSE_DISPLACEMENT_RADIUS,
  getDenseDisplacementLevels,
  getDenseDisplacementLinearAffine,
  usesDenseDisplacementIntegerOrigin,
  type DenseDisplacementLevel
} from './dense-displacement-parameters';
import {createDenseDisplacementNodes} from './dense-displacement-nodes';

const STATUS_FIELDS = ['iterationCount', 'iterationLimitReached', 'converged'] as const;

export type GPURasterDenseDisplacementOutput = {
  /** Row-major float32x2, (delta row, delta column) from reference to moving, in pixels. */
  pixelDisplacement: GraphDataView<'float32x2'>;
  /** Row-major float32x2, (delta x, delta y) in the affine's coordinate units. */
  worldDisplacement: GraphDataView<'float32x2'>;
  /** Smaller eigenvalue of the final window-mean gradient normal matrix. Zero for invalid cells. */
  confidence: GraphDataView<'float32'>;
  /** Zero if the reference or final warped center is missing, or the output is nonfinite. */
  validity: GraphDataView<'uint32'>;
  /** A sum of executed warps, a budget exhaustion flag, and convergence for supported data. */
  status: Required<Pick<GPUIterationStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

export type GPURasterDenseDisplacementProps = {
  id?: string;
  /** Common lattice of the two bands. The affine's linear part determines world displacement. */
  grid: GPURasterMetadata;
  reference: GPURasterBufferBand;
  moving: GPURasterBufferBand;
  /** Base radius of the integration window. Default 7. */
  radius?: number;
  /** Gaussian weighting. Default false uses uniform weights. */
  gaussian?: boolean;
  /** Componentwise 3x3 median prefilter before each warp. Default false. */
  prefilter?: boolean;
  /** Warp budget per level. Default 10. A zero budget publishes zero flow with diagnostics. */
  maximumIterations?: number;
  /** Maximum depth including the input. Default 10. Small rasters may use fewer levels. */
  maximumPyramidLevels?: number;
  /** Optional per-frame tolerance and linear affine from `getGPURasterDenseDisplacementParameterValues`. */
  parameters?: GraphDataView<'float32'>;
  output: GPURasterDenseDisplacementOutput;
};

export type DenseDisplacementConfiguration = Omit<
  GPURasterDenseDisplacementProps,
  'id' | 'radius' | 'gaussian' | 'prefilter' | 'maximumIterations' | 'maximumPyramidLevels'
> & {
  id: string;
  radius: number;
  gaussian: boolean;
  prefilter: boolean;
  maximumIterations: number;
  levels: readonly DenseDisplacementLevel[];
};

/**
 * Pyramidal iterative Lucas–Kanade on two calibrated single-band buffer rasters. For a reference
 * pixel at (row, column), sample the moving image at (row + delta row, column + delta column).
 * Warps use bilinear interpolation with edge clamping. Affine translations cancel from vectors.
 *
 * Dimensions, view layouts, band metadata, window settings and budgets are fixed at construction.
 * Band and validity contents can change per frame. When supplied, the parameter view provides
 * the tolerance and the current raster's linear affine. Otherwise the constructor's grid
 * supplies the affine. Use the parameter packer for each new affine.
 *
 * For a multilevel pyramid, a finite centered calibrated magnitude above 2^127 in either band
 * invalidates the frame and clears convergence to guard the Gaussian tap sums. Nonfinite affine
 * arithmetic invalidates the affected output, including cases where overflowing products would
 * cancel in exact arithmetic. Confidence can round to zero when a single local
 * scale cannot represent both gradient axes, even if the exact smaller eigenvalue fits float32.
 */
export class GPURasterDenseDisplacement implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly configuration: DenseDisplacementConfiguration;

  constructor(inputProps: GPURasterDenseDisplacementProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'reference',
      'moving',
      'radius',
      'gaussian',
      'prefilter',
      'maximumIterations',
      'maximumPyramidLevels',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? DENSE_DISPLACEMENT_OPERATION;
    validateRequirement(
      id,
      !!captured.grid && typeof captured.grid === 'object',
      'grid.affine must be six finite values'
    );
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine) && gridFields.affine.length === 6,
      'grid.affine must be six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const reference = captureBufferBand(id, 'reference', captured.reference);
    const moving = captureBufferBand(id, 'moving', captured.moving);
    validateRequirement(
      id,
      !!captured.output && typeof captured.output === 'object',
      'output.status must contain the iteration words'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'pixelDisplacement',
      'worldDisplacement',
      'confidence',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      !!outputFields.status && typeof outputFields.status === 'object',
      'output.status must contain the iteration words'
    );
    const output = {
      ...outputFields,
      status: captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS)
    };
    const radius = captured.radius ?? 7;
    const gaussian = captured.gaussian ?? false;
    const prefilter = captured.prefilter ?? false;
    const maximumIterations = captured.maximumIterations ?? 10;
    const maximumPyramidLevels =
      captured.maximumPyramidLevels ?? MAXIMUM_DENSE_DISPLACEMENT_PYRAMID_LEVELS;
    const cellCount = validateDenseDisplacementGrid(id, grid);

    validateCapacity(id, 'radius', radius, 1, MAXIMUM_DENSE_DISPLACEMENT_RADIUS);
    validateRequirement(id, typeof gaussian === 'boolean', 'gaussian must be a boolean');
    validateRequirement(id, typeof prefilter === 'boolean', 'prefilter must be a boolean');
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      MAXIMUM_DENSE_DISPLACEMENT_ITERATIONS
    );
    validateCapacity(
      id,
      'maximumPyramidLevels',
      maximumPyramidLevels,
      1,
      MAXIMUM_DENSE_DISPLACEMENT_PYRAMID_LEVELS
    );
    validateBand(id, 'reference', reference, cellCount);
    validateBand(id, 'moving', moving, cellCount);
    if (captured.parameters !== undefined) {
      validatePackedLength(
        id,
        'parameters',
        captured.parameters,
        'float32',
        DENSE_DISPLACEMENT_PARAMETER_COUNT
      );
    }
    validatePackedLength(
      id,
      'output.pixelDisplacement',
      output.pixelDisplacement,
      'float32x2',
      cellCount
    );
    validatePackedLength(
      id,
      'output.worldDisplacement',
      output.worldDisplacement,
      'float32x2',
      cellCount
    );
    validatePackedLength(id, 'output.confidence', output.confidence, 'float32', cellCount);
    validatePackedLength(id, 'output.validity', output.validity, 'uint32', cellCount);
    for (const field of STATUS_FIELDS) {
      validatePackedLength(id, `output.status.${field}`, output.status[field], 'uint32', 1);
    }
    const levels = getDenseDisplacementLevels(
      grid.width,
      grid.height,
      maximumIterations ? maximumPyramidLevels : 1
    );
    const configuration = {
      id,
      grid,
      reference,
      moving,
      parameters: captured.parameters,
      output,
      radius,
      gaussian,
      prefilter,
      maximumIterations,
      levels
    };
    const {inputs, outputs} = getNamedViews(configuration);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);
    // Confidence reads final validity in a later pass. WebGPU forbids co-binding the same
    // physical buffer as both read-only storage and writable storage, even at disjoint offsets.
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.confidence': output.confidence},
      {'output.validity': output.validity}
    );

    // Fixed work: two band conversions, summary reset/publication and five diagnostic passes.
    // A common integer origin takes two passes. A pyramid preflight guards the blur tap sums.
    this.estimatedCommandNodeCount =
      9 +
      2 * Number(usesDenseDisplacementIntegerOrigin(reference, moving)) +
      Number(levels.length > 1) +
      Number(captured.parameters === undefined) +
      REGISTRATION_PYRAMID_PAIR_NODE_COUNT * (levels.length - 1) +
      levels.length * (3 + (5 + Number(prefilter)) * maximumIterations);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.configuration = configuration;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, configuration} = this;
    const {inputs, outputs} = getNamedViews(configuration);
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    const limits = graph.device.limits;
    const momentBytes =
      configuration.levels[0].cellCount * DENSE_DISPLACEMENT_MOMENT_WORD_COUNT * 4;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'grid moment scratch',
      momentBytes,
      'reduce grid.width or grid.height'
    );
    validateCapacity(
      id,
      'grid moment scratch bytes (maxBufferSize)',
      momentBytes,
      1,
      limits.maxBufferSize
    );
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= DENSE_DISPLACEMENT_WORKGROUP_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= DENSE_DISPLACEMENT_WORKGROUP_SIZE &&
        limits.maxComputeWorkgroupSizeY >= 8,
      'grid kernels require 256 invocations per workgroup, size X of at least 256 and raster size Y of at least 8'
    );
    validateRequirement(
      id,
      limits.maxStorageBuffersPerShaderStage >= 8,
      'output publication needs a device with at least 8 storage buffers per shader stage'
    );
    // The published stencil uses an 8×8 workgroup with float32 values and uint32 validity.
    const stencilWidth =
      8 + (configuration.levels.length > 1 ? 2 * REGISTRATION_PYRAMID_RADIUS : 0);
    validateRequirement(
      id,
      limits.maxComputeWorkgroupStorageSize >= stencilWidth * 8 * 8,
      `grid gaussian pyramid needs at least ${stencilWidth * 8 * 8} bytes of device workgroup storage`
    );
    validateRequirement(
      id,
      Math.ceil(Math.max(configuration.grid.width, configuration.grid.height) / 8) <=
        limits.maxComputeWorkgroupsPerDimension,
      'grid.width and grid.height exceed the device raster dispatch limit'
    );
    return createDenseDisplacementNodes(graph, configuration);
  }
}

function validateDenseDisplacementGrid(id: string, grid: GPURasterMetadata): number {
  validateCapacity(id, 'grid.width', grid.width, 2, MAXIMUM_DENSE_DISPLACEMENT_DIMENSION);
  validateCapacity(id, 'grid.height', grid.height, 2, MAXIMUM_DENSE_DISPLACEMENT_DIMENSION);
  const cellCount = validateRasterGrid(id, grid);
  validateCapacity(id, 'grid cell count', cellCount, 4, MAXIMUM_DENSE_DISPLACEMENT_CELL_COUNT);
  validateOption(id, 'grid.pixelInterpretation', grid.pixelInterpretation, ['area', 'point']);
  getDenseDisplacementLinearAffine(id, 'grid.affine', grid.affine);
  return cellCount;
}

function captureBufferBand(
  id: string,
  name: string,
  band: GPURasterBufferBand
): GPURasterBufferBand {
  validateRequirement(id, !!band, `${name} must be a packed raster buffer band`);
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  const kind = captured.storage?.kind;
  validateRequirement(id, kind === 'buffer', `${name}.storage.kind must be buffer`);
  const {values} = captureConstructionFields(captured.storage, ['values']);
  const metadata = {
    id: captured.id,
    validity: captured.validity,
    noDataValue: captured.noDataValue,
    scale: captured.scale,
    offset: captured.offset
  };
  // The format and storage view remain correlated in upstream's published raster-band union.
  validateOption(id, `${name}.format`, captured.format, ['float32', 'uint32', 'sint32']);
  switch (captured.format) {
    case 'float32':
      validateSinglePackedView(values, ['float32'], `${id} ${name}.storage.values`);
      return {...metadata, format: 'float32', storage: {kind, values}};
    case 'uint32':
      validateSinglePackedView(values, ['uint32'], `${id} ${name}.storage.values`);
      return {...metadata, format: 'uint32', storage: {kind, values}};
    case 'sint32':
      validateSinglePackedView(values, ['sint32'], `${id} ${name}.storage.values`);
      return {...metadata, format: 'sint32', storage: {kind, values}};
  }
}

function validateBand(
  id: string,
  name: string,
  band: GPURasterBufferBand,
  cellCount: number
): void {
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    `${name}.id must be a nonempty string`
  );
  validateViewLength(id, `${name}.storage.values`, band.storage.values, cellCount);
  if (band.validity !== undefined)
    validatePackedLength(id, `${name}.validity`, band.validity, 'uint32', cellCount);
  validateFiniteNumber(id, `${name}.scale`, band.scale ?? 1);
  validateFiniteNumber(id, `${name}.offset`, band.offset ?? 0);
  if (band.noDataValue === undefined) return;
  if (band.format === 'float32') {
    if (!Number.isNaN(band.noDataValue))
      validateFiniteNumber(id, `${name}.noDataValue`, band.noDataValue);
  } else if (band.format === 'uint32') {
    validateCapacity(id, `${name}.noDataValue`, band.noDataValue, 0, 0xffffffff);
  } else {
    validateCapacity(id, `${name}.noDataValue`, band.noDataValue, -0x80000000, 0x7fffffff);
  }
}

function validatePackedLength(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x2' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}

function getNamedViews({reference, moving, parameters, output}: DenseDisplacementConfiguration) {
  return {
    inputs: {
      'reference.storage.values': reference.storage.values,
      'reference.validity': reference.validity,
      'moving.storage.values': moving.storage.values,
      'moving.validity': moving.validity,
      parameters
    },
    outputs: {
      'output.pixelDisplacement': output.pixelDisplacement,
      'output.worldDisplacement': output.worldDisplacement,
      'output.confidence': output.confidence,
      'output.validity': output.validity,
      'output.status.iterationCount': output.status.iterationCount,
      'output.status.iterationLimitReached': output.status.iterationLimitReached,
      'output.status.converged': output.status.converged
    }
  };
}
