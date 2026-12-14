// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {GPUCompletenessStatusPort} from '../../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateSpectralPoissonPlanarCRS} from '../../spectral-poisson/spectral-poisson-parameters';
import {getVolumeGradientBrickBoundsNode} from './volume-gradient-brick-kernel';
import {getVolumeGradientNodes} from './volume-gradient-kernels';
import {
  getVolumeGradientBrickCounts,
  GPU_VOLUME_GRADIENT_MAXIMUM_BRICK_AXIS,
  GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES,
  GPU_VOLUME_GRADIENT_PARAMETER_LENGTH,
  VOLUME_GRADIENT_ID,
  VOLUME_GRADIENT_MINIMUM_UPSTREAM_AXIS,
  packVolumeGradientSpacing,
  type GPUVolumeGradientGrid
} from './volume-gradient-parameters';

const BOUNDARIES = ['one-sided', 'periodic'] as const;
const STATUS_FIELDS = ['complete'] as const;

export type GPUVolumeGradientBoundary = (typeof BOUNDARIES)[number];
export type GPUVolumeGradientStatus = Required<Pick<GPUCompletenessStatusPort, 'complete'>>;

/** Caller-owned bounds on the original scalar samples, one row per brick in x-fastest order. */
export type GPUVolumeGradientBrickBoundsOutput = {
  /** Integer width, height and depth in samples, each from 1 to 8. High-edge bricks are clipped. */
  brickSize: GPUVolumeGradientGrid['dimensions'];
  /** Minimum finite, valid source value, or NaN when the brick contains none. */
  minimum: GraphDataView<'float32'>;
  /** Maximum finite, valid source value, or NaN when the brick contains none. */
  maximum: GraphDataView<'float32'>;
  /** One if at least one source value in the brick is finite and valid, otherwise zero. */
  validity: GraphDataView<'uint32'>;
};

/** Caller-owned packed sample bands, with an optional set of brick bands. */
export type GPUVolumeGradientOutput = {
  /** Signed x, y and z derivatives in field units per native distance. Invalid rows have three NaNs. */
  gradient: GraphDataView<'float32x3'>;
  /** One for a usable gradient, zero for a missing stencil sample or unusable arithmetic/settings. */
  validity: GraphDataView<'uint32'>;
  /** `complete` certifies the dense gradient and validity classification for usable spacings. */
  status: GPUVolumeGradientStatus;
  /** Optional bounds computed independently of gradient stencils and runtime spacing. */
  brickBounds?: GPUVolumeGradientBrickBoundsOutput;
};

export type GPUVolumeGradientProps = {
  id?: string;
  grid: GPUVolumeGradientGrid;
  /** Packed scalar samples at x + width * (y + height * z). */
  values: GraphDataView<'float32'>;
  /** Packed sample flags. Nonzero keeps a finite sample. */
  validity?: GraphDataView<'uint32'>;
  /** Required edge convention. Applied independently on each axis. */
  boundary: GPUVolumeGradientBoundary;
  /** Optional three-word float32 view supplying runtime spacing in place of grid.spacing. */
  parameters?: GraphDataView<'float32'>;
  /** Local Cartesian frame with a native metric and linear axis spacings. */
  spatialContext?: GPUSpatialContext;
  output: GPUVolumeGradientOutput;
};

/**
 * Estimates the metric gradient of a regular, axis-aligned Cartesian scalar volume. Uses centered
 * differences inside the grid. `one-sided` uses a three-point, second-order edge stencil, or
 * the shared secant for a two-sample axis. `periodic` wraps the centered neighbors, giving zero
 * on a two-sample axis when its opposite sample is usable. A singleton axis contributes zero.
 * The center and all distinct samples used by the stencils must be finite and valid. A bad
 * runtime spacing invalidates every row and clears `complete`. Missing samples and nonfinite
 * computed differences are represented by row validity in an otherwise complete dense result.
 * Float32 arithmetic can lose precision for large offsets or flush tiny values. Stencil
 * differences must fit in finite float32 before spacing is applied. For example, the two-point
 * secant between −2^127 and +2^127 is outside the supported range even at spacing 2, where the
 * mathematical derivative fits in float32.
 *
 * Per-frame: contents of values, validity and parameters. Without parameters the validated
 * construction spacing is uploaded. Compile-time: id, grid dimensions, boundary, spatialContext,
 * brick size, and view presence, identities and layouts. Optional brick bounds use finite source
 * samples with nonzero input validity (when supplied). They use the original volume, with no
 * stencil halo or periodic wrapping, and are published even when runtime spacing is unusable.
 * Bounds are exact for the stored finite float32 samples, including subnormals and signed zeros.
 * Work and scratch are linear in the admitted grid.
 */
export class GPUVolumeGradient implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly dimensions: GPUVolumeGradientGrid['dimensions'];
  private readonly differenceDimensions: GPUVolumeGradientGrid['dimensions'] | undefined;
  private readonly sampleCount: number;
  private readonly boundary: GPUVolumeGradientBoundary;
  private readonly spacing: GraphDataView<'float32'> | Float32Array;
  private readonly values: GraphDataView<'float32'>;
  private readonly validity: GraphDataView<'uint32'> | undefined;
  private readonly output: GPUVolumeGradientOutput;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUVolumeGradientProps) {
    const {
      id = VOLUME_GRADIENT_ID,
      grid,
      boundary,
      values,
      validity,
      parameters,
      spatialContext,
      output
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'boundary',
      'values',
      'validity',
      'parameters',
      'spatialContext',
      'output'
    ]);
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    const {frame} = this.spatialContext;
    if (frame?.kind === 'crs' && frame.crs) {
      validateSpectralPoissonPlanarCRS(`${id} spatialContext.frame.crs`, {authority: frame.crs});
    }
    validateOption(id, 'boundary', boundary, BOUNDARIES);
    this.boundary = boundary;

    validateRequirement(id, grid != null, 'grid must be given');
    const gridFields = captureConstructionFields(grid, ['dimensions', 'spacing']);
    const dimensions = gridFields.dimensions;
    validateRequirement(
      id,
      (Array.isArray(dimensions) || ArrayBuffer.isView(dimensions)) && dimensions.length === 3,
      'grid.dimensions must contain exactly three axis lengths'
    );
    const [width, height, depth] = [dimensions[0], dimensions[1], dimensions[2]];
    this.dimensions = [width, height, depth];
    for (const [axis, length] of this.dimensions.entries()) {
      validateCapacity(
        id,
        `grid.dimensions[${axis}]`,
        length,
        1,
        GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES,
        'GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES'
      );
    }
    this.sampleCount = width * height * depth;
    validateMaximumCount(
      id,
      'grid sample count',
      this.sampleCount,
      GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES,
      'GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES'
    );
    if (this.dimensions.some(length => length >= VOLUME_GRADIENT_MINIMUM_UPSTREAM_AXIS)) {
      this.differenceDimensions = [
        Math.max(width, VOLUME_GRADIENT_MINIMUM_UPSTREAM_AXIS),
        Math.max(height, VOLUME_GRADIENT_MINIMUM_UPSTREAM_AXIS),
        Math.max(depth, VOLUME_GRADIENT_MINIMUM_UPSTREAM_AXIS)
      ];
      const [differenceWidth, differenceHeight, differenceDepth] = this.differenceDimensions;
      validateMaximumCount(
        id,
        'grid padded sample count',
        differenceWidth * differenceHeight * differenceDepth,
        GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES,
        'GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES'
      );
    }
    const initialSpacing = packVolumeGradientSpacing(id, 'grid.spacing', gridFields.spacing);

    validateSinglePackedView(values, ['float32'], `${id} values`, id);
    validateViewLength(id, 'values', values, this.sampleCount);
    if (validity !== undefined) {
      validateSinglePackedView(validity, ['uint32'], `${id} validity`, id);
      validateViewLength(id, 'validity', validity, this.sampleCount);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
      validateViewLength(id, 'parameters', parameters, GPU_VOLUME_GRADIENT_PARAMETER_LENGTH);
    }
    this.values = values;
    this.validity = validity;
    this.spacing = parameters ?? initialSpacing;

    validateRequirement(id, output != null, 'output must be given');
    const result = captureConstructionFields(output, [
      'gradient',
      'validity',
      'status',
      'brickBounds'
    ]);
    validateSinglePackedView(result.gradient, ['float32x3'], `${id} output.gradient`, id);
    validateViewLength(id, 'output.gradient', result.gradient, this.sampleCount);
    validateSinglePackedView(result.validity, ['uint32'], `${id} output.validity`, id);
    validateViewLength(id, 'output.validity', result.validity, this.sampleCount);
    validateRequirement(
      id,
      result.status !== null && typeof result.status === 'object',
      'output.status must provide complete in an object'
    );
    const status = captureWritableStatusFields(id, result.status, STATUS_FIELDS);
    validateSinglePackedView(status.complete, ['uint32'], `${id} output.status.complete`, id);
    validateViewLength(id, 'output.status.complete', status.complete, 1);
    const brickBounds =
      result.brickBounds === undefined
        ? undefined
        : captureVolumeGradientBrickBounds(id, this.dimensions, result.brickBounds);
    this.output = {...result, status, brickBounds};

    const inputs = {values, validity, parameters};
    const outputs = {
      'output.gradient': result.gradient,
      'output.validity': result.validity,
      'output.status.complete': status.complete,
      'output.brickBounds.minimum': brickBounds?.minimum,
      'output.brickBounds.maximum': brickBounds?.maximum,
      'output.brickBounds.validity': brickBounds?.validity
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);
    validateWritableImportHandles(id, outputs, inputs);
    this.views = {...inputs, ...outputs};
    // Gradient publication, optional padded differences with preparation, spacing upload and bounds.
    this.estimatedCommandNodeCount =
      1 + (this.differenceDimensions ? 2 : 0) + (parameters ? 0 : 1) + Number(Boolean(brickBounds));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Preflights graph ownership, dense storage and the device's volume-axis limit. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      dimensions,
      differenceDimensions,
      sampleCount,
      boundary,
      spacing,
      values,
      validity,
      output
    } = this;
    const {device} = graph;
    validateRequirement(id, device.type === 'webgpu', 'device must support WebGPU');
    const maximumVolumeAxis = device.limits.maxTextureDimension3D;
    for (const [axis, length] of dimensions.entries()) {
      validateMaximumCount(
        id,
        `grid.dimensions[${axis}] (maximumVolumeAxis from device maxTextureDimension3D)`,
        length,
        maximumVolumeAxis
      );
    }
    validateMaximumCount(
      id,
      'gradient publication storage binding count',
      5 + Number(Boolean(validity)) + Number(Boolean(differenceDimensions)),
      device.limits.maxStorageBuffersPerShaderStage,
      'device maxStorageBuffersPerShaderStage'
    );
    validateGraphChunkBindingRanges(graph, id, this.views);
    for (const [name, view] of Object.entries(this.views)) {
      if (view) {
        validateCapacity(
          id,
          `${name} buffer byteLength`,
          view.buffer.byteLength,
          1,
          device.limits.maxBufferSize,
          'device maxBufferSize'
        );
      }
    }
    if (spacing instanceof Float32Array) {
      validateGPUStorageBindingByteLength(
        device,
        id,
        'grid.spacing upload',
        spacing.byteLength,
        'use a device that can bind all three spacings'
      );
      validateCapacity(
        id,
        'grid.spacing upload byteLength',
        spacing.byteLength,
        1,
        device.limits.maxBufferSize,
        'device maxBufferSize'
      );
    }
    if (differenceDimensions) {
      validateRequirement(
        id,
        device.limits.maxComputeWorkgroupSizeX >= 256 &&
          device.limits.maxComputeInvocationsPerWorkgroup >= 256,
        'grid padded gradient must meet GPUFiniteDifference3D device limits (256 invocations)'
      );
      // GPUFiniteDifference3D refuses an oversized chunk only after the scratch is declared.
      const paddedGradientByteLength =
        differenceDimensions[0] * differenceDimensions[1] * differenceDimensions[2] * 16;
      validateGPUStorageBindingByteLength(
        device,
        id,
        'grid padded gradient',
        paddedGradientByteLength,
        'use a smaller grid or a device with a larger storage binding'
      );
      validateCapacity(
        id,
        'grid padded gradient byteLength',
        paddedGradientByteLength,
        1,
        device.limits.maxBufferSize,
        'device maxBufferSize'
      );
    }
    // This pass binds only caller views and can preflight before gradient scratch is declared.
    const brickBoundsNode = output.brickBounds
      ? getVolumeGradientBrickBoundsNode(graph, {
          id,
          dimensions,
          values,
          validity,
          output: output.brickBounds
        })
      : undefined;
    const nodes = getVolumeGradientNodes(graph, {
      id,
      dimensions,
      differenceDimensions,
      sampleCount,
      boundary,
      spacing,
      values,
      validity,
      output
    });
    return brickBoundsNode ? [...nodes, brickBoundsNode] : nodes;
  }
}

function captureVolumeGradientBrickBounds(
  id: string,
  dimensions: GPUVolumeGradientGrid['dimensions'],
  output: GPUVolumeGradientBrickBoundsOutput
): GPUVolumeGradientBrickBoundsOutput {
  validateRequirement(
    id,
    output !== null && typeof output === 'object',
    'output.brickBounds must provide brickSize, minimum, maximum and validity in an object'
  );
  const {brickSize, minimum, maximum, validity} = captureConstructionFields(output, [
    'brickSize',
    'minimum',
    'maximum',
    'validity'
  ]);
  validateRequirement(
    id,
    (Array.isArray(brickSize) || ArrayBuffer.isView(brickSize)) && brickSize.length === 3,
    'output.brickBounds.brickSize must contain exactly three axis lengths'
  );
  const capturedSize = [brickSize[0], brickSize[1], brickSize[2]] as const;
  for (const [axis, length] of capturedSize.entries()) {
    validateCapacity(
      id,
      `output.brickBounds.brickSize[${axis}]`,
      length,
      1,
      GPU_VOLUME_GRADIENT_MAXIMUM_BRICK_AXIS,
      'GPU_VOLUME_GRADIENT_MAXIMUM_BRICK_AXIS'
    );
  }
  const [brickColumns, brickRows, brickLayers] = getVolumeGradientBrickCounts(
    dimensions,
    capturedSize
  );
  const brickCount = brickColumns * brickRows * brickLayers;
  validateSinglePackedView(minimum, ['float32'], `${id} output.brickBounds.minimum`, id);
  validateViewLength(id, 'output.brickBounds.minimum', minimum, brickCount);
  validateSinglePackedView(maximum, ['float32'], `${id} output.brickBounds.maximum`, id);
  validateViewLength(id, 'output.brickBounds.maximum', maximum, brickCount);
  validateSinglePackedView(validity, ['uint32'], `${id} output.brickBounds.validity`, id);
  validateViewLength(id, 'output.brickBounds.validity', validity, brickCount);
  return {brickSize: capturedSize, minimum, maximum, validity};
}
