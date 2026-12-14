// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {getAnalysisConvolutionSupport} from '../../analysis-core/kernels/analysis-spectral-limits';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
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
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSplatWritableStatus, type GPUSplatScene} from '../operations/splat-scene';
import {createDepthTerrainAnchorNodes} from './depth-terrain-anchor-nodes';
import {
  COLOR_TILE_AXIS,
  DEPTH_ANCHOR_WORKGROUP_SIZE,
  DEPTH_TERRAIN_ANCHOR_ID,
  GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH,
  HISTOGRAM_SUBBINS
} from './depth-terrain-anchor-parameters';

const STATUS_FIELDS = ['complete', 'approximation'] as const;
const SPLAT_FIELDS = [
  'positions',
  'scales',
  'rotations',
  'opacities',
  'colors',
  'semanticIds',
  'mask'
] as const;
const OUTPUT_FIELDS = [
  'curve',
  'range',
  'correction',
  'validity',
  'pixelClasses',
  'splats',
  'status'
] as const;
const INPUT_FIELDS = [
  'parameters',
  'predictedDepth',
  'modelValidity',
  'terrainRange',
  'terrainValidity',
  'skyMask',
  'objectMask',
  'normals',
  'colors',
  'modelComplete',
  'terrainComplete'
] as const;

const MAXIMUM_STORAGE_BINDINGS = 8;
// One clear and accumulation, with the same lane count as sort and reduction.
const HISTOGRAM_NODE_COUNT = 2;
const PRIMITIVE_WORKGROUP_SIZE = 256;
// Eight four-bit digits, each with a histogram, scatter, and at most seven scan dispatches
// for a scratch table of at most sixteen entries per original pixel workgroup.
const MAXIMUM_SORT_NODES = 8 * (2 + 7);
const MAXIMUM_REDUCTION_NODES = 6;
// A histogram domain needs a uint32 upper endpoint. Tap count and coordinates use signed indexing.
const MAXIMUM_QUANTILE_BINS = Math.floor(0xffffffff / HISTOGRAM_SUBBINS);
const MAXIMUM_TAP_RADIUS = Math.floor((0x7fffffff - 1) / 2);
// Allows the default radius at UHD while bounding direct fallback for long image axes.
const MAXIMUM_DIRECT_CORRECTION_TAP_VISITS = 2 ** 30;
// Pixel centers must be representable as half integers. Packed pixel scratch addresses four words.
const MAXIMUM_IMAGE_AXIS = 2 ** 23;
const MAXIMUM_IMAGE_PIXELS = Math.floor(0xffffffff / 4);

type CorrectionConvolution = {
  radius: number;
  strategy: 'direct' | 'fft';
  maximumNodeCount: number;
};

type SplatOutput = Required<Omit<GPUSplatScene, 'colors'>> & {
  colors: GraphDataView<'float32x4'>;
};

/** Caller-owned packed GPU destinations. Status fields are one-row uint32 views. */
export type GPUDepthTerrainAnchorOutput = {
  /** One (log predicted ray, log DEM range) pair per quantile bin. Empty bins are NaN pairs. */
  curve: GraphDataView<'float32x2'>;
  /** Corrected range in meters. DEM fallback when applicable. NaN if no usable range exists. */
  range: GraphDataView<'float32'>;
  /** Multiplicative correction. One with insufficient support, NaN if the factor is outside normal float32. */
  correction: GraphDataView<'float32'>;
  /** One for a finite nonnegative published range, including a zero-distance DEM hit. */
  validity: GraphDataView<'uint32'>;
  /** Per-pixel value from GPU_DEPTH_TERRAIN_PIXEL_CLASS. */
  pixelClasses: GraphDataView<'uint32'>;
  /** Fixed strided scene rows. Only retained Object samples have a nonzero scene mask. */
  splats: SplatOutput;
  /**
   * complete certifies that a usable fit and its derived image were produced. It is zero when
   * there is insufficient fit support, invalid packed parameters, or an incomplete input.
   * approximation is one when the result uses histogram-quantized medians.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

/** Inputs and destinations on one shared camera grid, row zero at the top. */
export type GPUDepthTerrainAnchorProps = {
  id?: string;
  /** The graph's WebGPU device, used to preflight storage and dispatch limits at construction. */
  device: Device;
  /** Local Cartesian ENU coordinates in meters with the native metric. */
  spatialContext?: GPUSpatialContext;
  width: number;
  height: number;
  /** Number of empirical log-ray quantile bins. Defaults to 32. Limits follow device storage. */
  binCount?: number;
  /** Gaussian half-width in pixels, default 12. Zero uses unsmoothed residuals.
   * Direct passes may visit at most 1,073,741,824 taps combined across both axes and fields. */
  correctionRadius?: number;
  /** Center pixel of each full stride block. Defaults to one, range [1, min(width, height)]. */
  stride?: number;
  /** Packed per-frame view from getGPUDepthTerrainAnchorParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Monocular forward camera z-depth, not Euclidean distance. */
  predictedDepth: GraphDataView<'float32'>;
  /** Nonzero means a model sample is available. The depth must also be finite and positive. */
  modelValidity: GraphDataView<'uint32'>;
  /** Same-camera DEM ray length in meters. Nonfinite or negative values mean no hit. */
  terrainRange: GraphDataView<'float32'>;
  /** Optional DEM hit validity. Zero marks a miss even when terrainRange contains a finite value. */
  terrainValidity?: GraphDataView<'uint32'>;
  /** Optional explicit sky mask. Nonzero is sky, including when also marked as object. */
  skyMask?: GraphDataView<'uint32'>;
  /** Optional foreground mask. Nonzero excludes the pixel from calibration and can force Object. */
  objectMask?: GraphDataView<'uint32'>;
  /** Optional camera-space normals for anisotropic splats. */
  normals?: GraphDataView<'float32x3'>;
  /** Optional little-endian RGBA bytes, one uint32 word per pixel with red in the low byte. */
  colors?: GraphDataView<'uint32'>;
  /** Optional input certificates from the relevant producing stage. Zero suppresses the result. */
  modelComplete?: GPUStatusScalar;
  terrainComplete?: GPUStatusScalar;
  output: GPUDepthTerrainAnchorOutput;
};

type AnchorInputs = Pick<GPUDepthTerrainAnchorProps, (typeof INPUT_FIELDS)[number]>;

export type DepthTerrainAnchorPlan = {
  id: string;
  width: number;
  pixelCount: number;
  stride: number;
  liftWidth: number;
  liftHeight: number;
  binCount: number;
  correctionRadius: number;
  fullFootprintFits: boolean;
  convolutions?: {horizontal: CorrectionConvolution; vertical: CorrectionConvolution};
  inputs: AnchorInputs;
  output: GPUDepthTerrainAnchorOutput;
};

function validateView<
  Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32'
>(id: string, name: string, view: GraphDataView<Format>, format: Format, length: number): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}

/**
 * Calibrates camera z-depth against a same-pose DEM range image, segments near-field foreground,
 * and lifts the retained foreground to Gaussian splats in local ENU. Coordinate inference,
 * model inference and DEM ray casting are separate stages.
 *
 * Compile-time: id, spatialContext, grid dimensions, binCount, correctionRadius,
 * stride, device, and view identities and layouts. Per-frame: all input and parameter contents.
 * The fit uses empirical quantile bins and 256 DEM histogram subdivisions per bin. Sparse knots
 * interpolate in log–log space. Near-camera extrapolation tapers positive scale corrections to
 * one at 15 m when the nearest knot is farther than that. The far tail uses the endpoint ratio.
 * Normalized convolution propagates eligible terrain residuals, with optional residual rejection.
 * An insufficient fit falls back to DEM-only ranges and classes. Incomplete input certificates suppress
 * all results. See the output types for sentinel values and the meaning of status.complete.
 */
export class GPUDepthTerrainAnchor implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly plan: DepthTerrainAnchorPlan;
  private readonly commandNodes = new WeakMap<object, unknown>();
  private readonly boundViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUDepthTerrainAnchorProps) {
    const {
      id = DEPTH_TERRAIN_ANCHOR_ID,
      device,
      spatialContext,
      width,
      height,
      stride = 1,
      binCount = 32,
      correctionRadius = 12,
      output: suppliedOutput
    } = captureConstructionFields(props, [
      'id',
      'device',
      'spatialContext',
      'width',
      'height',
      'stride',
      'binCount',
      'correctionRadius',
      'output'
    ]);
    const inputs = captureConstructionFields(props, INPUT_FIELDS);
    const context: GPUSpatialContext = spatialContext
      ? snapshotConstructionSpatialContext(spatialContext)
      : ({coordinateSpace: 'planar', metric: 'native', units: 'meters'} as const);
    resolveGPUSpatialContext(
      `${id} spatialContext`,
      {...context, units: context.units ?? 'meters'},
      {coordinateSpaces: ['planar'], units: ['meters'], measure: 'distance'}
    );
    validateRequirement(
      id,
      context.frame?.axisOrder === undefined || context.frame.axisOrder === 'enu',
      'spatialContext.frame.axisOrder must be enu when supplied'
    );
    validateRequirement(
      id,
      context.frame?.unit?.metersPerUnit === undefined || context.frame.unit.metersPerUnit === 1,
      'spatialContext.frame.unit must be one meter per coordinate unit'
    );
    validateCapacity(id, 'width', width, 1, MAXIMUM_IMAGE_AXIS, 'float32 pixel centers');
    validateCapacity(id, 'height', height, 1, MAXIMUM_IMAGE_AXIS, 'float32 pixel centers');
    const pixelCount = width * height;
    validateMaximumCount(
      id,
      'width * height',
      pixelCount,
      MAXIMUM_IMAGE_PIXELS,
      'uint32 pixel indexing'
    );
    validateCapacity(id, 'stride', stride, 1, Math.min(width, height));
    validateCapacity(id, 'binCount', binCount, 1, MAXIMUM_QUANTILE_BINS);
    validateCapacity(id, 'correctionRadius', correctionRadius, 0, MAXIMUM_TAP_RADIUS);
    const correctionTapCount = 2 * correctionRadius + 1;
    const fullFootprintFits = correctionTapCount <= Math.min(width, height);
    const liftWidth = Math.floor(width / stride);
    const liftHeight = Math.floor(height / stride);
    const splatCount = liftWidth * liftHeight;

    validateRequirement(id, suppliedOutput != null, 'output must be given');
    const outputFields = captureConstructionFields(suppliedOutput, OUTPUT_FIELDS);
    validateRequirement(id, outputFields.splats != null, 'output.splats must be given');
    validateSplatWritableStatus(id, outputFields.status, STATUS_FIELDS);
    const output = {
      ...outputFields,
      splats: captureConstructionFields(outputFields.splats, SPLAT_FIELDS),
      status: captureConstructionFields(outputFields.status, STATUS_FIELDS)
    };

    validateView(
      id,
      'parameters',
      inputs.parameters,
      'float32',
      GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH
    );
    validateView(id, 'predictedDepth', inputs.predictedDepth, 'float32', pixelCount);
    validateView(id, 'modelValidity', inputs.modelValidity, 'uint32', pixelCount);
    validateView(id, 'terrainRange', inputs.terrainRange, 'float32', pixelCount);
    for (const name of ['terrainValidity', 'skyMask', 'objectMask', 'colors'] as const) {
      if (inputs[name] !== undefined) validateView(id, name, inputs[name], 'uint32', pixelCount);
    }
    if (inputs.normals !== undefined)
      validateView(id, 'normals', inputs.normals, 'float32x3', pixelCount);
    for (const name of ['modelComplete', 'terrainComplete'] as const) {
      if (inputs[name] !== undefined) validateView(id, name, inputs[name], 'uint32', 1);
    }

    const {curve, range, correction, validity, pixelClasses, splats, status} = output;
    validateView(id, 'output.curve', curve, 'float32x2', binCount);
    validateView(id, 'output.range', range, 'float32', pixelCount);
    validateView(id, 'output.correction', correction, 'float32', pixelCount);
    validateView(id, 'output.validity', validity, 'uint32', pixelCount);
    validateView(id, 'output.pixelClasses', pixelClasses, 'uint32', pixelCount);
    validateView(id, 'output.splats.positions', splats.positions, 'float32x3', splatCount);
    validateView(id, 'output.splats.scales', splats.scales, 'float32x3', splatCount);
    validateView(id, 'output.splats.rotations', splats.rotations, 'float32x4', splatCount);
    validateView(id, 'output.splats.opacities', splats.opacities, 'float32', splatCount);
    validateView(id, 'output.splats.colors', splats.colors, 'float32x4', splatCount);
    validateView(id, 'output.splats.semanticIds', splats.semanticIds, 'uint32', splatCount);
    validateView(id, 'output.splats.mask', splats.mask, 'uint32', splatCount);
    for (const name of STATUS_FIELDS)
      validateView(id, `output.status.${name}`, status[name], 'uint32', 1);

    const pixelOutputs = {
      'output.range': range,
      'output.correction': correction,
      'output.validity': validity,
      'output.pixelClasses': pixelClasses
    };
    const geometry = {
      'output.splats.positions': splats.positions,
      'output.splats.scales': splats.scales,
      'output.splats.rotations': splats.rotations,
      'output.splats.opacities': splats.opacities
    };
    const attributes = {
      'output.splats.colors': splats.colors,
      'output.splats.semanticIds': splats.semanticIds,
      'output.splats.mask': splats.mask
    };
    const namedStatus = {
      'output.status.complete': status.complete,
      'output.status.approximation': status.approximation
    };
    const outputs = {
      'output.curve': curve,
      ...pixelOutputs,
      ...geometry,
      ...attributes,
      ...namedStatus
    };
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    for (const pass of [pixelOutputs, geometry, attributes, namedStatus]) {
      validateDisjointWritableViews(id, pass);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);

    validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
    validateRequirement(
      id,
      device.limits.maxStorageBuffersPerShaderStage >= MAXIMUM_STORAGE_BINDINGS,
      `device.limits.maxStorageBuffersPerShaderStage must be at least ${MAXIMUM_STORAGE_BINDINGS}`
    );
    this.boundViews = {...inputs, ...outputs};
    for (const [name, view] of Object.entries(this.boundViews)) {
      if (!view) continue;
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} must have STORAGE buffer usage`
      );
      validateRequirement(
        id,
        view.buffer.byteLength <= device.limits.maxBufferSize,
        `${name} buffer byteLength must be at most device.limits.maxBufferSize (${device.limits.maxBufferSize})`
      );
      const bindingBytes =
        getViewElementOffset(view) * Uint32Array.BYTES_PER_ELEMENT +
        view.length * view.rowByteLength;
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        bindingBytes,
        'use a smaller camera image'
      );
      validateMaximumCount(
        id,
        `${name} storage word count`,
        bindingBytes / Uint32Array.BYTES_PER_ELEMENT,
        0xffffffff,
        'uint32 storage indexing'
      );
    }
    for (const [name, size] of [
      ['image scratch', 16 * pixelCount],
      ['histogram scratch', 4 * binCount * HISTOGRAM_SUBBINS],
      ['Gaussian coefficients', 4 * correctionTapCount]
    ] as const) {
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        size,
        'reduce camera image size or fit shape'
      );
      validateRequirement(
        id,
        size <= device.limits.maxBufferSize,
        `${name} byteLength must be at most device.limits.maxBufferSize (${device.limits.maxBufferSize})`
      );
    }
    const {maxComputeWorkgroupsPerDimension} = device.limits;
    validateCapacity(
      id,
      'device.limits.maxComputeWorkgroupsPerDimension',
      maxComputeWorkgroupsPerDimension
    );
    // Only preflight capacity here. The kernel builder and upstream producers choose the layout.
    const dispatchWorkgroupLimit = maxComputeWorkgroupsPerDimension ** 3;
    validateMaximumCount(
      id,
      'width, height and correctionRadius dispatch workgroups',
      Math.ceil(
        Math.max(pixelCount, binCount + 1, correctionTapCount) / DEPTH_ANCHOR_WORKGROUP_SIZE
      ),
      dispatchWorkgroupLimit,
      'device.limits.maxComputeWorkgroupsPerDimension cubed'
    );
    // Histogram, sort and Gaussian reduction use 256 invocations per workgroup.
    validateRequirement(
      id,
      device.limits.maxComputeInvocationsPerWorkgroup >= PRIMITIVE_WORKGROUP_SIZE &&
        device.limits.maxComputeWorkgroupSizeX >= PRIMITIVE_WORKGROUP_SIZE,
      `device must support at least ${PRIMITIVE_WORKGROUP_SIZE} compute invocations and workgroup X size for histogram, sort and reduction`
    );
    validateMaximumCount(
      id,
      'width, height, binCount and correctionRadius primitive workgroups',
      Math.ceil(
        Math.max(pixelCount, binCount * HISTOGRAM_SUBBINS, correctionTapCount) /
          PRIMITIVE_WORKGROUP_SIZE
      ),
      dispatchWorkgroupLimit,
      'device.limits.maxComputeWorkgroupsPerDimension cubed'
    );
    const planConvolution = (axis: 'horizontal' | 'vertical'): CorrectionConvolution => {
      // An offset outside the image span only touches zero padding. The full Gaussian mass still
      // normalizes the taps; convolution binds the overlapping central slice.
      const radius = Math.min(correctionRadius, (axis === 'horizontal' ? width : height) - 1);
      const tapCount = 2 * radius + 1;
      const support = getAnalysisConvolutionSupport(device, {
        width,
        height,
        kernelWidth: axis === 'horizontal' ? tapCount : 1,
        kernelHeight: axis === 'vertical' ? tapCount : 1,
        boundary: 'zero',
        strategy: 'auto'
      });
      validateRequirement(
        id,
        support.supported && support.strategy !== undefined && support.stats !== undefined,
        `correctionRadius must fit ${axis} GPUConvolution limits: ${support.reason}`
      );
      return {
        radius,
        strategy: support.strategy,
        maximumNodeCount: support.strategy === 'direct' ? 1 : support.stats.fftDispatchCount
      };
    };
    const convolutions =
      correctionRadius > 0
        ? {
            horizontal: planConvolution('horizontal'),
            vertical: planConvolution('vertical')
          }
        : undefined;
    if (convolutions) {
      const directTaps = [convolutions.horizontal, convolutions.vertical]
        .filter(convolution => convolution.strategy === 'direct')
        .reduce((sum, convolution) => sum + 2 * convolution.radius + 1, 0);
      // Both residuals and support visit each tap, including taps that touch zero padding.
      validateMaximumCount(
        id,
        'correctionRadius direct convolution tap visits',
        2 * pixelCount * directTaps,
        MAXIMUM_DIRECT_CORRECTION_TAP_VISITS,
        'reduce correctionRadius or image size'
      );
    }

    this.id = id;
    this.device = device;
    this.plan = {
      id,
      width,
      pixelCount,
      stride,
      liftWidth,
      liftHeight,
      binCount,
      correctionRadius,
      fullFootprintFits,
      convolutions,
      inputs,
      output
    };
    const colorNodes = inputs.colors
      ? 1 + Math.ceil(Math.log2(Math.ceil(stride / COLOR_TILE_AXIS)))
      : 0;
    const correctionNodes = convolutions
      ? 2 +
        MAXIMUM_REDUCTION_NODES +
        2 * (convolutions.horizontal.maximumNodeCount + convolutions.vertical.maximumNodeCount) +
        (fullFootprintFits ? 2 * Math.ceil(Math.log2(correctionTapCount)) : 0)
      : 0;
    this.estimatedCommandNodeCount =
      15 +
      HISTOGRAM_NODE_COUNT +
      MAXIMUM_SORT_NODES +
      Math.ceil(Math.log2(binCount)) +
      Number(inputs.terrainValidity !== undefined) +
      colorNodes +
      correctionNodes;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRequirement(
      this.id,
      graph.device === this.device,
      'device must match the target graph device'
    );
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    validateGraphChunkBindingRanges(graph, this.id, this.boundViews);
    const nodes = Object.freeze(createDepthTerrainAnchorNodes(graph, this.plan));
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}
