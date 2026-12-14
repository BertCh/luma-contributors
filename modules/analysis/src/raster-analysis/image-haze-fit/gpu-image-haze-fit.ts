// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getAutomaticWGSLKernelWorkgroupSize} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterGrid} from '../raster-band-utils';
import {createImageHazeFitNodes} from './image-haze-fit-nodes';
import {
  GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH,
  HAZE_RADIX_DIGIT_COUNT,
  HAZE_RANK_COUNT,
  HAZE_SKY_KEY_BYTE_COUNT,
  HAZE_WORKGROUP_SIZE
} from './image-haze-fit-parameters';
import {HAZE_GROUP_COUNT} from './image-haze-statistics-kernels';

export type GPUImageHazeFitStatus = GPUApproximationStatusPort &
  GPUCompletenessStatusPort &
  GPUIterationStatusPort &
  GPUInvalidStatusPort;

export type GPUImageHazeFitOutput = {
  /** Three float32 rows in RGB order, in linear intensity units. */
  airlight: GraphDataView<'float32'>;
  /** Three float32 rows in RGB order, in inverse range units. NaN when there is no fit. */
  extinction: GraphDataView<'float32'>;
  /** Unclipped linear RGB, in the source grid's order. */
  dehazed: GraphDataView<'float32x3'>;
  /** One word per pixel. Zero marks missing input, bad parameters or positive range without a fit. */
  validity: GraphDataView<'uint32'>;
  /** Fitted dark radiance, three RGB rows. NaN when there is no fit. */
  darkRadiance?: GraphDataView<'float32'>;
  /** Number of sky pixels in the bright subset used to measure airlight. Zero on fallback. */
  skySampleCount?: GraphDataView<'uint32'>;
  /** Number of distance bands with usable dark tails in all three channels. */
  bandCount?: GraphDataView<'uint32'>;
  /** Optional scalar words. complete certifies a converged fit with measured airlight. */
  status?: GPUImageHazeFitStatus;
};

export type GPUImageHazeFitProps = {
  id?: string;
  device: Device;
  /** The single, already-aligned pixel grid for all bands. */
  grid: GPURasterMetadata;
  /** Calibrated, finite linear intensities in [0, 1]. Each band may carry its own validity. */
  image: {
    red: GPURasterBufferBand<'float32'>;
    green: GPURasterBufferBand<'float32'>;
    blue: GPURasterBufferBand<'float32'>;
  };
  /** Calibrated distance in one consistent unit. A valid zero-range pixel is sky. */
  range: GPURasterBufferBand<'float32'>;
  /** Optional fit selection. Nonzero samples can enter the sky and terrain statistics. */
  mask?: GraphDataView<'uint32'>;
  /** Optional sky preference. With cameraRangeComplete, supply the camera range producer's sky view. */
  skyMask?: GraphDataView<'uint32'>;
  /**
   * Optional camera range producer status.complete word, requiring skyMask. One admits the
   * frame and interprets sky-marked positive infinity as zero-range sky. Any other value
   * invalidates the whole range image because the producer does not certify rays individually.
   */
  cameraRangeComplete?: GraphDataView<'uint32'>;
  /** Packed values from getGPUImageHazeFitParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Square dilation radius in pixels, 0–8. Defaults to Rigi's width-scaled radius capped at 8. */
  depthEdgeRadius?: number;
  /** Budget for Cauchy reweighting rounds, 1–32. Defaults to four. */
  maximumIterations?: number;
  output: GPUImageHazeFitOutput;
};

const MAXIMUM_UINT32 = 0xffffffff;
// The published binary raster dilation supports radii 0–8 with an 8×8 workgroup.
const MAXIMUM_DEPTH_EDGE_RADIUS = 8;
const DILATION_WORKGROUP_SIDE = 8;
// The fit normally uses four rounds. Bound GPU work even when the tolerance is zero.
const MAXIMUM_ROBUST_ITERATIONS = 32;
const STATUS_FIELDS = [
  'approximation',
  'complete',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount'
] as const;

/**
 * Fits the Koschmieder model on aligned RGB and range rasters. Uses bright-sky medians and
 * dark-tail log-distance bands, followed by bounded robust regression and transmission flooring.
 * If sky support is insufficient, airlight is [0.62, 0.70, 0.80]. A fit requires three usable
 * bands, dark-tail contrast and an extinction-sensitive fitted prediction in each channel.
 * Without a fit, airlight remains available, positive-range pixels are invalid, and valid sky
 * is copied through.
 * The iteration budget publishes the current fit when exhausted.
 *
 * Compile-time: device, grid, band metadata, depthEdgeRadius, maximumIterations and view layout.
 * Per-frame: all view contents. Range is supplied explicitly; the affine is preserved through
 * identical source and destination row order, with no coordinate conversion or row reversal.
 */
export class GPUImageHazeFit implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ImageHazeFitPlan;

  constructor(props: GPUImageHazeFitProps) {
    this.plan = resolveImageHazeFitProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, device, namedInputs, namedOutputs, requiredScratchBindingBytes} = this.plan;
    validateRequirement(id, graph.device === device, 'device must match the target graph device');
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'haze fit scratch',
      requiredScratchBindingBytes,
      'use the construction device with its validated limits'
    );
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(namedInputs),
      ...Object.values(namedOutputs)
    ]);
    return createImageHazeFitNodes(graph, this.plan);
  }
}

/** @internal */
export type ImageHazeFitPlan = ReturnType<typeof resolveImageHazeFitProps>;

function resolveImageHazeFitProps(props: GPUImageHazeFitProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'image',
    'range',
    'mask',
    'skyMask',
    'cameraRangeComplete',
    'parameters',
    'depthEdgeRadius',
    'maximumIterations',
    'output'
  ]);
  const id = fields.id ?? 'image-haze-fit';
  const {device, mask, skyMask, cameraRangeComplete, parameters} = fields;
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU');
  validateRequirement(id, Boolean(fields.grid), 'grid must supply width, height and affine');
  const {width, height, affine, pixelInterpretation} = captureConstructionFields(fields.grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation'
  ]);
  validateRequirement(id, Boolean(affine), 'grid must supply width, height and affine');
  const pixelCount = validateRasterGrid(id, {width, height, affine, pixelInterpretation});
  // Four packed scratch words per pixel, addressed by uint32 in WGSL.
  validateMaximumCount(id, 'grid sample word count', 4 * pixelCount, MAXIMUM_UINT32);
  const depthEdgeRadius =
    fields.depthEdgeRadius ??
    Math.min(MAXIMUM_DEPTH_EDGE_RADIUS, Math.max(1, Math.round((3 * width) / 1024)));
  const maximumIterations = fields.maximumIterations ?? 4;
  validateCapacity(id, 'depthEdgeRadius', depthEdgeRadius, 0, MAXIMUM_DEPTH_EDGE_RADIUS);
  validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_ROBUST_ITERATIONS);
  validateRequirement(id, Boolean(fields.image), 'image must supply red, green and blue bands');
  const {red, green, blue} = captureConstructionFields(fields.image, ['red', 'green', 'blue']);
  const namedInputs: Record<string, GraphDataView | undefined> = {
    mask,
    skyMask,
    cameraRangeComplete,
    parameters
  };
  const bands = (
    [
      ['image.red', red],
      ['image.green', green],
      ['image.blue', blue],
      ['range', fields.range]
    ] as const
  ).map(([name, band]) => {
    const captured = captureBand(id, device, name, band, pixelCount);
    namedInputs[`${name}.storage.values`] = captured.values;
    namedInputs[`${name}.validity`] = captured.validity;
    return captured;
  });
  checkView(id, device, 'parameters', parameters, 'float32', GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH);
  if (mask !== undefined) checkView(id, device, 'mask', mask, 'uint32', pixelCount);
  if (skyMask !== undefined) checkView(id, device, 'skyMask', skyMask, 'uint32', pixelCount);
  let cameraRange: {complete: GraphDataView<'uint32'>; sky: GraphDataView<'uint32'>} | undefined;
  if (cameraRangeComplete !== undefined) {
    validateRequirement(id, skyMask != null, 'cameraRangeComplete requires skyMask');
    checkView(id, device, 'cameraRangeComplete', cameraRangeComplete, 'uint32', 1);
    cameraRange = {complete: cameraRangeComplete, sky: skyMask};
  }

  validateRequirement(
    id,
    Boolean(fields.output),
    'output must supply airlight, extinction, dehazed and validity views'
  );
  const suppliedOutput = captureConstructionFields(fields.output, [
    'airlight',
    'extinction',
    'dehazed',
    'validity',
    'darkRadiance',
    'skySampleCount',
    'bandCount',
    'status'
  ]);
  const suppliedStatus = suppliedOutput.status;
  if (suppliedStatus !== undefined) {
    validateRequirement(
      id,
      suppliedStatus !== null && typeof suppliedStatus === 'object',
      'output.status must map supported names to scalar views'
    );
    validateStatusFields(
      id,
      suppliedStatus,
      STATUS_FIELDS,
      field => `output.status.${String(field)} must be one of ${STATUS_FIELDS.join(', ')}`
    );
  }
  const status = suppliedStatus && captureConstructionFields(suppliedStatus, STATUS_FIELDS);
  const output = {...suppliedOutput, status};
  const namedOutputs: Record<string, GraphDataView | undefined> = {};
  for (const [name, format, length, optional] of [
    ['airlight', 'float32', 3, false],
    ['extinction', 'float32', 3, false],
    ['dehazed', 'float32x3', pixelCount, false],
    ['validity', 'uint32', pixelCount, false],
    ['darkRadiance', 'float32', 3, true],
    ['skySampleCount', 'uint32', 1, true],
    ['bandCount', 'uint32', 1, true]
  ] as const) {
    if (!optional || output[name] !== undefined) {
      checkView(id, device, `output.${name}`, output[name], format, length);
      namedOutputs[`output.${name}`] = output[name];
    }
  }
  for (const field of STATUS_FIELDS) {
    const view = status?.[field];
    if (view !== undefined) {
      checkView(id, device, `output.status.${field}`, view, 'uint32', 1);
      namedOutputs[`output.status.${field}`] = view;
    }
  }
  validateDisjointWritableViews(id, namedOutputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, namedInputs);

  const requiredScratchBindingBytes = preflightDevice(
    id,
    device,
    width,
    height,
    pixelCount,
    depthEdgeRadius
  );
  // Preparation, exact sky and RGB radix digits, band summaries, and publication.
  // The allowance includes one dilation node and the two-node single-chunk GPUHistogram.
  const estimatedCommandNodeCount = 38 + 3 * (HAZE_SKY_KEY_BYTE_COUNT + 4 + maximumIterations);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    device,
    width,
    height,
    pixelCount,
    bands,
    depthEdgeRadius,
    maximumIterations,
    parameters,
    mask,
    skyMask,
    cameraRange,
    output,
    namedInputs,
    namedOutputs,
    requiredScratchBindingBytes,
    estimatedCommandNodeCount
  };
}

function captureBand(
  id: string,
  device: Device,
  name: string,
  band: GPURasterBufferBand<'float32'>,
  pixelCount: number
) {
  validateRequirement(id, Boolean(band), `${name} must supply a packed float32 buffer band`);
  const fields = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    fields.format === 'float32' && fields.storage?.kind === 'buffer',
    `${name} must be a packed float32 buffer band`
  );
  const {values} = captureConstructionFields(fields.storage, ['values']);
  checkView(id, device, `${name}.storage.values`, values, 'float32', pixelCount);
  if (fields.validity !== undefined)
    checkView(id, device, `${name}.validity`, fields.validity, 'uint32', pixelCount);
  // A raw NaN is already rejected by the kernel's finite check.
  const noDataValue = Number.isNaN(fields.noDataValue) ? undefined : fields.noDataValue;
  if (noDataValue !== undefined) validateFiniteNumber(id, `${name}.noDataValue`, noDataValue);
  validateFiniteNumber(id, `${name}.scale`, fields.scale ?? 1);
  validateFiniteNumber(id, `${name}.offset`, fields.offset ?? 0);
  return {
    values,
    validity: fields.validity,
    noDataValue,
    scale: fields.scale ?? 1,
    offset: fields.offset ?? 0
  };
}

function checkView(
  id: string,
  device: Device,
  name: string,
  view: GraphDataView | undefined,
  format: 'uint32' | 'float32' | 'float32x3',
  length: number
): void {
  validateRequirement(id, view != null, `${name} must supply a packed ${format} view`);
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
  // The packed binding includes any prefix between its aligned start and this view.
  const bindingBytes =
    getViewElementOffset(view) * Uint32Array.BYTES_PER_ELEMENT + view.length * view.rowByteLength;
  validateGPUStorageBindingByteLength(
    device,
    id,
    name,
    bindingBytes,
    'reduce the bound view length'
  );
  validateMaximumCount(
    id,
    `${name} buffer bytes`,
    view.buffer.byteLength,
    device.limits.maxBufferSize,
    'device.limits.maxBufferSize'
  );
}

function preflightDevice(
  id: string,
  device: Device,
  width: number,
  height: number,
  pixelCount: number,
  radius: number
) {
  const {limits} = device;
  validateRequirement(
    id,
    limits.maxStorageBuffersPerShaderStage >= 7,
    'device.limits.maxStorageBuffersPerShaderStage must be at least 7'
  );
  validateRequirement(
    id,
    limits.maxComputeWorkgroupSizeX >= 256 && limits.maxComputeInvocationsPerWorkgroup >= 256,
    'device workgroup size X and invocations per workgroup must be at least 256 for GPUHistogram'
  );
  const maximumDispatch = limits.maxComputeWorkgroupsPerDimension;
  // All linear stages can tile a dispatch across three dimensions.
  validateMaximumCount(
    id,
    'grid dispatch workgroups',
    Math.ceil(pixelCount / HAZE_WORKGROUP_SIZE),
    maximumDispatch ** 3,
    'device.limits.maxComputeWorkgroupsPerDimension cubed'
  );
  const histogramLength = HAZE_RANK_COUNT * HAZE_RADIX_DIGIT_COUNT;
  validateMaximumCount(
    id,
    'percentile histogram clear workgroups',
    Math.ceil(histogramLength / getAutomaticWGSLKernelWorkgroupSize(histogramLength)),
    maximumDispatch ** 3,
    'device.limits.maxComputeWorkgroupsPerDimension cubed'
  );
  if (radius > 0) {
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeY >= DILATION_WORKGROUP_SIDE,
      'device.limits.maxComputeWorkgroupSizeY must be at least 8 for depth edge dilation'
    );
    validateMaximumCount(
      id,
      'grid.width dilation workgroups',
      Math.ceil(width / DILATION_WORKGROUP_SIDE),
      maximumDispatch
    );
    validateMaximumCount(
      id,
      'grid.height dilation workgroups',
      Math.ceil(height / DILATION_WORKGROUP_SIDE),
      maximumDispatch
    );
  }
  const sharedStorageBytes = Math.max(
    // One uint32 local histogram per cohort.
    HAZE_GROUP_COUNT * 4,
    radius > 0 ? 8 * (DILATION_WORKGROUP_SIDE + 2 * radius) ** 2 : 0
  );
  validateMaximumCount(
    id,
    'device workgroup scratch bytes',
    sharedStorageBytes,
    limits.maxComputeWorkgroupStorageSize
  );
  for (const [name, byteLength] of [
    ['grid sample scratch', 16 * pixelCount],
    ['percentile histogram scratch', 4 * histogramLength]
  ] as const) {
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      byteLength,
      'use a device with a larger limit or reduce grid dimensions'
    );
    validateMaximumCount(
      id,
      `${name} bytes`,
      byteLength,
      limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
  }
  return Math.max(16 * pixelCount, 4 * histogramLength);
}
