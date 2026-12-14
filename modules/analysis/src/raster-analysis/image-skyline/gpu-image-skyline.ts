// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {getAnalysisConvolutionSupport} from '../../analysis-core/kernels/analysis-spectral-limits';
import {
  getViewElementOffset,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  type GPUApproximationStatusPort,
  type GPUCompletenessStatusPort,
  type GPUIterationStatusPort,
  type GPUInvalidStatusPort,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createImageSkylineNodes} from './image-skyline-nodes';
import {
  GPU_IMAGE_SKYLINE_PARAMETER_LENGTH,
  MAXIMUM_IMAGE_SKYLINE_HEIGHT,
  SKYLINE_BACKTRACK_COLUMNS,
  SKYLINE_DIRECT_MAXIMUM_ROW_STEP,
  SKYLINE_FIT_DISPATCH_STRIDE_WORDS,
  SKYLINE_FIT_SAMPLE_STEP,
  SKYLINE_FIT_STATISTIC_COUNT,
  SKYLINE_FIT_WORKGROUP_SIZE
} from './image-skyline-parameters';

/** Optional one-word uint32 destinations, all overwritten on every submission. */
export type GPUImageSkylineStatus = GPUCompletenessStatusPort &
  GPUIterationStatusPort &
  GPUInvalidStatusPort &
  GPUApproximationStatusPort;

export type GPUImageSkylineOutput = {
  /** Subpixel row for each column, measured from the top. NaN means no usable boundary. */
  skylineRow: GraphDataView<'float32'>;
  /** Confidence in [0, 1] for each column. Unusable columns are zero. */
  confidence: GraphDataView<'float32'>;
  /** Row-major uint32 mask, 1 above the integer Viterbi boundary and 0 elsewhere. */
  skyMask: GraphDataView<'uint32'>;
  /** The model's row-major float32 sky probability in [0, 1], before boundary extraction. */
  skyProbability?: GraphDataView<'float32'>;
  /** Per-column uint32 validity, 1 when skylineRow is finite. */
  validity?: GraphDataView<'uint32'>;
  /** Fit progress, rejected inputs, and completeness of the bounded detector result. */
  status?: GPUImageSkylineStatus;
};

export type GPUImageSkylineProps = {
  id?: string;
  /** Device used for the construction-time preflight and for graph execution. */
  device: Device;
  /** Dimensions of the row-major photograph. Increasing row goes down the image. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** One packed RGBA8 word per pixel, red in the low byte. Alpha is ignored. */
  image: GPURasterBufferBand<'uint32'>;
  /** Packed values from getGPUImageSkylineParameterValues. */
  parameters: GraphDataView<'float32'>;
  /**
   * Maximum vertical change per column before subpixel refinement, default min(40, height).
   * Steps above 64 use a parallel range-minimum plan.
   */
  maximumRowStep?: number;
  /** Maximum attempted solves in each of the seed and refit stages, default four. */
  maximumIterations?: number;
  output: GPUImageSkylineOutput;
};

const STATUS_FIELDS = [
  'complete',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'approximation'
] as const;
// Hierarchies use 256 rows per group, a finalizer for reductions, and a reverse pass for scans.
const MAXIMUM_SCAN_NODES = 9;
const MAXIMUM_REDUCTION_NODES = 6;
// Tap fill, unpack, three feature kernels, seven direct convolutions, five border corrections.
const FEATURE_NODE_COUNT = 17;
// Reset, capped-edge preparation and reduction, subpixel columns, spike flags,
// two result writers and up to one status writer.
const FIXED_DETECTOR_NODE_COUNT = 8;
const MAXIMUM_UINT32 = 0xffffffff;

/**
 * Classical photographic skyline on the input pixel grid. A zero validity sample rejects the
 * entire image, since colour and texture features use mixed neighbourhoods. Alpha is ignored.
 *
 * Compile-time: device, grid dimensions, row step, iteration budget and view topology.
 * Per-frame: packed RGBA pixels, input validity and numeric parameters.
 */
export class GPUImageSkyline implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ImageSkylinePlan;

  constructor(props: GPUImageSkylineProps) {
    this.plan = resolveImageSkylineProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, device, namedInputs, namedOutputs, requiredScratchBindingBytes} = this.plan;
    validateRequirement(
      id,
      graph.device === device &&
        graph.device.limits.maxStorageBufferBindingSize >= requiredScratchBindingBytes,
      `device must match the target graph device and support a ${requiredScratchBindingBytes}-byte scratch binding`
    );
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(namedInputs),
      ...Object.values(namedOutputs)
    ]);
    return createImageSkylineNodes(graph, this.plan);
  }
}

/** @internal */
export type ImageSkylinePlan = ReturnType<typeof resolveImageSkylineProps>;

function resolveImageSkylineProps(props: GPUImageSkylineProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'image',
    'parameters',
    'maximumRowStep',
    'maximumIterations',
    'output'
  ]);
  const id = fields.id ?? 'image-skyline';
  const {device, parameters} = fields;
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU');
  validateRequirement(id, Boolean(fields.grid), 'grid must supply width and height');
  const {width, height} = captureConstructionFields(fields.grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_UINT32);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_IMAGE_SKYLINE_HEIGHT);
  const pixelCount = width * height;
  const statesPerColumn = height + 1;
  const stateCount = width * statesPerColumn;
  // Planar RGB indexes three consecutive image planes in a single WGSL storage array.
  validateMaximumCount(id, 'grid RGB element count', 3 * pixelCount, MAXIMUM_UINT32);
  validateMaximumCount(id, 'grid Viterbi cost word count', 2 * stateCount, MAXIMUM_UINT32);
  const maximumRowStep = fields.maximumRowStep ?? Math.min(40, height);
  validateCapacity(id, 'maximumRowStep', maximumRowStep, 0, height);
  const rangeMinimumLevels =
    maximumRowStep > SKYLINE_DIRECT_MAXIMUM_ROW_STEP && width > 1
      ? Math.floor(Math.log2(maximumRowStep + 1))
      : 0;
  const maximumIterations = fields.maximumIterations ?? 4;
  validateCapacity(id, 'maximumIterations', maximumIterations, 0, MAXIMUM_UINT32);
  const sampleColumns = Math.ceil(width / SKYLINE_FIT_SAMPLE_STEP);
  const sampleCount = sampleColumns * Math.ceil(height / SKYLINE_FIT_SAMPLE_STEP);
  const fitLevelLengths = maximumIterations
    ? [Math.ceil(sampleCount / SKYLINE_FIT_WORKGROUP_SIZE)]
    : [];
  while (fitLevelLengths[fitLevelLengths.length - 1] > 1) {
    fitLevelLengths.push(
      Math.ceil(fitLevelLengths[fitLevelLengths.length - 1] / SKYLINE_FIT_WORKGROUP_SIZE)
    );
  }

  validateRequirement(id, Boolean(fields.image), 'image must supply a packed uint32 buffer band');
  const imageFields = captureConstructionFields(fields.image, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    imageFields.format === 'uint32' && imageFields.storage?.kind === 'buffer',
    'image must be a packed uint32 buffer band'
  );
  validateRequirement(
    id,
    imageFields.noDataValue === undefined,
    'image.noDataValue must be omitted; use image.validity'
  );
  validateRequirement(
    id,
    imageFields.scale === undefined || imageFields.scale === 1,
    'image.scale must be 1 or omitted'
  );
  validateRequirement(
    id,
    imageFields.offset === undefined || imageFields.offset === 0,
    'image.offset must be 0 or omitted'
  );
  const {values} = captureConstructionFields(imageFields.storage, ['values']);
  const image = {values, validity: imageFields.validity};
  checkView(id, device, 'image.storage.values', values, 'uint32', pixelCount);
  if (image.validity !== undefined) {
    checkView(id, device, 'image.validity', image.validity, 'uint32', pixelCount);
  }
  checkView(id, device, 'parameters', parameters, 'float32', GPU_IMAGE_SKYLINE_PARAMETER_LENGTH);

  validateRequirement(
    id,
    Boolean(fields.output),
    'output must supply skylineRow, confidence and skyMask views'
  );
  const output = captureConstructionFields(fields.output, [
    'skylineRow',
    'confidence',
    'skyMask',
    'skyProbability',
    'validity',
    'status'
  ]);
  const declaredStatus = output.status;
  validateRequirement(
    id,
    declaredStatus === undefined ||
      (declaredStatus !== null &&
        typeof declaredStatus === 'object' &&
        !Array.isArray(declaredStatus)),
    'output.status must map supported names to scalar views'
  );
  const status = declaredStatus && captureWritableStatusFields(id, declaredStatus, STATUS_FIELDS);
  const namedOutputs: Record<string, GraphDataView | undefined> = {};
  for (const [name, format, length, optional] of [
    ['skylineRow', 'float32', width, false],
    ['confidence', 'float32', width, false],
    ['skyMask', 'uint32', pixelCount, false],
    ['skyProbability', 'float32', pixelCount, true],
    ['validity', 'uint32', width, true]
  ] as const) {
    const view = output[name];
    if (!optional || view !== undefined) {
      checkView(id, device, `output.${name}`, view, format, length);
      namedOutputs[`output.${name}`] = view;
    }
  }
  for (const field of STATUS_FIELDS) {
    const view = status?.[field];
    if (view !== undefined) {
      checkView(id, device, `output.status.${field}`, view, 'uint32', 1);
      namedOutputs[`output.status.${field}`] = view;
    }
  }
  const namedInputs = {
    'image.storage.values': values,
    'image.validity': image.validity,
    parameters
  };
  validateDisjointWritableViews(id, namedOutputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, namedInputs);

  const columnLevels = Math.ceil(Math.log2(width));
  // Public bitonic sort uses one local pass through 256 rows. Larger networks have two
  // wrapper passes plus one pass per compare-exchange stage.
  const confidenceSortNodes = width <= 256 ? 1 : 2 + (columnLevels * (columnLevels + 1)) / 2;
  const traceNodeCount =
    5 + // prefix input, unary costs and three terminal preparation passes
    MAXIMUM_SCAN_NODES +
    width +
    (rangeMinimumLevels ? (width - 1) * (1 + rangeMinimumLevels) : 0) +
    3 * MAXIMUM_REDUCTION_NODES +
    Math.ceil(width / SKYLINE_BACKTRACK_COLUMNS);
  const boundaryNodeCount = maximumIterations
    ? 1 + 2 * (traceNodeCount + 2 + maximumIterations * (fitLevelLengths.length + 1))
    : traceNodeCount;
  const estimatedCommandNodeCount =
    FEATURE_NODE_COUNT +
    FIXED_DETECTOR_NODE_COUNT +
    3 +
    columnLevels +
    confidenceSortNodes +
    Number(Boolean(image.validity)) * (1 + MAXIMUM_REDUCTION_NODES) +
    boundaryNodeCount;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  const dispatchTableLength = Math.ceil(maximumIterations / 2) * SKYLINE_FIT_DISPATCH_STRIDE_WORDS;
  const requiredScratchBindingBytes = preflightImageSkyline(
    id,
    device,
    width,
    height,
    [
      ['grid RGB scratch', 3 * pixelCount],
      ['grid Viterbi scratch', 2 * stateCount],
      ['grid fit partials', (fitLevelLengths[0] ?? 0) * SKYLINE_FIT_STATISTIC_COUNT],
      ['grid Viterbi range minima', rangeMinimumLevels ? 4 * statesPerColumn : 0],
      ['fit indirect arguments', dispatchTableLength],
      ['detector fixed scratch', 32]
    ],
    dispatchTableLength
  );
  // A segmented scan resets at each column. Round to a power of two that cannot overflow a column.
  const probabilityScale =
    2 ** Math.floor(Math.log2(Math.min(2 ** 20, Math.floor(MAXIMUM_UINT32 / height))));
  return {
    id,
    device,
    image,
    parameters,
    width,
    height,
    statesPerColumn,
    stateCount,
    pixelCount,
    maximumRowStep,
    rangeMinimumLevels,
    maximumIterations,
    sampleColumns,
    sampleCount,
    fitLevelLengths,
    dispatchTableLength,
    requiredScratchBindingBytes,
    probabilityScale,
    output: {...output, status},
    namedInputs,
    namedOutputs,
    estimatedCommandNodeCount
  };
}

function checkView(
  id: string,
  device: Device,
  name: string,
  view: GraphDataView | undefined,
  format: 'uint32' | 'float32',
  length: number
) {
  validateRequirement(
    id,
    view !== undefined && view !== null,
    `${name} must supply a packed ${format} view`
  );
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
  // Every accepted view has at least one packed 32-bit word. The binding also
  // includes any words between the aligned binding start and the first row.
  const bindingBytes = (getViewElementOffset(view) + view.length) * Uint32Array.BYTES_PER_ELEMENT;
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

function preflightImageSkyline(
  id: string,
  device: Device,
  width: number,
  height: number,
  scratch: readonly (readonly [string, number])[],
  dispatchTableLength: number
) {
  const {limits} = device;
  validateRequirement(
    id,
    limits.maxStorageBuffersPerShaderStage >= 7,
    'device.limits.maxStorageBuffersPerShaderStage must be at least 7'
  );
  validateRequirement(
    id,
    dispatchTableLength === 0 ||
      limits.maxComputeWorkgroupStorageSize >=
        SKYLINE_FIT_WORKGROUP_SIZE * SKYLINE_FIT_STATISTIC_COUNT * 4,
    `device.limits.maxComputeWorkgroupStorageSize must be at least ${SKYLINE_FIT_WORKGROUP_SIZE * SKYLINE_FIT_STATISTIC_COUNT * 4}`
  );
  let requiredScratchBindingBytes = 0;
  for (const [name, length] of scratch) {
    const byteLength = length * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(device, id, name, byteLength, 'reduce grid dimensions');
    requiredScratchBindingBytes = Math.max(requiredScratchBindingBytes, byteLength);
    validateMaximumCount(
      id,
      `${name} bytes`,
      byteLength,
      limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
  }
  const support = getAnalysisConvolutionSupport(device, {
    width,
    height: 3 * height,
    kernelWidth: 7,
    kernelHeight: 1,
    strategy: 'direct',
    boundary: 'zero'
  });
  validateRequirement(
    id,
    support.supported,
    `grid box convolution must fit device limits: ${support.reason ?? 'unsupported'}`
  );
  const largestDispatch = Math.max(width * (height + 1), 3 * width * height, dispatchTableLength);
  validateMaximumCount(
    id,
    'grid dispatch workgroups',
    Math.max(width, Math.ceil(largestDispatch / SKYLINE_FIT_WORKGROUP_SIZE)),
    limits.maxComputeWorkgroupsPerDimension ** 3,
    'device.limits.maxComputeWorkgroupsPerDimension cubed'
  );
  return requiredScratchBindingBytes;
}
