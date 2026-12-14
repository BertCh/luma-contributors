// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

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
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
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
import {TESSERA_NANO_ATTENTION_WORKGROUP_SIZE} from '../tessera-encoder/tessera-nano-kernels';
import {
  IMAGE_GEOMETRY_CAMERA_WORKGROUP_BYTES,
  IMAGE_GEOMETRY_DEFAULT_ITERATIONS,
  IMAGE_GEOMETRY_MAXIMUM_ITERATIONS
} from './image-geometry-camera';
import {
  IMAGE_GEOMETRY_BLOCKED_WORKGROUP_BYTES,
  IMAGE_GEOMETRY_WORKGROUP_SIZE
} from './image-geometry-kernels';
import {createImageGeometryNodes} from './image-geometry-nodes';
import {
  getImageGeometryElementCount,
  getImageGeometryTensorShapes,
  IMAGE_GEOMETRY_DEFAULT_TOKENS,
  IMAGE_GEOMETRY_ID,
  IMAGE_GEOMETRY_INDEX_LIMIT,
  IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE,
  IMAGE_GEOMETRY_MAXIMUM_TOKENS,
  IMAGE_GEOMETRY_SMALL_MODEL,
  IMAGE_GEOMETRY_WEIGHT_ALIGNMENT,
  IMAGE_GEOMETRY_WORD_BYTES,
  snapshotImageGeometryModel,
  type ImageGeometryModel,
  type ImageGeometryWeightLayout
} from './image-geometry-parameters';
import {
  createImageGeometryPlan,
  IMAGE_GEOMETRY_RGB,
  type ImageGeometryActivation,
  type ImageGeometryKernelVariants
} from './image-geometry-plan';

// Rectangular rounding can add tokens beyond the requested budget. Attention keeps one score per token.
const MAXIMUM_ROUNDED_PATCH_COUNT = 4096;
const STATUS_NAMES = [
  'complete',
  'approximation',
  'converged',
  'iterationLimitReached',
  'iterationCount'
] as const;

export type GPUImageGeometryEstimateImage = readonly [
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>
];

export type GPUImageGeometryEstimateStatus = Required<
  GPUCompletenessStatusPort &
    GPUApproximationStatusPort &
    Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached' | 'iterationCount'>
>;

export type GPUImageGeometryEstimateOutput = {
  /** Per-pixel metric XYZ, interleaved with three float32 components. X right, Y down, Z forward. */
  pointMap: GraphDataView<'float32x3'>;
  /** Per-pixel unit camera-space normals, with zero on invalid pixels. Omit to skip the normal head. */
  normals?: GraphDataView<'float32x3'>;
  /** Metric Z in the point map, in the same pixel order. */
  depth: GraphDataView<'float32'>;
  /** One for finite, positive-depth geometry passing the mask and any requested normal check. */
  validity: GraphDataView<'uint32'>;
  /** One row with horizontal and vertical angles in degrees. */
  fieldOfView: GraphDataView<'float32x2'>;
  /** One uint32 row. A settled fit reached an endpoint of the allowed shift domain. */
  cameraBoundary: GraphDataView<'uint32'>;
  status: GPUImageGeometryEstimateStatus;
};

export type GPUImageGeometryEstimateProps = {
  id?: string;
  /** Target WebGPU device, for allocation and dispatch preflight. */
  device: Device;
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  image: GPUImageGeometryEstimateImage;
  weights: {buffers: readonly GraphDataView<'float32'>[]; layout: ImageGeometryWeightLayout};
  output: GPUImageGeometryEstimateOutput;
  /** Requested base encoder tokens. Resolved to a rectangular grid at construction. Default 1200. */
  tokenBudget?: number;
  /** Maximum camera refinement rounds following the camera probes. Defaults to 28. */
  maximumIterations?: number;
  /** Float32 execution. Optimized mode can reassociate decoder operations. Default 'reference'. */
  executionMode?: 'reference' | 'optimized';
  /** Defaults to the MoGe-2 ViT-S normal checkpoint topology. */
  model?: ImageGeometryModel;
};

/**
 * MoGe-2 ViT-S metric geometry estimation on a single RGB pixel grid. Point positions and depth
 * are camera-space and have no projected CRS. Nonfinite or masked source RGB invalidates the
 * image: every token participates in global attention.
 *
 * Compile-time: grid, device, tokenBudget, model dimensions, maximumIterations, executionMode,
 * weight layout and view topology.
 * Per-frame: contents of RGB, input masks and weight shards.
 */
export class GPUImageGeometryEstimate implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly weightByteLength: number;
  readonly peakActivationByteLength: number;
  readonly largestStorageBindingByteLength: number;
  private readonly plan: ReturnType<typeof resolveImageGeometryProps>;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUImageGeometryEstimateProps) {
    this.plan = resolveImageGeometryProps(props);
    const {id, steps, weightByteLength, peakActivationByteLength, largestStorageBindingByteLength} =
      this.plan;
    this.id = id;
    this.estimatedCommandNodeCount = steps.length;
    this.weightByteLength = weightByteLength;
    this.peakActivationByteLength = peakActivationByteLength;
    this.largestStorageBindingByteLength = largestStorageBindingByteLength;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = Object.freeze(createImageGeometryNodes(graph, this.plan));
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

function roundPatchAxis(value: number): number {
  // MoGe's host-side dimensions use round-to-nearest, ties to even.
  const floor = Math.floor(value);
  return Math.max(1, value - floor === 0.5 ? floor + (floor % 2) : Math.round(value));
}

export function resolveImageGeometryShape(
  props: Pick<
    GPUImageGeometryEstimateProps,
    'id' | 'device' | 'grid' | 'model' | 'tokenBudget' | 'maximumIterations' | 'executionMode'
  >
) {
  const {
    id = IMAGE_GEOMETRY_ID,
    device,
    grid,
    model = IMAGE_GEOMETRY_SMALL_MODEL,
    tokenBudget = IMAGE_GEOMETRY_DEFAULT_TOKENS,
    maximumIterations = IMAGE_GEOMETRY_DEFAULT_ITERATIONS,
    executionMode = 'reference'
  } = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'model',
    'tokenBudget',
    'maximumIterations',
    'executionMode'
  ]);
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  validateRequirement(
    id,
    executionMode === 'reference' || executionMode === 'optimized',
    'executionMode must be reference or optimized'
  );
  validateRequirement(id, Boolean(grid), 'grid must supply width and height');
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE);
  validateCapacity(id, 'grid.height', height, 1, IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE);
  validateCapacity(id, 'tokenBudget', tokenBudget, 1, IMAGE_GEOMETRY_MAXIMUM_TOKENS);
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    IMAGE_GEOMETRY_MAXIMUM_ITERATIONS
  );
  const patchWidth = roundPatchAxis(Math.sqrt(tokenBudget * (width / height)));
  const patchHeight = roundPatchAxis(Math.sqrt(tokenBudget * (height / width)));
  validateCapacity(
    id,
    'tokenBudget rounded patch count',
    patchWidth * patchHeight,
    1,
    MAXIMUM_ROUNDED_PATCH_COUNT
  );
  return {
    id,
    device,
    width,
    height,
    patchWidth,
    patchHeight,
    tokenBudget,
    maximumIterations,
    executionMode,
    model: snapshotImageGeometryModel(id, model)
  };
}

export function captureImageGeometryStatus<Value>(
  id: string,
  source: Record<(typeof STATUS_NAMES)[number], Value>
) {
  validateRequirement(
    id,
    Boolean(source),
    'output.status must supply complete, approximation, converged, iterationLimitReached and iterationCount'
  );
  for (const name of Object.keys(source)) {
    validateRequirement(
      id,
      STATUS_NAMES.some(field => field === name),
      `output.status.${name} must be one of ${STATUS_NAMES.join(', ')}`
    );
  }
  const status = captureConstructionFields(source, STATUS_NAMES);
  for (const name of STATUS_NAMES) {
    validateRequirement(
      id,
      status[name] !== undefined && status[name] !== null,
      `output.status.${name} must be supplied`
    );
  }
  return status;
}

export function snapshotImageGeometryLayout(
  id: string,
  layout: ImageGeometryWeightLayout | undefined,
  model: ImageGeometryModel
) {
  validateRequirement(
    id,
    layout !== undefined && layout !== null,
    'weights.layout must supply bufferLengths and tensors'
  );
  const {bufferLengths: sourceLengths, tensors: sourceTensors} = captureConstructionFields(layout, [
    'bufferLengths',
    'tensors'
  ]);
  validateRequirement(
    id,
    Array.isArray(sourceLengths) && sourceLengths.length > 0,
    'weights.layout.bufferLengths must contain at least one shard length'
  );
  const bufferLengths = [...sourceLengths];
  for (const [index, length] of bufferLengths.entries()) {
    validateCapacity(
      id,
      `weights.layout.bufferLengths[${index}]`,
      length,
      1,
      IMAGE_GEOMETRY_INDEX_LIMIT
    );
  }
  const expected = getImageGeometryTensorShapes(model);
  validateRequirement(
    id,
    Boolean(sourceTensors) && Object.keys(sourceTensors).length === Object.keys(expected).length,
    `weights.layout.tensors must contain exactly ${Object.keys(expected).length} checkpoint tensors`
  );
  const tensors: Record<
    string,
    {buffer: number; offset: number; length: number; shape: readonly number[]}
  > = {};
  const ranges = bufferLengths.map((): {name: string; offset: number; length: number}[] => []);
  for (const [name, expectedShape] of Object.entries(expected)) {
    const path = `weights.layout.tensors.${name}`;
    const tensor = sourceTensors[name];
    validateRequirement(id, Boolean(tensor), `${path} must be supplied`);
    const {buffer, offset, shape} = captureConstructionFields(tensor, [
      'buffer',
      'offset',
      'shape'
    ]);
    validateCapacity(id, `${path}.buffer`, buffer, 0, bufferLengths.length - 1);
    validateRequirement(
      id,
      Array.isArray(shape) &&
        shape.length === expectedShape.length &&
        expectedShape.every((length, axis) => shape[axis] === length),
      `${path}.shape must equal [${expectedShape.join(', ')}]`
    );
    const length = getImageGeometryElementCount(expectedShape);
    validateCapacity(id, `${path}.offset`, offset, 0, bufferLengths[buffer] - length);
    validateRequirement(
      id,
      (offset * IMAGE_GEOMETRY_WORD_BYTES) % IMAGE_GEOMETRY_WEIGHT_ALIGNMENT === 0,
      `${path}.offset must start at a ${IMAGE_GEOMETRY_WEIGHT_ALIGNMENT}-byte boundary`
    );
    tensors[name] = {buffer, offset, length, shape: expectedShape};
    ranges[buffer].push({name, offset, length});
  }
  for (const [index, range] of ranges.entries()) {
    validateRequirement(
      id,
      range.length > 0,
      `weights.layout.bufferLengths[${index}] must describe a used shard`
    );
    range.sort((left, right) => left.offset - right.offset);
    let end = 0;
    for (const {name, offset, length} of range) {
      validateRequirement(
        id,
        offset >= end,
        `weights.layout.tensors.${name}.offset must follow the previous tensor range`
      );
      end = offset + length;
    }
  }
  return {bufferLengths, tensors};
}

export function resolveImageGeometryProps(
  props: GPUImageGeometryEstimateProps,
  variants?: Partial<ImageGeometryKernelVariants>
) {
  const shape = resolveImageGeometryShape(props);
  const {id, device, model, width, height} = shape;
  const {image, weights, output} = captureConstructionFields(props, ['image', 'weights', 'output']);
  const pixels = width * height;
  const inputViews: Record<string, GraphDataView> = {};
  validateRequirement(
    id,
    Array.isArray(image) && image.length === 3,
    'image must supply three RGB buffer bands'
  );
  const masks = IMAGE_GEOMETRY_RGB.map((name, channel) => {
    const band = image[channel];
    const path = `image[${channel}]`;
    validateRequirement(id, Boolean(band), `${path} must supply a float32 buffer band`);
    const {format, storage, validity, scale, offset, noDataValue} = captureConstructionFields(
      band,
      ['format', 'storage', 'validity', 'scale', 'offset', 'noDataValue']
    );
    validateRequirement(
      id,
      format === 'float32' && storage?.kind === 'buffer',
      `${path} must supply a float32 buffer band`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) &&
        (offset === undefined || offset === 0) &&
        noDataValue === undefined,
      `${path} must have scale 1, offset 0 and encode no-data through validity`
    );
    inputViews[name] = checkView(id, `${path}.storage.values`, storage.values, 'float32', pixels);
    if (validity !== undefined) {
      inputViews[`${name}Mask`] = checkView(id, `${path}.validity`, validity, 'uint32', pixels);
    }
    return validity !== undefined;
  });
  validateRequirement(
    id,
    Boolean(output),
    'output must supply pointMap, depth, validity, fieldOfView, cameraBoundary and status'
  );
  const fields = captureConstructionFields(output, [
    'pointMap',
    'normals',
    'depth',
    'validity',
    'fieldOfView',
    'cameraBoundary',
    'status'
  ]);
  const status = captureImageGeometryStatus(id, fields.status);
  const pointMap = checkView(id, 'output.pointMap', fields.pointMap, 'float32x3', pixels);
  const normals =
    fields.normals === undefined
      ? undefined
      : checkView(id, 'output.normals', fields.normals, 'float32x3', pixels);
  const outputs = {
    pointMap,
    ...(normals === undefined ? {} : {normals}),
    depth: checkView(id, 'output.depth', fields.depth, 'float32', pixels),
    validity: checkView(id, 'output.validity', fields.validity, 'uint32', pixels),
    fieldOfView: checkView(id, 'output.fieldOfView', fields.fieldOfView, 'float32x2', 1),
    cameraBoundary: checkView(id, 'output.cameraBoundary', fields.cameraBoundary, 'uint32', 1),
    iterationCount: checkView(
      id,
      'output.status.iterationCount',
      status.iterationCount,
      'uint32',
      1
    ),
    complete: checkView(id, 'output.status.complete', status.complete, 'uint32', 1),
    approximation: checkView(id, 'output.status.approximation', status.approximation, 'uint32', 1),
    converged: checkView(id, 'output.status.converged', status.converged, 'uint32', 1),
    iterationLimitReached: checkView(
      id,
      'output.status.iterationLimitReached',
      status.iterationLimitReached,
      'uint32',
      1
    )
  };
  const {buffers: sourceBuffers, layout: sourceLayout} = weights
    ? captureConstructionFields(weights, ['buffers', 'layout'])
    : {};
  validateRequirement(
    id,
    Array.isArray(sourceBuffers),
    'weights.buffers must supply an array of float32 shard views'
  );
  const layout = snapshotImageGeometryLayout(id, sourceLayout, model);
  validateViewLength(id, 'weights.buffers', sourceBuffers, layout.bufferLengths.length);
  const buffers = layout.bufferLengths.map((length, index) => {
    const path = `weights.buffers[${index}]`;
    const view = checkView(id, path, sourceBuffers[index], 'float32', length);
    validateRequirement(
      id,
      getViewElementOffset(view) === 0,
      `${path}.byteOffset must be ${IMAGE_GEOMETRY_WEIGHT_ALIGNMENT}-byte aligned`
    );
    return view;
  });
  const namedWeights = Object.fromEntries(
    buffers.map((view, index) => [`weights.buffers[${index}]`, view])
  );
  validateDisjointWritableViews(id, namedWeights, {strictAlignedBindings: true});
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, outputs, {...inputViews, ...namedWeights});
  const views = {...inputViews, ...outputs};
  const {limits} = device;
  const preflight = (name: string, count: number, limit: keyof typeof limits) =>
    validateMaximumCount(id, name, count, limits[limit], String(limit));
  let largestStorageBindingByteLength = 0;
  const checkBinding = (name: string, bytes: number) => {
    validateCapacity(
      id,
      `${name} addressable elements`,
      bytes / IMAGE_GEOMETRY_WORD_BYTES,
      1,
      IMAGE_GEOMETRY_INDEX_LIMIT
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      bytes,
      'reduce the input or model dimensions'
    );
    largestStorageBindingByteLength = Math.max(largestStorageBindingByteLength, bytes);
  };
  for (const [name, view] of Object.entries({...views, ...namedWeights})) {
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
    preflight(`${name} buffer bytes`, view.buffer.byteLength, 'maxBufferSize');
    validateMaximumCount(
      id,
      `${name} byte range end`,
      view.byteOffset + view.length * view.rowByteLength,
      view.buffer.byteLength,
      'buffer byteLength'
    );
  }
  for (const [name, view] of Object.entries(views)) {
    checkBinding(
      name,
      getViewElementOffset(view) * IMAGE_GEOMETRY_WORD_BYTES + view.length * view.rowByteLength
    );
  }
  for (const [name, tensor] of Object.entries(layout.tensors)) {
    checkBinding(`weights.layout.tensors.${name}`, tensor.length * IMAGE_GEOMETRY_WORD_BYTES);
  }
  const weightByteLength = buffers.reduce(
    (total, buffer) => total + buffer.length * IMAGE_GEOMETRY_WORD_BYTES,
    0
  );
  // WebGPU exposes per-buffer limits. This is the aggregate capacity of the supplied shard count.
  validateMaximumCount(
    id,
    'weights total shard bytes',
    weightByteLength,
    limits.maxBufferSize * buffers.length,
    'shard count × maxBufferSize'
  );

  const {steps, attentionWorkgroupBytes} = createImageGeometryPlan({
    ...shape,
    masks,
    includeNormals: normals !== undefined,
    variants,
    maximumTransformBytes: Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize / 4),
    maximumWorkgroupBytes: limits.maxComputeWorkgroupStorageSize
  });
  validateCommandNodeBudget(id, steps.length);
  const maximumWorkgroupSize = Math.max(
    IMAGE_GEOMETRY_WORKGROUP_SIZE,
    TESSERA_NANO_ATTENTION_WORKGROUP_SIZE
  );
  preflight(
    'kernel workgroup invocations',
    maximumWorkgroupSize,
    'maxComputeInvocationsPerWorkgroup'
  );
  preflight('kernel workgroup size X', maximumWorkgroupSize, 'maxComputeWorkgroupSizeX');
  preflight(
    'matrix and convolution workgroup bytes',
    IMAGE_GEOMETRY_BLOCKED_WORKGROUP_BYTES,
    'maxComputeWorkgroupStorageSize'
  );
  preflight(
    'camera workgroup bytes',
    IMAGE_GEOMETRY_CAMERA_WORKGROUP_BYTES,
    'maxComputeWorkgroupStorageSize'
  );
  preflight('attention workgroup bytes', attentionWorkgroupBytes, 'maxComputeWorkgroupStorageSize');

  const lifetimes = new Map<ImageGeometryActivation, {first: number; last: number}>();
  for (const [index, step] of steps.entries()) {
    const invocations = step.kernel.invocationCount;
    const lanes = step.kernel.workgroupSize ?? IMAGE_GEOMETRY_WORKGROUP_SIZE;
    validateCapacity(
      id,
      `${step.name} dispatch invocations`,
      invocations,
      1,
      IMAGE_GEOMETRY_INDEX_LIMIT
    );
    validateMaximumCount(
      id,
      `${step.name} dispatch workgroups`,
      Math.ceil(invocations / lanes),
      limits.maxComputeWorkgroupsPerDimension ** 3,
      'maxComputeWorkgroupsPerDimension cubed'
    );
    preflight(
      `${step.name} storage bindings`,
      step.bindings.length,
      'maxStorageBuffersPerShaderStage'
    );
    for (const {storage} of step.bindings) {
      if (typeof storage === 'string') continue;
      const lifetime = lifetimes.get(storage);
      if (lifetime) {
        lifetime.last = index;
        continue;
      }
      const bytes = storage.length * IMAGE_GEOMETRY_WORD_BYTES;
      checkBinding(`${storage.name} activation`, bytes);
      preflight(`${storage.name} activation bytes`, bytes, 'maxBufferSize');
      lifetimes.set(storage, {first: index, last: index});
    }
  }
  const deltas = new Float64Array(steps.length + 1);
  for (const [storage, {first, last}] of lifetimes) {
    const bytes = storage.length * IMAGE_GEOMETRY_WORD_BYTES;
    deltas[first] += bytes;
    deltas[last + 1] -= bytes;
  }
  let liveBytes = 0;
  let peakActivationByteLength = 0;
  for (const delta of deltas) {
    liveBytes += delta;
    peakActivationByteLength = Math.max(peakActivationByteLength, liveBytes);
  }
  preflight('peak logical activation bytes', peakActivationByteLength, 'maxBufferSize');
  return {
    id,
    device,
    steps,
    buffers,
    views,
    layout,
    activations: [...lifetimes.keys()],
    weightByteLength,
    peakActivationByteLength,
    largestStorageBindingByteLength
  };
}

function checkView<Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
  id: string,
  path: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
) {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
  return view;
}
