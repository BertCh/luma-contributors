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
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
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
import {getDepthAttentionWorkgroupByteLength} from './monocular-depth-kernels';
import {createMonocularDepthNodes} from './monocular-depth-nodes';
import {
  DEPTH_STORAGE_ALIGNMENT_BYTES,
  DEPTH_WORD_BYTES,
  MAXIMUM_DEPTH_INDEX,
  MONOCULAR_DEPTH_DEFAULT_WEIGHT_BUFFER_BYTES,
  MONOCULAR_DEPTH_MAXIMUM_INPUT_SIZE,
  MONOCULAR_DEPTH_PATCH_SIZE,
  MONOCULAR_DEPTH_SMALL_MODEL,
  planMonocularDepthWeights,
  snapshotMonocularDepthModel,
  type MonocularDepthModel
} from './monocular-depth-parameters';
import {
  DEPTH_KERNEL_WORKGROUP_SIZE,
  createMonocularDepthPlan,
  getDepthStepStorage,
  type DepthActivation
} from './monocular-depth-plan';

// The published GPUMatMul lowers one 16 by 16 tile per workgroup.
const DENSE_MATRIX_TILE_SIZE = 16;
const DENSE_MATRIX_TILE_ELEMENTS = DENSE_MATRIX_TILE_SIZE ** 2;

export type GPURasterMonocularDepthImage = readonly [
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>
];

export type GPURasterMonocularDepthWeights = {
  /** Shards described by getMonocularDepthWeightLayout, in its buffer order. */
  buffers: readonly GraphDataView<'float32'>[];
  /** Shard packing limit used to prepare buffers. Default 32 MiB. */
  maximumBufferBytes?: number;
};

export type GPURasterMonocularDepthOutput = {
  /** Row-major nonnegative relative inverse depth on the original input grid. */
  depth: GraphDataView<'float32'>;
  /** One uint32 per input pixel. All zero if the image cannot be certified. */
  validity?: GraphDataView<'uint32'>;
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPURasterMonocularDepthProps = {
  id?: string;
  /** Device of the target command graph, used for construction preflight. */
  device: Device;
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Planar RGB samples in [0, 1], with optional per-band uint32 validity. */
  image: GPURasterMonocularDepthImage;
  weights: GPURasterMonocularDepthWeights;
  output: GPURasterMonocularDepthOutput;
  /** Maximum extent of either input axis. Must be divisible by 14. Default 518. */
  maximumInputSize?: number;
  /** Defaults to the Depth Anything V2 Small architecture. */
  model?: MonocularDepthModel;
};

/**
 * Single-image Depth Anything V2 relative inverse depth with a DINOv2 encoder and DPT fusion.
 * Larger predictions represent nearer surfaces. Spatial context is inherited from the input grid.
 * The bounded model grid rounds each axis to its nearest multiple of 14, with a minimum of 14.
 * A masked, nonfinite or out-of-domain RGB sample invalidates the entire image.
 *
 * Compile-time: device, grid, maximumInputSize, model, shard layout and view topology.
 * Per-frame: contents of input bands, validity masks and weight shards.
 */
export class GPURasterMonocularDepth implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  /** Packed weight bytes, including padding and synthesized zero biases. */
  readonly weightByteLength: number;
  /** Estimated peak live activation working set in bytes, excluding imports and allocator slack. */
  readonly peakActivationByteLength: number;
  readonly largestStorageBindingByteLength: number;
  private readonly plan: ReturnType<typeof resolveMonocularDepthProps>;

  constructor(props: GPURasterMonocularDepthProps) {
    this.plan = resolveMonocularDepthProps(props);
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
    return createMonocularDepthNodes(graph, this.plan);
  }
}

export function resolveMonocularDepthShape(
  props: Pick<GPURasterMonocularDepthProps, 'id' | 'device' | 'grid' | 'model' | 'maximumInputSize'>
) {
  const fields = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'model',
    'maximumInputSize'
  ]);
  const id = fields.id ?? 'raster-monocular-depth';
  const {device} = fields;
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  const maximumInputSize = fields.maximumInputSize ?? MONOCULAR_DEPTH_MAXIMUM_INPUT_SIZE;
  // Even when allocation limits allow larger axes, pixel and token addressing use uint32.
  const maximumIndexableAxis = Math.floor(Math.sqrt(MAXIMUM_DEPTH_INDEX));
  validateCapacity(
    id,
    'maximumInputSize',
    maximumInputSize,
    MONOCULAR_DEPTH_PATCH_SIZE,
    maximumIndexableAxis
  );
  validateRequirement(
    id,
    maximumInputSize % MONOCULAR_DEPTH_PATCH_SIZE === 0,
    `maximumInputSize must be a multiple of ${MONOCULAR_DEPTH_PATCH_SIZE}`
  );
  validateRequirement(id, Boolean(fields.grid), 'grid must supply width and height');
  const {width, height} = captureConstructionFields(fields.grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, maximumInputSize);
  validateCapacity(id, 'grid.height', height, 1, maximumInputSize);
  const modelAxis = (axis: number) =>
    Math.max(1, Math.round(axis / MONOCULAR_DEPTH_PATCH_SIZE)) * MONOCULAR_DEPTH_PATCH_SIZE;
  const model = snapshotMonocularDepthModel(id, fields.model ?? MONOCULAR_DEPTH_SMALL_MODEL);
  return {
    id,
    device,
    width,
    height,
    maximumInputSize,
    modelWidth: modelAxis(width),
    modelHeight: modelAxis(height),
    model
  };
}

export function requireMonocularDepthStatus<Value>(id: string, status: {complete: Value}): Value {
  const complete = status?.complete;
  validateRequirement(
    id,
    complete !== undefined && complete !== null,
    'output.status must supply complete'
  );
  for (const name of Object.keys(status)) {
    validateRequirement(id, name === 'complete', `output.status.${name} must be complete`);
  }
  return complete;
}

export function resolveMonocularDepthProps(props: GPURasterMonocularDepthProps) {
  const shape = resolveMonocularDepthShape(props);
  const {id, device, width, height, model} = shape;
  const fields = captureConstructionFields(props, ['image', 'output', 'weights']);
  const pixels = width * height;
  const views: Record<string, GraphDataView> = {};
  validateRequirement(
    id,
    Array.isArray(fields.image) && fields.image.length === 3,
    'image must have three RGB float32 buffer bands'
  );
  const names = ['red', 'green', 'blue'] as const;
  const masks = names.map((name, index) => {
    const band = fields.image[index];
    const path = `image[${index}]`;
    validateRequirement(id, Boolean(band), `${path} must be a float32 buffer band`);
    const {format, storage, validity, noDataValue, scale, offset} = captureConstructionFields(
      band,
      ['format', 'storage', 'validity', 'noDataValue', 'scale', 'offset']
    );
    validateRequirement(
      id,
      format === 'float32' && storage?.kind === 'buffer',
      `${path} must be a float32 buffer band`
    );
    validateRequirement(
      id,
      noDataValue === undefined,
      `${path}.noDataValue must be undefined; use uint32 validity`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
      `${path}.scale and offset must be identity (1 and 0)`
    );
    views[name] = checkView(id, `${path}.storage.values`, storage.values, 'float32', pixels);
    if (validity !== undefined)
      views[`${name}Mask`] = checkView(id, `${path}.validity`, validity, 'uint32', pixels);
    return validity !== undefined;
  });
  validateRequirement(id, Boolean(fields.output), 'output must supply depth and status.complete');
  const {depth, validity, status} = captureConstructionFields(fields.output, [
    'depth',
    'validity',
    'status'
  ]);
  const complete = requireMonocularDepthStatus(id, status);
  const outputs = {
    'output.depth': checkView(id, 'output.depth', depth, 'float32', pixels),
    'output.validity':
      validity === undefined
        ? undefined
        : checkView(id, 'output.validity', validity, 'uint32', pixels),
    'output.status.complete': checkView(id, 'output.status.complete', complete, 'uint32', 1)
  };

  const weightFields =
    fields.weights && captureConstructionFields(fields.weights, ['buffers', 'maximumBufferBytes']);
  validateRequirement(
    id,
    Array.isArray(weightFields?.buffers),
    'weights.buffers must be an array of packed float32 shards'
  );
  const maximumBufferBytes =
    weightFields.maximumBufferBytes ?? MONOCULAR_DEPTH_DEFAULT_WEIGHT_BUFFER_BYTES;
  const layout = planMonocularDepthWeights(id, model, maximumBufferBytes);
  const buffers = [...weightFields.buffers];
  validateViewLength(id, 'weights.buffers', buffers, layout.bufferLengths.length);
  const weightViews: Record<string, GraphDataView> = {};
  for (const [index, length] of layout.bufferLengths.entries()) {
    const name = `weights.buffers[${index}]`;
    const view = checkView(id, name, buffers[index], 'float32', length);
    validateRequirement(
      id,
      getViewElementOffset(view) === 0,
      `${name}.byteOffset must be ${DEPTH_STORAGE_ALIGNMENT_BYTES}-byte aligned`
    );
    validateAllocation(id, device, name, view);
    weightViews[name] = view;
  }

  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, outputs, {...views, ...weightViews});
  const namedViews = {...views, ...outputs};
  let largestStorageBindingByteLength = 0;
  const checkBinding = (name: string, bytes: number) => {
    validateMaximumCount(
      id,
      `${name} addressable elements`,
      bytes / DEPTH_WORD_BYTES,
      MAXIMUM_DEPTH_INDEX
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      bytes,
      'reduce the model or raster dimensions'
    );
    largestStorageBindingByteLength = Math.max(largestStorageBindingByteLength, bytes);
  };
  for (const [name, view] of Object.entries(namedViews)) {
    if (!view) continue;
    validateAllocation(id, device, name, view);
    checkBinding(name, (getViewElementOffset(view) + view.length) * DEPTH_WORD_BYTES);
  }

  const {steps, tokenCount} = createMonocularDepthPlan({
    ...shape,
    layout,
    masks,
    publishValidity: Boolean(validity)
  });
  validateCommandNodeBudget(id, steps.length);
  const weightByteLength = layout.bufferLengths.reduce(
    (total, length) => total + length * DEPTH_WORD_BYTES,
    0
  );
  // WebGPU exposes per-buffer sizes, with no device-wide resident-memory limit.
  validateMaximumCount(
    id,
    'total packed weight bytes',
    weightByteLength,
    buffers.length * device.limits.maxBufferSize,
    'maxBufferSize × shard count'
  );
  const {limits} = device;
  const preflight = (name: string, count: number, limit: keyof typeof limits) =>
    validateMaximumCount(id, name, count, limits[limit], String(limit));
  preflight(
    'tiled matrix workgroup invocations',
    DENSE_MATRIX_TILE_ELEMENTS,
    'maxComputeInvocationsPerWorkgroup'
  );
  preflight('kernel workgroup size X', DEPTH_KERNEL_WORKGROUP_SIZE, 'maxComputeWorkgroupSizeX');
  preflight('tiled matrix workgroup size Y', DENSE_MATRIX_TILE_SIZE, 'maxComputeWorkgroupSizeY');
  preflight(
    'tiled matrix workgroup storage bytes',
    2 * DENSE_MATRIX_TILE_ELEMENTS * DEPTH_WORD_BYTES,
    'maxComputeWorkgroupStorageSize'
  );
  preflight(
    'attention workgroup storage bytes',
    getDepthAttentionWorkgroupByteLength(tokenCount),
    'maxComputeWorkgroupStorageSize'
  );

  const activationLifetimes = new Map<DepthActivation, {first: number; last: number}>();
  const checkedWeightRanges = new Set<string>();
  for (const [index, step] of steps.entries()) {
    const groups =
      'matrix' in step
        ? Math.ceil(step.matrix.rows / DENSE_MATRIX_TILE_SIZE) *
          Math.ceil(step.matrix.columns / DENSE_MATRIX_TILE_SIZE)
        : Math.ceil(step.kernel.invocationCount / DEPTH_KERNEL_WORKGROUP_SIZE);
    const invocations =
      'matrix' in step ? groups * DENSE_MATRIX_TILE_ELEMENTS : step.kernel.invocationCount;
    validateCapacity(id, `${step.name} dispatch invocations`, invocations, 1, MAXIMUM_DEPTH_INDEX);
    validateMaximumCount(
      id,
      `${step.name} dispatch workgroups`,
      groups,
      limits.maxComputeWorkgroupsPerDimension ** 3,
      'maxComputeWorkgroupsPerDimension cubed'
    );
    preflight(
      `${step.name} storage bindings`,
      'kernel' in step ? step.kernel.bindings.length : 3,
      'maxStorageBuffersPerShaderStage'
    );
    for (const storage of getDepthStepStorage(step)) {
      if (typeof storage === 'string') continue;
      if ('buffer' in storage) {
        const range = `${storage.name}:${storage.length}`;
        if (checkedWeightRanges.has(range)) continue;
        checkedWeightRanges.add(range);
        // Shard start is aligned. Bias and shift subviews can include their aligned prefix.
        const prefix = (storage.offset * DEPTH_WORD_BYTES) % DEPTH_STORAGE_ALIGNMENT_BYTES;
        checkBinding(`weights ${storage.name}`, prefix + storage.length * DEPTH_WORD_BYTES);
      } else {
        const lifetime = activationLifetimes.get(storage);
        if (lifetime) {
          lifetime.last = index;
          continue;
        }
        validateCapacity(
          id,
          `${storage.name} activation elements`,
          storage.length,
          1,
          MAXIMUM_DEPTH_INDEX
        );
        const bytes = storage.length * DEPTH_WORD_BYTES;
        checkBinding(`${storage.name} activation`, bytes);
        preflight(`${storage.name} activation bytes`, bytes, 'maxBufferSize');
        activationLifetimes.set(storage, {first: index, last: index});
      }
    }
  }
  const byteChanges = new Float64Array(steps.length + 1);
  for (const [storage, lifetime] of activationLifetimes) {
    const bytes = storage.length * DEPTH_WORD_BYTES;
    byteChanges[lifetime.first] += bytes;
    byteChanges[lifetime.last + 1] -= bytes;
  }
  let liveBytes = 0;
  let peakActivationByteLength = 0;
  for (const change of byteChanges) {
    liveBytes += change;
    peakActivationByteLength = Math.max(peakActivationByteLength, liveBytes);
  }
  return {
    id,
    device,
    steps,
    buffers,
    views: {...views, depth, validity, complete},
    activations: [...activationLifetimes.keys()],
    weightByteLength,
    peakActivationByteLength,
    largestStorageBindingByteLength
  };
}

function checkView<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
) {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  return view;
}

function validateAllocation(id: string, device: Device, name: string, view: GraphDataView) {
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
  validateMaximumCount(
    id,
    `${name} buffer byteLength`,
    view.buffer.byteLength,
    device.limits.maxBufferSize,
    'maxBufferSize'
  );
  validateMaximumCount(
    id,
    `${name} byte range end`,
    view.byteOffset + view.length * DEPTH_WORD_BYTES,
    view.buffer.byteLength,
    'buffer byteLength'
  );
}
