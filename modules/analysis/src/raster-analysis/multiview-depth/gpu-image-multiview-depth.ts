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
import {
  captureConstructionFields,
  captureWritableStatusFields,
  type WritableStatusDestinations
} from '../../analysis-core/kernels/construction-snapshot';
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
import {
  resolveMultiviewDepthCameraConditioning,
  type MultiviewDepthCameraConditioning
} from './multiview-depth-camera-conditioning';
import {createMultiviewDepthNodes} from './multiview-depth-nodes';
import {
  MULTIVIEW_DEPTH_CAMERA_POSE_WIDTH,
  MULTIVIEW_DEPTH_ID,
  MULTIVIEW_DEPTH_MAXIMUM_WORD_COUNT,
  MULTIVIEW_DEPTH_SMALL,
  MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES,
  MULTIVIEW_DEPTH_WORD_BYTES,
  planMultiviewDepthWeights,
  validateMultiviewDepthGrid,
  type MultiviewDepthModel
} from './multiview-depth-parameters';
import {
  createMultiviewDepthPlan,
  MULTIVIEW_DEPTH_WORKGROUP_SIZE,
  MULTIVIEW_DEPTH_WORKGROUP_STORAGE_BYTES
} from './multiview-depth-plan';

export type GPUImageMultiviewDepthImage = readonly [
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>
];

export type GPUImageMultiviewDepthWeights = {
  /** Packed views in getMultiviewDepthWeightLayout order, including encoder shards when conditioned. */
  buffers: readonly GraphDataView<'float32'>[];
  /** The same ceiling used to pack the checkpoint. Default 8 MiB. */
  maximumShardBytes?: number;
};

export type GPUImageMultiviewDepthOutput = {
  /** Positive relative axial depth (camera-space Z), view-major and row-major within each view. */
  depth: GraphDataView<'float32'>;
  /** Pixel confidence in the same order, exp(logit) + 1. */
  confidence: GraphDataView<'float32'>;
  /** Optional one-word-per-pixel mask in the same order. */
  validity?: GraphDataView<'uint32'>;
  /** Row-major [viewCount, 3, 4] world-to-camera matrices in the OpenCV convention. */
  extrinsics: GraphDataView<'float32'>;
  /** Row-major [viewCount, 3, 3] intrinsic matrices with the learned decoder’s half-integer pixel centers. */
  intrinsics: GraphDataView<'float32'>;
  /** One only when the entire scene has valid RGB and usable depth and cameras. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPUImageMultiviewDepthProps = {
  id?: string;
  device: Device;
  /** Common processed image size. Both axes must be positive multiples of 14. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  viewCount: number;
  /** Planar RGB in [0, 1]. Each band packs [viewCount, height, width]. */
  image: GPUImageMultiviewDepthImage;
  weights: GPUImageMultiviewDepthWeights;
  /** Validated CPU camera metadata. Supply encoder weight shards when present. */
  cameraConditioning?: MultiviewDepthCameraConditioning;
  /** Optional mutable pose rows from packMultiviewDepthCameraPoses for the configured enabled views. */
  cameraPoseParameters?: GraphDataView<'float32'>;
  /** Defaults to saddle-balanced for image-only scenes of three or more views. */
  referenceViewStrategy?: 'first' | 'saddle-balanced';
  output: GPUImageMultiviewDepthOutput;
};

/**
 * Depth Anything 3 Small depth and learned camera inference, optionally conditioned on known cameras.
 * All rasters use the input image grid without resampling or row reversal.
 * Depth and camera translation share the model's relative scale.
 * A missing image pixel or numerical failure withholds the scene and clears complete.
 *
 * Compile-time: device, grid, view count, camera mask, reference strategy, shard layout and view
 * topology. Camera matrices supply validated defaults. Conditioned inference uses the supplied
 * model frame and scale. Masked cameras use learned tokens and their images participate.
 * Per-frame: caller-owned image, validity, checkpoint and optional cameraPoseParameters contents.
 */
export class GPUImageMultiviewDepth implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof resolveMultiviewDepthProps>;

  constructor(props: GPUImageMultiviewDepthProps) {
    this.plan = resolveMultiviewDepthProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createMultiviewDepthNodes(graph, this.plan);
  }
}

export function resolveMultiviewDepthShape(
  props: Pick<
    GPUImageMultiviewDepthProps,
    'id' | 'device' | 'grid' | 'viewCount' | 'referenceViewStrategy'
  >
) {
  const {
    id = MULTIVIEW_DEPTH_ID,
    device,
    grid,
    viewCount,
    referenceViewStrategy = 'saddle-balanced'
  } = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'viewCount',
    'referenceViewStrategy'
  ]);
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  const {width, height} = validateMultiviewDepthGrid(id, grid, viewCount);
  validateRequirement(
    id,
    referenceViewStrategy === 'first' || referenceViewStrategy === 'saddle-balanced',
    'referenceViewStrategy must be first or saddle-balanced'
  );
  return {id, device, width, height, viewCount, referenceViewStrategy};
}

export function requireMultiviewDepthComplete<Value>(
  id: string,
  status: {complete: Value},
  destinations: WritableStatusDestinations
): Value {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must supply complete'
  );
  return captureWritableStatusFields(id, status, ['complete'], 'output.status', destinations)
    .complete;
}

export function validateMultiviewDepthPosePort(id: string, port: unknown, parameterCount: number) {
  validateRequirement(
    id,
    port === undefined || parameterCount > 0,
    'cameraPoseParameters requires cameraConditioning with at least one enabled view'
  );
}

/** Internal model and summary ceiling support fixed-size fixtures of the production schedule. */
export function resolveMultiviewDepthProps(
  props: GPUImageMultiviewDepthProps,
  model: MultiviewDepthModel = MULTIVIEW_DEPTH_SMALL,
  maximumAttentionSummaryBytes?: number
) {
  const {id, device, width, height, viewCount, referenceViewStrategy} =
    resolveMultiviewDepthShape(props);
  const {image, weights, output, cameraConditioning, cameraPoseParameters} =
    captureConstructionFields(props, [
      'image',
      'weights',
      'output',
      'cameraConditioning',
      'cameraPoseParameters'
    ]);
  const camera =
    cameraConditioning === undefined
      ? undefined
      : resolveMultiviewDepthCameraConditioning(id, cameraConditioning, viewCount, width, height);
  const pixelCount = width * height * viewCount;
  const inputs: Record<string, GraphDataView> = {};
  const parameterCount = camera?.poses.length ?? 0;
  validateMultiviewDepthPosePort(id, cameraPoseParameters, parameterCount);
  if (cameraPoseParameters !== undefined) {
    inputs['cameraPoseParameters'] = checkView(
      id,
      device,
      'cameraPoseParameters',
      cameraPoseParameters,
      'float32',
      parameterCount
    );
  }
  const colors = ['red', 'green', 'blue'];
  validateRequirement(
    id,
    Array.isArray(image) && image.length === colors.length,
    'image must contain three RGB float32 buffer bands'
  );
  const masks = colors.map((color, index) => {
    const band = image[index];
    const path = `image[${index}]`;
    validateRequirement(id, Boolean(band), `${path} must be a float32 buffer band`);
    const {format, storage, scale, offset, noDataValue, validity} = captureConstructionFields(
      band,
      ['format', 'storage', 'scale', 'offset', 'noDataValue', 'validity']
    );
    validateRequirement(
      id,
      format === 'float32' && storage?.kind === 'buffer',
      `${path} must be a float32 buffer band`
    );
    validateRequirement(
      id,
      noDataValue === undefined,
      `${path}.noDataValue must be undefined; use validity`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
      `${path}.scale and offset must be identity (1 and 0)`
    );
    inputs[color] = checkView(
      id,
      device,
      `${path}.storage.values`,
      storage.values,
      'float32',
      pixelCount
    );
    if (validity !== undefined)
      inputs[`${color}Mask`] = checkView(
        id,
        device,
        `${path}.validity`,
        validity,
        'uint32',
        pixelCount
      );
    return validity !== undefined;
  });
  validateRequirement(
    id,
    Boolean(output),
    'output must supply depth, confidence, extrinsics, intrinsics and status.complete'
  );
  const {depth, confidence, validity, extrinsics, intrinsics, status} = captureConstructionFields(
    output,
    ['depth', 'confidence', 'validity', 'extrinsics', 'intrinsics', 'status']
  );
  const complete = requireMultiviewDepthComplete(id, status, 'views');
  const outputs = {
    depth: checkView(id, device, 'output.depth', depth, 'float32', pixelCount),
    confidence: checkView(id, device, 'output.confidence', confidence, 'float32', pixelCount),
    validity:
      validity === undefined
        ? undefined
        : checkView(id, device, 'output.validity', validity, 'uint32', pixelCount),
    extrinsics: checkView(id, device, 'output.extrinsics', extrinsics, 'float32', viewCount * 12),
    intrinsics: checkView(id, device, 'output.intrinsics', intrinsics, 'float32', viewCount * 9),
    complete: checkView(id, device, 'output.status.complete', complete, 'uint32', 1)
  };
  const rasterOutputs = {
    'output.depth': outputs.depth,
    'output.confidence': outputs.confidence,
    'output.validity': outputs.validity,
    'output.status.complete': outputs.complete
  };
  const namedOutputs = {
    ...rasterOutputs,
    'output.extrinsics': outputs.extrinsics,
    'output.intrinsics': outputs.intrinsics
  };
  validateDisjointWritableViews(id, namedOutputs, {separateDispatches: true});
  // Only the raster and status destinations are bound together by publication.
  validateDisjointWritableViews(id, rasterOutputs, {strictAlignedBindings: true});
  const weightFields =
    weights && captureConstructionFields(weights, ['buffers', 'maximumShardBytes']);
  validateRequirement(
    id,
    Array.isArray(weightFields?.buffers),
    'weights.buffers must be an array of packed float32 shards'
  );
  const layout = planMultiviewDepthWeights(
    id,
    model,
    weightFields.maximumShardBytes ?? MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES,
    camera !== undefined
  );
  const buffers = [...weightFields.buffers];
  validateViewLength(id, 'weights.buffers', buffers, layout.shardLengths.length);
  const weightInputs: Record<string, GraphDataView> = {};
  for (const [index, length] of layout.shardLengths.entries()) {
    const path = `weights.buffers[${index}]`;
    const view = checkView(id, device, path, buffers[index], 'float32', length, false);
    validateRequirement(
      id,
      getViewElementOffset(view) === 0,
      `${path}.byteOffset must be 256-byte aligned`
    );
    weightInputs[path] = view;
  }
  for (const tensor of layout.tensors) {
    const shard = buffers[tensor.shard];
    const path = `weights tensor ${tensor.name}`;
    const byteOffset = shard.byteOffset + tensor.offset * MULTIVIEW_DEPTH_WORD_BYTES;
    validateRequirement(
      id,
      byteOffset % device.limits.minStorageBufferOffsetAlignment === 0,
      `${path} binding offset must be a multiple of ${device.limits.minStorageBufferOffsetAlignment}`
    );
    checkBinding(id, device, path, tensor.length * MULTIVIEW_DEPTH_WORD_BYTES);
  }

  validateGraphOutputsDisjointFromInputs(id, namedOutputs, {...inputs, ...weightInputs});
  const cameraPoses =
    cameraPoseParameters === undefined && parameterCount > 0 ? camera?.poses : undefined;
  if (cameraPoses) {
    checkBinding(id, device, 'cameraConditioning pose parameters', cameraPoses.byteLength);
    validateMaximumCount(
      id,
      'cameraConditioning pose parameter byteLength',
      cameraPoses.byteLength,
      device.limits.maxBufferSize,
      'maxBufferSize'
    );
  }
  const plan = createMultiviewDepthPlan({
    id,
    device,
    width,
    height,
    viewCount,
    model,
    masks,
    publishValidity: validity !== undefined,
    referenceViewStrategy,
    maximumAttentionSummaryBytes,
    cameraConditioning:
      camera && parameterCount > 0
        ? {slots: camera.slots, poseCount: parameterCount / MULTIVIEW_DEPTH_CAMERA_POSE_WIDTH}
        : undefined
  });
  const estimatedCommandNodeCount = preflightPlan(id, device, plan, cameraPoses !== undefined);
  return {
    id,
    device,
    buffers,
    layout,
    plan,
    cameraPoses,
    views: {...inputs, ...outputs},
    estimatedCommandNodeCount
  };
}

function checkBinding(id: string, device: Device, name: string, bytes: number) {
  validateCapacity(
    id,
    `${name} addressable elements`,
    bytes / MULTIVIEW_DEPTH_WORD_BYTES,
    1,
    MULTIVIEW_DEPTH_MAXIMUM_WORD_COUNT
  );
  validateGPUStorageBindingByteLength(
    device,
    id,
    name,
    bytes,
    'reduce viewCount or grid dimensions'
  );
}

function checkView<Format extends 'float32' | 'uint32'>(
  id: string,
  device: Device,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number,
  binding = true
) {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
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
    view.byteOffset + view.length * MULTIVIEW_DEPTH_WORD_BYTES,
    view.buffer.byteLength,
    'buffer byteLength'
  );
  if (binding) {
    const prefix = getViewElementOffset(view) * MULTIVIEW_DEPTH_WORD_BYTES;
    const alignment = device.limits.minStorageBufferOffsetAlignment;
    validateRequirement(
      id,
      (view.byteOffset - prefix) % alignment === 0,
      `${name} binding offset must be a multiple of ${alignment}`
    );
    checkBinding(id, device, name, prefix + view.length * MULTIVIEW_DEPTH_WORD_BYTES);
  }
  return view;
}

function preflightPlan(
  id: string,
  device: Device,
  plan: ReturnType<typeof createMultiviewDepthPlan>,
  uploadCameraPoses: boolean
) {
  const {limits} = device;
  const limit = (name: string, value: number, field: keyof typeof limits) =>
    validateMaximumCount(id, name, value, limits[field], String(field));
  const workgroupSize = MULTIVIEW_DEPTH_WORKGROUP_SIZE;
  limit('workgroupSize.x', workgroupSize, 'maxComputeWorkgroupSizeX');
  limit('workgroupSize.z', 1, 'maxComputeWorkgroupSizeZ');
  limit('workgroup invocations', workgroupSize, 'maxComputeInvocationsPerWorkgroup');
  limit('bind groups', 1, 'maxBindGroups');
  limit(
    'workgroup storage bytes',
    MULTIVIEW_DEPTH_WORKGROUP_STORAGE_BYTES,
    'maxComputeWorkgroupStorageSize'
  );
  for (const {name, length} of plan.activations.values()) {
    const bytes = length * MULTIVIEW_DEPTH_WORD_BYTES;
    checkBinding(id, device, `${name} activation`, bytes);
    limit(`${name} activation byteLength`, bytes, 'maxBufferSize');
  }
  let nodeCount = Number(uploadCameraPoses);
  for (const step of plan.steps) {
    let invocationCount: number;
    let storageBindings: number;
    let lanes = workgroupSize;
    if (step.kind === 'kernel') {
      invocationCount = step.invocationCount;
      storageBindings = step.bindings.length;
      nodeCount++;
    } else if (step.kind === 'attention') {
      invocationCount = Math.max(
        step.invocationCount,
        plan.activations.get(step.destination)!.length
      );
      storageBindings = 4;
      nodeCount += 4 + step.mergePasses;
    } else if (step.kind === 'normalize') {
      invocationCount = Math.max(step.rows * workgroupSize, step.rows * step.columns);
      storageBindings = 4;
      nodeCount += 5;
    } else {
      // Plain products are delegated to the upstream 16×16 GPUMatMul; the fused paths
      // use the analysis neural GEMM register tiles.
      if (step.kind === 'matmul' && !step.bias) {
        const axis = 16;
        lanes = axis ** 2;
        limit(`${step.name} workgroupSize.y`, axis, 'maxComputeWorkgroupSizeY');
        limit(`${step.name} workgroup invocations`, lanes, 'maxComputeInvocationsPerWorkgroup');
        invocationCount = Math.ceil(step.rows / axis) * Math.ceil(step.columns / axis) * lanes;
        storageBindings = 3;
      } else {
        const destination = plan.activations.get(step.destination)!;
        const rows = step.kind === 'matmul' ? step.rows : step.shape.outputChannels;
        const batch = step.kind === 'matmul' ? 1 : step.shape.batchSize;
        const columns = destination.length / (rows * batch);
        // A 16×16 register tile bounds the workgroup count for the shared fused paths.
        const minimumTileAxis = 16;
        invocationCount = Math.max(
          destination.length,
          Math.ceil(rows / minimumTileAxis) * Math.ceil(columns / minimumTileAxis) * batch * lanes
        );
        storageBindings =
          3 +
          Number(Boolean(step.bias)) +
          Number(step.kind === 'convolution' && Boolean(step.residual));
      }
      nodeCount += 4;
    }
    validateMaximumCount(
      id,
      `${step.name} dispatch invocations`,
      invocationCount,
      MULTIVIEW_DEPTH_MAXIMUM_WORD_COUNT
    );
    const maximumGroups = limits.maxComputeWorkgroupsPerDimension;
    validateMaximumCount(
      id,
      `${step.name} dispatch workgroups`,
      Math.ceil(invocationCount / lanes),
      Math.min(maximumGroups ** 3, Number.MAX_SAFE_INTEGER),
      'maxComputeWorkgroupsPerDimension cubed'
    );
    limit(`${step.name} storage bindings`, storageBindings, 'maxStorageBuffersPerShaderStage');
    limit(`${step.name} bindings per group`, storageBindings, 'maxBindingsPerBindGroup');
  }
  validateCommandNodeBudget(id, nodeCount);
  return nodeCount;
}
