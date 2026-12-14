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
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {planNeuralAttention} from '../../analysis-core/neural-kernels/neural-attention-wgsl';
import type {GPUImageDenseFeaturesImage} from '../image-dense-features/gpu-image-dense-features';
import {getDepthAttentionWorkgroupByteLength} from '../monocular-depth/monocular-depth-kernels';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {createObjectDetectionBackbone} from './object-detection-backbone';
import {createObjectDetectionDecoder} from './object-detection-decoder';
import {ObjectDetectionGraph} from './object-detection-graph';
import {publishObjectDetections} from './object-detection-output';
import {
  IMAGE_OBJECT_DETECTION_DEFAULT_CLASS_COUNT,
  IMAGE_OBJECT_DETECTION_DEFAULT_SHARD_BYTES,
  IMAGE_OBJECT_DETECTION_ID,
  IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH,
  IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT,
  getObjectDetectionSelfAttentionShape,
  planImageObjectDetectionWeights,
  resolveImageObjectDetectionModel,
  validateImageObjectDetectionAffine,
  validateImageObjectDetectionCRS,
  type ImageObjectDetectionModel,
  type ImageObjectDetectionTopology
} from './object-detection-parameters';

const BAND_NAMES = ['red', 'green', 'blue'] as const;
export const OBJECT_DETECTION_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'invalidCount'
] as const;

export type GPUImageObjectDetectionOutput = {
  /** Compact, clipped [minimumX, minimumY, maximumX, maximumY] affine envelopes. */
  boxes: GraphDataView<'float32x4'>;
  /**
   * Optional packed [left, top, right, bottom] in original tile pixels. Matches boxes.length
   * and row order, with live rows in [0, status.count). Coordinates use image edges in
   * [0, tile size] for both area and point grids.
   */
  pixelBoxes?: GraphDataView<'float32x4'>;
  /** Sigmoid probabilities sorted descending. */
  scores: GraphDataView<'float32'>;
  /** Direct checkpoint logit column indices. */
  classIds: GraphDataView<'uint32'>;
  /** Zero-based decoder query identified by each detection. */
  queryIds: GraphDataView<'uint32'>;
  /**
   * Only rows below count are live. requiredCount counts survivors of the model's top 300
   * after clipping and thresholding. invalidCount counts unusable final query rows, including
   * intersecting boxes with nonfinite or collapsed float32 affine envelopes.
   */
  status: Required<
    Pick<GPUBoundedResultStatusPort, (typeof OBJECT_DETECTION_STATUS_FIELDS)[number]>
  >;
};

export type GPUImageObjectDetectionProps = {
  id?: string;
  device: Device;
  grid: GPURasterMetadata;
  /** Native planar coordinates of grid.affine. */
  spatialContext?: GPUSpatialContext;
  /** Red, green, blue float32 bands in [0, 1] with optional uint32 validity. */
  image: GPUImageDenseFeaturesImage;
  model?: ImageObjectDetectionModel;
  /** Number of logit columns in each checkpoint head, including any spare columns. Default 91. */
  classCount?: number;
  weights: {
    /** Ordered scalar float32 shards from getImageObjectDetectionWeightLayout. */
    buffers: readonly GraphDataView<'float32'>[];
    /** Must match the layout used to create these buffers. Default 32 MiB. */
    maximumBufferBytes?: number;
  };
  /** Packed by getGPUImageObjectDetectionParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Output row capacity is boxes.length. Each detection column has the same capacity. */
  output: GPUImageObjectDetectionOutput;
};

/**
 * Single-tile RF-DETR Nano/Small detection with a windowed DINOv2 ViT-S/16 backbone and
 * two-stage, one-level deformable decoder. Publication selects the model's top 300 before
 * clipping and score filtering. Readback and suppression belong to the caller.
 *
 * Compile-time: model, grid dimensions and pixel interpretation, device, classCount, spatial
 * context, optional band validity and pixel box views, output capacity and packed shard/view topology.
 * Per-frame: affine, threshold, RGB, validity and weight contents.
 */
export class GPUImageObjectDetection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ObjectDetectionPlan;
  private readonly cache = new WeakMap<object, unknown>();

  constructor(props: GPUImageObjectDetectionProps) {
    this.plan = createObjectDetectionPlan(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.cache.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = Object.freeze(getObjectDetectionNodes(graph, this.plan));
    this.cache.set(graph, nodes);
    return nodes;
  }
}

export function resolveObjectDetectionGrid(
  id: string,
  grid: GPURasterMetadata,
  topology: Pick<ImageObjectDetectionTopology, 'inputSize'>,
  spatialContext: GPUSpatialContext
) {
  validateRequirement(
    id,
    Boolean(grid),
    'grid must supply width, height, affine and pixelInterpretation'
  );
  const captured = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem'
  ]);
  const {width, height, affine, pixelInterpretation} = captured;
  validateCapacity(id, 'grid.width', width, topology.inputSize, topology.inputSize);
  validateCapacity(id, 'grid.height', height, topology.inputSize, topology.inputSize);
  validateRequirement(
    id,
    pixelInterpretation === 'area' || pixelInterpretation === 'point',
    "grid.pixelInterpretation must be 'area' or 'point'"
  );
  const affineValues = validateImageObjectDetectionAffine(id, affine);
  const snapshot = snapshotRasterGrid({...captured, affine: affineValues});
  validateImageObjectDetectionCRS(id, snapshot.coordinateReferenceSystem, spatialContext.frame);
  return snapshot;
}

export function createObjectDetectionPlan(
  props: GPUImageObjectDetectionProps,
  /** Private reduced-shape entry used by the end-to-end synthetic tests. */
  testTopology?: ImageObjectDetectionTopology
) {
  const {
    id = IMAGE_OBJECT_DETECTION_ID,
    device,
    grid,
    spatialContext,
    model = 'nano',
    classCount = IMAGE_OBJECT_DETECTION_DEFAULT_CLASS_COUNT,
    image,
    weights,
    parameters,
    output
  } = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'spatialContext',
    'model',
    'classCount',
    'image',
    'weights',
    'parameters',
    'output'
  ]);
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  const resolvedSpatialContext = resolveGPUSpatialContext(id, spatialContext);
  const topology = testTopology ?? resolveImageObjectDetectionModel(id, model);
  const {width, height, pixelInterpretation} = resolveObjectDetectionGrid(
    id,
    grid,
    topology,
    resolvedSpatialContext
  );
  const pixels = width * height;

  validateRequirement(
    id,
    Array.isArray(image) && image.length === 3,
    'image must supply three RGB buffer bands'
  );
  validateRequirement(id, Boolean(weights), 'weights must supply packed float32 buffers');
  const {buffers, maximumBufferBytes = IMAGE_OBJECT_DETECTION_DEFAULT_SHARD_BYTES} =
    captureConstructionFields(weights, ['buffers', 'maximumBufferBytes']);
  const {layout, backboneLayout, backboneModel} = planImageObjectDetectionWeights(
    id,
    topology,
    classCount,
    maximumBufferBytes
  );
  validateRequirement(
    id,
    Array.isArray(buffers),
    'weights.buffers must be an array of packed float32 shards'
  );
  const weightViews = [...buffers];
  validateViewLength(id, 'weights.buffers', weightViews, layout.bufferLengths.length);

  const {limits} = device;
  const checkView = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number
  ) => {
    validateSinglePackedView(view, [format], {id, contributor: 'GPUImageObjectDetection'}, name);
    validateViewLength(id, name, view, length);
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
    const bindingOffset = view.byteOffset - getViewElementOffset(view) * 4;
    const byteLength = view.byteOffset - bindingOffset + length * view.rowByteLength;
    validateRequirement(
      id,
      bindingOffset % limits.minStorageBufferOffsetAlignment === 0,
      `${name} binding offset must be a multiple of ${limits.minStorageBufferOffsetAlignment}`
    );
    validateMaximumCount(
      id,
      `${name} binding end`,
      bindingOffset + byteLength,
      view.buffer.byteLength
    );
    validateMaximumCount(
      id,
      `${name} buffer bytes`,
      view.buffer.byteLength,
      limits.maxBufferSize,
      'maxBufferSize'
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      byteLength,
      'reduce the tensor or its shard size'
    );
    return view;
  };
  const inputs: Record<string, GraphDataView> = {};
  for (const [index, name] of BAND_NAMES.entries()) {
    const path = `image[${index}]`;
    const band = image[index];
    validateRequirement(id, Boolean(band), `${path} must supply an RGB float32 buffer band`);
    const {format, storage, validity, scale, offset, noDataValue} = captureConstructionFields(
      band,
      ['format', 'storage', 'validity', 'scale', 'offset', 'noDataValue']
    );
    validateRequirement(
      id,
      format === 'float32' && storage?.kind === 'buffer',
      `${path} must be a float32 buffer band`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) &&
        (offset === undefined || offset === 0) &&
        noDataValue === undefined,
      `${path} requires identity scale/offset and undefined noDataValue; supply validity to mark missing samples`
    );
    inputs[name] = checkView(`${path}.storage.values`, storage.values, 'float32', pixels);
    if (validity !== undefined)
      inputs[`${name}Mask`] = checkView(`${path}.validity`, validity, 'uint32', pixels);
  }
  checkView('parameters', parameters, 'float32', IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH);
  for (const [index, view] of weightViews.entries()) {
    const path = `weights.buffers[${index}]`;
    checkView(path, view, 'float32', layout.bufferLengths[index]);
    validateRequirement(
      id,
      view.byteOffset % IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT === 0,
      `${path}.byteOffset must be aligned to ${IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT} bytes`
    );
  }

  validateRequirement(id, Boolean(output), 'output must supply detection columns and status');
  const {boxes, pixelBoxes, scores, classIds, queryIds, status} = captureConstructionFields(
    output,
    ['boxes', 'pixelBoxes', 'scores', 'classIds', 'queryIds', 'status']
  );
  validateRequirement(id, Boolean(boxes), 'output.boxes must be a packed float32x4 view');
  const capacity = boxes.length;
  validateCapacity(id, 'output.boxes capacity', capacity, 1, topology.queryCount);
  validateRequirement(id, Boolean(status), 'output.status must supply the named scalar views');
  const capturedStatus = captureWritableStatusFields(id, status, OBJECT_DETECTION_STATUS_FIELDS);
  const outputs: Record<string, GraphDataView> = {
    'output.boxes': checkView('output.boxes', boxes, 'float32x4', capacity),
    'output.scores': checkView('output.scores', scores, 'float32', capacity),
    'output.classIds': checkView('output.classIds', classIds, 'uint32', capacity),
    'output.queryIds': checkView('output.queryIds', queryIds, 'uint32', capacity)
  };
  for (const name of OBJECT_DETECTION_STATUS_FIELDS) {
    outputs[`output.status.${name}`] = checkView(
      `output.status.${name}`,
      capturedStatus[name],
      'uint32',
      1
    );
  }
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  if (pixelBoxes !== undefined) {
    outputs['output.pixelBoxes'] = checkView(
      'output.pixelBoxes',
      pixelBoxes,
      'float32x4',
      capacity
    );
    // The pixel writer binds this column on its own, so aligned prefixes may overlap.
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  }
  const borrowed = {
    ...inputs,
    parameters,
    ...Object.fromEntries(weightViews.map((view, index) => [`weights.buffers[${index}]`, view]))
  };
  validateGraphOutputsDisjointFromInputs(id, outputs, borrowed);

  const patchCount = (width / topology.patchSize) ** 2;
  const tokenCount = patchCount + 4;
  const pairCount = topology.queryCount * classCount;
  const bindingWords = Math.max(
    3 * pixels,
    4 * tokenCount * topology.backboneWidth,
    patchCount * topology.backboneWidth * topology.featureStages.length,
    topology.queryCount * topology.feedForwardWidth,
    patchCount * topology.hiddenWidth,
    topology.crossAttentionHeads * patchCount * 6,
    pairCount,
    // Padded bitonic sort or a bitonic key/value scratch binding.
    2 ** Math.ceil(Math.log2(Math.max(patchCount, pairCount)))
  );
  const selfAttention = planNeuralAttention(`${id} decoder self-attention`, device, {
    ...getObjectDetectionSelfAttentionShape(topology),
    parameters: false
  });
  const largestScratchBytes = Math.max(
    4 * bindingWords + IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT,
    selfAttention.leadingScratch * 4
  );
  validateGPUStorageBindingByteLength(
    device,
    id,
    'largest planned scratch',
    largestScratchBytes,
    'reduce the model or class count'
  );
  validateMaximumCount(
    id,
    'largest planned scratch bytes',
    largestScratchBytes,
    limits.maxBufferSize,
    'maxBufferSize'
  );
  validateMaximumCount(
    id,
    'kernel storage bindings',
    8,
    limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  validateMaximumCount(
    id,
    'kernel bindings per group',
    8,
    limits.maxBindingsPerBindGroup,
    'maxBindingsPerBindGroup'
  );
  validateMaximumCount(id, 'kernel bind groups', 1, limits.maxBindGroups, 'maxBindGroups');
  validateMaximumCount(
    id,
    'sort workgroup width',
    256,
    limits.maxComputeWorkgroupSizeX,
    'maxComputeWorkgroupSizeX'
  );
  validateMaximumCount(
    id,
    'matrix workgroup height',
    16,
    limits.maxComputeWorkgroupSizeY,
    'maxComputeWorkgroupSizeY'
  );
  validateMaximumCount(
    id,
    'kernel workgroup invocations',
    256,
    limits.maxComputeInvocationsPerWorkgroup,
    'maxComputeInvocationsPerWorkgroup'
  );
  validateMaximumCount(
    id,
    'kernel workgroup memory bytes',
    Math.max(8192, getDepthAttentionWorkgroupByteLength(tokenCount), selfAttention.tile.bytes),
    limits.maxComputeWorkgroupStorageSize,
    'maxComputeWorkgroupStorageSize'
  );
  const workgroups = Math.max(
    Math.ceil(bindingWords / 64),
    tokenCount * topology.backboneHeads,
    Math.ceil(selfAttention.invocationCount / 64)
  );
  validateMaximumCount(
    id,
    'planned dispatch workgroups',
    workgroups,
    limits.maxComputeWorkgroupsPerDimension ** 3,
    'maxComputeWorkgroupsPerDimension cubed'
  );
  // Reused encoder stages (up to 14 per block), up to 80 per decoder layer including split
  // attention merges, fixed projector/head/publication work (including bounded compaction),
  // and two published bitonic sorts.
  const bitonicNodes = (length: number) => {
    const exponent = Math.ceil(Math.log2(length));
    return 3 + (exponent * (exponent + 1)) / 2;
  };
  const estimatedCommandNodeCount =
    14 * backboneModel.blockCount +
    80 * topology.decoderLayers +
    180 +
    bitonicNodes(patchCount) +
    bitonicNodes(pairCount) +
    Number(pixelBoxes !== undefined);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  const capturedOutput: GPUImageObjectDetectionOutput = {
    boxes,
    pixelBoxes,
    scores,
    classIds,
    queryIds,
    status: capturedStatus
  };
  return {
    id,
    device,
    topology,
    classCount,
    inputs,
    layout,
    backboneLayout,
    backboneModel,
    weightViews,
    borrowed,
    outputs,
    parameters,
    pointPixels: pixelInterpretation === 'point',
    output: capturedOutput,
    largestScratchBytes,
    estimatedCommandNodeCount
  };
}

export type ObjectDetectionPlan = ReturnType<typeof createObjectDetectionPlan>;

export function getObjectDetectionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ObjectDetectionPlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, device, borrowed, outputs, largestScratchBytes} = plan;
  validateRequirement(id, graph.device === device, 'graph.device must match device');
  validateGraphViewsBelongToGraph(id, graph, [
    ...Object.values(borrowed),
    ...Object.values(outputs)
  ]);
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'largest planned scratch',
    largestScratchBytes,
    'reduce the model or class count'
  );
  const commands = new ObjectDetectionGraph(graph, id, plan.layout, plan.weightViews);
  const {memory, invalid} = createObjectDetectionBackbone(commands, plan);
  const {boxes, logits} = createObjectDetectionDecoder(commands, plan, memory, invalid);
  publishObjectDetections(commands, plan, boxes, logits, invalid);
  return commands.nodes;
}
