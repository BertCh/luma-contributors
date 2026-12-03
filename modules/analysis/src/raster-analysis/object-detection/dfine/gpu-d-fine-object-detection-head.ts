// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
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
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  OBJECT_DETECTION_STATUS_FIELDS,
  resolveObjectDetectionGrid,
  type GPUImageObjectDetectionOutput
} from '../gpu-image-object-detection';
import {ObjectDetectionGraph} from '../object-detection-graph';
import {publishObjectDetections} from '../object-detection-output';
import {
  IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH,
  IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT
} from '../object-detection-parameters';
import {createDFineHeadKernels} from './dfine-head-kernels';
import {
  DFINE_HEAD_DEFAULT_CLASS_COUNT,
  DFINE_HEAD_DISTRIBUTION_WIDTH,
  DFINE_HEAD_ID,
  DFINE_HEAD_LAYER_COUNT,
  DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES,
  DFINE_HEAD_SIDE_COUNT,
  planDFineHeadWeights,
  resolveDFineHeadTopology,
  type DFineObjectDetectionHeadModel
} from './dfine-head-parameters';

// The shared publication kernels co-bind eight storage buffers. Sort, scan and reduction
// use 256 lanes. 8 KiB covers their workgroup storage and that of the neural GEMMs.
const MAXIMUM_KERNEL_BINDINGS = 8;
const MAXIMUM_WORKGROUP_WIDTH = 256;
const MAXIMUM_WORKGROUP_STORAGE_BYTES = 8192;
// At most 79 nodes for the head, plus 50 for publication's fixed-size kernels and primitives.
const NON_SORT_NODE_BUDGET = 129;
const nextScratchScope = new WeakMap<object, number>();

export type GPUDFineObjectDetectionHeadOutput = GPUImageObjectDetectionOutput;

export type GPUDFineObjectDetectionHeadProps = {
  id?: string;
  device: Device;
  /** Grid of the 640 x 640 model input. Boxes are reported in its planar frame. */
  grid: GPURasterMetadata;
  spatialContext?: GPUSpatialContext;
  model: DFineObjectDetectionHeadModel;
  /** Logit columns in the caller's score head. Default 80. */
  classCount?: number;
  /** Three packed [300, hiddenWidth] decoder outputs in layer order, before the heads. */
  decoderQueries: readonly GraphDataView<'float32'>[];
  /** Packed [300, 4] sigmoid encoder references in normalized [centerX, centerY, width, height]. */
  referenceBoxes: GraphDataView<'float32'>;
  weights: {
    /** Ordered shards from getDFineObjectDetectionHeadWeightLayout. */
    buffers: readonly GraphDataView<'float32'>[];
    /** Match the layout planner. Default 4 MiB. */
    maximumBufferBytes?: number;
  };
  /** Score threshold and affine packed by getGPUImageObjectDetectionParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUDFineObjectDetectionHeadOutput;
};

/**
 * D-FINE-N/S inference heads for one tile. The caller supplies the three decoder outputs
 * and encoder references. Applies fine-grained distribution refinement and localization
 * quality estimation before the shared top-300 object detection publication.
 * Checkpoints and inputs must keep the f32 arithmetic intermediates finite.
 *
 * Compile-time: device, model, class count, grid dimensions and pixel interpretation,
 * spatial context, shard layout and all view shapes, including output capacity.
 * Per-frame: query, reference, weight and parameter contents (threshold and affine).
 */
export class GPUDFineObjectDetectionHead implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof createDFineHeadPlan>;
  private readonly cache = new WeakMap<object, unknown>();

  constructor(props: GPUDFineObjectDetectionHeadProps) {
    this.plan = createDFineHeadPlan(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.cache.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const {id, device, inputs, outputs, largestScratchBytes} = this.plan;
    const boundViews = [...Object.values(inputs), ...Object.values(outputs)];
    validateRequirement(id, graph.device === device, 'graph.device must match device');
    validateGraphViewsBelongToGraph(id, graph, boundViews);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'largest planned scratch',
      largestScratchBytes,
      'reduce classCount or select nano'
    );
    // The diagnostic ID can repeat. Reserve a different scratch prefix for each declaration.
    for (;;) {
      const scope = nextScratchScope.get(graph) ?? 0;
      nextScratchScope.set(graph, scope + 1);
      const namespace = `${DFINE_HEAD_ID}-scratch-${scope}`;
      if (boundViews.some(view => view.buffer.id.startsWith(`${namespace}-`))) continue;
      const commands = new ObjectDetectionGraph(
        graph,
        id,
        this.plan.layout,
        this.plan.weightViews,
        namespace
      );
      try {
        const {boxes, logits, invalid} = createDFineHeadKernels(
          commands,
          this.plan.topology,
          this.plan.classCount,
          this.plan.decoderQueries,
          this.plan.referenceBoxes
        );
        publishObjectDetections(commands, this.plan, boxes, logits, invalid);
      } catch (error) {
        // Other graph resources may also occupy this prefix. This attempt's nodes have not
        // been added, so abandoned scratch handles require no physical allocation.
        if (
          !(error instanceof Error) ||
          !error.message.startsWith(`GPUCommandGraph resource id "${namespace}-`) ||
          !error.message.endsWith('" is already in use')
        ) {
          throw error;
        }
        continue;
      }
      const nodes = Object.freeze(commands.nodes);
      this.cache.set(graph, nodes);
      return nodes;
    }
  }
}

function createDFineHeadPlan(props: GPUDFineObjectDetectionHeadProps) {
  const {
    id = DFINE_HEAD_ID,
    device,
    grid,
    spatialContext,
    model,
    classCount = DFINE_HEAD_DEFAULT_CLASS_COUNT,
    decoderQueries: suppliedDecoderQueries,
    referenceBoxes,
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
    'decoderQueries',
    'referenceBoxes',
    'weights',
    'parameters',
    'output'
  ]);
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  const topology = resolveDFineHeadTopology(id, model);
  const {queryCount, hiddenWidth} = topology;
  const {pixelInterpretation} = resolveObjectDetectionGrid(
    id,
    grid,
    topology,
    resolveGPUSpatialContext(id, spatialContext)
  );
  validateRequirement(id, Boolean(weights), 'weights must supply packed float32 buffers');
  const {buffers, maximumBufferBytes = DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES} =
    captureConstructionFields(weights, ['buffers', 'maximumBufferBytes']);
  const layout = planDFineHeadWeights(id, topology, classCount, maximumBufferBytes);
  validateRequirement(
    id,
    Array.isArray(buffers),
    'weights.buffers must be an array of packed float32 shards'
  );
  const weightViews = [...buffers];
  validateViewLength(id, 'weights.buffers', weightViews, layout.bufferLengths.length);
  validateRequirement(
    id,
    Array.isArray(suppliedDecoderQueries),
    'decoderQueries must be an array of packed float32 views'
  );
  const decoderQueries = [...suppliedDecoderQueries];
  validateViewLength(id, 'decoderQueries', decoderQueries, DFINE_HEAD_LAYER_COUNT);

  const {limits} = device;
  const checkView = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number
  ) => {
    validateSinglePackedView(view, [format], {id, contributor: 'GPUDFineObjectDetectionHead'}, name);
    validateViewLength(id, name, view, length);
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
    const prefixBytes = getViewElementOffset(view) * 4;
    const alignedOffset = view.byteOffset - prefixBytes;
    const bindingBytes = prefixBytes + view.rowByteLength * length;
    validateRequirement(
      id,
      alignedOffset % limits.minStorageBufferOffsetAlignment === 0,
      `${name} binding offset must be a multiple of ${limits.minStorageBufferOffsetAlignment}`
    );
    validateMaximumCount(
      id,
      `${name} binding end`,
      alignedOffset + bindingBytes,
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
      bindingBytes,
      'reduce the tensor or its shard size'
    );
    return view;
  };
  const inputs: Record<string, GraphDataView> = {
    referenceBoxes: checkView(
      'referenceBoxes',
      referenceBoxes,
      'float32',
      queryCount * DFINE_HEAD_SIDE_COUNT
    ),
    parameters: checkView('parameters', parameters, 'float32', IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH)
  };
  for (const [index, view] of decoderQueries.entries()) {
    const name = `decoderQueries[${index}]`;
    inputs[name] = checkView(name, view, 'float32', queryCount * hiddenWidth);
  }
  for (const [index, view] of weightViews.entries()) {
    const name = `weights.buffers[${index}]`;
    inputs[name] = checkView(name, view, 'float32', layout.bufferLengths[index]);
    validateRequirement(
      id,
      view.byteOffset % IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT === 0,
      `${name}.byteOffset must be aligned to ${IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT} bytes`
    );
  }

  validateRequirement(id, Boolean(output), 'output must supply detection columns and status');
  const {boxes, scores, classIds, queryIds, status} = captureConstructionFields(output, [
    'boxes',
    'scores',
    'classIds',
    'queryIds',
    'status'
  ]);
  validateRequirement(id, Boolean(boxes), 'output.boxes must be a packed float32x4 view');
  const capacity = boxes.length;
  validateCapacity(id, 'output.boxes capacity', capacity, 1, queryCount);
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
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);

  const sortExponent = Math.ceil(Math.log2(queryCount * classCount));
  const largestScratchWords = Math.max(
    queryCount * hiddenWidth,
    queryCount * DFINE_HEAD_DISTRIBUTION_WIDTH,
    2 ** sortExponent
  );
  const largestScratchBytes = largestScratchWords * 4;
  validateGPUStorageBindingByteLength(
    device,
    id,
    'largest planned scratch',
    largestScratchBytes,
    'reduce classCount or select nano'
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
    MAXIMUM_KERNEL_BINDINGS,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'kernel bindings per group',
    MAXIMUM_KERNEL_BINDINGS,
    limits.maxBindingsPerBindGroup
  );
  validateMaximumCount(
    id,
    'workgroup width',
    MAXIMUM_WORKGROUP_WIDTH,
    limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(id, 'kernel bind groups', 1, limits.maxBindGroups);
  validateMaximumCount(id, 'workgroup height', 1, limits.maxComputeWorkgroupSizeY);
  validateMaximumCount(id, 'workgroup depth', 1, limits.maxComputeWorkgroupSizeZ);
  validateMaximumCount(
    id,
    'workgroup invocations',
    MAXIMUM_WORKGROUP_WIDTH,
    limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'workgroup memory bytes',
    MAXIMUM_WORKGROUP_STORAGE_BYTES,
    limits.maxComputeWorkgroupStorageSize
  );
  validateMaximumCount(
    id,
    'planned dispatch workgroups',
    Math.ceil(largestScratchWords / 64),
    limits.maxComputeWorkgroupsPerDimension ** 3
  );

  // Bitonic sort adds setup, compare/exchange stages and gather.
  const estimatedCommandNodeCount =
    NON_SORT_NODE_BUDGET + 3 + (sortExponent * (sortExponent + 1)) / 2;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    device,
    topology,
    classCount,
    inputs,
    outputs,
    layout,
    weightViews,
    decoderQueries,
    referenceBoxes,
    parameters,
    pointPixels: pixelInterpretation === 'point',
    output: {boxes, scores, classIds, queryIds, status: capturedStatus},
    largestScratchBytes,
    estimatedCommandNodeCount
  };
}
