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
import {
  type GPUCompletenessStatusPort,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {getCoreDefaultBuffer} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  type WritableStatusDestinations
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getDepthAttentionWorkgroupByteLength} from '../monocular-depth/monocular-depth-kernels';
import {
  DEPTH_STORAGE_ALIGNMENT_BYTES,
  DEPTH_WORD_BYTES
} from '../monocular-depth/monocular-depth-parameters';
import {createImageDenseFeaturesNodes} from './image-dense-features-nodes';
import {
  IMAGE_DENSE_FEATURES_ID,
  IMAGE_DENSE_FEATURES_MAXIMUM_INPUT_SIZE,
  IMAGE_DENSE_FEATURES_SMALL_MODEL,
  MAXIMUM_IMAGE_DENSE_FEATURES_INDEX,
  planImageDenseFeaturesWeights,
  resolveImageDenseFeaturesModel,
  type ImageDenseFeaturesModel,
  type ImageDenseFeaturesWeightLayout
} from './image-dense-features-parameters';
import {
  IMAGE_DENSE_FEATURES_BANDS,
  IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
  createImageDenseFeaturesPlan,
  getImageDenseFeaturesStepStorage,
  type ImageDenseFeaturesScratch
} from './image-dense-features-plan';

// Public GPUMatMul assigns a 16-by-16 tile per workgroup and retains one tile from each input.
const MATRIX_TILE_EDGE = 16;
// Ensures a square grid can be indexed in uint32 before considering channels or device limits.
const MAXIMUM_INDEXABLE_AXIS = Math.floor(Math.sqrt(MAXIMUM_IMAGE_DENSE_FEATURES_INDEX));

export type GPUImageDenseFeaturesImage = readonly [
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>
];

export type GPUImageDenseFeaturesWeights = {
  /** Canonical shard layout returned by getImageDenseFeaturesWeightLayout. */
  layout: ImageDenseFeaturesWeightLayout;
  /** Caller-owned, packed scalar float32 views in layout order. */
  buffers: readonly GraphDataView<'float32'>[];
};

export type GPUImageDenseFeaturesOutput = {
  /** Row-major [patchRows, patchColumns, embeddingWidth], with channels contiguous. */
  patchEmbeddings: GraphDataView<'float32'>;
  /** Optional one-word validity per patch. */
  patchValidity?: GraphDataView<'uint32'>;
  /** Optional row-major [height, width, embeddingWidth], interpolated from patch centres. */
  pixelEmbeddings?: GraphDataView<'float32'>;
  /** Optional one-word validity per pixel. Requires pixelEmbeddings. */
  pixelValidity?: GraphDataView<'uint32'>;
  /** Complete is 1 only when every input sample is valid and every written feature is finite. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPUImageDenseFeaturesProps = {
  id?: string;
  /** WebGPU device of the target command graph, used for construction preflight. */
  device: Device;
  /** Image grid in pixel coordinates. Both axes must be positive multiples of model.patchSize. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Red, green and blue in [0, 1], with optional per-band uint32 validity. */
  image: GPUImageDenseFeaturesImage;
  /** Caller owns the packed weights and any applicable checkpoint licence. */
  weights: GPUImageDenseFeaturesWeights;
  output: GPUImageDenseFeaturesOutput;
  /** Maximum extent of either input axis, in pixels. Defaults to 512. */
  maximumInputSize?: number;
  /** Defaults to DINOv3 ViT-S/16. Select dinov2 for absolute learned position embeddings. */
  model?: ImageDenseFeaturesModel;
};

/**
 * Single-image ViT-S dense feature encoder in pixel coordinates. Attention couples all tokens.
 * Invalid RGB or any nonfinite output invalidates the whole image; features become NaN and
 * supplied validity words become zero. Patch and pixel grids preserve image row-major ordering.
 *
 * Compile-time: device, grid, maximumInputSize, model, weight layout and all view topology.
 * Per-frame: contents of RGB bands, optional masks and weight shards.
 */
export class GPUImageDenseFeatures implements GPUCommandNodeProducer {
  readonly id: string;
  readonly patchRows: number;
  readonly patchColumns: number;
  readonly embeddingWidth: number;
  readonly estimatedCommandNodeCount: number;
  /** Total packed weight bytes, including shard alignment. */
  readonly weightByteLength: number;
  /** Peak concurrently live logical scratch bytes, excluding caller buffers and allocator slack. */
  readonly peakActivationByteLength: number;
  readonly largestStorageBindingByteLength: number;
  private readonly plan: ReturnType<typeof resolveImageDenseFeaturesProps>;
  // Each graph key fixes the node parameter type for the cached value.
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUImageDenseFeaturesProps) {
    this.plan = resolveImageDenseFeaturesProps(props);
    const {
      id,
      patchRows,
      patchColumns,
      model,
      steps,
      weightByteLength,
      peakActivationByteLength,
      largestStorageBindingByteLength
    } = this.plan;
    this.id = id;
    this.patchRows = patchRows;
    this.patchColumns = patchColumns;
    this.embeddingWidth = model.embeddingWidth;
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
    const nodes = Object.freeze(createImageDenseFeaturesNodes(graph, this.plan));
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

export function resolveImageDenseFeaturesShape(
  props: Pick<GPUImageDenseFeaturesProps, 'id' | 'device' | 'grid' | 'model' | 'maximumInputSize'>
) {
  const fields = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'model',
    'maximumInputSize'
  ]);
  const id = fields.id ?? IMAGE_DENSE_FEATURES_ID;
  const {device} = fields;
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  const model = resolveImageDenseFeaturesModel(
    id,
    fields.model ?? IMAGE_DENSE_FEATURES_SMALL_MODEL
  );
  const {patchSize} = model;
  const maximumInputSize = fields.maximumInputSize ?? IMAGE_DENSE_FEATURES_MAXIMUM_INPUT_SIZE;
  validateCapacity(id, 'maximumInputSize', maximumInputSize, patchSize, MAXIMUM_INDEXABLE_AXIS);
  validateRequirement(id, Boolean(fields.grid), 'grid must supply width and height');
  const {width, height} = captureConstructionFields(fields.grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, patchSize, maximumInputSize);
  validateCapacity(id, 'grid.height', height, patchSize, maximumInputSize);
  validateRequirement(
    id,
    width % patchSize === 0,
    `grid.width must be a multiple of model.patchSize (${patchSize})`
  );
  validateRequirement(
    id,
    height % patchSize === 0,
    `grid.height must be a multiple of model.patchSize (${patchSize})`
  );
  const patchColumns = width / patchSize;
  const patchRows = height / patchSize;
  const patchCount = patchColumns * patchRows;
  const pixelCount = width * height;
  const tokenCount = patchCount + 1 + model.registerCount;
  validateCapacity(
    id,
    'grid patch count + model.registerCount + CLS',
    tokenCount,
    1,
    MAXIMUM_IMAGE_DENSE_FEATURES_INDEX
  );
  validateCapacity(
    id,
    'patch input elements',
    3 * pixelCount,
    1,
    MAXIMUM_IMAGE_DENSE_FEATURES_INDEX
  );
  validateCapacity(
    id,
    'packed token elements',
    tokenCount * model.embeddingWidth * 4,
    1,
    MAXIMUM_IMAGE_DENSE_FEATURES_INDEX
  );
  return {
    id,
    device,
    width,
    height,
    patchColumns,
    patchRows,
    patchCount,
    pixelCount,
    tokenCount,
    model,
    maximumInputSize
  };
}

export function requireImageDenseFeaturesComplete<Value>(
  id: string,
  status: {complete: Value},
  destinations: WritableStatusDestinations = 'views'
): Value {
  validateRequirement(
    id,
    status !== null && (typeof status === 'object' || typeof status === 'function'),
    'output.status must supply complete'
  );
  const {complete} = captureWritableStatusFields(
    id,
    status,
    ['complete'],
    'output.status',
    destinations
  );
  validateRequirement(
    id,
    complete !== undefined && complete !== null,
    'output.status must supply complete'
  );
  return complete;
}

export function snapshotImageDenseFeaturesLayout(
  id: string,
  device: Device,
  model: ReturnType<typeof resolveImageDenseFeaturesModel>,
  supplied: ImageDenseFeaturesWeightLayout
) {
  validateRequirement(
    id,
    Boolean(supplied),
    'weights.layout must supply the canonical packed tensor layout'
  );
  const {maximumBufferBytes, bufferLengths, tensors} = captureConstructionFields(supplied, [
    'maximumBufferBytes',
    'bufferLengths',
    'tensors'
  ]);
  const layout = planImageDenseFeaturesWeights(
    id,
    model,
    maximumBufferBytes,
    device.limits.maxStorageBufferBindingSize
  );
  validateRequirement(
    id,
    Array.isArray(bufferLengths),
    'weights.layout.bufferLengths must be an array of shard lengths'
  );
  validateViewLength(
    id,
    'weights.layout.bufferLengths',
    bufferLengths,
    layout.bufferLengths.length
  );
  for (const [index, length] of layout.bufferLengths.entries()) {
    validateRequirement(
      id,
      bufferLengths[index] === length,
      `weights.layout.bufferLengths[${index}] must be ${length} float32 words`
    );
  }
  validateRequirement(
    id,
    Boolean(tensors) && typeof tensors === 'object',
    'weights.layout.tensors must supply the canonical named tensors'
  );
  for (const [name, expected] of Object.entries(layout.tensors)) {
    const actual = Object.hasOwn(tensors, name) ? tensors[name] : undefined;
    validateRequirement(
      id,
      actual?.buffer === expected.buffer &&
        actual.offset === expected.offset &&
        Array.isArray(actual.shape) &&
        actual.shape.length === expected.shape.length &&
        expected.shape.every((axis, index) => actual.shape[index] === axis),
      `weights.layout.tensors.${name} must use shard ${expected.buffer}, offset ${expected.offset}, and shape [${expected.shape}]`
    );
  }
  validateViewLength(
    id,
    'weights.layout.tensors names',
    Object.keys(tensors),
    Object.keys(layout.tensors).length
  );
  return layout;
}

/** Minimum output binding sizes, available before graph ports resolve to views. */
export function preflightImageDenseFeaturesOutputs(
  shape: ReturnType<typeof resolveImageDenseFeaturesShape>,
  selection: {patchValidity: boolean; pixelEmbeddings: boolean; pixelValidity: boolean}
) {
  const {id, device, patchCount, pixelCount, model} = shape;
  validateRequirement(
    id,
    !selection.pixelValidity || selection.pixelEmbeddings,
    'output.pixelValidity requires output.pixelEmbeddings'
  );
  const lengths = {
    patchEmbeddings: patchCount * model.embeddingWidth,
    ...(selection.patchValidity ? {patchValidity: patchCount} : {}),
    ...(selection.pixelEmbeddings ? {pixelEmbeddings: pixelCount * model.embeddingWidth} : {}),
    ...(selection.pixelValidity ? {pixelValidity: pixelCount} : {}),
    complete: 1
  };
  for (const [port, length] of Object.entries(lengths)) {
    const name = port === 'complete' ? 'output.status.complete' : `output.${port}`;
    const bytes = length * DEPTH_WORD_BYTES;
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      bytes,
      'reduce the model or grid dimensions'
    );
    validateMaximumCount(id, `${name} bytes`, bytes, device.limits.maxBufferSize, 'maxBufferSize');
    validateCapacity(
      id,
      `${name} addressable elements`,
      length,
      1,
      MAXIMUM_IMAGE_DENSE_FEATURES_INDEX
    );
  }
  return lengths;
}

function validateImageDenseFeaturesImportHandles(
  id: string,
  outputs: Record<string, GraphDataView | undefined>,
  inputs: Record<string, GraphDataView>
) {
  // Match graph encode's conflict rule for known default physical imports.
  const writable = new Map<object, {port: string; handle: GraphDataView['buffer']}>();
  const check = (views: Record<string, GraphDataView | undefined>, writeAccess: boolean) => {
    for (const [port, view] of Object.entries(views)) {
      if (!view?.buffer.defaultBuffer) continue;
      const core = getCoreDefaultBuffer(view.buffer.defaultBuffer);
      const handle = core.handle;
      const physical =
        (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
          ? handle
          : core;
      const previous = writable.get(physical);
      validateRequirement(
        id,
        !previous || previous.handle === view.buffer,
        `${port} and ${previous?.port} must use one graph handle for the same writable physical buffer`
      );
      if (writeAccess && !previous) writable.set(physical, {port, handle: view.buffer});
    }
  };
  check(outputs, true);
  check(inputs, false);
}

export function resolveImageDenseFeaturesProps(
  props: GPUImageDenseFeaturesProps,
  /** Internal entry for exercising consecutive checkpoint block ranges in bounded GPU tests. */
  initialTokens?: GraphDataView<'float32'>
) {
  const shape = resolveImageDenseFeaturesShape(props);
  const {id, device, width, height, model, pixelCount, tokenCount} = shape;
  const {image, weights, output} = captureConstructionFields(props, ['image', 'weights', 'output']);
  validateRequirement(
    id,
    Array.isArray(image) && image.length === 3,
    'image must have three RGB float32 buffer bands'
  );
  let largestStorageBindingByteLength = 0;
  const limits = device.limits;
  const preflight = (name: string, count: number, limit: keyof typeof limits) =>
    validateMaximumCount(id, name, count, limits[limit], limit);
  const checkBinding = (name: string, length: number, prefix = 0) => {
    validateCapacity(
      id,
      `${name} addressable elements`,
      prefix + length,
      1,
      MAXIMUM_IMAGE_DENSE_FEATURES_INDEX
    );
    const bytes = (prefix + length) * DEPTH_WORD_BYTES;
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      bytes,
      'reduce the model or grid dimensions'
    );
    largestStorageBindingByteLength = Math.max(largestStorageBindingByteLength, bytes);
  };
  const checkView = <Format extends 'float32' | 'uint32'>(
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number,
    weightShard = false
  ) => {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    validateViewLength(id, name, view, length);
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
    preflight(`${name} buffer byteLength`, view.buffer.byteLength, 'maxBufferSize');
    validateMaximumCount(
      id,
      `${name} byte range end`,
      view.byteOffset + length * DEPTH_WORD_BYTES,
      view.buffer.byteLength,
      'buffer byteLength'
    );
    if (!weightShard) checkBinding(name, length, getViewElementOffset(view));
    return view;
  };

  const inputs: Record<string, GraphDataView> = {};
  const masks = IMAGE_DENSE_FEATURES_BANDS.map((name, index) => {
    const band = image[index];
    const path = `image[${index}]`;
    validateRequirement(id, Boolean(band), `${path} must supply a float32 buffer band`);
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
      `${path}.noDataValue must be undefined; supply a uint32 validity view`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
      `${path}.scale and offset must be identity (1 and 0)`
    );
    inputs[name] = checkView(`${path}.storage.values`, storage.values, 'float32', pixelCount);
    if (validity !== undefined)
      inputs[`${name}Mask`] = checkView(`${path}.validity`, validity, 'uint32', pixelCount);
    return validity !== undefined;
  });

  if (initialTokens) {
    inputs['initialTokens'] = checkView(
      'initialTokens',
      initialTokens,
      'float32',
      tokenCount * model.embeddingWidth
    );
  }
  validateRequirement(
    id,
    Boolean(output),
    'output must supply patchEmbeddings and status.complete'
  );
  const {patchEmbeddings, patchValidity, pixelEmbeddings, pixelValidity, status} =
    captureConstructionFields(output, [
      'patchEmbeddings',
      'patchValidity',
      'pixelEmbeddings',
      'pixelValidity',
      'status'
    ]);
  const complete = requireImageDenseFeaturesComplete(id, status);
  const lengths = preflightImageDenseFeaturesOutputs(shape, {
    patchValidity: patchValidity !== undefined,
    pixelEmbeddings: pixelEmbeddings !== undefined,
    pixelValidity: pixelValidity !== undefined
  });
  const outputs = {
    'output.patchEmbeddings': checkView(
      'output.patchEmbeddings',
      patchEmbeddings,
      'float32',
      lengths.patchEmbeddings
    ),
    'output.patchValidity':
      patchValidity === undefined || lengths.patchValidity === undefined
        ? undefined
        : checkView('output.patchValidity', patchValidity, 'uint32', lengths.patchValidity),
    'output.pixelEmbeddings':
      pixelEmbeddings === undefined || lengths.pixelEmbeddings === undefined
        ? undefined
        : checkView('output.pixelEmbeddings', pixelEmbeddings, 'float32', lengths.pixelEmbeddings),
    'output.pixelValidity':
      pixelValidity === undefined || lengths.pixelValidity === undefined
        ? undefined
        : checkView('output.pixelValidity', pixelValidity, 'uint32', lengths.pixelValidity),
    'output.status.complete': checkView(
      'output.status.complete',
      complete,
      'uint32',
      lengths.complete
    )
  };

  const weightFields = weights && captureConstructionFields(weights, ['buffers', 'layout']);
  validateRequirement(
    id,
    Array.isArray(weightFields?.buffers),
    'weights.buffers must be an array of packed float32 shards'
  );
  const layout = snapshotImageDenseFeaturesLayout(id, device, model, weightFields.layout);
  validateViewLength(id, 'weights.buffers', weightFields.buffers, layout.bufferLengths.length);
  const buffers = layout.bufferLengths.map((length, index) => {
    const path = `weights.buffers[${index}]`;
    const view = checkView(path, weightFields.buffers[index], 'float32', length, true);
    validateRequirement(
      id,
      getViewElementOffset(view) === 0,
      `${path}.byteOffset must be ${DEPTH_STORAGE_ALIGNMENT_BYTES}-byte aligned`
    );
    return view;
  });
  const weightViews = Object.fromEntries(
    buffers.map((view, index) => [`weights.buffers[${index}]`, view])
  );
  validateDisjointWritableViews(id, weightViews, {strictAlignedBindings: true});
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  validateImageDenseFeaturesImportHandles(id, outputs, {...inputs, ...weightViews});
  validateGraphOutputsDisjointFromInputs(id, outputs, {...inputs, ...weightViews});
  const weightByteLength = layout.bufferLengths.reduce(
    (sum, length) => sum + length * DEPTH_WORD_BYTES,
    0
  );
  validateCapacity(id, 'weights total packed bytes', weightByteLength, 1, Number.MAX_SAFE_INTEGER);

  const steps = createImageDenseFeaturesPlan({
    width,
    height,
    model,
    layout,
    masks,
    initialTokens: initialTokens !== undefined,
    pixelEmbeddings: pixelEmbeddings !== undefined,
    patchValidity: patchValidity !== undefined,
    pixelValidity: pixelValidity !== undefined
  });
  validateCommandNodeBudget(id, steps.length);
  preflight(
    'kernel workgroup invocations',
    Math.max(IMAGE_DENSE_FEATURES_WORKGROUP_SIZE, MATRIX_TILE_EDGE ** 2),
    'maxComputeInvocationsPerWorkgroup'
  );
  preflight(
    'kernel workgroup width',
    IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
    'maxComputeWorkgroupSizeX'
  );
  preflight('matrix tile height', MATRIX_TILE_EDGE, 'maxComputeWorkgroupSizeY');
  preflight(
    'matrix workgroup storage bytes',
    2 * MATRIX_TILE_EDGE ** 2 * DEPTH_WORD_BYTES,
    'maxComputeWorkgroupStorageSize'
  );
  preflight(
    'attention workgroup storage bytes',
    getDepthAttentionWorkgroupByteLength(tokenCount),
    'maxComputeWorkgroupStorageSize'
  );

  const lifetimes = new Map<ImageDenseFeaturesScratch, {start: number; end: number}>();
  const checkedWeights = new Set<string>();
  for (const [index, step] of steps.entries()) {
    const groups =
      'matrix' in step
        ? Math.ceil(step.matrix.rows / MATRIX_TILE_EDGE) *
          Math.ceil(step.matrix.columns / MATRIX_TILE_EDGE)
        : Math.ceil(step.kernel.invocationCount / IMAGE_DENSE_FEATURES_WORKGROUP_SIZE);
    if ('kernel' in step)
      validateCapacity(
        id,
        `${step.name} dispatch invocations`,
        step.kernel.invocationCount,
        1,
        MAXIMUM_IMAGE_DENSE_FEATURES_INDEX
      );
    validateMaximumCount(
      id,
      `${step.name} dispatch workgroups`,
      groups,
      limits.maxComputeWorkgroupsPerDimension ** 3,
      'maxComputeWorkgroupsPerDimension cubed'
    );
    preflight(
      `${step.name} storage bindings`,
      'matrix' in step ? 3 : step.kernel.bindings.length,
      'maxStorageBuffersPerShaderStage'
    );
    for (const storage of getImageDenseFeaturesStepStorage(step)) {
      if (typeof storage === 'string') continue;
      if ('buffer' in storage) {
        if (!checkedWeights.has(storage.name)) {
          checkedWeights.add(storage.name);
          checkBinding(`weights.layout.tensors.${storage.name}`, storage.length);
        }
      } else {
        const lifetime = lifetimes.get(storage);
        if (lifetime) {
          lifetime.end = index;
        } else {
          checkBinding(`${storage.name} activation`, storage.length);
          preflight(
            `${storage.name} activation bytes`,
            storage.length * DEPTH_WORD_BYTES,
            'maxBufferSize'
          );
          lifetimes.set(storage, {start: index, end: index});
        }
      }
    }
  }
  const byteChanges = new Float64Array(steps.length + 1);
  for (const [storage, {start, end}] of lifetimes) {
    byteChanges[start] += storage.length * DEPTH_WORD_BYTES;
    byteChanges[end + 1] -= storage.length * DEPTH_WORD_BYTES;
  }
  let liveBytes = 0;
  let peakActivationByteLength = 0;
  for (const change of byteChanges) {
    liveBytes += change;
    peakActivationByteLength = Math.max(peakActivationByteLength, liveBytes);
  }
  // WebGPU exposes no aggregate memory limit. Use maxBufferSize as the working-set budget.
  preflight('peak activation bytes', peakActivationByteLength, 'maxBufferSize');
  return {
    ...shape,
    steps,
    buffers,
    weightByteLength,
    peakActivationByteLength,
    largestStorageBindingByteLength,
    scratch: [...lifetimes.keys()],
    views: {...inputs, patchEmbeddings, patchValidity, pixelEmbeddings, pixelValidity, complete}
  };
}
