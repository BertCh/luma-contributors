// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  type GPUCompletenessStatusPort,
  type GPUInvalidStatusPort,
  type GPUStatusScalar,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateSinglePackedView,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createImageFeatureMatchNodes} from './image-feature-match-nodes';
import {
  getXFeatArchitecture,
  getXFeatConvolutionShape,
  getXFeatConvolutionWeightCount,
  MAXIMUM_XFEAT_AFFINE_HYPOTHESES,
  MAXIMUM_XFEAT_IMAGE_AXIS,
  MAXIMUM_XFEAT_KEYPOINT_COUNT,
  XFEAT_AFFINE_MODEL_WORD_COUNT,
  XFEAT_CHECKPOINT_CHANNELS,
  XFEAT_DESCRIPTOR_DIMENSIONS,
  XFEAT_IMAGE_ALIGNMENT,
  XFEAT_PARAMETER_COUNT,
  type XFeatChannels,
  type XFeatWeightLayout
} from './image-feature-match-parameters';

type FloatView = GraphDataView<'float32'>;
type UIntView = GraphDataView<'uint32'>;

export type GPUImageFeatureMatchImage = {
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** One grayscale or three planar RGB bands, with calibrated values in [0, 1]. */
  bands:
    | readonly [GPURasterBufferBand<'float32'>]
    | readonly [
        GPURasterBufferBand<'float32'>,
        GPURasterBufferBand<'float32'>,
        GPURasterBufferBand<'float32'>
      ];
};

export type GPUImageFeatureMatchWeights = {
  /** Packed float32 storage shards. Their contents must be finite. */
  shards: readonly FloatView[];
  layout: XFeatWeightLayout;
};

export type GPUImageFeatureMatchCountStatus = {
  count: GPUStatusScalar;
  requiredCount: GPUStatusScalar;
  overflow: GPUStatusScalar;
};

export type GPUImageFeatureMatchKeypoints = {
  /** K packed (column, row) pairs in original pixel-center coordinates. */
  coordinates: FloatView;
  scores: FloatView;
  /** K rows of 64 float32 components. */
  descriptors: FloatView;
  /** K flags. A selected point with a zero or non-finite descriptor is excluded from matching. */
  validity: UIntView;
  /** Counts refer to detections with a positive reliability-weighted score. */
  status: GPUImageFeatureMatchCountStatus & GPUInvalidStatusPort;
};

export type GPUImageFeatureMatchPairs = {
  /** Left and right keypoint rows, in ascending left row order. */
  leftRows: UIntView;
  rightRows: UIntView;
  scores: FloatView;
  /** Completeness certifies all thresholded mutual pairs among the selected features. */
  status: GPUImageFeatureMatchCountStatus & GPUCompletenessStatusPort;
};

export type GPUImageFeatureMatchAffine = {
  /** Six row-major coefficients mapping first-image pixels to second-image pixels. */
  coefficients: FloatView;
  /** Inliers used to score the winning hypothesis, zero when no fit is available. */
  inlierCount: UIntView;
  /** One when a finite model with at least three inliers was found. */
  validity: UIntView;
  status: {
    iterationCount: UIntView;
    converged: UIntView;
    iterationLimitReached: UIntView;
    approximation: UIntView;
  };
};

export type GPUImageFeatureMatchOutput = {
  first: GPUImageFeatureMatchKeypoints;
  second: GPUImageFeatureMatchKeypoints;
  matches: GPUImageFeatureMatchPairs;
  /** Supply together with maximumIterations, to fit using every match before output truncation. */
  affine?: GPUImageFeatureMatchAffine;
};

export type GPUImageFeatureMatchProps = {
  id?: string;
  first: GPUImageFeatureMatchImage;
  second: GPUImageFeatureMatchImage;
  weights: GPUImageFeatureMatchWeights;
  channels?: XFeatChannels;
  /** Top K retained detections per image. Defaults to 4096. */
  keypointCount?: number;
  /** Affine RANSAC iteration budget, with one parallel hypothesis per iteration. Omit to skip fitting. */
  maximumIterations?: number;
  /** Record from getGPUImageFeatureMatchParameterValues in a caller-owned GPUParameterBuffer. */
  parameters: FloatView;
  output: GPUImageFeatureMatchOutput;
};

/**
 * Sparse XFeat inference and bounded exact mutual-neighbour matching, optionally followed by
 * a sampled affine fit. Coordinates are zero-based pixel centers, in column then row order.
 * A masked, non-finite or out-of-range source pixel invalidates the corresponding image.
 *
 * Compile-time: image sizes, view topology, channels, weight layout, K and hypothesis count.
 * Per-frame: image values and masks, weight contents and the parameter record.
 */
export class GPUImageFeatureMatch implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly estimatedPeakActivationByteLength: number;
  private readonly plan: ReturnType<typeof resolveImageFeatureMatchProps>;

  constructor(props: GPUImageFeatureMatchProps) {
    this.plan = resolveImageFeatureMatchProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
    this.estimatedPeakActivationByteLength = this.plan.estimatedPeakActivationByteLength;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createImageFeatureMatchNodes(graph, this.plan);
  }
}

export const COUNT_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
export const FEATURE_STATUS_FIELDS = [...COUNT_FIELDS, 'invalidCount'] as const;
export const MATCH_STATUS_FIELDS = [...COUNT_FIELDS, 'complete'] as const;
export const AFFINE_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;
const CHANNEL_FIELDS = ['stem', 'downsample', 'residual', 'pyramid', 'deep', 'keypoint'] as const;
// Conservative reserve for reduction, scan, compaction and bounded similarity dispatches.
const PARALLEL_PRIMITIVE_NODE_ALLOWANCE = 192;
// Bitonic sort performs at most one pass per merge step plus pack and publish passes.
const SORT_EXTRA_NODE_ALLOWANCE = 4;

export type ImageInput = ReturnType<typeof captureImage>;

/** Validate and snapshot all ports, including storage preflight on their owning device. @internal */
export function resolveImageFeatureMatchProps(props: GPUImageFeatureMatchProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'first',
    'second',
    'weights',
    'channels',
    'keypointCount',
    'maximumIterations',
    'parameters',
    'output'
  ]);
  const {id, keypointCount, maximumIterations, channels, architecture} =
    captureXFeatMatchOptions(fields);
  validateRequirement(id, Boolean(fields.output), 'output must supply first, second and matches');
  const outputFields = captureConstructionFields(fields.output, [
    'first',
    'second',
    'matches',
    'affine'
  ]);
  validateRequirement(
    id,
    Boolean(outputFields.affine) === maximumIterations > 0,
    'output.affine and maximumIterations must be supplied together'
  );
  const first = captureImage(id, 'first', fields.first);
  const second = captureImage(id, 'second', fields.second);
  checkView(id, 'parameters', fields.parameters, 'float32', XFEAT_PARAMETER_COUNT);

  const inputs: Record<string, GraphDataView | undefined> = {parameters: fields.parameters};
  for (const [name, image] of [
    ['first', first],
    ['second', second]
  ] as const) {
    image.bands.forEach((band, index) => {
      inputs[`${name}.bands[${index}].values`] = band.values;
      inputs[`${name}.bands[${index}].validity`] = band.validity;
    });
  }
  const weights = captureWeights(id, fields.weights, Object.values(architecture).flat());
  weights.shards.forEach((shard, index) => {
    inputs[`weights.shards[${index}]`] = shard;
  });

  const outputs: Record<string, GraphDataView | undefined> = {};
  function checkedOutput<Format extends 'float32' | 'uint32'>(
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number
  ) {
    checkView(id, name, view, format, length);
    outputs[name] = view;
  }
  function captureFeatures(name: string, source: GPUImageFeatureMatchKeypoints) {
    validateRequirement(id, Boolean(source), `${name} must supply keypoint output views`);
    const views = captureConstructionFields(source, [
      'coordinates',
      'scores',
      'descriptors',
      'validity',
      'status'
    ]);
    const status = captureXFeatStatus(id, `${name}.status`, views.status, FEATURE_STATUS_FIELDS);
    checkedOutput(`${name}.coordinates`, views.coordinates, 'float32', keypointCount * 2);
    checkedOutput(`${name}.scores`, views.scores, 'float32', keypointCount);
    checkedOutput(
      `${name}.descriptors`,
      views.descriptors,
      'float32',
      keypointCount * XFEAT_DESCRIPTOR_DIMENSIONS
    );
    checkedOutput(`${name}.validity`, views.validity, 'uint32', keypointCount);
    for (const field of FEATURE_STATUS_FIELDS) {
      if (status[field] !== undefined)
        checkedOutput(`${name}.status.${field}`, status[field], 'uint32', 1);
    }
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {[`${name}.status.count`]: status.count, [`${name}.status.overflow`]: status.overflow},
      {[`${name}.status.requiredCount`]: status.requiredCount}
    );
    return {...views, status};
  }
  function captureMatches(source: GPUImageFeatureMatchPairs) {
    validateRequirement(id, Boolean(source), 'output.matches must supply match output views');
    const views = captureConstructionFields(source, ['leftRows', 'rightRows', 'scores', 'status']);
    const status = captureXFeatStatus(
      id,
      'output.matches.status',
      views.status,
      MATCH_STATUS_FIELDS
    );
    const capacity = views.leftRows?.length;
    validateCapacity(id, 'output.matches.leftRows length', capacity, 1, keypointCount);
    checkedOutput('output.matches.leftRows', views.leftRows, 'uint32', capacity);
    checkedOutput('output.matches.rightRows', views.rightRows, 'uint32', capacity);
    checkedOutput('output.matches.scores', views.scores, 'float32', capacity);
    for (const field of MATCH_STATUS_FIELDS) {
      if (status[field] !== undefined)
        checkedOutput(`output.matches.status.${field}`, status[field], 'uint32', 1);
    }
    return {...views, status, capacity};
  }
  function captureAffine(source: GPUImageFeatureMatchAffine) {
    const views = captureConstructionFields(source, [
      'coefficients',
      'inlierCount',
      'validity',
      'status'
    ]);
    const status = captureXFeatStatus(
      id,
      'output.affine.status',
      views.status,
      AFFINE_STATUS_FIELDS
    );
    checkedOutput('output.affine.coefficients', views.coefficients, 'float32', 6);
    checkedOutput('output.affine.inlierCount', views.inlierCount, 'uint32', 1);
    checkedOutput('output.affine.validity', views.validity, 'uint32', 1);
    for (const field of AFFINE_STATUS_FIELDS)
      checkedOutput(`output.affine.status.${field}`, status[field], 'uint32', 1);
    return {...views, status};
  }
  const output = {
    first: captureFeatures('output.first', outputFields.first),
    second: captureFeatures('output.second', outputFields.second),
    matches: captureMatches(outputFields.matches),
    affine: outputFields.affine && captureAffine(outputFields.affine)
  };
  validateDisjointWritableViews(id, outputs);
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.matches.status.complete': output.matches.status.complete},
    {
      'output.matches.status.overflow': output.matches.status.overflow,
      'output.first.status.invalidCount': output.first.status.invalidCount,
      'output.second.status.invalidCount': output.second.status.invalidCount
    }
  );
  const graph = fields.parameters.buffer.graph;

  validateRequirement(
    id,
    graph instanceof GPUCommandGraph,
    'parameters must belong to a GPUCommandGraph'
  );
  const {device} = graph;
  // WebGPU guarantees eight storage buffers and 256 lanes on the supported compute profile.
  validateRequirement(
    id,
    device.limits.maxStorageBuffersPerShaderStage >= 8,
    'device.maxStorageBuffersPerShaderStage must be at least 8'
  );
  validateRequirement(
    id,
    Math.min(
      device.limits.maxComputeInvocationsPerWorkgroup,
      device.limits.maxComputeWorkgroupSizeX
    ) >= 256,
    'device workgroup X and invocation limits must both be at least 256'
  );
  let largestStorageBindingByteLength = 0;
  for (const [name, view] of Object.entries({...inputs, ...outputs})) {
    if (!view) continue;
    validateRequirement(
      id,
      view.buffer.graph === graph,
      `${name} must belong to the parameters graph`
    );
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
    // The public offset includes the alignment prefix of the logical view's storage binding.
    checkBinding(name, (view.length + getViewElementOffset(view)) * 4);
    checkAllocation(name, view.buffer.byteLength);
  }

  function checkAllocation(name: string, bytes: number) {
    validateRequirement(
      id,
      bytes <= device.limits.maxBufferSize,
      `${name} buffer bytes must be at most device.maxBufferSize (${device.limits.maxBufferSize})`
    );
  }

  function checkBinding(name: string, bytes: number) {
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      bytes,
      'use smaller views or additional weight shards'
    );
    validateRequirement(
      id,
      bytes / 4 <= 0xffffffff,
      `${name} must be addressable by 32-bit WGSL indices`
    );
    largestStorageBindingByteLength = Math.max(largestStorageBindingByteLength, bytes);
  }
  let maximumSortNodes = 0;
  let activationWords = 0;
  for (const [name, image] of [
    ['first', first],
    ['second', second]
  ] as const) {
    const pixels = image.width * image.height;
    const sourcePixels = image.sourceWidth * image.sourceHeight;
    const cellPixels = pixels / 64;
    // Raw grayscale, invalid flags, resized intensity, squared deviations, normalized input,
    // pooled skip input, the residual sum, pyramid sum, unfold, dense unit descriptors and heatmap.
    const baseActivations = [
      sourcePixels,
      sourcePixels,
      pixels,
      pixels,
      pixels,
      pixels / 16,
      (pixels / 16) * channels.residual,
      cellPixels * 64,
      cellPixels * 64,
      cellPixels * 64,
      pixels
    ];
    const sortExponent = Math.ceil(Math.log2(pixels));
    const sortPadded = 2 ** sortExponent;
    maximumSortNodes += (sortExponent * (sortExponent + 1)) / 2 + SORT_EXTRA_NODE_ALLOWANCE;
    // Include candidate keys, flags, row IDs and a conservative reserve for sort and reduction scratch.
    const scratch = [
      pixels,
      pixels,
      pixels,
      pixels,
      pixels,
      sortPadded,
      sortPadded,
      sortPadded,
      sortPadded
    ];
    const tensorCounts = [...baseActivations, ...scratch];
    const starts = {
      skip: pixels / 16,
      block1: pixels,
      block2: pixels / 16,
      block3: pixels / 16,
      block4: cellPixels,
      block5: pixels / 256,
      fusion: cellPixels,
      reliability: cellPixels,
      keypoints: cellPixels
    };
    for (const block of Object.keys(starts) as (keyof typeof starts)[]) {
      let layerPixels = starts[block];
      const layers = architecture[block];
      for (const layer of Array.isArray(layers) ? layers : [layers]) {
        layerPixels /= layer.stride ** 2;
        const length = layerPixels * layer.outputChannels;
        checkBinding(`${name} activation ${layer.name}`, length * 4);
        checkAllocation(`${name} activation ${layer.name}`, length * 4);
        activationWords += length;
      }
    }
    tensorCounts.forEach((length, index) => {
      checkBinding(`${name} activation scratch[${index}]`, length * 4);
      checkAllocation(`${name} activation scratch[${index}]`, length * 4);
      activationWords += length;
    });
  }
  // The descriptor buffers were checked as output views. Match scratch uses at most K rows
  // per binding, and affine scratch is largest in the buffer of packed hypotheses.
  const matchingBindingBytes =
    4 * Math.max(keypointCount, maximumIterations * XFEAT_AFFINE_MODEL_WORD_COUNT, 3);
  checkBinding('matching and affine scratch', matchingBindingBytes);
  checkAllocation('matching and affine scratch', matchingBindingBytes);
  // Sum of activation and scratch allocations before graph aliasing.
  const matchingWords =
    keypointCount * 32 + maximumIterations * (XFEAT_AFFINE_MODEL_WORD_COUNT + 3) + 256;
  const estimatedPeakActivationByteLength = 4 * (activationWords + matchingWords);
  const estimatedCommandNodeCount = 104 + maximumSortNodes + PARALLEL_PRIMITIVE_NODE_ALLOWANCE;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    graph,
    keypointCount,
    maximumIterations,
    parameters: fields.parameters,
    architecture,
    weights,
    first,
    second,
    output,
    estimatedCommandNodeCount,
    estimatedPeakActivationByteLength,
    largestStorageBindingByteLength
  };
}

/** Shared graph-independent options validation. @internal */
export function captureXFeatMatchOptions(
  props: Pick<GPUImageFeatureMatchProps, 'id' | 'keypointCount' | 'maximumIterations' | 'channels'>
) {
  const options = captureConstructionFields(props, [
    'id',
    'keypointCount',
    'maximumIterations',
    'channels'
  ]);
  const id = options.id ?? 'image-feature-match';
  const keypointCount = options.keypointCount ?? MAXIMUM_XFEAT_KEYPOINT_COUNT;
  validateCapacity(id, 'keypointCount', keypointCount, 1, MAXIMUM_XFEAT_KEYPOINT_COUNT);
  const maximumIterations = options.maximumIterations ?? 0;
  if (options.maximumIterations !== undefined) {
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      1,
      MAXIMUM_XFEAT_AFFINE_HYPOTHESES
    );
  }
  const channels = captureConstructionFields(
    options.channels ?? XFEAT_CHECKPOINT_CHANNELS,
    CHANNEL_FIELDS
  );
  for (const name of CHANNEL_FIELDS) {
    validateCapacity(id, `channels.${name}`, channels[name], 1, 0xffffffff);
  }
  return {
    id,
    keypointCount,
    maximumIterations,
    channels,
    architecture: getXFeatArchitecture(channels)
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
}

export function captureXFeatStatus<
  Status extends object,
  const Keys extends readonly (keyof Status)[]
>(
  id: string,
  name: string,
  status: Status,
  keys: Keys & (number extends Keys['length'] ? never : unknown)
) {
  validateRequirement(id, Boolean(status), `${name} must supply ${keys.join(', ')} scalar views`);
  for (const field of Object.keys(status)) {
    validateRequirement(
      id,
      keys.some(key => key === field),
      `${name}.${field} must be one of ${keys.join(', ')}`
    );
  }
  const captured = captureConstructionFields<Status, Keys>(status, keys);
  for (const field of keys) {
    if (field !== 'invalidCount' && field !== 'complete') {
      validateRequirement(
        id,
        Boolean(captured[field]),
        `${name}.${String(field)} must supply one uint32 row`
      );
    }
  }
  return captured;
}

/** Validate the original pixel grid before deriving its inference resolution. @internal */
export function captureXFeatGrid(
  id: string,
  name: string,
  grid: GPUImageFeatureMatchImage['grid']
) {
  validateRequirement(id, Boolean(grid), `${name}.grid must declare width and height`);
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(
    id,
    `${name}.grid.width`,
    width,
    XFEAT_IMAGE_ALIGNMENT,
    MAXIMUM_XFEAT_IMAGE_AXIS
  );
  validateCapacity(
    id,
    `${name}.grid.height`,
    height,
    XFEAT_IMAGE_ALIGNMENT,
    MAXIMUM_XFEAT_IMAGE_AXIS
  );
  return {width, height};
}

function captureImage(id: string, name: string, image: GPUImageFeatureMatchImage) {
  validateRequirement(id, Boolean(image), `${name} must supply a grid and bands`);
  const {grid, bands: suppliedBands} = captureConstructionFields(image, ['grid', 'bands']);
  const {width, height} = captureXFeatGrid(id, name, grid);
  validateRequirement(
    id,
    Array.isArray(suppliedBands) && (suppliedBands.length === 1 || suppliedBands.length === 3),
    `${name}.bands must contain one grayscale or three RGB bands`
  );
  const bands = Array.from(suppliedBands, (band, index) => {
    const path = `${name}.bands[${index}]`;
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
      `${path}.noDataValue must be undefined; supply validity flags`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
      `${path}.scale and offset must be identity (1 and 0)`
    );
    const {values} = captureConstructionFields(storage, ['values']);
    checkView(id, `${path}.values`, values, 'float32', width * height);
    if (validity !== undefined)
      checkView(id, `${path}.validity`, validity, 'uint32', width * height);
    return {values, validity};
  });
  return {
    bands,
    sourceWidth: width,
    sourceHeight: height,
    width: Math.floor(width / XFEAT_IMAGE_ALIGNMENT) * XFEAT_IMAGE_ALIGNMENT,
    height: Math.floor(height / XFEAT_IMAGE_ALIGNMENT) * XFEAT_IMAGE_ALIGNMENT
  };
}

function captureWeights(
  id: string,
  weights: GPUImageFeatureMatchWeights,
  layers: ReturnType<typeof getXFeatArchitecture>['block1']
) {
  validateRequirement(id, Boolean(weights), 'weights must supply shards and layout');
  const {shards, layout} = captureConstructionFields(weights, ['shards', 'layout']);
  const capturedLayout = captureXFeatWeightLayout(id, shards, layout, layers);
  const capturedShards = Array.from(shards);
  capturedShards.forEach((shard, index) => {
    checkView(id, `weights.shards[${index}]`, shard, 'float32', capturedLayout.shardLengths[index]);
  });
  return {shards: capturedShards, layers: capturedLayout.layers};
}

/** Shared validation for bound weight views and logical weight ports. @internal */
export function captureXFeatWeightLayout(
  id: string,
  shards: readonly unknown[],
  layout: XFeatWeightLayout,
  layers: ReturnType<typeof getXFeatArchitecture>['block1']
) {
  validateRequirement(id, Boolean(layout), 'weights.layout must supply shardLengths and layers');
  const {shardLengths, layers: supplied} = captureConstructionFields(layout, [
    'shardLengths',
    'layers'
  ]);
  validateRequirement(
    id,
    Array.isArray(shards) && Array.isArray(shardLengths) && shards.length === shardLengths.length,
    'weights.shards length must equal weights.layout.shardLengths length'
  );
  validateCapacity(id, 'weights.shards length', shards.length, 1, layers.length);
  validateRequirement(
    id,
    Boolean(supplied) && Object.keys(supplied).length === layers.length,
    `weights.layout.layers must contain exactly ${layers.length} XFeat convolution layers`
  );
  const lengths = [...shardLengths];
  const ranges: {offset: number; end: number; name: string}[][] = lengths.map((length, index) => {
    validateCapacity(id, `weights.layout.shardLengths[${index}]`, length, 1, 0xffffffff);
    return [];
  });
  const captured = Object.fromEntries(
    layers.map(layer => {
      const path = `weights.layout.layers[${layer.name}]`;
      const layoutLayer = supplied[layer.name];
      validateRequirement(
        id,
        Boolean(layoutLayer && Object.hasOwn(supplied, layer.name)),
        `${path} must exist`
      );
      const {shard, offset, shape} = captureConstructionFields(layoutLayer, [
        'shard',
        'offset',
        'shape'
      ]);
      const expected = getXFeatConvolutionShape(layer);
      validateRequirement(
        id,
        Array.isArray(shape) &&
          shape.length === expected.length &&
          expected.every((dimension, index) => dimension === shape[index]),
        `${path}.shape must be [${expected.join(', ')}]`
      );
      validateCapacity(id, `${path}.shard`, shard, 0, lengths.length - 1);
      const count = getXFeatConvolutionWeightCount(layer);
      validateRequirement(
        id,
        Number.isSafeInteger(count) && count <= lengths[shard],
        `${path} needs ${count} coefficients and biases; shard capacity is ${lengths[shard]}`
      );
      validateCapacity(id, `${path}.offset`, offset, 0, lengths[shard] - count);
      ranges[shard].push({offset, end: offset + count, name: path});
      return [layer.name, {shard, offset, shape: expected}] as const;
    })
  );
  ranges.forEach((shard, index) => {
    let end = 0;
    for (const range of shard.sort((left, right) => left.offset - right.offset)) {
      validateRequirement(
        id,
        range.offset === end,
        `${range.name}.offset must equal ${end} for packed, disjoint layers`
      );
      end = range.end;
    }
    validateRequirement(
      id,
      end === lengths[index],
      `weights.layout.shardLengths[${index}] must equal the packed extent ${end}`
    );
  });
  return {shardLengths: lengths, layers: captured};
}
