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
import {
  type GPUIterationStatusPort,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSinglePackedView} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {
  GPUImageFeatureMatchImage,
  GPUImageFeatureMatchKeypoints,
  GPUImageFeatureMatchPairs
} from '../image-feature-match/gpu-image-feature-match';
import {
  ALIKED_DESCRIPTOR_DIMENSIONS,
  ALIKED_IMAGE_ALIGNMENT,
  ALIKED_SAMPLE_POSITIONS,
  ALIKED_WEIGHTS,
  LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH,
  LIGHTGLUE_DIMENSIONS,
  LIGHTGLUE_HEAD_COUNT,
  LIGHTGLUE_HEAD_DIMENSIONS,
  LIGHTGLUE_ID,
  LIGHTGLUE_LAYER_COUNT,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_PARAMETER_COUNT,
  LIGHTGLUE_PROJECTION_WEIGHTS
} from './image-feature-match-lightglue-parameters';
import {createImageFeatureMatchLightGlueNodes} from './image-feature-match-lightglue-nodes';

type FloatView = GraphDataView<'float32'>;
type UIntView = GraphDataView<'uint32'>;

export type GPUImageFeatureMatchLightGlueWeights = {
  /** Packed float32 records from readGPUImageFeatureMatchLightGlueSafetensors. */
  aliked: FloatView;
  projection: FloatView;
  layers: readonly FloatView[];
  assignment: FloatView;
};

export type GPUImageFeatureMatchLightGlueKeypoints = Omit<
  GPUImageFeatureMatchKeypoints,
  'descriptors'
> & {
  /** Packed keypoint-major rows of 128 unit-normalized float32 components. */
  descriptors: FloatView;
};

export type GPUImageFeatureMatchLightGlueOutput = {
  /** Same field layout as XFeat, with 128 descriptor components per row. */
  first: GPUImageFeatureMatchLightGlueKeypoints;
  second: GPUImageFeatureMatchLightGlueKeypoints;
  /** Matches from the last executed assignment head. Finishing trained layer nine counts as convergence. */
  matches: GPUImageFeatureMatchPairs & {
    status: GPUImageFeatureMatchPairs['status'] &
      Required<
        Pick<GPUIterationStatusPort, 'iterationCount' | 'converged' | 'iterationLimitReached'>
      >;
  };
};

export type GPUImageFeatureMatchLightGlueProps = {
  id?: string;
  first: GPUImageFeatureMatchImage;
  second: GPUImageFeatureMatchImage;
  weights: GPUImageFeatureMatchLightGlueWeights;
  /** Top detections retained per image. Default 1024. Upper limit follows the device's binding size. */
  keypointCount?: number;
  /** Maximum number of trained transformer blocks to execute, from 1 to 9. Default 9. */
  maximumIterations?: number;
  /** Packed [0, 1] thresholds. Invalid records suppress detections and matches for that submission. */
  parameters: FloatView;
  output: GPUImageFeatureMatchLightGlueOutput;
};

/**
 * ALIKED-n16 extraction and adaptive LightGlue matching on native pixel grids.
 * Accepts grayscale or planar RGB. A masked, non-finite or out-of-range pixel excludes its image.
 * Coordinates are zero-based column and row pixel centers. Affine fitting is a separate operation.
 *
 * Compile-time: image dimensions, graph views, keypoint capacity, transformer layer budget.
 * Per-frame: calibrated source values and masks, finite checkpoint values and threshold record.
 */
export class GPUImageFeatureMatchLightGlue implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: LightGluePlan;

  constructor(props: GPUImageFeatureMatchLightGlueProps) {
    this.plan = resolveLightGlueProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createImageFeatureMatchLightGlueNodes(graph, this.plan);
  }
}

export const LIGHTGLUE_ATTENTION_TILE = 64;
// Four heads each retain a max, denominator, and a weighted value vector per 64-key tile.
export const LIGHTGLUE_ATTENTION_TILE_WORDS = LIGHTGLUE_HEAD_DIMENSIONS + 2;
// Worst-case command reserve for extraction, stable sort, scan and their hierarchical scratch.
const EXTRACTION_NODE_RESERVE = 320;
// Covers both self and cross attention, projections, gates and adaptation for both sides.
const TRANSFORMER_NODE_RESERVE = 128;
// A one-word storage index uses uint32, with one value reserved as the missing row.
export const MAXIMUM_LIGHTGLUE_STORAGE_INDEX = 0xfffffffe;

export const LIGHTGLUE_COUNT_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
export const LIGHTGLUE_FEATURE_FIELDS = [...LIGHTGLUE_COUNT_FIELDS, 'invalidCount'] as const;
export const LIGHTGLUE_MATCH_FIELDS = [
  ...LIGHTGLUE_COUNT_FIELDS,
  'complete',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

export function captureLightGlueStatus<
  Status extends object,
  const Keys extends readonly (keyof Status)[]
>(
  id: string,
  name: string,
  source: Status,
  keys: Keys & (number extends Keys['length'] ? never : unknown)
) {
  validateRequirement(id, Boolean(source), `${name} must supply ${keys.join(', ')} scalar views`);
  for (const field of Object.keys(source)) {
    validateRequirement(
      id,
      keys.some(key => key === field),
      `${name}.${field} must be one of ${keys.join(', ')}`
    );
  }
  return captureConstructionFields<Status, Keys>(source, keys);
}

export type LightGluePlan = ReturnType<typeof resolveLightGlueProps>;
export type LightGlueImage = ReturnType<typeof captureImage>;

export function captureLightGlueGrid(
  id: string,
  name: string,
  input: GPUImageFeatureMatchImage['grid']
) {
  validateRequirement(id, Boolean(input), `${name}.grid must supply width and height`);
  const grid = captureConstructionFields(input, ['width', 'height']);
  const {width, height} = grid;
  // The DKD border and the SDDH 3×3 patch require a nonempty interior.
  validateCapacity(id, `${name}.grid.width`, width, 5, MAXIMUM_LIGHTGLUE_STORAGE_INDEX);
  validateCapacity(id, `${name}.grid.height`, height, 5, MAXIMUM_LIGHTGLUE_STORAGE_INDEX);
  return grid;
}

function captureImage(id: string, name: string, source: GPUImageFeatureMatchImage) {
  const {width, height} = captureLightGlueGrid(id, name, source?.grid);
  validateRequirement(
    id,
    Array.isArray(source.bands) && (source.bands.length === 1 || source.bands.length === 3),
    `${name}.bands must supply one grayscale or three RGB bands`
  );
  const paddedWidth = Math.ceil(width / ALIKED_IMAGE_ALIGNMENT) * ALIKED_IMAGE_ALIGNMENT;
  const paddedHeight = Math.ceil(height / ALIKED_IMAGE_ALIGNMENT) * ALIKED_IMAGE_ALIGNMENT;
  return {
    width,
    height,
    paddedWidth,
    paddedHeight,
    left: Math.floor((paddedWidth - width) / 2),
    top: Math.floor((paddedHeight - height) / 2),
    bands: source.bands.map((band, index) => {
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
      return {values: storage.values, validity};
    })
  };
}

/** Construction-time plan shared with the operation adapter and the stage parity check. @internal */
export function resolveLightGlueProps(props: GPUImageFeatureMatchLightGlueProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'first',
    'second',
    'weights',
    'keypointCount',
    'maximumIterations',
    'parameters',
    'output'
  ]);
  const id = fields.id ?? LIGHTGLUE_ID;
  const keypointCount = fields.keypointCount ?? 1024;
  const maximumIterations = fields.maximumIterations ?? LIGHTGLUE_LAYER_COUNT;
  validateCapacity(id, 'maximumIterations', maximumIterations, 1, LIGHTGLUE_LAYER_COUNT);
  validateRequirement(
    id,
    fields.parameters?.buffer.graph instanceof GPUCommandGraph,
    'parameters must belong to a GPUCommandGraph'
  );
  const graph = fields.parameters.buffer.graph as GPUCommandGraph;
  const {device} = graph;
  const limits = device.limits;
  validateRequirement(id, device.type === 'webgpu', 'device.type must be webgpu');
  validateRequirement(
    id,
    limits.maxStorageBuffersPerShaderStage >= 8,
    'device.maxStorageBuffersPerShaderStage must be at least 8'
  );
  validateRequirement(
    id,
    limits.maxComputeInvocationsPerWorkgroup >= 256 &&
      limits.maxComputeWorkgroupSizeX >= 256 &&
      limits.maxComputeWorkgroupSizeY >= 16 &&
      limits.maxComputeWorkgroupStorageSize >= 8192 &&
      limits.maxComputeWorkgroupsPerDimension >= 1,
    'device must support 256 workgroup invocations and X lanes, 16 Y lanes, 8192 workgroup bytes and at least one workgroup per axis'
  );
  const maximumWords = Math.min(
    Math.floor(Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) / 4),
    MAXIMUM_LIGHTGLUE_STORAGE_INDEX,
    256 * limits.maxComputeWorkgroupsPerDimension ** 3
  );
  validateCapacity(
    id,
    'keypointCount',
    keypointCount,
    1,
    Math.max(
      0,
      Math.floor(
        Math.min(
          Math.sqrt(maximumWords),
          maximumWords / (ALIKED_SAMPLE_POSITIONS * ALIKED_DESCRIPTOR_DIMENSIONS)
        )
      )
    )
  );

  const inputs: Record<string, GraphDataView | undefined> = {};
  const outputs: Record<string, GraphDataView | undefined> = {};
  function checkAllocation(name: string, wordCount: number, prefix = 0) {
    validateCapacity(id, name, wordCount, 1, MAXIMUM_LIGHTGLUE_STORAGE_INDEX);
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      (wordCount + prefix) * 4,
      'use smaller views, images or keypointCount'
    );
    validateRequirement(
      id,
      wordCount + prefix <= MAXIMUM_LIGHTGLUE_STORAGE_INDEX,
      `${name} including the binding prefix must fit 32-bit WGSL indexing`
    );
    validateRequirement(
      id,
      wordCount * 4 <= limits.maxBufferSize,
      `${name} must fit device.maxBufferSize (${limits.maxBufferSize} bytes)`
    );
  }
  function checkView<Format extends 'float32' | 'uint32'>(
    ports: Record<string, GraphDataView | undefined>,
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number
  ) {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    validateViewLength(id, name, view, length);
    validateRequirement(
      id,
      view.buffer.graph === graph,
      `${name} must belong to the parameters graph`
    );
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} must use Buffer.STORAGE`
    );
    validateRequirement(
      id,
      view.buffer.byteLength <= limits.maxBufferSize,
      `${name} buffer must fit device.maxBufferSize (${limits.maxBufferSize} bytes)`
    );
    checkAllocation(name, length, getViewElementOffset(view));
    ports[name] = view;
  }
  checkView(inputs, 'parameters', fields.parameters, 'float32', LIGHTGLUE_PARAMETER_COUNT);
  const first = captureImage(id, 'first', fields.first);
  const second = captureImage(id, 'second', fields.second);
  let sortNodeReserve = 0;
  for (const [name, image] of [
    ['first', first],
    ['second', second]
  ] as const) {
    const pixels = image.width * image.height;
    // Encoder/residual scratch is largest at full resolution with sixteen channels.
    const activationWords = image.paddedWidth * image.paddedHeight * 32;
    checkAllocation(`${name} padded ALIKED activation`, activationWords);
    const sortExponent = Math.ceil(Math.log2(pixels));
    checkAllocation(`${name} candidate sort`, 2 ** sortExponent);
    sortNodeReserve += (sortExponent * (sortExponent + 1)) / 2;
    for (const [index, band] of image.bands.entries()) {
      checkView(inputs, `${name}.bands[${index}].values`, band.values, 'float32', pixels);
      if (band.validity !== undefined) {
        checkView(inputs, `${name}.bands[${index}].validity`, band.validity, 'uint32', pixels);
      }
    }
    validateRequirement(
      id,
      Math.ceil(activationWords / 256) <= limits.maxComputeWorkgroupsPerDimension ** 3,
      `${name} activation exceeds device.maxComputeWorkgroupsPerDimension`
    );
  }
  const attentionTiles = Math.ceil(keypointCount / LIGHTGLUE_ATTENTION_TILE);
  checkAllocation(
    'keypointCount attention tiles',
    keypointCount * LIGHTGLUE_HEAD_COUNT * attentionTiles * LIGHTGLUE_ATTENTION_TILE_WORDS
  );
  checkAllocation('keypointCount assignment', keypointCount ** 2);
  checkAllocation(
    'keypointCount SDDH normalized corner activations',
    keypointCount * ALIKED_SAMPLE_POSITIONS * 4 * ALIKED_DESCRIPTOR_DIMENSIONS
  );
  checkAllocation('keypointCount packed transformer row map', keypointCount * 2);
  validateRequirement(
    id,
    Math.ceil(
      Math.max(
        keypointCount * ALIKED_SAMPLE_POSITIONS * 4,
        keypointCount * LIGHTGLUE_HEAD_COUNT * attentionTiles,
        Math.ceil(keypointCount ** 2 / 64),
        Math.ceil((keypointCount * LIGHTGLUE_DIMENSIONS * 3) / 64)
      )
    ) <=
      limits.maxComputeWorkgroupsPerDimension ** 3,
    'keypointCount exceeds device.maxComputeWorkgroupsPerDimension'
  );
  validateRequirement(
    id,
    Boolean(fields.weights),
    'weights must supply ALIKED and LightGlue checkpoint views'
  );
  const weightFields = captureConstructionFields(fields.weights, [
    'aliked',
    'projection',
    'layers',
    'assignment'
  ]);
  validateRequirement(
    id,
    weightFields.layers?.length === maximumIterations,
    `weights.layers must have exactly maximumIterations (${maximumIterations}) entries`
  );
  const weights = {...weightFields, layers: [...weightFields.layers]};
  checkView(inputs, 'weights.aliked', weights.aliked, 'float32', ALIKED_WEIGHTS.length);
  checkView(
    inputs,
    'weights.projection',
    weights.projection,
    'float32',
    LIGHTGLUE_PROJECTION_WEIGHTS.length
  );
  checkView(
    inputs,
    'weights.assignment',
    weights.assignment,
    'float32',
    LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH * maximumIterations
  );
  weights.layers.forEach((layer, index) =>
    checkView(
      inputs,
      `weights.layers[${index}]`,
      layer,
      'float32',
      LIGHTGLUE_LAYER_WEIGHTS[index].length
    )
  );

  function captureFeatures(name: string, source: GPUImageFeatureMatchLightGlueKeypoints) {
    validateRequirement(id, Boolean(source), `${name} must supply keypoint output views`);
    const views = captureConstructionFields(source, [
      'coordinates',
      'scores',
      'descriptors',
      'validity',
      'status'
    ]);
    const status = captureLightGlueStatus(
      id,
      `${name}.status`,
      views.status,
      LIGHTGLUE_FEATURE_FIELDS
    );
    checkView(outputs, `${name}.coordinates`, views.coordinates, 'float32', keypointCount * 2);
    checkView(outputs, `${name}.scores`, views.scores, 'float32', keypointCount);
    checkView(
      outputs,
      `${name}.descriptors`,
      views.descriptors,
      'float32',
      keypointCount * ALIKED_DESCRIPTOR_DIMENSIONS
    );
    checkView(outputs, `${name}.validity`, views.validity, 'uint32', keypointCount);
    for (const field of LIGHTGLUE_FEATURE_FIELDS) {
      if (field !== 'invalidCount' || status[field] !== undefined) {
        checkView(outputs, `${name}.status.${field}`, status[field] as UIntView, 'uint32', 1);
      }
    }
    return {...views, status};
  }
  validateRequirement(
    id,
    Boolean(fields.output?.matches),
    'output must supply first, second and matches'
  );
  const matchViews = captureConstructionFields(fields.output.matches, [
    'leftRows',
    'rightRows',
    'scores',
    'status'
  ]);
  const matchStatus = captureLightGlueStatus(
    id,
    'output.matches.status',
    matchViews.status,
    LIGHTGLUE_MATCH_FIELDS
  );
  const matchCapacity = matchViews.leftRows?.length;
  validateCapacity(id, 'output.matches.leftRows length', matchCapacity, 1, keypointCount);
  checkView(outputs, 'output.matches.leftRows', matchViews.leftRows, 'uint32', matchCapacity);
  checkView(outputs, 'output.matches.rightRows', matchViews.rightRows, 'uint32', matchCapacity);
  checkView(outputs, 'output.matches.scores', matchViews.scores, 'float32', matchCapacity);
  for (const field of LIGHTGLUE_MATCH_FIELDS) {
    if (field !== 'complete' || matchStatus[field] !== undefined) {
      checkView(
        outputs,
        `output.matches.status.${field}`,
        matchStatus[field] as UIntView,
        'uint32',
        1
      );
    }
  }
  const output = {
    first: captureFeatures('output.first', fields.output.first),
    second: captureFeatures('output.second', fields.output.second),
    matches: {...matchViews, status: matchStatus, capacity: matchCapacity}
  };
  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const estimatedCommandNodeCount =
    EXTRACTION_NODE_RESERVE + sortNodeReserve + maximumIterations * TRANSFORMER_NODE_RESERVE;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    graph,
    first,
    second,
    weights,
    parameters: fields.parameters,
    keypointCount,
    maximumIterations,
    attentionTiles,
    output,
    estimatedCommandNodeCount
  };
}
