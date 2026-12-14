// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  type GPUCompletenessStatusPort,
  type GPUIterationStatusPort,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSinglePackedView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createRasterOpticalFlowNodes} from './optical-flow-nodes';
import {
  FEATURE_ENCODER,
  CONTEXT_ENCODER,
  getEncoderConvolutions,
  getRaftSmallWeightLayout,
  MAXIMUM_RASTER_OPTICAL_FLOW_AXIS,
  MAXIMUM_RASTER_OPTICAL_FLOW_ITERATIONS,
  MAXIMUM_RASTER_OPTICAL_FLOW_PIXELS,
  MINIMUM_RASTER_OPTICAL_FLOW_AXIS,
  RAFT_SMALL_CORRELATION_LEVELS,
  RAFT_SMALL_DEFAULT_ITERATIONS,
  RAFT_SMALL_DOWNSAMPLE,
  type GPURasterOpticalFlowWeights,
  type RaftSmallWeightLayout,
  type RasterOpticalFlowNormalization
} from './optical-flow-parameters';

export type GPURasterOpticalFlowImage =
  | readonly [GPURasterBufferBand<'float32'>]
  | readonly [
      GPURasterBufferBand<'float32'>,
      GPURasterBufferBand<'float32'>,
      GPURasterBufferBand<'float32'>
    ];

export type GPURasterOpticalFlowComponents = {
  /** Horizontal displacement (positive towards increasing columns), in input-grid pixels. */
  u: GraphDataView<'float32'>;
  /** Vertical displacement (positive towards increasing rows), in input-grid pixels. */
  v: GraphDataView<'float32'>;
};

export type GPURasterOpticalFlowOutput = {
  /** One row-major raster per component. */
  flow: GPURasterOpticalFlowComponents;
  /** One uint32 per cell: zero when the corresponding flow is invalid. */
  validity?: GraphDataView<'uint32'>;
  /** Full-resolution flow after each refinement, packed iteration-major, then row-major. */
  perIteration?: GPURasterOpticalFlowComponents;
  /** Completeness certifies that all refinements ran and every final flow cell is finite. */
  status?: GPUCompletenessStatusPort & GPUIterationStatusPort;
};

export type GPURasterOpticalFlowProps = {
  id?: string;
  /** Shared grid dimensions; alignment is the caller's responsibility. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Source and target, each as one grey or three planar RGB float32 bands. */
  first: GPURasterOpticalFlowImage;
  second: GPURasterOpticalFlowImage;
  /** Shared input sample domain. Values must be finite and inside this range. */
  normalization: RasterOpticalFlowNormalization;
  /** Caller-supplied weights with torchvision RAFT Small tensor names and shapes. */
  weights: GPURasterOpticalFlowWeights;
  /** Number of learned refinements, default 12. */
  maximumIterations?: number;
  output: GPURasterOpticalFlowOutput;
};

/**
 * Fixed-budget torchvision RAFT Small inference. Flow measures displacement from the first image
 * to the second on their shared input pixel grid. Grayscale is replicated into RGB. Masks,
 * non-finite samples and out-of-domain samples invalidate the whole image pair.
 *
 * Compile-time: grid dimensions, normalization, iteration count, layout and view topology.
 * Per-frame: sample values, masks and the contents of the weights storage.
 */
export class GPURasterOpticalFlow implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof resolveRasterOpticalFlowProps>;

  constructor(props: GPURasterOpticalFlowProps) {
    this.plan = resolveRasterOpticalFlowProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createRasterOpticalFlowNodes(graph, this.plan);
  }
}

/** @internal */
export const OPTICAL_FLOW_STATUS_FIELDS = [
  'complete',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;
const FEATURE_ENCODER_NODES =
  getEncoderConvolutions(FEATURE_ENCODER).length * 4 - 3 + FEATURE_ENCODER.stages.length;
const CONTEXT_ENCODER_NODES =
  getEncoderConvolutions(CONTEXT_ENCODER).length + CONTEXT_ENCODER.stages.length;
// One packed MatMul has one tile-dispatch node. This allowance also permits an upstream zero fill.
const CORRELATION_MATMUL_NODE_ALLOWANCE = 2;
const ITERATION_NODES = 15;

/** Snapshot and validate the immutable inference plan. @internal */
export function resolveRasterOpticalFlowProps(props: GPURasterOpticalFlowProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'grid',
    'first',
    'second',
    'normalization',
    'weights',
    'maximumIterations',
    'output'
  ]);
  const {id, width, height, pixelCount, iterations, normalization} =
    resolveRasterOpticalFlowShape(fields);
  const first = snapshotImage(id, 'first', fields.first, pixelCount);
  const second = snapshotImage(id, 'second', fields.second, pixelCount);
  validateRequirement(id, Boolean(fields.weights), 'weights must supply values and layout');
  const weightFields = captureConstructionFields(fields.weights, ['values', 'layout']);
  const weights = {
    values: weightFields.values,
    layout: snapshotWeightsLayout(id, weightFields.layout)
  };
  checkView(id, 'weights.values', weights.values, 'float32', weights.layout.elementCount);

  validateRequirement(id, Boolean(fields.output?.flow), 'output.flow must supply u and v views');
  const outputFields = captureConstructionFields(fields.output, [
    'flow',
    'validity',
    'perIteration',
    'status'
  ]);
  const status = snapshotRasterOpticalFlowStatus(id, outputFields.status);
  const output = {
    flow: captureConstructionFields(outputFields.flow, ['u', 'v']),
    validity: outputFields.validity,
    perIteration:
      outputFields.perIteration && captureConstructionFields(outputFields.perIteration, ['u', 'v']),
    status
  };
  const namedOutputs: Record<string, GraphDataView | undefined> = {};
  for (const [prefix, components, length] of [
    ['output.flow', output.flow, pixelCount],
    ['output.perIteration', output.perIteration, pixelCount * iterations]
  ] as const) {
    if (components) {
      for (const component of ['u', 'v'] as const) {
        const name = `${prefix}.${component}`;
        checkView(id, name, components[component], 'float32', length);
        namedOutputs[name] = components[component];
      }
    }
  }
  if (output.validity !== undefined) {
    checkView(id, 'output.validity', output.validity, 'uint32', pixelCount);
    namedOutputs['output.validity'] = output.validity;
  }
  for (const name of OPTICAL_FLOW_STATUS_FIELDS) {
    const view = output.status?.[name];
    if (view !== undefined) {
      checkView(id, `output.status.${name}`, view, 'uint32', 1);
      namedOutputs[`output.status.${name}`] = view;
    }
  }
  const namedInputs: Record<string, GraphDataView | undefined> = {'weights.values': weights.values};
  for (const [name, image] of [
    ['first', first],
    ['second', second]
  ] as const) {
    image.forEach((band, index) => {
      namedInputs[`${name}[${index}].storage.values`] = band.values;
      namedInputs[`${name}[${index}].validity`] = band.validity;
    });
  }
  validateDisjointWritableViews(id, namedOutputs);
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, namedInputs);

  // Reset, two input packs, gate setup, encoders, transpose and scaling, pyramid, initialization and outputs.
  const estimatedCommandNodeCount =
    9 +
    RAFT_SMALL_CORRELATION_LEVELS -
    1 +
    CORRELATION_MATMUL_NODE_ALLOWANCE +
    2 * FEATURE_ENCODER_NODES +
    CONTEXT_ENCODER_NODES +
    iterations * (ITERATION_NODES + Number(Boolean(output.perIteration)));
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    width,
    height,
    pixelCount,
    iterations,
    normalization,
    first,
    second,
    weights,
    output,
    namedInputs,
    namedOutputs,
    estimatedCommandNodeCount
  };
}

/** @internal Resolve the compile-time scalar and grid options shared by both entry forms. */
export function resolveRasterOpticalFlowShape(
  fields: Pick<GPURasterOpticalFlowProps, 'id' | 'grid' | 'maximumIterations' | 'normalization'>
) {
  const id = fields.id ?? 'raster-optical-flow';
  validateRequirement(id, Boolean(fields.grid), 'grid must declare width and height');
  const {width, height} = captureConstructionFields(fields.grid, ['width', 'height']);
  for (const [axis, size] of Object.entries({width, height})) {
    validateCapacity(
      id,
      `grid.${axis}`,
      size,
      MINIMUM_RASTER_OPTICAL_FLOW_AXIS,
      MAXIMUM_RASTER_OPTICAL_FLOW_AXIS
    );
    validateRequirement(
      id,
      size % RAFT_SMALL_DOWNSAMPLE === 0,
      `grid.${axis} must be a multiple of 8`
    );
  }
  const pixelCount = width * height;
  validateCapacity(id, 'grid pixel count', pixelCount, 1, MAXIMUM_RASTER_OPTICAL_FLOW_PIXELS);
  const iterations = fields.maximumIterations ?? RAFT_SMALL_DEFAULT_ITERATIONS;
  validateCapacity(id, 'maximumIterations', iterations, 1, MAXIMUM_RASTER_OPTICAL_FLOW_ITERATIONS);
  const normalization = fields.normalization;
  validateRequirement(
    id,
    normalization === 'zero-to-one' || normalization === 'minus-one-to-one',
    "normalization must be 'zero-to-one' or 'minus-one-to-one'"
  );
  return {id, width, height, pixelCount, iterations, normalization};
}

/** @internal Refuse unsupported status names before taking a port snapshot. */
export function snapshotRasterOpticalFlowStatus<Value>(
  id: string,
  status: Partial<Record<(typeof OPTICAL_FLOW_STATUS_FIELDS)[number], Value>> | undefined
) {
  if (status === undefined) return undefined;
  validateRequirement(
    id,
    status !== null,
    'output.status must map supported names to output views'
  );
  for (const name of Object.keys(status)) {
    validateRequirement(
      id,
      OPTICAL_FLOW_STATUS_FIELDS.some(field => field === name),
      `output.status.${name} must be complete, iterationCount, converged, or iterationLimitReached`
    );
  }
  return captureConstructionFields(status, OPTICAL_FLOW_STATUS_FIELDS);
}

function checkView<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
}

function snapshotImage(id: string, name: string, image: GPURasterOpticalFlowImage, length: number) {
  validateRequirement(
    id,
    Array.isArray(image) && (image.length === 1 || image.length === 3),
    `${name} must have one or three bands`
  );
  return [...image].map((band, index) => {
    const path = `${name}[${index}]`;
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
      `${path}.noDataValue must be undefined; use a uint32 validity view for sentinels`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
      `${path}.scale and offset must be identity (1 and 0); supply calibrated samples`
    );
    const values = storage.values;
    checkView(id, `${path}.storage.values`, values, 'float32', length);
    if (validity !== undefined) checkView(id, `${path}.validity`, validity, 'uint32', length);
    return {values, validity};
  });
}

/** @internal Validate and capture the complete named state layout. */
export function snapshotWeightsLayout(
  id: string,
  layout: RaftSmallWeightLayout
): RaftSmallWeightLayout {
  validateRequirement(id, Boolean(layout), 'weights.layout must declare elementCount and tensors');
  const {elementCount, tensors} = captureConstructionFields(layout, ['elementCount', 'tensors']);
  const expected = getRaftSmallWeightLayout();
  validateRequirement(
    id,
    elementCount === expected.elementCount,
    `weights.layout.elementCount must equal ${expected.elementCount}`
  );
  validateRequirement(
    id,
    Boolean(tensors) && Object.keys(tensors).length === Object.keys(expected.tensors).length,
    `weights.layout.tensors must contain exactly ${Object.keys(expected.tensors).length} RAFT Small tensors`
  );
  const captured: Record<string, {offset: number; shape: number[]}> = {};
  let previousEnd = 0;
  const ranges = Object.entries(expected.tensors).map(([name, target]) => {
    const path = `weights.layout.tensors[${name}]`;
    const tensor = tensors[name];
    validateRequirement(id, Object.hasOwn(tensors, name) && Boolean(tensor), `${path} must exist`);
    const {offset, shape} = captureConstructionFields(tensor, ['offset', 'shape']);
    const actual = Array.isArray(shape) ? [...shape] : [];
    validateRequirement(
      id,
      actual.length === target.shape.length &&
        target.shape.every((dimension, index) => dimension === actual[index]),
      `${path}.shape must be [${target.shape.join(', ')}]`
    );
    const length = target.shape.reduce((product, dimension) => product * dimension, 1);
    validateCapacity(id, `${path}.offset`, offset, 0, elementCount - length);
    captured[name] = {offset, shape: actual};
    return {path, offset, length};
  });
  for (const {path, offset, length} of ranges.sort(
    (first, second) => first.offset - second.offset
  )) {
    validateRequirement(
      id,
      offset === previousEnd,
      `${path}.offset must equal ${previousEnd} for a packed, disjoint layout`
    );
    previousEnd = offset + length;
  }
  return {elementCount, tensors: captured};
}
