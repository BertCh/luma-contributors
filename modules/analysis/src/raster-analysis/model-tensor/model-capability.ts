// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  packNeuralQuantizedWeights,
  type NeuralQuantizedWeightLayout
} from '../../analysis-core/neural-kernels/index';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Bounds raster indices, the prediction grid origin, and the integer coordinate products. */
export const MAXIMUM_MODEL_TENSOR_AXIS = 2 ** 22;
/** Bounds the number of input gather passes. */
export const MAXIMUM_MODEL_INPUT_BANDS = 64;
/** Bounds per-pixel prediction channel scans while allowing dense feature embeddings. */
export const MAXIMUM_MODEL_OUTPUT_CHANNELS = 1024;

export type GPUModelTensorSize = readonly [width: number, height: number];
export type GPUModelTensorLayout = 'NCHW' | 'NHWC';
export type GPUModelTensorDtype = 'float32' | 'float16';
export type GPUModelTensorPadding = 'zero' | 'edge' | 'reflect';
export type GPUModelPredictionGrid =
  | Readonly<{kind: 'half-pixel'}>
  | Readonly<{
      kind: 'explicit';
      /** First prediction center in input center-index coordinates, in half-pixel increments. */
      origin: readonly [column: number, row: number];
      /** Full tensor extent, fixed or computed from the padded input width and height. */
      extent: GPUModelTensorSize | ((paddedInputSize: GPUModelTensorSize) => GPUModelTensorSize);
    }>;

export type GPUModelBandNormalization =
  | Readonly<{kind: 'mean-std'; mean: number; standardDeviation: number}>
  | Readonly<{kind: 'min-max'; minimum: number; maximum: number}>;

export type GPUModelInputSchema = Readonly<{
  /** Channel order, selected by raster band identifier. */
  bands: readonly Readonly<{name: string; normalization: GPUModelBandNormalization}>[];
  layout: GPUModelTensorLayout;
  dtype: GPUModelTensorDtype;
  /** Largest padded tile accepted by this model. A fixed-shape model may require that exact size. */
  tileSize: GPUModelTensorSize;
  paddingMultiple: number;
  padding: GPUModelTensorPadding;
  /** Receptive field size and recommended per-side halo, in model input pixels. */
  receptiveField: GPUModelTensorSize;
  recommendedHalo: GPUModelTensorSize;
}>;

export type GPUModelOutputSchema = Readonly<{
  layout: GPUModelTensorLayout;
  /** Prediction sample spacing in input tensor pixels, on both axes. */
  outputStride: number;
  /** Defaults to half-pixel placement, whose first prediction center is (stride - 1) / 2. */
  predictionGrid?: GPUModelPredictionGrid;
}> &
  (
    | Readonly<{
        kind: 'probability' | 'logit';
        dtype: GPUModelTensorDtype;
        classNames: readonly string[];
      }>
    | Readonly<{
        kind: 'class-id';
        dtype: 'uint32';
        classNames: readonly string[];
      }>
    | Readonly<{
        kind: 'regression';
        dtype: GPUModelTensorDtype;
        bandNames: readonly string[];
      }>
  );

export type GPUModelMemoryEstimate = Readonly<{
  weightsBytes: number;
  peakActivationBytes: number;
  /** Largest single allocation. Required when the total exceeds device.limits.maxBufferSize. */
  maximumAllocationBytes?: number;
  /** Largest storage binding. Required when the allocation bound exceeds the storage binding limit. */
  maximumStorageBindingBytes?: number;
}>;

export type GPUModelCapability = Readonly<{
  id: string;
  task: string;
  input: GPUModelInputSchema;
  output: GPUModelOutputSchema;
  weights: Readonly<{
    format: 'safetensors';
    quantization?: Readonly<NeuralQuantizedWeightLayout>;
  }>;
  license: string;
  /** Called at construction with the requested padded input tile size. */
  estimateMemory: (tileSize: GPUModelTensorSize) => GPUModelMemoryEstimate;
}>;

/** Checks metadata and device limits for the padded tile size, defaulting to the model maximum. */
export function validateGPUModelCapability(
  model: GPUModelCapability,
  device: Device,
  tileSize?: GPUModelTensorSize,
  memoryBudgetBytes?: number
): GPUModelMemoryEstimate {
  const id = 'model-capability';
  const capability = captureModelCapability(id, model);
  const size =
    tileSize === undefined
      ? capability.input.tileSize
      : captureModelSize(id, 'padded tile size', tileSize);
  const memory = validateModelDevice(id, capability, device, size, memoryBudgetBytes);
  getModelPredictionGeometry(id, capability.output, size, size);
  return memory;
}

export function captureModelCapability(id: string, inputModel: GPUModelCapability) {
  validateRequirement(id, Boolean(inputModel), 'model must supply a capability record');
  const model = captureConstructionFields(inputModel, [
    'id',
    'task',
    'input',
    'output',
    'weights',
    'license',
    'estimateMemory'
  ]);
  for (const field of ['id', 'task', 'license'] as const) {
    validateName(id, `model.${field}`, model[field]);
  }
  validateRequirement(
    id,
    typeof model.estimateMemory === 'function',
    'model.estimateMemory must be a function'
  );
  validateRequirement(id, Boolean(model.input), 'model.input must supply an input tensor schema');
  validateRequirement(
    id,
    Boolean(model.output),
    'model.output must supply a prediction tensor schema'
  );
  validateRequirement(id, Boolean(model.weights), 'model.weights must supply a safetensors format');

  const input = captureConstructionFields(model.input, [
    'bands',
    'layout',
    'dtype',
    'tileSize',
    'paddingMultiple',
    'padding',
    'receptiveField',
    'recommendedHalo'
  ]);
  validateLayout(id, 'model.input.layout', input.layout);
  validateFloatDtype(id, 'model.input.dtype', input.dtype);
  const bands = captureModelInputBands(id, 'model.input.bands', input.bands);
  const tileSize = captureModelSize(id, 'model.input.tileSize', input.tileSize);
  validateCapacity(
    id,
    'model.input.paddingMultiple',
    input.paddingMultiple,
    1,
    MAXIMUM_MODEL_TENSOR_AXIS
  );
  validatePaddedSize(id, 'model.input.tileSize', tileSize, tileSize, input.paddingMultiple);
  validateRequirement(
    id,
    input.padding === 'zero' || input.padding === 'edge' || input.padding === 'reflect',
    'model.input.padding must be zero, edge or reflect'
  );
  const receptiveField = captureModelSize(id, 'model.input.receptiveField', input.receptiveField);
  const recommendedHalo = captureModelSize(
    id,
    'model.input.recommendedHalo',
    input.recommendedHalo,
    0
  );

  const output = captureOutputSchema(id, model.output);
  const weights = captureConstructionFields(model.weights, ['format', 'quantization']);
  validateRequirement(
    id,
    weights.format === 'safetensors',
    'model.weights.format must be safetensors'
  );
  validateRequirement(
    id,
    weights.quantization !== null,
    'model.weights.quantization must supply bits and groupSize'
  );
  const quantization =
    weights.quantization === undefined
      ? undefined
      : captureConstructionFields(weights.quantization, ['bits', 'groupSize']);
  if (quantization) {
    validateRequirement(
      id,
      quantization.bits === 4 || quantization.bits === 8,
      'model.weights.quantization.bits must be 4 or 8'
    );
    try {
      // A one-element probe applies the staged packer's layout bound without allocating weights.
      packNeuralQuantizedWeights(new Uint8Array(1), new Uint16Array(1), quantization, 1, 1);
    } catch (cause) {
      const detail =
        cause instanceof Error
          ? cause.message.replace(/^neural-quantized-weights weights\.groupSize /, '')
          : String(cause);
      throw new Error(`${id} model.weights.quantization.groupSize ${detail}`, {cause});
    }
  }
  return Object.freeze({
    ...model,
    input: Object.freeze({
      ...input,
      bands,
      tileSize,
      receptiveField,
      recommendedHalo
    }),
    output,
    weights: Object.freeze({format: weights.format, quantization})
  });
}

export function captureModelInputBands(
  id: string,
  port: string,
  input: GPUModelInputSchema['bands']
) {
  validateRequirement(id, Array.isArray(input), `${port} must be an array`);
  validateCapacity(id, `${port} count`, input.length, 1, MAXIMUM_MODEL_INPUT_BANDS);
  const bands = Array.from(input, (band, index) => {
    const name = `${port}[${index}]`;
    validateRequirement(id, Boolean(band), `${name} must supply a name and normalization`);
    const captured = captureConstructionFields(band, ['name', 'normalization']);
    return Object.freeze({
      name: captured.name,
      normalization: captureNormalization(id, `${name}.normalization`, captured.normalization)
    });
  });
  validateNames(
    id,
    port,
    bands.map(band => band.name)
  );
  return Object.freeze(bands);
}

function captureOutputSchema(id: string, schema: GPUModelOutputSchema): GPUModelOutputSchema {
  const fields = captureConstructionFields(schema, [
    'kind',
    'layout',
    'dtype',
    'outputStride',
    'predictionGrid'
  ]);
  const output = {...fields, predictionGrid: capturePredictionGrid(id, fields.predictionGrid)};
  validateLayout(id, 'model.output.layout', output.layout);
  validateCapacity(
    id,
    'model.output.outputStride',
    output.outputStride,
    1,
    MAXIMUM_MODEL_TENSOR_AXIS
  );
  if (output.kind === 'regression') {
    validateFloatDtype(id, 'model.output.dtype', output.dtype);
    const {bandNames} = captureConstructionFields(
      schema as Extract<GPUModelOutputSchema, {kind: 'regression'}>,
      ['bandNames']
    );
    return Object.freeze({
      ...output,
      kind: 'regression',
      dtype: output.dtype,
      bandNames: captureChannelNames(
        id,
        'model.output.bandNames',
        bandNames,
        MAXIMUM_MODEL_OUTPUT_CHANNELS
      )
    });
  }
  validateRequirement(
    id,
    output.kind === 'probability' || output.kind === 'logit' || output.kind === 'class-id',
    'model.output.kind must be probability, logit, regression or class-id'
  );
  const {classNames} = captureConstructionFields(
    schema as Extract<GPUModelOutputSchema, {classNames: readonly string[]}>,
    ['classNames']
  );
  const names = captureChannelNames(
    id,
    'model.output.classNames',
    classNames,
    MAXIMUM_MODEL_OUTPUT_CHANNELS
  );
  if (output.kind === 'class-id') {
    validateRequirement(
      id,
      output.dtype === 'uint32',
      'model.output.dtype must be uint32 for class-id'
    );
    return Object.freeze({...output, kind: output.kind, dtype: output.dtype, classNames: names});
  }
  validateFloatDtype(id, 'model.output.dtype', output.dtype);
  return Object.freeze({...output, kind: output.kind, dtype: output.dtype, classNames: names});
}

function capturePredictionGrid(id: string, grid?: GPUModelPredictionGrid): GPUModelPredictionGrid {
  const port = 'model.output.predictionGrid';
  if (grid === undefined) return Object.freeze({kind: 'half-pixel'});
  const kind = grid?.kind;
  if (kind === 'half-pixel') return Object.freeze({kind});
  validateRequirement(id, kind === 'explicit', `${port}.kind must be half-pixel or explicit`);
  const {origin, extent} = captureConstructionFields(
    grid as Extract<GPUModelPredictionGrid, {kind: 'explicit'}>,
    ['origin', 'extent']
  );
  validateRequirement(
    id,
    Array.isArray(origin) && origin.length === 2,
    `${port}.origin must be [column, row]`
  );
  const [column, row] = origin;
  const originLimit = MAXIMUM_MODEL_TENSOR_AXIS;
  for (const [axis, value] of [column, row].entries()) {
    validateRequirement(
      id,
      typeof value === 'number' && Number.isInteger(value * 2) && Math.abs(value) <= originLimit,
      `${port}.origin[${axis}] must be a half-pixel increment in [-${originLimit}, ${originLimit}]`
    );
  }
  return Object.freeze({
    kind,
    origin: Object.freeze([column, row] as const),
    extent: typeof extent === 'function' ? extent : captureModelSize(id, `${port}.extent`, extent)
  });
}

export function getModelPredictionGeometry(
  id: string,
  schema: GPUModelOutputSchema,
  paddedSize: GPUModelTensorSize,
  modelSize: GPUModelTensorSize
) {
  const {outputStride, predictionGrid} = schema;
  const predictionSize = getPredictionSize(id, schema, paddedSize);
  const halfPixelOrigin = (outputStride - 1) / 2;
  const predictionOrigin =
    predictionGrid?.kind === 'explicit'
      ? predictionGrid.origin
      : Object.freeze([halfPixelOrigin, halfPixelOrigin] as const);
  const [firstColumn, croppedWidth] = cropPredictionAxis(
    id,
    'width',
    predictionSize[0],
    predictionOrigin[0],
    outputStride,
    modelSize[0]
  );
  const [firstRow, croppedHeight] = cropPredictionAxis(
    id,
    'height',
    predictionSize[1],
    predictionOrigin[1],
    outputStride,
    modelSize[1]
  );
  return {
    predictionSize,
    predictionOrigin,
    predictionCropOrigin: Object.freeze([firstColumn, firstRow] as const),
    croppedPredictionSize: Object.freeze([croppedWidth, croppedHeight] as const)
  };
}

function cropPredictionAxis(
  id: string,
  axis: string,
  size: number,
  origin: number,
  stride: number,
  modelSize: number
) {
  // Retain cells whose center +/- half a stride overlaps the unpadded pixel footprint.
  const first = Math.max(0, Math.floor((-0.5 - stride / 2 - origin) / stride) + 1);
  const end = Math.min(size, Math.ceil((modelSize - 0.5 + stride / 2 - origin) / stride));
  validateRequirement(
    id,
    end > first,
    `model.output.predictionGrid ${axis} must overlap the model tile`
  );
  return [first, end - first] as const;
}

function getPredictionSize(
  id: string,
  schema: GPUModelOutputSchema,
  paddedSize: GPUModelTensorSize
): GPUModelTensorSize {
  const {predictionGrid, outputStride} = schema;
  if (predictionGrid?.kind !== 'explicit') {
    return Object.freeze([
      Math.ceil(paddedSize[0] / outputStride),
      Math.ceil(paddedSize[1] / outputStride)
    ]);
  }
  const {extent} = predictionGrid;
  if (typeof extent !== 'function') return extent;
  let size: GPUModelTensorSize;
  try {
    size = extent(paddedSize);
  } catch (cause) {
    throw new Error(
      `${id} model.output.predictionGrid.extent must return a size for tile ${paddedSize.join(' × ')}`,
      {cause}
    );
  }
  return captureModelSize(id, 'model.output.predictionGrid.extent', size);
}

function captureNormalization(
  id: string,
  name: string,
  normalization: GPUModelBandNormalization
): GPUModelBandNormalization {
  validateRequirement(id, Boolean(normalization), `${name} must supply mean-std or min-max`);
  const kind = normalization.kind;
  if (kind === 'mean-std') {
    const meanStd = normalization as Extract<GPUModelBandNormalization, {kind: 'mean-std'}>;
    return Object.freeze({
      kind,
      ...captureConstructionFields(meanStd, ['mean', 'standardDeviation'])
    });
  }
  validateRequirement(id, kind === 'min-max', `${name}.kind must be mean-std or min-max`);
  const minMax = normalization as Extract<GPUModelBandNormalization, {kind: 'min-max'}>;
  return Object.freeze({kind, ...captureConstructionFields(minMax, ['minimum', 'maximum'])});
}

export function getNormalizationValues(
  id: string,
  name: string,
  normalization: GPUModelBandNormalization
) {
  const center = normalization.kind === 'mean-std' ? normalization.mean : normalization.minimum;
  const divisor =
    normalization.kind === 'mean-std'
      ? normalization.standardDeviation
      : Math.fround(normalization.maximum) - Math.fround(normalization.minimum);
  validateFiniteNumber(
    id,
    `${name}.${normalization.kind === 'mean-std' ? 'mean' : 'minimum'}`,
    center
  );
  if (normalization.kind === 'min-max') {
    validateFiniteNumber(id, `${name}.maximum`, normalization.maximum);
  }
  validateFiniteNumber(
    id,
    normalization.kind === 'mean-std' ? `${name}.standardDeviation` : `${name} maximum - minimum`,
    divisor,
    2 ** -126
  );
  return [center, divisor] as const;
}

export function captureModelSize(
  id: string,
  name: string,
  size: GPUModelTensorSize,
  minimum = 1
): GPUModelTensorSize {
  validateRequirement(
    id,
    Array.isArray(size) && size.length === 2,
    `${name} must be [width, height]`
  );
  const [width, height] = size;
  validateCapacity(id, `${name}[0]`, width, minimum, MAXIMUM_MODEL_TENSOR_AXIS);
  validateCapacity(id, `${name}[1]`, height, minimum, MAXIMUM_MODEL_TENSOR_AXIS);
  return Object.freeze([width, height] as const);
}

export function validatePaddedSize(
  id: string,
  name: string,
  size: GPUModelTensorSize,
  tileSize: GPUModelTensorSize,
  multiple: number
): void {
  for (const axis of [0, 1] as const) {
    validateMaximumCount(id, `${name}[${axis}]`, size[axis], tileSize[axis]);
    validateRequirement(
      id,
      size[axis] % multiple === 0,
      `${name}[${axis}] must be a multiple of ${multiple}`
    );
  }
}

export function validateModelDevice(
  id: string,
  model: GPUModelCapability,
  device: Device,
  tileSize: GPUModelTensorSize,
  memoryBudgetBytes?: number
): GPUModelMemoryEstimate {
  validateRequirement(id, device?.type === 'webgpu', 'device must be a WebGPU device');
  for (const schema of ['input', 'output'] as const) {
    validateRequirement(
      id,
      model[schema].dtype !== 'float16' || device.features.has('shader-f16'),
      `model.${schema}.dtype float16 requires device feature shader-f16`
    );
  }
  validatePaddedSize(
    id,
    'padded tile size',
    tileSize,
    model.input.tileSize,
    model.input.paddingMultiple
  );
  // The validator checks every normalization, including when a runtime buffer supplies its values.
  for (const [index, band] of model.input.bands.entries()) {
    getNormalizationValues(id, `model.input.bands[${index}].normalization`, band.normalization);
  }
  let estimate: GPUModelMemoryEstimate;
  try {
    estimate = model.estimateMemory(tileSize);
  } catch (cause) {
    throw new Error(
      `${id} model.estimateMemory must return a memory estimate for tile ${tileSize.join(' × ')}`,
      {cause}
    );
  }
  validateRequirement(
    id,
    Boolean(estimate),
    'model.estimateMemory must return weightsBytes and peakActivationBytes'
  );
  const memory = captureConstructionFields(estimate, [
    'weightsBytes',
    'peakActivationBytes',
    'maximumAllocationBytes',
    'maximumStorageBindingBytes'
  ]);
  for (const field of ['weightsBytes', 'peakActivationBytes'] as const) {
    validateCapacity(
      id,
      `model.estimateMemory.${field}`,
      memory[field],
      0,
      Number.MAX_SAFE_INTEGER
    );
  }
  const memoryBytes = memory.weightsBytes + memory.peakActivationBytes;
  validateCapacity(id, 'model.estimateMemory total bytes', memoryBytes, 0, Number.MAX_SAFE_INTEGER);
  if (memoryBudgetBytes !== undefined) {
    validateCapacity(id, 'memoryBudgetBytes', memoryBudgetBytes, 0, Number.MAX_SAFE_INTEGER);
    validateMaximumCount(
      id,
      'model.estimateMemory weightsBytes + peakActivationBytes',
      memoryBytes,
      memoryBudgetBytes,
      'memoryBudgetBytes'
    );
  }
  if (memory.maximumAllocationBytes !== undefined) {
    validateCapacity(
      id,
      'model.estimateMemory.maximumAllocationBytes',
      memory.maximumAllocationBytes,
      0,
      memoryBytes
    );
    validateMaximumCount(
      id,
      'model.estimateMemory.maximumAllocationBytes',
      memory.maximumAllocationBytes,
      device.limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
  }
  validateRequirement(
    id,
    memory.maximumAllocationBytes !== undefined || memoryBytes <= device.limits.maxBufferSize,
    `model.estimateMemory.maximumAllocationBytes is required when total bytes exceed device.limits.maxBufferSize (${device.limits.maxBufferSize})`
  );
  if (memory.maximumStorageBindingBytes !== undefined) {
    validateCapacity(
      id,
      'model.estimateMemory.maximumStorageBindingBytes',
      memory.maximumStorageBindingBytes,
      0,
      memory.maximumAllocationBytes ?? memoryBytes
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      'model.estimateMemory.maximumStorageBindingBytes',
      memory.maximumStorageBindingBytes,
      'split model weights or activations into smaller bindings'
    );
    validateMaximumCount(
      id,
      'model.estimateMemory.maximumStorageBindingBytes',
      memory.maximumStorageBindingBytes,
      device.limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
  }
  const allocationBound = memory.maximumAllocationBytes ?? memoryBytes;
  validateRequirement(
    id,
    memory.maximumStorageBindingBytes !== undefined ||
      allocationBound <= device.limits.maxStorageBufferBindingSize,
    `model.estimateMemory.maximumStorageBindingBytes is required when the allocation bound exceeds device.limits.maxStorageBufferBindingSize (${device.limits.maxStorageBufferBindingSize})`
  );
  return memory;
}

function validateName(id: string, name: string, value: string): void {
  validateRequirement(
    id,
    typeof value === 'string' && value.trim().length > 0,
    `${name} must be a nonempty string`
  );
}

function validateNames(id: string, name: string, values: readonly string[]): void {
  for (const [index, value] of values.entries()) validateName(id, `${name}[${index}]`, value);
  validateRequirement(
    id,
    new Set(values).size === values.length,
    `${name} must contain unique names`
  );
}

function captureChannelNames(id: string, name: string, values: readonly string[], maximum: number) {
  validateRequirement(id, Array.isArray(values), `${name} must be an array`);
  validateCapacity(id, `${name} count`, values.length, 1, maximum);
  const names = Array.from(values);
  validateNames(id, name, names);
  return Object.freeze(names);
}

function validateLayout(id: string, name: string, layout: string): void {
  validateRequirement(id, layout === 'NCHW' || layout === 'NHWC', `${name} must be NCHW or NHWC`);
}

function validateFloatDtype(
  id: string,
  name: string,
  dtype: string
): asserts dtype is GPUModelTensorDtype {
  validateRequirement(
    id,
    dtype === 'float32' || dtype === 'float16',
    `${name} must be float32 or float16`
  );
}
