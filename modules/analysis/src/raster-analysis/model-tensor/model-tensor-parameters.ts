// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {
  GPURasterBand,
  GPURasterBufferBand,
  GPURasterMetadata,
  GPURasterTextureBand
} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {
  captureModelCapability,
  captureModelInputBands,
  captureModelSize,
  getModelPredictionGeometry,
  getNormalizationValues,
  validateModelDevice,
  validatePaddedSize,
  type GPUModelCapability,
  type GPUModelInputSchema,
  type GPUModelMemoryEstimate,
  type GPUModelTensorDtype,
  type GPUModelTensorLayout,
  type GPUModelTensorSize
} from './model-capability';

/** Leaves room for a storage binding's aligned prefix and the final partial workgroup. */
const MAXIMUM_TENSOR_ELEMENT_COUNT = 0xffffffff - 256;
/** Largest finite IEEE binary16 number. */
export const MAXIMUM_FLOAT16 = 65504;
export const MODEL_TENSOR_BAND_PARAMETER_WORD_COUNT = 6;

type ModelTensorShape = readonly [batch: 1, number, number, number];

export type GPUModelTensorGeometry = Readonly<{
  sourceGrid: Readonly<GPURasterMetadata>;
  /** Unpadded tensor dimensions, in [width, height] order. */
  modelSize: GPUModelTensorSize;
  /** Padded input grid. Synthetic columns and rows extend right and bottom. */
  tensorGrid: Readonly<GPURasterMetadata>;
  predictionSize: GPUModelTensorSize;
  /** First prediction center in model input center-index coordinates. */
  predictionOrigin: readonly [column: number, row: number];
  /** First retained prediction column and row in the full prediction tensor. */
  predictionCropOrigin: readonly [column: number, row: number];
  /** Prediction samples whose stride footprint intersects the unpadded tile. */
  croppedPredictionSize: GPUModelTensorSize;
  inputShape: ModelTensorShape;
  predictionShape: ModelTensorShape;
  /** Logical view lengths, in 32-bit storage words. Binary16 packs two elements per word. */
  tensorWordCount: number;
  predictionWordCount: number;
}>;

export type GPUModelTensorInputSettings = Readonly<{
  model: Pick<GPUModelInputSchema, 'bands' | 'dtype'>;
  bands: readonly GPURasterBand[];
  /** Finite value in normalized units, written when a band sample is invalid. Defaults to zero. */
  fillValue?: number;
}>;

/** Plans shapes and georeferencing without graphics resources; use it to allocate caller views. */
export function getGPUModelTensorGeometry(
  sourceGrid: GPURasterMetadata,
  model: GPUModelCapability,
  modelSize?: GPUModelTensorSize
): GPUModelTensorGeometry {
  const id = 'getGPUModelTensorGeometry';
  return planGeometry(id, sourceGrid, captureModelCapability(id, model), modelSize);
}

/**
 * Packs uint32 parameters for the input contributor. Word zero is the float32 fill value.
 * Each channel adds float32 center, divisor, scale and offset, then a nodata-present flag and
 * a native raster nodata word. The band metadata and model normalization can change on replay.
 */
export function getGPUModelTensorInputParameterValues(
  settings: GPUModelTensorInputSettings
): Uint32Array {
  const id = 'getGPUModelTensorInputParameterValues';
  validateRequirement(id, Boolean(settings), 'settings must supply model and bands');
  const {model, bands, fillValue} = captureConstructionFields(settings, [
    'model',
    'bands',
    'fillValue'
  ]);
  validateRequirement(id, Boolean(model), 'model must supply bands and dtype');
  const input = captureConstructionFields(model, ['bands', 'dtype']);
  validateRequirement(
    id,
    input.dtype === 'float32' || input.dtype === 'float16',
    'model.dtype must be float32 or float16'
  );
  const schema = {...input, bands: captureModelInputBands(id, 'model.input.bands', input.bands)};
  return packModelInputParameters(id, schema, selectModelBands(id, schema, bands), fillValue);
}

export function prepareModelTensor(
  id: string,
  sourceGrid: GPURasterMetadata,
  inputModel: GPUModelCapability,
  device: Device,
  modelSize?: GPUModelTensorSize,
  memoryBudgetBytes?: number
): {model: GPUModelCapability; geometry: GPUModelTensorGeometry; memory: GPUModelMemoryEstimate} {
  const model = captureModelCapability(id, inputModel);
  const geometry = planGeometry(id, sourceGrid, model, modelSize);
  const memory = validateModelDevice(
    id,
    model,
    device,
    [geometry.tensorGrid.width, geometry.tensorGrid.height],
    memoryBudgetBytes
  );
  return {model, geometry, memory};
}

function planGeometry(
  id: string,
  sourceGrid: GPURasterMetadata,
  model: GPUModelCapability,
  requestedSize?: GPUModelTensorSize
): GPUModelTensorGeometry {
  validateRequirement(id, Boolean(sourceGrid), 'sourceGrid must supply raster grid metadata');
  const gridFields = captureConstructionFields(sourceGrid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(
    id,
    Array.isArray(gridFields.affine),
    'sourceGrid.affine must contain six finite values'
  );
  if (gridFields.level !== undefined) {
    validateCapacity(id, 'sourceGrid.level', gridFields.level, 0, Number.MAX_SAFE_INTEGER);
  }
  const origin = gridFields.levelZeroOrigin;
  validateRequirement(
    id,
    origin === undefined ||
      (Array.isArray(origin) && origin.length === 2 && Array.from(origin).every(Number.isFinite)),
    'sourceGrid.levelZeroOrigin must contain two finite coordinates'
  );
  const grid = snapshotRasterGrid(gridFields);
  const [sourceWidth, sourceHeight] = captureModelSize(id, 'sourceGrid dimensions', [
    grid.width,
    grid.height
  ]);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'sourceGrid.pixelInterpretation must be area or point'
  );
  validateRequirement(
    id,
    grid.affine.length === 6 && grid.affine.every(Number.isFinite),
    'sourceGrid.affine must contain six finite values'
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'sourceGrid.affine must have a finite, nonzero determinant'
  );
  const modelSize = captureModelSize(id, 'modelSize', requestedSize ?? [sourceWidth, sourceHeight]);
  const [modelWidth, modelHeight] = modelSize;
  const {paddingMultiple, tileSize} = model.input;
  const width = Math.ceil(modelWidth / paddingMultiple) * paddingMultiple;
  const height = Math.ceil(modelHeight / paddingMultiple) * paddingMultiple;
  validatePaddedSize(id, 'padded modelSize', [width, height], tileSize, paddingMultiple);
  getTensorElementCount(id, 'sourceGrid cell count', sourceWidth, sourceHeight, 1);
  const tensorElementCount = getTensorElementCount(
    id,
    'input tensor element count',
    width,
    height,
    model.input.bands.length
  );
  const prediction = getModelPredictionGeometry(
    id,
    model.output,
    Object.freeze([width, height]),
    modelSize
  );
  const {predictionSize} = prediction;
  const predictionChannels =
    model.output.kind === 'class-id'
      ? 1
      : model.output.kind === 'regression'
        ? model.output.bandNames.length
        : model.output.classNames.length;
  const predictionElementCount = getTensorElementCount(
    id,
    'prediction tensor element count',
    ...predictionSize,
    predictionChannels
  );
  const scaleColumn = sourceWidth / modelWidth;
  const scaleRow = sourceHeight / modelHeight;
  // Area affines start at the outer corner. Point affines start at the first center.
  const shiftColumn = grid.pixelInterpretation === 'point' ? (scaleColumn - 1) / 2 : 0;
  const shiftRow = grid.pixelInterpretation === 'point' ? (scaleRow - 1) / 2 : 0;
  const affine =
    scaleColumn === 1 && scaleRow === 1
      ? grid.affine
      : Object.freeze([
          columnX * scaleColumn,
          rowX * scaleRow,
          originX + columnX * shiftColumn + rowX * shiftRow,
          columnY * scaleColumn,
          rowY * scaleRow,
          originY + columnY * shiftColumn + rowY * shiftRow
        ] as const);
  validateRequirement(
    id,
    affine.every(Number.isFinite),
    'tensorGrid.affine must contain six finite values'
  );
  return Object.freeze({
    sourceGrid: grid,
    modelSize,
    tensorGrid: Object.freeze({
      width,
      height,
      affine,
      pixelInterpretation: grid.pixelInterpretation,
      coordinateReferenceSystem: grid.coordinateReferenceSystem
    }),
    ...prediction,
    inputShape: getTensorShape(model.input.layout, width, height, model.input.bands.length),
    predictionShape: getTensorShape(model.output.layout, ...predictionSize, predictionChannels),
    tensorWordCount: getTensorWordCount(tensorElementCount, model.input.dtype),
    predictionWordCount: getTensorWordCount(predictionElementCount, model.output.dtype)
  });
}

function getTensorShape(
  layout: GPUModelTensorLayout,
  width: number,
  height: number,
  channels: number
): ModelTensorShape {
  return Object.freeze(
    layout === 'NCHW' ? [1, channels, height, width] : [1, height, width, channels]
  );
}

export function getTensorElementCount(
  id: string,
  name: string,
  width: number,
  height: number,
  channels: number
): number {
  const count = width * height * channels;
  validateCapacity(id, name, count, 1, MAXIMUM_TENSOR_ELEMENT_COUNT);
  return count;
}

function getTensorWordCount(elementCount: number, dtype: GPUModelTensorDtype | 'uint32'): number {
  return dtype === 'float16' ? Math.ceil(elementCount / 2) : elementCount;
}

export function selectModelBands(
  id: string,
  modelInput: Pick<GPUModelInputSchema, 'bands'>,
  input: readonly GPURasterBand[]
): readonly GPURasterBand[] {
  validateRequirement(id, Array.isArray(input), 'bands must be an array of raster bands');
  const positions = new Map<string, {band: GPURasterBand; index: number}>();
  for (const [index, band] of input.entries()) {
    const name = band?.id;
    validateRequirement(
      id,
      typeof name === 'string' && name.trim().length > 0,
      `bands[${index}].id must be a nonempty string`
    );
    validateRequirement(
      id,
      !positions.has(name),
      `bands must contain unique ids, including "${name}"`
    );
    positions.set(name, {band, index});
  }
  return modelInput.bands.map(({name}, channel) => {
    const match = positions.get(name);
    validateRequirement(
      id,
      match !== undefined,
      `bands must supply "${name}" for model.input.bands[${channel}]`
    );
    const {band, index} = match;
    const {storage, ...metadata} = captureConstructionFields(band, [
      'storage',
      'format',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    const kind = storage?.kind;
    validateRequirement(
      id,
      kind === 'buffer' || kind === 'texture',
      `bands[${index}].storage.kind must be buffer or texture`
    );
    const capturedStorage =
      kind === 'buffer'
        ? {
            kind,
            ...captureConstructionFields(storage as GPURasterBufferBand['storage'], ['values'])
          }
        : {
            kind,
            ...captureConstructionFields(storage as GPURasterTextureBand['storage'], [
              'view',
              'channel'
            ])
          };
    // The source band discriminator guarantees that format and storage have matching types.
    return Object.freeze({
      ...metadata,
      id: name,
      storage: Object.freeze(capturedStorage)
    }) as GPURasterBand;
  });
}

export function packModelInputParameters(
  id: string,
  model: Pick<GPUModelInputSchema, 'bands' | 'dtype'>,
  bands: readonly GPURasterBand[],
  fillValue = 0
): Uint32Array {
  validateViewLength(id, 'bands', bands, model.bands.length);
  const limit = model.dtype === 'float16' ? MAXIMUM_FLOAT16 : Infinity;
  validateFiniteNumber(id, 'fillValue', fillValue, -limit, limit);
  const words = new Uint32Array(1 + bands.length * MODEL_TENSOR_BAND_PARAMETER_WORD_COUNT);
  const floats = new Float32Array(words.buffer);
  floats[0] = fillValue;
  for (const [channel, band] of bands.entries()) {
    const name = `bands["${band.id}"]`;
    const {format, noDataValue, scale = 1, offset = 0} = band;
    validateRequirement(
      id,
      format === 'float32' || format === 'uint32' || format === 'sint32',
      `${name}.format must be float32, uint32 or sint32`
    );
    validateFiniteNumber(id, `${name}.scale`, scale);
    validateFiniteNumber(id, `${name}.offset`, offset);
    const [center, divisor] = getNormalizationValues(
      id,
      `model.input.bands[${channel}].normalization`,
      model.bands[channel].normalization
    );
    const start = 1 + channel * MODEL_TENSOR_BAND_PARAMETER_WORD_COUNT;
    floats.set([center, divisor, scale, offset], start);
    if (noDataValue === undefined || (format === 'float32' && Number.isNaN(noDataValue))) continue;
    words[start + 4] = 1;
    if (format === 'float32') {
      validateFiniteNumber(id, `${name}.noDataValue`, noDataValue);
      floats[start + 5] = noDataValue;
    } else {
      validateCapacity(
        id,
        `${name}.noDataValue`,
        noDataValue,
        format === 'sint32' ? -0x80000000 : 0,
        format === 'sint32' ? 0x7fffffff : 0xffffffff
      );
      words[start + 5] = noDataValue;
    }
  }
  return words;
}
