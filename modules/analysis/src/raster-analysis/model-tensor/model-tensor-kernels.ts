// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import type {ShaderModule} from '@luma.gl/shaders';
import {getCoreDefaultBuffer} from '../../analysis-core/graph-support/buffer-identity';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  IS_FINITE_VALUE_WGSL,
  GET_QUIET_NAN_SEEDED_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import type {
  GPUModelTensorDtype,
  GPUModelTensorLayout,
  GPUModelTensorPadding
} from './model-capability';
import {
  MAXIMUM_FLOAT16,
  MODEL_TENSOR_BAND_PARAMETER_WORD_COUNT,
  type GPUModelTensorGeometry
} from './model-tensor-parameters';

export const MODEL_TENSOR_WORKGROUP_SIZE = 64;
export const MODEL_TENSOR_HALF_MODULE: ShaderModule = {
  name: 'modelTensorHalf',
  source: 'enable f16;'
};

export function validateModelTensorView(
  id: string,
  name: string,
  view: GraphDataView,
  format: GPURasterScalarFormat,
  length: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: id}, name);
  validateViewLength(id, name, view, length);
}

type ModelTensorViews = Record<string, GraphDataView | undefined>;

export function validateModelTensorResources<Parameters>(
  id: string,
  device: Device,
  graph: GPUCommandGraph<Parameters>,
  inputs: ModelTensorViews,
  outputs: ModelTensorViews
): Readonly<ModelTensorViews> {
  validateRequirement(id, graph.device === device, 'graph.device must match device');
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  // Register writes first so any later alias of their physical buffer is checked against them.
  const views = {...outputs, ...inputs};
  validateGraphChunkBindingRanges(graph, id, views);
  const imports = new Map<
    object,
    {handle: GraphDataView['buffer']; port: string; writable: boolean}
  >();
  for (const [port, view] of Object.entries(views)) {
    if (view) {
      validateMaximumCount(
        id,
        `${port} buffer byteLength`,
        view.buffer.byteLength,
        device.limits.maxBufferSize
      );
      if (view.buffer.defaultBuffer) {
        const coreBuffer = getCoreDefaultBuffer(view.buffer.defaultBuffer);
        const handle = coreBuffer.handle;
        const physicalBuffer =
          (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
            ? handle
            : coreBuffer;
        const writable = outputs[port] !== undefined;
        const previous = imports.get(physicalBuffer);
        validateRequirement(
          id,
          !previous || previous.handle === view.buffer || !(previous.writable || writable),
          `${port} and ${previous?.port} refer to one physical buffer that participates in a write and must use one imported handle`
        );
        if (!previous || writable)
          imports.set(physicalBuffer, {handle: view.buffer, port, writable});
      }
    }
  }
  return Object.freeze(views);
}

export function validateModelTensorScratch(
  id: string,
  device: Device,
  scratch: Readonly<Record<string, number>>
): void {
  for (const [port, byteLength] of Object.entries(scratch)) {
    validateMaximumCount(id, `${port} buffer byteLength`, byteLength, device.limits.maxBufferSize);
    validateGPUStorageBindingByteLength(
      device,
      id,
      port,
      byteLength,
      'reduce the model tile or source grid dimensions'
    );
  }
}

export function validateModelTensorDispatch(
  id: string,
  device: Device,
  invocationCount: number,
  bindingCount: number
): void {
  const {limits} = device;
  validateMaximumCount(
    id,
    'workgroupSize.x',
    MODEL_TENSOR_WORKGROUP_SIZE,
    limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'workgroupSize invocation count',
    MODEL_TENSOR_WORKGROUP_SIZE,
    limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'dispatch workgroup count',
    Math.ceil(invocationCount / MODEL_TENSOR_WORKGROUP_SIZE),
    limits.maxComputeWorkgroupsPerDimension ** 3
  );
  validateMaximumCount(
    id,
    'storage buffer count',
    bindingCount,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(id, 'bindings per bind group', bindingCount, limits.maxBindingsPerBindGroup);
  validateMaximumCount(id, 'bind group count', 1, limits.maxBindGroups);
}

const MODEL_RESAMPLE_WGSL = /* wgsl */ `
${UINT64_WGSL}
struct ModelSample {
  value: f32,
  valid: bool,
}

struct ModelCenter {
  whole: u32,
  remainder: u32,
  denominator: u32,
}

struct ModelAxis {
  lower: u32,
  nearest: u32,
  lowerWeight: f32,
  upperWeight: f32,
}

// Map to the input grid in corner coordinates. Keep the quotient and remainder exact even
// when a center is closer to a nearest-neighbor boundary than a float32 ULP.
fn mapModelCenter(pixel: u32, sourceSize: u32, destinationSize: u32) -> ModelCenter {
  let denominator = 2u * destinationSize;
  if (sourceSize == destinationSize) { return ModelCenter(pixel, destinationSize, denominator); }
  let wide = multiplyUint32Wide(2u * pixel + 1u, sourceSize);
  if (wide.x == 0u) {
    return ModelCenter(wide.y / denominator, wide.y % denominator, denominator);
  }
  let divided = divideUint64ByUint32(wide, denominator);
  return ModelCenter(divided.quotient.y, divided.remainder, denominator);
}

// Subtract the half-pixel corner-to-center shift and the prediction origin, then divide by
// stride. Integer comparisons choose neighbors before computing either interpolation weight.
fn getModelAxis(center: ModelCenter, originTwice: i32, stride: u32, first: u32, last: u32) -> ModelAxis {
  let offsetTwice = 1i + originTwice;
  var whole = i32(center.whole) - (offsetTwice >> 1u);
  var remainder = center.remainder;
  let halfDenominator = center.denominator / 2u;
  if ((offsetTwice & 1i) != 0i) {
    whole -= select(0i, 1i, remainder < halfDenominator);
    remainder = (remainder + halfDenominator) % center.denominator;
  }
  if (whole < 0i) { return ModelAxis(first, first, 1.0, 0.0); }
  let lower = u32(whole) / stride;
  if (lower < first) { return ModelAxis(first, first, 1.0, 0.0); }
  if (lower >= last) { return ModelAxis(last, last, 1.0, 0.0); }
  let strideRemainder = u32(whole) % stride;
  let roundsUp = 2u * strideRemainder >= stride ||
    (2u * strideRemainder + 1u == stride && remainder >= halfDenominator);
  // Compute complements independently so a tiny nonzero tap still participates in validity.
  let upper = (f32(strideRemainder) + f32(remainder) / f32(center.denominator)) / f32(stride);
  let lowerWeight = (f32(stride - 1u - strideRemainder) +
    f32(center.denominator - remainder) / f32(center.denominator)) / f32(stride);
  return ModelAxis(lower, lower + u32(roundsUp), lowerWeight, upper);
}

fn nearestModelCell(horizontal: ModelAxis, vertical: ModelAxis, rowWidth: u32) -> u32 {
  return vertical.nearest * rowWidth + horizontal.nearest;
}
`;

function getModelBilinearWGSL(probability = false): string {
  return /* wgsl */ `
fn sampleModelBilinear(horizontal: ModelAxis, vertical: ModelAxis, rowWidth: u32, channel: u32) -> ModelSample {
  var value = 0.0;
  ${
    probability
      ? /* wgsl */ `
  var minimumTap = 1.0;
  var maximumTap = 0.0;`
      : ''
  }
  for (var rowOffset = 0u; rowOffset < 2u; rowOffset++) {
    for (var columnOffset = 0u; columnOffset < 2u; columnOffset++) {
      let weight = select(horizontal.lowerWeight, horizontal.upperWeight, columnOffset != 0u)
        * select(vertical.lowerWeight, vertical.upperWeight, rowOffset != 0u);
      if (weight > 0.0) {
        let cell = (vertical.lower + rowOffset) * rowWidth + horizontal.lower + columnOffset;
        let tap = loadModelSample(cell, channel);
        if (!tap.valid) { return ModelSample(0.0, false); }
        value += weight * tap.value;
        ${
          probability
            ? /* wgsl */ `
        minimumTap = min(minimumTap, tap.value);
        maximumTap = max(maximumTap, tap.value);`
            : ''
        }
      }
    }
  }
  ${
    probability
      ? /* wgsl */ `
  // Restore the convex bounds of the valid taps after floating-point rounding.
  value = clamp(value, minimumTap, maximumTap);`
      : ''
  }
  return ModelSample(value, isFiniteValue(value));
}
`;
}

function getTensorIndex(
  layout: GPUModelTensorLayout,
  cell: string,
  channel: string,
  pixels: number,
  channelCount: number
): string {
  return layout === 'NCHW'
    ? `${channel} * ${pixels}u + ${cell}`
    : `${cell} * ${channelCount}u + ${channel}`;
}

function getPaddingWGSL(padding: GPUModelTensorPadding): string {
  if (padding === 'edge') return 'return min(pixel, size - 1u);';
  if (padding === 'zero') return 'return pixel;'; // Padded cells exit before sampling.
  return /* wgsl */ `
    if (size == 1u) { return 0u; }
    let period = 2u * (size - 1u);
    let phase = pixel % period;
    return min(phase, period - phase);
  `;
}

const MODEL_PARAMETER_WGSL = /* wgsl */ `
fn readModelParameter(slot: u32) -> f32 {
  return bitcast<f32>(modelParameters[modelParametersOffset + slot]);
}
fn validModelBandParameters(start: u32, floatNodata: bool) -> bool {
  let flag = modelParameters[modelParametersOffset + start + 4u];
  let divisor = readModelParameter(start + 1u);
  return isFiniteValue(readModelParameter(start)) &&
    isFiniteValue(divisor) && divisor >= 1.1754943508222875e-38 &&
    isFiniteValue(readModelParameter(start + 2u)) &&
    isFiniteValue(readModelParameter(start + 3u)) &&
    flag <= 1u && (!floatNodata || flag == 0u || isFiniteValue(readModelParameter(start + 5u)));
}
`;

function getModelFillPredicate(dtype: GPUModelTensorDtype): string {
  return dtype === 'float16'
    ? `isFiniteValue(fillValue) && abs(fillValue) <= ${MAXIMUM_FLOAT16}.0`
    : 'isFiniteValue(fillValue)';
}

export function getModelInputStatusKernel(
  formats: readonly GPURasterScalarFormat[],
  dtype: GPUModelTensorDtype
) {
  const checks = formats.map(
    (format, channel) =>
      `validModelBandParameters(${1 + channel * MODEL_TENSOR_BAND_PARAMETER_WORD_COUNT}u, ${format === 'float32'})`
  );
  return {
    declarations: IS_FINITE_VALUE_WGSL + MODEL_PARAMETER_WGSL,
    body: /* wgsl */ `
  let fillValue = readModelParameter(0u);
  complete[completeOffset] = u32((${getModelFillPredicate(dtype)}) && ${checks.join(' && ')});
`
  };
}

function getCenteredSampleWGSL(format: GPURasterScalarFormat): string {
  if (format === 'float32') {
    return /* wgsl */ `
  let scaledValue = rawValue * scale;
  // Cancel the dominant opposing terms before adding the smaller term.
  if (abs(scaledValue) <= min(abs(offset), abs(center)) && (offset < 0.0) == (center < 0.0)) {
    return (offset - center) + scaledValue;
  }
  if (abs(offset) <= min(abs(scaledValue), abs(center)) && (scaledValue < 0.0) == (center < 0.0)) {
    return (scaledValue - center) + offset;
  }
  return (scaledValue + offset) - center;
`;
  }
  const signed = format === 'sint32';
  const lower = signed ? '-2147483648.0' : '0.0';
  const upper = signed ? '2147483648.0' : '4294967296.0';
  const rawOrder = signed ? 'bitcast<u32>(rawValue) ^ 0x80000000u' : 'rawValue';
  const centerOrder = signed ? 'bitcast<u32>(i32(centerWhole)) ^ 0x80000000u' : 'u32(centerWhole)';
  const lowWord = signed ? 'bitcast<u32>(rawValue)' : 'rawValue';
  return /* wgsl */ `
  let centerWhole = trunc(center);
  if (scale == 1.0 && offset == 0.0 && centerWhole >= ${lower} && centerWhole <= ${upper}) {
    // Compare and subtract native integers before converting the residual to float32.
    let sampleOrder = ${rawOrder};
    if (centerWhole == ${upper}) {
      return -f32(0xffffffffu - sampleOrder) - 1.0;
    }
    let anchorOrder = ${centerOrder};
    if (sampleOrder >= anchorOrder) {
      return f32(sampleOrder - anchorOrder) - (center - centerWhole);
    }
    return -f32(anchorOrder - sampleOrder) - (center - centerWhole);
  }
  // Keep native low bits through calibration where float32 products and sums permit.
  let upperValue = f32(rawValue >> 16u) * 65536.0;
  let lowerValue = f32(${lowWord} & 65535u);
  let scaledUpper = upperValue * scale;
  if (abs(center) > abs(offset)) {
    return ((scaledUpper - center) + offset) + lowerValue * scale;
  }
  return ((scaledUpper + offset) - center) + lowerValue * scale;
`;
}

export function getModelInputKernel(options: {
  geometry: GPUModelTensorGeometry;
  channel: number;
  channelCount: number;
  layout: GPUModelTensorLayout;
  dtype: GPUModelTensorDtype;
  padding: GPUModelTensorPadding;
  method: 'nearest' | 'bilinear';
  bandFormat: GPURasterScalarFormat;
  hasValidity: boolean;
}) {
  const {geometry, channel, channelCount, layout, dtype, padding, method, bandFormat, hasValidity} =
    options;
  const {sourceGrid, tensorGrid, modelSize} = geometry;
  const tensorCellCount = tensorGrid.width * tensorGrid.height;
  const parametersBase = 1 + channel * MODEL_TENSOR_BAND_PARAMETER_WORD_COUNT;
  const rawType = bandFormat === 'uint32' ? 'u32' : bandFormat === 'sint32' ? 'i32' : 'f32';

  return {
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${MODEL_RESAMPLE_WGSL}
${method === 'bilinear' ? getModelBilinearWGSL() : ''}
fn getPaddedCoordinate(pixel: u32, size: u32) -> u32 {
  ${getPaddingWGSL(padding)}
}
${MODEL_PARAMETER_WGSL}
fn centerModelSample(rawValue: ${rawType}, center: f32, scale: f32, offset: f32) -> f32 {
  ${getCenteredSampleWGSL(bandFormat)}
}
fn loadModelSample(cell: u32, channel: u32) -> ModelSample {
  _ = channel;
  ${hasValidity ? 'if (bandValidity[bandValidityOffset + cell] == 0u) { return ModelSample(0.0, false); }' : ''}
  let rawValue = rasterValues[rasterValuesOffset + cell];
  ${bandFormat === 'float32' ? 'if (!isFiniteValue(rawValue)) { return ModelSample(0.0, false); }' : ''}
  if (modelParameters[modelParametersOffset + ${parametersBase + 4}u] != 0u &&
      rawValue == ${rawType === 'u32' ? '' : `bitcast<${rawType}>`}(
        modelParameters[modelParametersOffset + ${parametersBase + 5}u])) {
    return ModelSample(0.0, false);
  }
  let centered = centerModelSample(rawValue, readModelParameter(${parametersBase}u),
    readModelParameter(${parametersBase + 2}u), readModelParameter(${parametersBase + 3}u));
  return ModelSample(centered, isFiniteValue(centered));
}`,
    body: /* wgsl */ `
  let tensorIndex = tensorValuesOffset + ${getTensorIndex(layout, 'index', `${channel}u`, tensorCellCount, channelCount)};
  let column = index % ${tensorGrid.width}u;
  let row = index / ${tensorGrid.width}u;
  let inside = column < ${modelSize[0]}u && row < ${modelSize[1]}u;
  ${
    padding === 'zero'
      ? `
  if (!inside) {
    tensorValues[tensorIndex] = 0.0;
    pixelValidity[pixelValidityOffset + index] = 0u;
    return;
  }`
      : ''
  }
  let fillValue = readModelParameter(0u);
  let safeFill = select(0.0, fillValue, ${getModelFillPredicate(dtype)});
  if (!validModelBandParameters(${parametersBase}u, ${bandFormat === 'float32'})) {
    tensorValues[tensorIndex] = safeFill;
    pixelValidity[pixelValidityOffset + index] = 0u;
    return;
  }
  let modelColumn = getPaddedCoordinate(column, ${modelSize[0]}u);
  let modelRow = getPaddedCoordinate(row, ${modelSize[1]}u);
  let horizontal = getModelAxis(mapModelCenter(modelColumn, ${sourceGrid.width}u, ${modelSize[0]}u), 0i, 1u, 0u, ${sourceGrid.width - 1}u);
  let vertical = getModelAxis(mapModelCenter(modelRow, ${sourceGrid.height}u, ${modelSize[1]}u), 0i, 1u, 0u, ${sourceGrid.height - 1}u);
  let bandSample = ${
    method === 'bilinear'
      ? `sampleModelBilinear(horizontal, vertical, ${sourceGrid.width}u, ${channel}u)`
      : `loadModelSample(nearestModelCell(horizontal, vertical, ${sourceGrid.width}u), ${channel}u)`
  };
  let normalized = bandSample.value / readModelParameter(${parametersBase + 1}u);
  let valid = bandSample.valid && isFiniteValue(normalized)${dtype === 'float16' ? ` && abs(normalized) <= ${MAXIMUM_FLOAT16}.0` : ''};
  tensorValues[tensorIndex] = select(safeFill, normalized, valid);
  pixelValidity[pixelValidityOffset + index] = u32(inside && valid${channel === 0 ? '' : ' && pixelValidity[pixelValidityOffset + index] != 0u'});
`
  };
}

export function getModelHalfPackingBody(elementCount: number): string {
  return /* wgsl */ `
  let first = 2u * index;
  var second = 0.0;
  if (first + 1u < ${elementCount}u) {
    second = floatValues[floatValuesOffset + first + 1u];
  }
  halfWords[halfWordsOffset + index] = pack2x16float(vec2<f32>(floatValues[floatValuesOffset + first], second));
`;
}

export function getModelOutputKernel(options: {
  geometry: GPUModelTensorGeometry;
  outputStride: number;
  channelCount: number;
  layout: GPUModelTensorLayout;
  dtype: GPUModelTensorDtype | 'uint32';
  method: 'nearest' | 'bilinear';
  probability: boolean;
  softmax: boolean;
  hasRasterValues: boolean;
  hasClassIds: boolean;
  hasSourceValidity: boolean;
  hasPredictionValidity: boolean;
  hasPredictionComplete: boolean;
}) {
  const {
    geometry,
    outputStride,
    channelCount,
    layout,
    dtype,
    method,
    probability,
    softmax,
    hasRasterValues,
    hasClassIds,
    hasSourceValidity,
    hasPredictionValidity,
    hasPredictionComplete
  } = options;
  const {
    sourceGrid,
    modelSize,
    tensorGrid,
    predictionSize,
    predictionOrigin,
    predictionCropOrigin,
    croppedPredictionSize
  } = geometry;
  const sourceCellCount = sourceGrid.width * sourceGrid.height;
  const predictionCellCount = predictionSize[0] * predictionSize[1];
  const originTwice = predictionOrigin.map(origin => 2 * origin);
  const lastColumn = predictionCropOrigin[0] + croppedPredictionSize[0] - 1;
  const lastRow = predictionCropOrigin[1] + croppedPredictionSize[1] - 1;
  const predictionMask = hasPredictionValidity
    ? 'predictionValidity[predictionValidityOffset + cell] != 0u'
    : /* wgsl */ `
    let column = cell % ${predictionSize[0]}u;
    let row = cell / ${predictionSize[0]}u;
    // Retained prediction cells overlap the model footprint, so these products fit i32.
    let modelColumn = u32(clamp(i32(column * ${outputStride}u) + ${Math.floor(predictionOrigin[0] + 0.5)}i, 0i, ${modelSize[0] - 1}i));
    let modelRow = u32(clamp(i32(row * ${outputStride}u) + ${Math.floor(predictionOrigin[1] + 0.5)}i, 0i, ${modelSize[1] - 1}i));
    return inputValidity[inputValidityOffset + modelRow * ${tensorGrid.width}u + modelColumn] != 0u;
`;
  const invalidValues = hasRasterValues
    ? /* wgsl */ `
  if (!valid) {
    for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
      rasterValues[rasterValuesOffset + channel * ${sourceCellCount}u + index] = getQuietNaN(index);
    }
  }`
    : '';
  const predictionLoad =
    dtype === 'float16'
      ? 'unpack2x16float(predictions[predictionsOffset + element / 2u])[element % 2u]'
      : 'predictions[predictionsOffset + element]';
  const scanScores = /* wgsl */ `
  var classId = 0u;
  var highest = -3.402823466e+38;
  if (valid) {
    for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
      let prediction = ${
        method === 'bilinear'
          ? `sampleModelBilinear(horizontal, vertical, ${predictionSize[0]}u, channel)`
          : `loadModelSample(nearestModelCell(horizontal, vertical, ${predictionSize[0]}u), channel)`
      };
      if (!prediction.valid) { valid = false; break; }
      if (prediction.value > highest) {
        highest = prediction.value;
        classId = channel;
      }
      ${hasRasterValues ? `rasterValues[rasterValuesOffset + channel * ${sourceCellCount}u + index] = prediction.value;` : ''}
    }
  }
  ${
    softmax
      ? /* wgsl */ `
  if (valid) {
    var denominator = 0.0;
    for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
      let address = rasterValuesOffset + channel * ${sourceCellCount}u + index;
      let score = rasterValues[address];
      var exponent = 0.0;
      // exp(-104) rounds to zero in float32. Avoid overflow before subtracting opposite signs.
      if (!(score < 0.0 && highest > 0.0 && (score <= -104.0 || highest >= 104.0))) {
        exponent = exp(score - highest);
      }
      rasterValues[address] = exponent;
      denominator += exponent;
    }
    for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
      let address = rasterValuesOffset + channel * ${sourceCellCount}u + index;
      rasterValues[address] /= denominator;
    }
  }`
      : ''
  }
  ${invalidValues}`;
  return {
    declarations: /* wgsl */ `
const CHANNEL_COUNT: u32 = ${channelCount}u;
${MODEL_RESAMPLE_WGSL}
fn validPredictionCell(cell: u32) -> bool {
  ${hasPredictionValidity ? `return ${predictionMask};` : predictionMask}
}
${
  dtype !== 'uint32'
    ? /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${hasRasterValues ? GET_QUIET_NAN_SEEDED_WGSL : ''}
${method === 'bilinear' ? getModelBilinearWGSL(probability) : ''}
fn loadModelSample(cell: u32, channel: u32) -> ModelSample {
  if (!validPredictionCell(cell)) { return ModelSample(0.0, false); }
  let element = ${getTensorIndex(layout, 'cell', 'channel', predictionCellCount, channelCount)};
  let value = ${predictionLoad};
  return ModelSample(value, isFiniteValue(value)${probability ? ' && value >= 0.0 && value <= 1.0' : ''});
}`
    : ''
}
`,
    body: /* wgsl */ `
  let column = index % ${sourceGrid.width}u;
  let row = index / ${sourceGrid.width}u;
  let modelColumn = mapModelCenter(column, ${modelSize[0]}u, ${sourceGrid.width}u);
  let modelRow = mapModelCenter(row, ${modelSize[1]}u, ${sourceGrid.height}u);
  let modelCell = modelRow.whole * ${tensorGrid.width}u + modelColumn.whole;
  let horizontal = getModelAxis(modelColumn, ${originTwice[0]}i, ${outputStride}u, ${predictionCropOrigin[0]}u, ${lastColumn}u);
  let vertical = getModelAxis(modelRow, ${originTwice[1]}i, ${outputStride}u, ${predictionCropOrigin[1]}u, ${lastRow}u);
  var valid = inputValidity[inputValidityOffset + modelCell] != 0u
    ${hasSourceValidity ? '&& sourceValidity[sourceValidityOffset + index] != 0u' : ''}
    ${hasPredictionComplete ? '&& predictionComplete[predictionCompleteOffset] == 1u' : ''};
  ${
    dtype === 'uint32'
      ? /* wgsl */ `
  let cell = nearestModelCell(horizontal, vertical, ${predictionSize[0]}u);
  let classId = predictions[predictionsOffset + cell];
  valid = valid && classId < CHANNEL_COUNT && validPredictionCell(cell);`
      : scanScores
  }
  ${hasClassIds ? 'classIds[classIdsOffset + index] = select(0xffffffffu, classId, valid);' : ''}
  pixelValidity[pixelValidityOffset + index] = u32(valid);
`
  };
}
