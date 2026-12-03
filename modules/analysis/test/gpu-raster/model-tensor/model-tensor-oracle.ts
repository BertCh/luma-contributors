// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUModelCapability,
  GPUModelTensorDtype,
  GPUModelTensorSize
} from '../../../src/raster-analysis/model-tensor/model-capability';

export type ReferenceBand = {
  name: string;
  format?: 'float32' | 'uint32' | 'sint32';
  values: ArrayLike<number>;
  validity?: ArrayLike<number>;
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

type Method = 'nearest' | 'bilinear';
type ReadCell = (column: number, row: number) => number | undefined;

function encodeRasterValue(value: number, format: ReferenceBand['format']): number {
  if (format === 'uint32') return value >>> 0;
  if (format === 'sint32') return value | 0;
  return Math.fround(value);
}

function encodeTensorValue(value: number, dtype: GPUModelTensorDtype | 'uint32'): number {
  if (dtype === 'uint32') return value;
  if (dtype === 'float32') return Math.fround(value);
  if (!Number.isFinite(value) || value === 0) return value;
  const magnitude = Math.abs(value);
  const step = 2 ** (Math.max(-14, Math.floor(Math.log2(magnitude))) - 10);
  const units = magnitude / step;
  const lower = Math.floor(units);
  const fraction = units - lower;
  const rounded = (lower + Number(fraction > 0.5 || (fraction === 0.5 && lower % 2 !== 0))) * step;
  return Math.sign(value) * (rounded > 65504 ? Infinity : rounded);
}

function resizeAt(
  column: number,
  row: number,
  [width, height]: GPUModelTensorSize,
  method: Method,
  read: ReadCell
) {
  const horizontal = Math.max(0, Math.min(column, width - 1));
  const vertical = Math.max(0, Math.min(row, height - 1));
  if (method === 'nearest') return read(Math.round(horizontal), Math.round(vertical));
  // Separable interpolation makes zero-weight taps unreachable, even when the boundary is invalid.
  const interpolate = (coordinate: number, valueAt: (position: number) => number | undefined) => {
    const lower = Math.floor(coordinate);
    const first = valueAt(lower);
    const fraction = coordinate - lower;
    if (first === undefined || fraction === 0) return first;
    const second = valueAt(lower + 1);
    return second === undefined ? undefined : first + (second - first) * fraction;
  };
  return interpolate(vertical, sampleRow =>
    interpolate(horizontal, sampleColumn => read(sampleColumn, sampleRow))
  );
}

function reflect(index: number, length: number): number {
  if (length === 1) return 0;
  let position = 0;
  let step = 1;
  for (let stepIndex = 0; stepIndex < index; stepIndex++) {
    position += step;
    if (position === 0 || position === length - 1) step *= -1;
  }
  return position;
}

function paddedSize([width, height]: GPUModelTensorSize, multiple: number): GPUModelTensorSize {
  const roundUp = (size: number) => size + ((multiple - (size % multiple)) % multiple);
  return [roundUp(width), roundUp(height)];
}

/** Independent float64 reference for one input tile. */
export function prepareModelTileOnCPU(options: {
  model: GPUModelCapability;
  sourceSize: GPUModelTensorSize;
  modelSize: GPUModelTensorSize;
  bands: readonly ReferenceBand[];
  method?: Method;
  fillValue?: number;
}) {
  const {model, modelSize, sourceSize, bands, method = 'bilinear', fillValue = 0} = options;
  const [sourceWidth, sourceHeight] = sourceSize;
  const [width, height] = paddedSize(modelSize, model.input.paddingMultiple);
  const [modelWidth, modelHeight] = modelSize;
  const channelCount = model.input.bands.length;
  const values = new Float64Array(width * height * channelCount);
  const validity = new Uint32Array(width * height);
  const orderedBands = model.input.bands.map(({name}) => bands.find(band => band.name === name)!);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const inside = column < modelWidth && row < modelHeight;
      if (!inside && model.input.padding === 'zero') continue;
      const sourceColumn =
        model.input.padding === 'reflect'
          ? reflect(column, modelWidth)
          : Math.min(column, modelWidth - 1);
      const sourceRow =
        model.input.padding === 'reflect'
          ? reflect(row, modelHeight)
          : Math.min(row, modelHeight - 1);
      const rasterColumn = ((2 * sourceColumn + 1) * sourceWidth - modelWidth) / (2 * modelWidth);
      const rasterRow = ((2 * sourceRow + 1) * sourceHeight - modelHeight) / (2 * modelHeight);
      const pixel = row * width + column;
      let valid = inside;
      for (const [channel, band] of orderedBands.entries()) {
        const {normalization} = model.input.bands[channel];
        const calibrated = resizeAt(
          rasterColumn,
          rasterRow,
          sourceSize,
          method,
          (tapColumn, tapRow) => {
            const tap = tapRow * sourceWidth + tapColumn;
            const raw = encodeRasterValue(band.values[tap], band.format);
            const nodata =
              band.noDataValue === undefined
                ? undefined
                : encodeRasterValue(band.noDataValue, band.format);
            if (!Number.isFinite(raw) || raw === nodata || band.validity?.[tap] === 0)
              return undefined;
            return raw * (band.scale ?? 1) + (band.offset ?? 0);
          }
        );
        const normalized =
          calibrated === undefined
            ? NaN
            : normalization.kind === 'mean-std'
              ? (calibrated - normalization.mean) / normalization.standardDeviation
              : (calibrated - normalization.minimum) /
                (normalization.maximum - normalization.minimum);
        const usable =
          Number.isFinite(normalized) &&
          (model.input.dtype !== 'float16' || Math.abs(normalized) <= 65504);
        valid = valid && usable;
        const destination =
          model.input.layout === 'NCHW'
            ? channel * width * height + pixel
            : pixel * channelCount + channel;
        values[destination] = encodeTensorValue(usable ? normalized : fillValue, model.input.dtype);
      }
      validity[pixel] = Number(valid);
    }
  }
  return {values, validity};
}

/** Independent float64 reference for predictions, with inputs decoded into numeric elements. */
export function restoreModelTileOnCPU(options: {
  model: GPUModelCapability;
  sourceSize: GPUModelTensorSize;
  modelSize: GPUModelTensorSize;
  predictions: ArrayLike<number>;
  inputValidity: ArrayLike<number>;
  predictionValidity?: ArrayLike<number>;
  sourceValidity?: ArrayLike<number>;
  predictionComplete?: number;
  method?: Method;
  softmax?: boolean;
}) {
  const {
    model,
    sourceSize,
    modelSize,
    predictions,
    inputValidity,
    predictionValidity,
    sourceValidity,
    predictionComplete = 1,
    softmax
  } = options;
  const [paddedWidth, paddedHeight] = paddedSize(modelSize, model.input.paddingMultiple);
  const schema = model.output;
  const {outputStride: stride} = schema;
  const [sourceWidth, sourceHeight] = sourceSize;
  const [modelWidth, modelHeight] = modelSize;
  const placement = schema.predictionGrid;
  const extent = placement?.kind === 'explicit' ? placement.extent : undefined;
  const [predictionWidth, predictionHeight] =
    typeof extent === 'function'
      ? extent([paddedWidth, paddedHeight])
      : (extent ?? [Math.ceil(paddedWidth / stride), Math.ceil(paddedHeight / stride)]);
  const [originX, originY] =
    placement?.kind === 'explicit' ? placement.origin : [(stride - 1) / 2, (stride - 1) / 2];
  const retained = (size: number, origin: number, support: number) =>
    Array.from({length: size}, (_, index) => index).filter(index => {
      const center = origin + index * stride;
      return center + stride / 2 > -0.5 && center - stride / 2 < support - 0.5;
    });
  const columns = retained(predictionWidth, originX, modelWidth);
  const rows = retained(predictionHeight, originY, modelHeight);
  const crop: GPUModelTensorSize = [columns.length, rows.length];
  const isLabel = schema.kind === 'class-id';
  const method = options.method ?? (isLabel ? 'nearest' : 'bilinear');
  const names = schema.kind === 'regression' ? schema.bandNames : schema.classNames;
  const cellCount = sourceWidth * sourceHeight;
  const channelCount = isLabel ? 1 : names.length;
  const validity = new Uint32Array(cellCount);
  const values = new Float64Array(isLabel ? 0 : cellCount * channelCount).fill(NaN);
  const classIds = new Uint32Array(cellCount).fill(0xffffffff);

  for (let row = 0; row < sourceHeight; row++) {
    for (let column = 0; column < sourceWidth; column++) {
      const pixel = row * sourceWidth + column;
      if (predictionComplete !== 1 || sourceValidity?.[pixel] === 0) continue;
      const modelCenterX = ((column + 0.5) * modelWidth) / sourceWidth;
      const modelCenterY = ((row + 0.5) * modelHeight) / sourceHeight;
      const inputCell = Math.floor(modelCenterY) * paddedWidth + Math.floor(modelCenterX);
      if (inputValidity[inputCell] === 0) continue;
      const scores = Array.from({length: channelCount}, (_, channel) =>
        resizeAt(
          (modelCenterX - 0.5 - originX) / stride - columns[0],
          (modelCenterY - 0.5 - originY) / stride - rows[0],
          crop,
          method,
          (tapColumn, tapRow) => {
            const predictionColumn = columns[tapColumn];
            const predictionRow = rows[tapRow];
            const tap = predictionRow * predictionWidth + predictionColumn;
            const nearestInputColumn = Math.max(
              0,
              Math.min(modelWidth - 1, Math.round(originX + predictionColumn * stride))
            );
            const nearestInputRow = Math.max(
              0,
              Math.min(modelHeight - 1, Math.round(originY + predictionRow * stride))
            );
            const support =
              predictionValidity?.[tap] ??
              inputValidity[nearestInputRow * paddedWidth + nearestInputColumn];
            if (support === 0) return undefined;
            const element =
              schema.layout === 'NHWC'
                ? tap * channelCount + channel
                : channel * predictionWidth * predictionHeight + tap;
            const score = encodeTensorValue(predictions[element], schema.dtype);
            if (!Number.isFinite(score)) return undefined;
            if (schema.kind === 'probability' && (score < 0 || score > 1)) return undefined;
            if (isLabel && score >= names.length) return undefined;
            return score;
          }
        )
      );
      if (!scores.every(score => score !== undefined)) continue;
      validity[pixel] = 1;
      const best = Math.max(...scores);
      classIds[pixel] = isLabel ? best : scores.indexOf(best);
      if (isLabel) continue;
      const weights = softmax ? scores.map(score => Math.exp(score - best)) : scores;
      const divisor = softmax ? weights.reduce((sum, weight) => sum + weight, 0) : 1;
      for (const [channel, weight] of weights.entries()) {
        values[channel * cellCount + pixel] = weight / divisor;
      }
    }
  }
  return {values, validity, classIds};
}
