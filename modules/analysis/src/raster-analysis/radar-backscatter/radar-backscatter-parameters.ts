// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';

/** One scalar band occupies at most 64 MiB before alignment. Coordinates also fit signed WGSL indices. */
export const MAXIMUM_RADAR_PIXEL_COUNT = 2 ** 24;
/** Last float32 dB value before exponent rounding can reach 128 for a finite power. */
export const MAXIMUM_RADAR_DECIBELS = 385.318359375;
/** Bounds each of the Lee kernel's neighborhood walks to at most 17 by 17 samples. */
export const MAXIMUM_LEE_RADIUS = 8;

export type RadarBackscatterEncoding = 'intensity' | 'decibels';
export type LeeSpeckleBorderMode = 'nodata' | 'clamp';

export const RASTER_BACKSCATTER_ID = 'raster-backscatter';
export const LEE_SPECKLE_FILTER_ID = 'lee-speckle-filter';
export const TESSERA_RADAR_PACK_ID = 'tessera-radar-pack';

/** Exact-length packed outputs on the source grid, with NaN and zero validity for missing cells. */
export type GPURasterBackscatterOutput = {
  values: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  /** One after classifying the whole grid, including nodata. Zero for invalid parameters or input certificate. */
  status: Required<GPUCompletenessStatusPort>;
};

export type RadarBandProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: GPURasterBufferBand<'float32'>;
  /** If supplied, a value other than one suppresses all cells and clears output.status.complete. */
  inputComplete?: GraphDataView<'uint32'>;
  output: GPURasterBackscatterOutput;
};

/** Packs one float32 word containing the relative variance of unit-mean multiplicative noise. */
export function getGPURasterLeeSpeckleFilterParameterValues(noiseVariance: number): Float32Array {
  validateRequirement(
    LEE_SPECKLE_FILTER_ID,
    Number.isFinite(noiseVariance) &&
      noiseVariance >= 0 &&
      Number.isFinite(Math.fround(noiseVariance)),
    'noiseVariance must be nonnegative and finite in float32'
  );
  return new Float32Array([noiseVariance]);
}

export function captureRadarGrid(id: string, sourceGrid: GPURasterMetadata) {
  validateRequirement(
    id,
    sourceGrid && typeof sourceGrid === 'object',
    'grid must supply raster metadata'
  );
  const fields = captureConstructionFields(sourceGrid, [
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
    Array.isArray(fields.affine) &&
      fields.affine.length === 6 &&
      fields.affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  const [columnX, rowX, , columnY, rowY] = fields.affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must have a finite nonzero determinant'
  );
  validateRequirement(
    id,
    fields.pixelInterpretation === 'area' || fields.pixelInterpretation === 'point',
    "grid.pixelInterpretation must be 'area' or 'point'"
  );
  validateRequirement(
    id,
    fields.level === undefined || (Number.isSafeInteger(fields.level) && fields.level >= 0),
    'grid.level must be a nonnegative safe integer'
  );
  const origin = fields.levelZeroOrigin;
  validateRequirement(
    id,
    origin === undefined ||
      (Array.isArray(origin) &&
        origin.length === 2 &&
        Number.isFinite(origin[0]) &&
        Number.isFinite(origin[1])),
    'grid.levelZeroOrigin must contain two finite coordinates'
  );
  const grid = snapshotRasterGrid(fields);
  const pixelCount = validateRasterGrid(id, grid);
  validateCapacity(id, 'grid pixel count', pixelCount, 1, MAXIMUM_RADAR_PIXEL_COUNT);
  return {grid, pixelCount};
}

export function captureRadarBand(
  id: string,
  path: string,
  input: GPURasterBufferBand<'float32'>,
  pixelCount: number
) {
  validateRequirement(
    id,
    input && typeof input === 'object',
    `${path} must supply a float32 buffer band`
  );
  const {format, storage, validity, noDataValue, scale, offset} = captureConstructionFields(input, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(id, format === 'float32', `${path}.format must be float32`);
  validateRequirement(id, storage?.kind === 'buffer', `${path}.storage must be a buffer`);
  validateRequirement(id, scale === undefined || scale === 1, `${path}.scale must equal 1`);
  validateRequirement(id, offset === undefined || offset === 0, `${path}.offset must equal 0`);
  validateRequirement(
    id,
    noDataValue === undefined ||
      (typeof noDataValue === 'number' &&
        (Number.isNaN(noDataValue) || Number.isFinite(Math.fround(noDataValue)))),
    `${path}.noDataValue must be finite in float32 or NaN`
  );
  const {values} = captureConstructionFields(storage, ['values']);
  validateRadarView(id, `${path}.storage.values`, values, 'float32', pixelCount);
  if (validity !== undefined) {
    validateRadarView(id, `${path}.validity`, validity, 'uint32', pixelCount);
  }
  return {
    values,
    validity,
    // Nonfinite values are already rejected by the shader.
    noDataValue:
      noDataValue !== undefined && Number.isFinite(noDataValue)
        ? Math.fround(noDataValue)
        : undefined
  };
}

export function captureRadarOutput(
  id: string,
  source: GPURasterBackscatterOutput,
  pixelCount: number
) {
  validateRequirement(
    id,
    source && typeof source === 'object',
    'output must supply values, validity and status.complete'
  );
  const {values, validity, status} = captureConstructionFields(source, [
    'values',
    'validity',
    'status'
  ]);
  validateRadarView(id, 'output.values', values, 'float32', pixelCount);
  validateRadarView(id, 'output.validity', validity, 'uint32', pixelCount);
  const complete = captureRadarComplete(id, status);
  return {values, validity, complete};
}

export function captureRadarComplete(id: string, status: Required<GPUCompletenessStatusPort>) {
  validateRequirement(
    id,
    status && typeof status === 'object',
    'output.status must supply complete'
  );
  const {complete} = captureWritableStatusFields(id, status, ['complete']);
  validateRadarView(id, 'output.status.complete', complete, 'uint32', 1);
  return complete;
}

export function validateRadarView(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: id}, path);
  validateViewLength(id, path, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${path} must include Buffer.STORAGE usage`
  );
}

export function resolveRadarBandPlan(
  id: string,
  fields: Pick<RadarBandProps, 'grid' | 'input' | 'inputComplete' | 'output'>,
  parameters?: GraphDataView<'float32'>
) {
  const {grid, pixelCount} = captureRadarGrid(id, fields.grid);
  const input = captureRadarBand(id, 'input', fields.input, pixelCount);
  const {inputComplete} = fields;
  if (inputComplete !== undefined)
    validateRadarView(id, 'inputComplete', inputComplete, 'uint32', 1);
  const output = captureRadarOutput(id, fields.output, pixelCount);
  const inputs = {
    'input.storage.values': input.values,
    'input.validity': input.validity,
    inputComplete,
    parameters
  };
  const outputs = {
    'output.values': output.values,
    'output.validity': output.validity,
    'output.status.complete': output.complete
  };
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const band: GPURasterBufferBand<'float32'> & {validity: GraphDataView<'uint32'>} = Object.freeze({
    id,
    format: 'float32',
    storage: Object.freeze({kind: 'buffer', values: output.values}),
    validity: output.validity
  });
  return {id, grid, pixelCount, input, inputComplete, output, band, views: {...inputs, ...outputs}};
}

export type RadarBandPlan = ReturnType<typeof resolveRadarBandPlan>;
