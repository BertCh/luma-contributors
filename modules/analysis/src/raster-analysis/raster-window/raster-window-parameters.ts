// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NumericRasterData, RasterBandMetadata} from '@loaders.gl/core/loader-utils';
import type {
  GPURasterMetadata,
  GPURasterPixelBounds,
  GPURasterScalarFormat
} from '@luma.gl/graph/gpu-raster';
import {inferCRSRepresentation} from '@math.gl/geospatial/crs';
import {snapshotRasterGrid} from '../raster-band-utils';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  getTypedArrayName,
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const RASTER_WINDOW_ID = 'raster-window';
export const RASTER_WINDOW_WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;
// Match the default loaders.gl pixel limit; a single resident Float32/Int32/Uint32 plane fits.
export const MAXIMUM_RASTER_WINDOW_CELL_COUNT = 16_000_000;
// Bound per-band validation, metadata and the number of copy commands in one graph node.
export const MAXIMUM_RASTER_WINDOW_BAND_COUNT = 256;
// Bound the one contiguous host snapshot and the corresponding immutable GPU copy source.
export const MAXIMUM_RASTER_WINDOW_UPLOAD_BYTES = 128 * 1024 * 1024;
export const RASTER_WINDOW_UPLOAD_WORDS_PER_BAND_CELL = 2;

const DATA_TYPES = {
  uint8: {arrayName: 'Uint8Array', format: 'uint32'},
  uint16: {arrayName: 'Uint16Array', format: 'uint32'},
  uint32: {arrayName: 'Uint32Array', format: 'uint32'},
  int8: {arrayName: 'Int8Array', format: 'sint32'},
  int16: {arrayName: 'Int16Array', format: 'sint32'},
  int32: {arrayName: 'Int32Array', format: 'sint32'},
  float32: {arrayName: 'Float32Array', format: 'float32'},
  float64: {arrayName: 'Float64Array', format: 'float32'}
} as const;

/** All pixel rectangles are half-open in the decoded payload's pixel lattice. */
export type RasterWindowOptions = {
  /** Zero-based payload positions in requested output order. Default is the loader's order. */
  bands?: readonly number[];
  /** Requested window, including halo. It may extend outside the decoded payload. */
  pixelBounds?: GPURasterPixelBounds;
  /** Core within pixelBounds. Its intersection with the payload must be nonempty. */
  corePixelBounds?: GPURasterPixelBounds;
  /** Alpha payload position. Default detects an alpha declaration; null disables alpha masking. */
  alphaBand?: number | null;
};

/** Band allocation and interpretation, in requested output order. */
export type RasterWindowBandDescription = Readonly<{
  id: string;
  format: GPURasterScalarFormat;
  payloadBandIndex: number;
  sourceBandIndex: number;
  scale?: number;
  offset?: number;
}>;

/** Geometry and formats needed to allocate a window's caller-owned destinations. */
export type RasterWindowDescription = Readonly<{
  grid: Readonly<GPURasterMetadata>;
  bands: readonly RasterWindowBandDescription[];
  pixelCount: number;
  requestedPixelBounds: GPURasterPixelBounds;
  /** Actual stored rectangle in decoded payload coordinates. */
  availablePixelBounds: GPURasterPixelBounds;
  /** Clipped core rebased to the resident grid, when a core was supplied. */
  corePixelBounds?: GPURasterPixelBounds;
  /** Effective CRS-coordinate size of output columns and rows, measured from the affine. */
  resolution: readonly [number, number];
  nativeResolution?: readonly [number, number];
  overzoom?: boolean;
}>;

/** Report resident geometry and buffer shapes. The four extremal sample centers must be finite. */
export function describeRasterWindow(
  raster: NumericRasterData,
  options: RasterWindowOptions = {},
  id: string = RASTER_WINDOW_ID
): RasterWindowDescription {
  return planRasterWindow(raster, options, id).description;
}

export function planRasterWindow(
  raster: NumericRasterData,
  options: RasterWindowOptions,
  id: string
) {
  const window = captureConstructionFields(options, [
    'bands',
    'pixelBounds',
    'corePixelBounds',
    'alphaBand'
  ]);
  const captured = captureConstructionFields(raster, [
    'width',
    'height',
    'bandCount',
    'data',
    'dtype',
    'interleaved',
    'bands',
    'validityMasks',
    'noData',
    'transform',
    'pixelRegistration',
    'overview',
    'crs',
    'nativeResolution',
    'overzoom'
  ]);
  const {width, height, bandCount, dtype, interleaved, noData} = captured;
  validateCapacity(id, 'raster.width', width, 1, MAXIMUM_RASTER_WINDOW_CELL_COUNT);
  validateCapacity(id, 'raster.height', height, 1, MAXIMUM_RASTER_WINDOW_CELL_COUNT);
  const sourcePixelCount = width * height;
  validateMaximumCount(id, 'raster cell count', sourcePixelCount, MAXIMUM_RASTER_WINDOW_CELL_COUNT);
  validateCapacity(id, 'raster.bandCount', bandCount, 1, MAXIMUM_RASTER_WINDOW_BAND_COUNT);
  validateRequirement(
    id,
    captured.bands === undefined || captured.bands.length === bandCount,
    `raster.bands must have ${bandCount} entries when supplied`
  );
  validateRequirement(
    id,
    noData == null || typeof noData === 'number',
    'raster.noData must be a number, null or omitted'
  );
  validateRequirement(
    id,
    interleaved === undefined || typeof interleaved === 'boolean',
    'raster.interleaved must be a boolean or omitted'
  );
  validateRequirement(
    id,
    !Array.isArray(captured.data) || captured.data.length === bandCount,
    `raster.data must have ${bandCount} planar arrays or one packed typed array`
  );
  const data = Array.isArray(captured.data) ? [...captured.data] : captured.data;
  const bands = captured.bands?.map(band =>
    captureConstructionFields(band, [
      'index',
      'dtype',
      'scale',
      'offset',
      'noData',
      'colorInterpretation'
    ])
  );
  const validityMasks = captured.validityMasks?.map(mask =>
    captureConstructionFields(mask, [
      'data',
      'band',
      'width',
      'height',
      'offset',
      'pixelStride',
      'rowStride'
    ])
  );
  const fields = {...captured, validityMasks};
  let payload: NumericRasterData;
  if (dtype === 'mixed') {
    validateRequirement(
      id,
      bands !== undefined && Array.isArray(data) && interleaved === false,
      'raster.dtype mixed requires separate planar typed arrays and per-band metadata'
    );
    payload = {...fields, dtype, data, bands, interleaved: false};
  } else {
    validateRequirement(
      id,
      !Array.isArray(data) || !interleaved,
      'raster.data must be one packed typed array when raster.interleaved is true'
    );
    payload = {...fields, dtype, data, bands, interleaved};
  }

  const availableBands = Array.from({length: bandCount}, (_, payloadBandIndex) => {
    const band = bands?.[payloadBandIndex];
    const bandType = band?.dtype ?? dtype;
    const representation = Object.hasOwn(DATA_TYPES, bandType)
      ? DATA_TYPES[bandType as keyof typeof DATA_TYPES]
      : undefined;
    const name = `raster.bands[${payloadBandIndex}]`;
    validateRequirement(
      id,
      representation !== undefined && (dtype === 'mixed' || bandType === dtype),
      `${name}.dtype must describe a supported numeric type matching raster.dtype for homogeneous data`
    );
    const sourceBandIndex = band?.index ?? payloadBandIndex;
    validateCapacity(id, `${name}.index`, sourceBandIndex, 0, Number.MAX_SAFE_INTEGER);
    validateRequirement(
      id,
      band?.noData == null || typeof band.noData === 'number',
      `${name}.noData must be a number, null or omitted`
    );
    validateRequirement(
      id,
      band?.scale === undefined || Number.isFinite(band.scale),
      `${name}.scale must be finite`
    );
    validateRequirement(
      id,
      band?.offset === undefined || Number.isFinite(band.offset),
      `${name}.offset must be finite`
    );

    const plane = Array.isArray(data) ? data[payloadBandIndex] : data;
    const expectedLength = Array.isArray(data) ? sourcePixelCount : sourcePixelCount * bandCount;
    const arrayName = getTypedArrayName(plane);
    validateRequirement(
      id,
      arrayName === representation.arrayName ||
        (bandType === 'uint8' && arrayName === 'Uint8ClampedArray'),
      `raster.data for payload band ${payloadBandIndex} must be a ${bandType} typed array`
    );
    validateRequirement(
      id,
      plane.length === expectedLength,
      `raster.data for payload band ${payloadBandIndex} must have ${expectedLength} samples`
    );

    return Object.freeze({
      id: `band-${payloadBandIndex}`,
      format: representation.format,
      payloadBandIndex,
      sourceBandIndex,
      scale: band?.scale,
      offset: band?.offset
    });
  });

  for (const [maskIndex, mask] of (validityMasks ?? []).entries()) {
    const name = `raster.validityMasks[${maskIndex}]`;
    validateCapacity(id, `${name}.width`, mask.width, 1, width);
    validateCapacity(id, `${name}.height`, mask.height, 1, height);
    if (mask.band !== undefined) validateCapacity(id, `${name}.band`, mask.band, 0, bandCount - 1);
    const offset = mask.offset ?? 0;
    const pixelStride = mask.pixelStride ?? 1;
    const rowStride = mask.rowStride ?? mask.width;
    validateCapacity(id, `${name}.offset`, offset, 0, Number.MAX_SAFE_INTEGER);
    validateCapacity(id, `${name}.pixelStride`, pixelStride, 1, Number.MAX_SAFE_INTEGER);
    validateCapacity(id, `${name}.rowStride`, rowStride, 1, Number.MAX_SAFE_INTEGER);
    const lastIndex = offset + (mask.height - 1) * rowStride + (mask.width - 1) * pixelStride;
    validateRequirement(
      id,
      getTypedArrayName(mask.data) === 'Uint8Array' && lastIndex < mask.data.length,
      `${name}.data must be a Uint8Array covering the declared offset, extent and strides`
    );
  }

  const selection = window.bands
    ? [...window.bands]
    : availableBands.map(band => band.payloadBandIndex);
  validateCapacity(id, 'bands.length', selection.length, 1, bandCount);
  validateRequirement(
    id,
    new Set(selection).size === selection.length,
    'bands must contain unique payload positions'
  );
  const selectedBands = selection.map((band, index) => {
    validateCapacity(id, `bands[${index}]`, band, 0, bandCount - 1);
    return availableBands[band];
  });
  const alphaBand = resolveAlphaBand(id, bandCount, bands, window.alphaBand);

  const payloadBounds: GPURasterPixelBounds = [0, 0, width, height];
  const requestedPixelBounds = snapshotPixelBounds(
    id,
    'pixelBounds',
    window.pixelBounds ?? payloadBounds
  );
  const availablePixelBounds = intersectPixelBounds(payloadBounds, requestedPixelBounds);
  validateRequirement(
    id,
    availablePixelBounds !== undefined,
    'pixelBounds must intersect the decoded raster'
  );
  const [left, top, right, bottom] = availablePixelBounds;
  let corePixelBounds: GPURasterPixelBounds | undefined;
  if (window.corePixelBounds) {
    const core = snapshotPixelBounds(id, 'corePixelBounds', window.corePixelBounds);
    validateRequirement(
      id,
      core[0] >= requestedPixelBounds[0] &&
        core[1] >= requestedPixelBounds[1] &&
        core[2] <= requestedPixelBounds[2] &&
        core[3] <= requestedPixelBounds[3],
      'corePixelBounds must be contained in pixelBounds'
    );
    const clippedCore = intersectPixelBounds(core, availablePixelBounds);
    validateRequirement(
      id,
      clippedCore !== undefined,
      'corePixelBounds must intersect the decoded raster'
    );
    corePixelBounds = Object.freeze([
      clippedCore[0] - left,
      clippedCore[1] - top,
      clippedCore[2] - left,
      clippedCore[3] - top
    ] as const);
  }

  const outputWidth = right - left;
  const outputHeight = bottom - top;
  const pixelCount = outputWidth * outputHeight;
  const uploadBytes =
    (RASTER_WINDOW_UPLOAD_WORDS_PER_BAND_CELL * pixelCount * selectedBands.length + 1) *
    RASTER_WINDOW_WORD_BYTES;
  validateMaximumCount(
    id,
    'selected raster upload byteLength',
    uploadBytes,
    MAXIMUM_RASTER_WINDOW_UPLOAD_BYTES
  );

  const grid = describeGrid(payload, id, outputWidth, outputHeight, left, top);
  const resolution = Object.freeze([
    Math.hypot(grid.affine[0], grid.affine[3]),
    Math.hypot(grid.affine[1], grid.affine[4])
  ] as const);
  validateRequirement(
    id,
    resolution.every(value => Number.isFinite(value) && value > 0),
    'raster.transform must produce positive finite pixel spacing'
  );
  const nativeResolution =
    payload.nativeResolution && Object.freeze([...payload.nativeResolution] as const);
  validateRequirement(
    id,
    !nativeResolution ||
      (nativeResolution.length === 2 &&
        nativeResolution.every(value => Number.isFinite(value) && value > 0)),
    'raster.nativeResolution must contain two positive finite spacings'
  );
  const description: RasterWindowDescription = Object.freeze({
    grid,
    bands: Object.freeze(selectedBands),
    pixelCount,
    requestedPixelBounds,
    availablePixelBounds,
    corePixelBounds,
    resolution,
    nativeResolution,
    overzoom: payload.overzoom
  });
  return {description, alphaBand, uploadBytes, payload};
}

function resolveAlphaBand(
  id: string,
  bandCount: number,
  bands: readonly RasterBandMetadata[] | undefined,
  alphaBand: number | null | undefined
): number | undefined {
  if (alphaBand === null) return undefined;
  if (alphaBand !== undefined) {
    validateCapacity(id, 'alphaBand', alphaBand, 0, bandCount - 1);
    return alphaBand;
  }
  const positions =
    bands?.flatMap((band, index) => (band.colorInterpretation === 'alpha' ? [index] : [])) ?? [];
  validateRequirement(
    id,
    positions.length <= 1,
    'alphaBand must be explicit when raster.bands declares more than one alpha band'
  );
  return positions[0];
}

function snapshotPixelBounds(
  id: string,
  name: string,
  bounds: GPURasterPixelBounds
): GPURasterPixelBounds {
  const snapshot = [...bounds] as const;
  validateRequirement(
    id,
    snapshot.length === 4 &&
      snapshot.every(Number.isSafeInteger) &&
      snapshot[0] < snapshot[2] &&
      snapshot[1] < snapshot[3],
    `${name} must be an increasing half-open rectangle of safe integer coordinates`
  );
  return Object.freeze(snapshot);
}

function intersectPixelBounds(
  first: GPURasterPixelBounds,
  second: GPURasterPixelBounds
): GPURasterPixelBounds | undefined {
  const left = Math.max(first[0], second[0]);
  const top = Math.max(first[1], second[1]);
  const right = Math.min(first[2], second[2]);
  const bottom = Math.min(first[3], second[3]);
  return left < right && top < bottom
    ? Object.freeze([left, top, right, bottom] as const)
    : undefined;
}

function describeGrid(
  raster: NumericRasterData,
  id: string,
  width: number,
  height: number,
  left: number,
  top: number
): Readonly<GPURasterMetadata> {
  const {transform, pixelRegistration = 'area', overview, crs} = raster;
  validateRequirement(
    id,
    transform?.length === 6 && transform.every(Number.isFinite),
    'raster.transform must contain six finite affine coefficients'
  );
  const [columnScale, rowShear, originX, columnShear, rowScale, originY] = transform;
  const determinant = columnScale * rowScale - rowShear * columnShear;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'raster.transform must be invertible with a finite determinant'
  );
  const translatedX = originX + columnScale * left + rowShear * top;
  const translatedY = originY + columnShear * left + rowScale * top;
  validateRequirement(
    id,
    Number.isFinite(translatedX) && Number.isFinite(translatedY),
    'raster.transform must produce a finite clipped window origin'
  );
  validateRequirement(
    id,
    pixelRegistration === 'area' || pixelRegistration === 'point',
    'raster.pixelRegistration must be area or point'
  );
  const centerOffset = pixelRegistration === 'area' ? 0.5 : 0;
  for (const column of [centerOffset, width - 1 + centerOffset]) {
    for (const row of [centerOffset, height - 1 + centerOffset]) {
      // Match GPURaster.getPixelWorldPosition's evaluation order at the four extrema.
      const sampleX = columnScale * column + rowShear * row + translatedX;
      const sampleY = columnShear * column + rowScale * row + translatedY;
      validateRequirement(
        id,
        Number.isFinite(sampleX) && Number.isFinite(sampleY),
        'raster.transform must produce finite extremal sample centers in the clipped window'
      );
    }
  }
  if (overview !== undefined)
    validateCapacity(id, 'raster.overview', overview, 0, Number.MAX_SAFE_INTEGER);
  let coordinateReferenceSystem: GPURasterMetadata['coordinateReferenceSystem'];
  if (typeof crs === 'string') {
    const representation = inferCRSRepresentation(crs);
    validateRequirement(
      id,
      representation === 'identifier' || representation === 'wkt',
      'raster.crs must be a CRS identifier, WKT or PROJJSON'
    );
    coordinateReferenceSystem = representation === 'wkt' ? {wellKnownText: crs} : {authority: crs};
  } else if (crs !== undefined) {
    coordinateReferenceSystem = {projectionJson: {...crs}};
  }
  return snapshotRasterGrid({
    width,
    height,
    affine: [columnScale, rowShear, translatedX, columnShear, rowScale, translatedY],
    pixelInterpretation: pixelRegistration,
    level: overview,
    coordinateReferenceSystem
  });
}
