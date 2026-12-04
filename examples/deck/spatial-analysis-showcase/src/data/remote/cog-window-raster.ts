// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  isRasterSampleValid,
  type NumericRasterData,
  type RasterAffineTransform,
  type RasterBandMetadata,
  type RasterBoundingBox,
  type RasterSourceMetadata,
  type TypedArray
} from '@loaders.gl/core/loader-utils';
import type {CogWindowOptions} from './cog';
import type {CogWindowPlan} from './cog-native-window';

const BAND_ARRAY_TYPES = {
  uint8: Uint8Array,
  uint16: Uint16Array,
  uint32: Uint32Array,
  int8: Int8Array,
  int16: Int16Array,
  int32: Int32Array,
  float32: Float32Array,
  float64: Float64Array
} as const;
const MAXIMUM_COG_WINDOW_DECODED_BYTES = 256 * 1024 * 1024;
const CELLS_PER_RESIZE_TASK = 8192;

export function getCogBandMetadata(
  metadata: RasterSourceMetadata,
  bands: number[]
): RasterBandMetadata[] {
  return bands.map(
    index => metadata.bands?.[index] ?? {index, dtype: metadata.dtype, noData: metadata.noData}
  );
}

export function getCogBands(raster: NumericRasterData): TypedArray[] {
  return Array.isArray(raster.data) ? raster.data : [raster.data];
}

export function validateCogDecodedBytes(bands: RasterBandMetadata[], length: number): void {
  const bytesPerCell = bands.reduce(
    (total, band) => total + BAND_ARRAY_TYPES[band.dtype].BYTES_PER_ELEMENT + 1,
    0
  );
  if (
    !Number.isSafeInteger(length) ||
    length < 1 ||
    bytesPerCell * length > MAXIMUM_COG_WINDOW_DECODED_BYTES
  )
    throw new Error(
      `COG window samples and validity must fit in ${MAXIMUM_COG_WINDOW_DECODED_BYTES} bytes`
    );
}

export function allocateCogBands(bands: RasterBandMetadata[], length: number): TypedArray[] {
  validateCogDecodedBytes(bands, length);
  return bands.map(band => new BAND_ARRAY_TYPES[band.dtype](length));
}

export function translateCogTransform(
  transform: RasterAffineTransform | undefined,
  column: number,
  row: number,
  columnRatio = 1,
  rowRatio = 1
): RasterAffineTransform | undefined {
  if (!transform) return undefined;
  const [columnX, rowX, originX, columnY, rowY, originY] = transform;
  return [
    columnX * columnRatio,
    rowX * rowRatio,
    originX + column * columnX + row * rowX,
    columnY * columnRatio,
    rowY * rowRatio,
    originY + column * columnY + row * rowY
  ];
}

export function makeCogPayload({
  metadata,
  plan,
  bands,
  data,
  width,
  height,
  transform,
  validity,
  derived = false
}: {
  metadata: RasterSourceMetadata;
  plan: CogWindowPlan;
  bands: RasterBandMetadata[];
  data: TypedArray[];
  width: number;
  height: number;
  transform?: RasterAffineTransform;
  validity?: Uint8Array[];
  derived?: boolean;
}): NumericRasterData {
  const nativeSpacing = plan.resolution;
  const nativeResolution: [number, number] | undefined = nativeSpacing && [
    Math.abs(nativeSpacing[0]),
    Math.abs(nativeSpacing[1])
  ];
  const resolution: [number, number] | undefined = transform && [
    Math.hypot(transform[0], transform[3]),
    Math.hypot(transform[1], transform[4])
  ];
  const fields = {
    data,
    width,
    height,
    bandCount: bands.length,
    interleaved: false as const,
    bands: derived ? bands.map(band => ({...band, noData: null})) : bands,
    noData: derived ? null : (metadata.noData ?? null),
    crs: metadata.crs,
    transform,
    boundingBox: transform && getCogBounds(transform, width, height),
    pixelRegistration: 'area' as const,
    overview: plan.index,
    resolution,
    nativeResolution,
    overzoom:
      nativeResolution &&
      resolution &&
      (nativeResolution[0] > resolution[0] || nativeResolution[1] > resolution[1]),
    validityMasks: validity?.map((mask, band) => ({data: mask, width, height, band})),
    provenance: {sourceType: 'geotiff'},
    ownership: 'owned' as const
  };
  const {dtype} = bands[0];
  return bands.every(band => band.dtype === dtype)
    ? {...fields, dtype}
    : {...fields, dtype: 'mixed'};
}

function getCogBounds(
  transform: RasterAffineTransform,
  width: number,
  height: number
): RasterBoundingBox {
  const [columnX, rowX, originX, columnY, rowY, originY] = transform;
  const x = [
    originX,
    originX + columnX * width,
    originX + rowX * height,
    originX + columnX * width + rowX * height
  ];
  const y = [
    originY,
    originY + columnY * width,
    originY + rowY * height,
    originY + columnY * width + rowY * height
  ];
  return [
    [Math.min(...x), Math.min(...y)],
    [Math.max(...x), Math.max(...y)]
  ];
}

export async function prepareCogRaster(
  metadata: RasterSourceMetadata,
  plan: CogWindowPlan,
  selectedBands: number[],
  native: NumericRasterData | undefined,
  width: number,
  height: number,
  options: Pick<CogWindowOptions, 'signal' | 'fillValue' | 'resampleMethod'>
): Promise<NumericRasterData> {
  const [left, top, right, bottom] = plan.window;
  const [clipLeft, clipTop, clipRight, clipBottom] = plan.clippedWindow ?? plan.window;
  const nativeWidth = right - left;
  const nativeHeight = bottom - top;
  const clipping =
    clipLeft !== left || clipTop !== top || clipRight !== right || clipBottom !== bottom;
  const alpha =
    native?.bands?.flatMap((band, index) =>
      band.colorInterpretation === 'alpha' ? [index] : []
    ) ?? [];
  if (native && !clipping && !alpha.length && width === nativeWidth && height === nativeHeight)
    return native;

  const bandMetadata =
    native?.bands?.slice(0, selectedBands.length) ?? getCogBandMetadata(metadata, selectedBands);
  const source = native ? getCogBands(native) : [];
  const data = allocateCogBands(bandMetadata, width * height);
  const validity = data.map(() => new Uint8Array(width * height));
  const fill = (options.fillValue ?? metadata.noData) || 0;
  const columnRatio = nativeWidth / width;
  const rowRatio = nativeHeight / height;
  const bilinear = options.resampleMethod === 'bilinear';
  for (const [band, plane] of data.entries()) {
    options.signal?.throwIfAborted();
    if (!native) {
      plane.fill(fill);
      continue;
    }
    await samplePlane(native, plane, validity[band], band);
  }
  options.signal?.throwIfAborted();
  // The legacy resampler starts at source sample center zero on each axis.
  const transform = translateCogTransform(
    native?.transform ?? plan.transform,
    (native ? left - clipLeft : left) + (1 - columnRatio) / 2,
    (native ? top - clipTop : top) + (1 - rowRatio) / 2,
    columnRatio,
    rowRatio
  );
  return makeCogPayload({
    metadata: {...metadata, crs: native?.crs ?? metadata.crs},
    plan,
    bands: bandMetadata,
    data,
    width,
    height,
    transform,
    validity,
    derived: true
  });

  async function samplePlane(
    raster: NumericRasterData,
    plane: TypedArray,
    mask: Uint8Array,
    band: number
  ): Promise<void> {
    const sourcePlane = source[band];
    // Coerce the fill to the original sample representation before interpolation.
    plane[0] = fill;
    const fillSample = plane[0];
    const gateWithAlpha = !alpha.includes(band);
    for (let start = 0; start < plane.length; start += CELLS_PER_RESIZE_TASK) {
      if (start) await new Promise<void>(resolve => setTimeout(resolve, 0));
      options.signal?.throwIfAborted();
      const end = Math.min(start + CELLS_PER_RESIZE_TASK, plane.length);
      for (let index = start; index < end; index++) {
        const sourceRow = Math.floor(index / width) * rowRatio;
        const sourceColumn = (index % width) * columnRatio;
        const firstRow = top + getSampleIndex(sourceRow, nativeHeight, bilinear);
        const firstColumn = left + getSampleIndex(sourceColumn, nativeWidth, bilinear);
        const first = read(firstColumn, firstRow);
        const firstValid = valid(firstColumn, firstRow);
        if (!bilinear) {
          plane[index] = first;
          mask[index] = Number(firstValid);
          continue;
        }
        const lastColumn = left + Math.min(Math.ceil(sourceColumn), nativeWidth - 1);
        const lastRow = top + Math.min(Math.ceil(sourceRow), nativeHeight - 1);
        const columnFraction = sourceColumn % 1;
        const rowFraction = sourceRow % 1;
        plane[index] = interpolate(
          interpolate(first, read(lastColumn, firstRow), columnFraction),
          interpolate(read(firstColumn, lastRow), read(lastColumn, lastRow), columnFraction),
          rowFraction
        );
        mask[index] = Number(
          firstValid &&
            valid(lastColumn, firstRow) &&
            valid(firstColumn, lastRow) &&
            valid(lastColumn, lastRow)
        );
      }
    }

    function read(column: number, row: number): number {
      return column >= clipLeft && column < clipRight && row >= clipTop && row < clipBottom
        ? sourcePlane[(row - clipTop) * raster.width + column - clipLeft]
        : fillSample;
    }

    function valid(column: number, row: number): boolean {
      const sourceColumn = column - clipLeft;
      const sourceRow = row - clipTop;
      return (
        isRasterSampleValid(raster, sourceColumn, sourceRow, band) &&
        (!gateWithAlpha ||
          alpha.every(
            alphaBand =>
              source[alphaBand][sourceRow * raster.width + sourceColumn] > 0 &&
              isRasterSampleValid(raster, sourceColumn, sourceRow, alphaBand)
          ))
      );
    }
  }
}

function getSampleIndex(coordinate: number, size: number, bilinear: boolean): number {
  return Math.min(bilinear ? Math.floor(coordinate) : Math.round(coordinate), size - 1);
}

function interpolate(first: number, second: number, fraction: number): number {
  return (1 - fraction) * first + fraction * second;
}
