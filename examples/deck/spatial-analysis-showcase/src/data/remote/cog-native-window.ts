// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  isRasterSampleValid,
  type NumericRasterData,
  type RasterAffineTransform,
  type RasterOverview,
  type RasterSourceMetadata
} from '@loaders.gl/core/loader-utils';
import type {createGeoTIFFSource} from '@loaders.gl/raster/geotiff/api';
import type {CogNativeGrid, CogWindow, CogWindowOptions} from './cog';
import {
  allocateCogBands,
  getCogBandMetadata,
  getCogBands,
  makeCogPayload,
  translateCogTransform
} from './cog-window-raster';

export type CogLevel = RasterOverview & {
  reduced: boolean;
  transform?: RasterAffineTransform;
};
export type CogWindowPlan = CogLevel & {
  window: CogWindow;
  nativeGrid: CogNativeGrid;
  clippedWindow?: CogWindow;
};

export function getNativeTileLevels(metadata: RasterSourceMetadata): CogLevel[] {
  const matrices = metadata.tileGrid?.tileMatrixSet?.matrices;
  return (metadata.overviews ?? []).flatMap(level => {
    const matrix = matrices?.find(candidate => candidate.id === String(level.index));
    if (!matrix || !metadata.nativeTileMatrixIds?.includes(matrix.id)) return [];
    const [originX, originY] = matrix.origin;
    const rowStep = matrix.resolutionY ?? matrix.resolution;
    const transform: RasterAffineTransform = [
      matrix.resolution,
      0,
      originX,
      0,
      matrix.cornerOfOrigin === 'topLeft' ? -rowStep : rowStep,
      originY
    ];
    return [{...level, reduced: level.index !== 0, transform}];
  });
}

export function getCogWindowPlan(
  levels: CogLevel[],
  window: CogWindow,
  overview: NonNullable<CogWindowOptions['overview']>,
  outputSize: CogWindowOptions['outputSize']
): CogWindowPlan {
  const base = levels[0];
  let selected = base;
  if (typeof overview === 'number') {
    const level = levels.find(candidate => candidate.index === overview);
    if (!level) throw new Error(`overview ${overview} is not an available raster image`);
    selected = level;
  } else if (outputSize) {
    for (const level of levels) {
      if (!level.reduced || level.width * level.height >= selected.width * selected.height)
        continue;
      const [left, top, right, bottom] = scaleWindow(level);
      if (
        [left, top, right, bottom].every(Number.isInteger) &&
        right - left >= outputSize[0] &&
        bottom - top >= outputSize[1]
      )
        selected = level;
    }
  }
  const fractionalWindow = scaleWindow(selected);
  const [left, top, right, bottom] = fractionalWindow;
  const nativeWindow: CogWindow = [
    Math.floor(left),
    Math.floor(top),
    Math.ceil(right),
    Math.ceil(bottom)
  ];
  const clipped: CogWindow = [
    Math.max(0, nativeWindow[0]),
    Math.max(0, nativeWindow[1]),
    Math.min(selected.width, nativeWindow[2]),
    Math.min(selected.height, nativeWindow[3])
  ];
  return {
    ...selected,
    window: nativeWindow,
    nativeGrid: {
      baseSize: [base.width, base.height],
      scale: [selected.width / base.width, selected.height / base.height],
      fractionalWindow,
      window: nativeWindow
    },
    clippedWindow: clipped[0] < clipped[2] && clipped[1] < clipped[3] ? clipped : undefined
  };

  function scaleWindow(level: CogLevel): CogWindow {
    return [
      (window[0] * level.width) / base.width,
      (window[1] * level.height) / base.height,
      (window[2] * level.width) / base.width,
      (window[3] * level.height) / base.height
    ];
  }
}

export async function readCogTiles(
  source: ReturnType<typeof createGeoTIFFSource>,
  metadata: RasterSourceMetadata,
  plan: CogWindowPlan,
  bands: number[],
  signal?: AbortSignal
): Promise<NumericRasterData> {
  const window = plan.clippedWindow!;
  const width = window[2] - window[0];
  const height = window[3] - window[1];
  const matrix = metadata.tileGrid!.tileMatrixSet!.matrices.find(
    candidate => candidate.id === String(plan.index)
  )!;
  const [tileWidth, tileHeight] = matrix.tileSize;
  const bandMetadata = getCogBandMetadata(metadata, bands);
  const data = allocateCogBands(bandMetadata, width * height);
  const validity = bands.map(() => new Uint8Array(width * height));
  let tileBands = bandMetadata;
  for (
    let tileRow = Math.floor(window[1] / tileHeight);
    tileRow * tileHeight < window[3];
    tileRow++
  ) {
    const tileTop = tileRow * tileHeight;
    for (
      let tileColumn = Math.floor(window[0] / tileWidth);
      tileColumn * tileWidth < window[2];
      tileColumn++
    ) {
      signal?.throwIfAborted();
      const tileLeft = tileColumn * tileWidth;
      const tile = await source.getRasterTile({
        tileMatrix: matrix.id,
        x: tileColumn,
        y: tileRow,
        bands,
        interleaved: false,
        signal
      });
      if (!tile || tile.overview !== plan.index)
        throw new Error(`overview ${plan.index} returned no native data for a requested tile`);
      tileBands = tile.bands ?? bandMetadata;
      getCogBands(tile).forEach((values, band) => {
        const left = Math.max(tileLeft, window[0]);
        const right = Math.min(tileLeft + tileWidth, window[2]);
        const top = Math.max(tileTop, window[1]);
        const bottom = Math.min(tileTop + tileHeight, window[3]);
        for (let row = top; row < bottom; row++) {
          const destination = (row - window[1]) * width + left - window[0];
          const sourceOffset = (row - tileTop) * tile.width + left - tileLeft;
          data[band].set(values.subarray(sourceOffset, sourceOffset + right - left), destination);
          for (let column = left; column < right; column++) {
            validity[band][destination + column - left] = Number(
              isRasterSampleValid(tile, column - tileLeft, row - tileTop, band)
            );
          }
        }
      });
    }
  }
  return makeCogPayload({
    metadata,
    plan,
    bands: tileBands,
    data,
    width,
    height,
    validity,
    transform: translateCogTransform(plan.transform, window[0], window[1])
  });
}
