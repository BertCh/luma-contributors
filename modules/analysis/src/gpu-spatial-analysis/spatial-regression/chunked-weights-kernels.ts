// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {
  getGPUSpatialWeightsChunkDispatches,
  type GPUChunkedSpatialWeights,
  type GPUSpatialWeightsChunkDispatch
} from '../spatial-weights/gpu-chunked-spatial-weights';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';

/**
 * A weights-reading dispatch of a tile-structured kernel. Tiles are laid out per chunk (a chunk
 * never shares a tile with another chunk), so the tile partials of chunk `c` occupy
 * `[tileBase, tileBase + chunkTileCount)` of the total tile range. A whole CSR is one dispatch
 * with `tileBase` 0 and keeps its generated WGSL unchanged.
 */
export type GPUSpatialWeightsTileDispatch = GPUSpatialWeightsChunkDispatch & {
  tileBase: number;
  chunkTileCount: number;
  /** Declarations for chunk dispatches (empty for whole weights). */
  tileConstantsWGSL: string;
};

export type GPUSpatialWeightsTilePlan = {
  /** Total tiles over all chunks; the tile count of the whole CSR when not chunked. */
  tileCount: number;
  /** Total focus rows over all chunks. */
  rowCount: number;
  dispatches: GPUSpatialWeightsTileDispatch[];
};

/** Lays out the tiles (`tileRowCount` rows each) of either form of weights. */
export function getGPUSpatialWeightsTilePlan(
  weights: GPUSpatialWeights | GPUChunkedSpatialWeights,
  tileRowCount: number
): GPUSpatialWeightsTilePlan {
  let tileBase = 0;
  let rowCount = 0;
  const dispatches = getGPUSpatialWeightsChunkDispatches(weights).map(dispatch => {
    const chunkTileCount = Math.ceil(dispatch.rowCount / tileRowCount);
    const tileDispatch: GPUSpatialWeightsTileDispatch = {
      ...dispatch,
      tileBase,
      chunkTileCount,
      tileConstantsWGSL: dispatch.isWhole
        ? ''
        : `${dispatch.constantsWGSL}
const WEIGHTS_ROW_COUNT: u32 = ${dispatch.rowCount}u;
const TILE_BASE: u32 = ${tileBase}u;
const CHUNK_TILE_COUNT: u32 = ${chunkTileCount}u;`
    };
    tileBase += chunkTileCount;
    rowCount += dispatch.rowCount;
    return tileDispatch;
  });
  return {tileCount: tileBase, rowCount, dispatches};
}

/** Reads a CSR offset at a global row, with an optional increment for the end offset. */
export type GetWeightsRowOffsetWGSL = (row: string, increment?: number) => string;

export type WeightsTileAccessors = {
  getRowOffset: GetWeightsRowOffsetWGSL;
  firstRow: string;
  lastRow: string;
  partialTile: string;
};

type WeightsProbeTileAccessors = WeightsTileAccessors & {
  probe: string;
  tile: string;
};

function getWeightsRowStart(
  id: string,
  dispatch: GPUSpatialWeightsChunkDispatch
): string | undefined {
  if (dispatch.isWhole) {
    return undefined;
  }
  const {rowStartWGSL} = dispatch;
  validateRequirement(
    id,
    typeof rowStartWGSL === 'string' && rowStartWGSL.trim().length > 0,
    'rowStartWGSL must be a non-empty expression for a chunked weights dispatch'
  );
  return rowStartWGSL;
}

export function getWeightsRowOffset(rowStart?: string): GetWeightsRowOffsetWGSL {
  return (row, increment = 0) =>
    `offsets[offsetsOffset + ${row}${rowStart ? ` - ${rowStart}` : ''}${increment ? ` + ${increment}u` : ''}]`;
}

/** A row invocation uses a global row index and reads offsets from the selected CSR. */
export function getWeightsRowBodyWGSL(
  id: string,
  dispatch: GPUSpatialWeightsChunkDispatch,
  getBody: (getRowOffset: GetWeightsRowOffsetWGSL) => string
): string {
  const rowStart = getWeightsRowStart(id, dispatch);
  const body = getBody(getWeightsRowOffset(rowStart));
  return rowStart
    ? `{ let index = index + ${rowStart};
${body}
}`
    : body;
}

function getWeightsTileLastRow(rowStart: string | undefined): string {
  const rowEnd = rowStart ? `${rowStart} + WEIGHTS_ROW_COUNT` : 'ROWS';
  return `min(firstRow + TILE_ROWS, ${rowEnd})`;
}

/** A tile invocation uses the global tile index for partials and the chunk-local tile for rows. */
export function getWeightsTileAccessors(
  id: string,
  dispatch: GPUSpatialWeightsTileDispatch
): WeightsTileAccessors & {wrapBody: (body: string) => string} {
  const rowStart = getWeightsRowStart(id, dispatch);
  return {
    getRowOffset: getWeightsRowOffset(rowStart),
    firstRow: rowStart ? `${rowStart} + (index - TILE_BASE) * TILE_ROWS` : 'index * TILE_ROWS',
    lastRow: getWeightsTileLastRow(rowStart),
    partialTile: 'index',
    wrapBody: body =>
      rowStart
        ? `{ let index = index + TILE_BASE;
${body}
}`
        : body
  };
}

export function getWeightsTileBodyWGSL(
  id: string,
  dispatch: GPUSpatialWeightsTileDispatch,
  getBody: (accessors: WeightsTileAccessors) => string
): string {
  const accessors = getWeightsTileAccessors(id, dispatch);
  return accessors.wrapBody(getBody(accessors));
}

/** A probe invocation uses a chunk-local tile index for rows and a global tile index for partials. */
export function getWeightsProbeTileBodyWGSL(
  id: string,
  dispatch: GPUSpatialWeightsTileDispatch,
  getBody: (accessors: WeightsProbeTileAccessors) => string
): string {
  const rowStart = getWeightsRowStart(id, dispatch);
  const tileCount = rowStart ? 'CHUNK_TILE_COUNT' : 'TILE_COUNT';
  return getBody({
    getRowOffset: getWeightsRowOffset(rowStart),
    probe: `index / ${tileCount}`,
    tile: `index % ${tileCount}`,
    firstRow: rowStart ? `${rowStart} + tile * TILE_ROWS` : 'tile * TILE_ROWS',
    lastRow: getWeightsTileLastRow(rowStart),
    partialTile: rowStart ? 'TILE_BASE + tile' : 'tile'
  });
}
