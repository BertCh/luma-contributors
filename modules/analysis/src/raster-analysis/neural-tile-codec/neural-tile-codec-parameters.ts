// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_FITTING_MAXIMUM_WORK} from '../../analysis-core/kernels/fitting-utils';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  planRasterNeuralField,
  validateNeuralFieldGrid,
  type GPURasterNeuralFieldModel
} from '../neural-field/neural-field-parameters';

export const NEURAL_TILE_CODEC_ID = 'raster-neural-tile-codec';
/** Keeps one source tile within the representation-error report's square-tile limit. */
const MAXIMUM_TILE_SIZE = 64;
/** Bounds unrolled tile fitting and decoding. */
const MAXIMUM_TILE_COUNT = 64;
/** Bounds activation scratch and gives exact uint32 products for mask lookups. */
const MAXIMUM_AXIS_LENGTH = 4096;
const MAXIMUM_DECODE_CELL_COUNT = 2 ** 20;
/** Small, local network limits bound dense work and per-round scratch. */
const MAXIMUM_HIDDEN_LAYER_COUNT = 2;
const MAXIMUM_HIDDEN_WIDTH = 32;
const MAXIMUM_FREQUENCY_COUNT = 16;
/** Limit on unrolled Adam updates per tile, subject to the shared graph budget. */
export const NEURAL_TILE_CODEC_MAXIMUM_ITERATIONS = 128;
export const NEURAL_TILE_CODEC_TIME_PARAMETER_LENGTH = 3;
export const EMPTY_MODEL_HEADER = 0x7fc00000;
export const FAILED_MODEL_HEADER = 0x7f800000;
const MINIMUM_NORMAL_FLOAT = 2 ** -126;
/** Ceiling enforced by the composed GPURasterNeuralField before allocating its fit scratch. */
const MAXIMUM_FIELD_FIT_SCRATCH_BYTES = 512 * 1024 * 1024;

export type GPURasterNeuralTileCodecLayout = Readonly<{
  tileColumnCount: number;
  tileRowCount: number;
  tileCount: number;
  parameterCount: number;
  denseControlCount: number;
  frequencyValueCount: number;
  /** One float32 magnitude header and ceil(parameterCount / 4) packed words per tile. */
  modelWordsPerTile: number;
  modelWordCount: number;
  validityWordCount: number;
  sourceByteLength: number;
  /** Payload, dense controls and Fourier basis for one slice. Excludes grid and container metadata. */
  encodedByteLength: number;
  /** Float32 source sample bytes divided by encodedByteLength. Can be less than one. */
  ratio: number;
}>;

type Rectangle = {column: number; row: number; width: number; height: number};
export type NeuralCodecTile = {
  index: number;
  predecessor: number | undefined;
  core: Rectangle;
  halo: Rectangle;
};

export function getGPURasterNeuralTileCodecLayout(
  grid: GPURasterMetadata,
  model: GPURasterNeuralFieldModel,
  tileSize: number,
  haloSize = 1
): GPURasterNeuralTileCodecLayout {
  return planNeuralTileCodec(NEURAL_TILE_CODEC_ID, grid, model, tileSize, haloSize).layout;
}

export function planNeuralTileCodec(
  id: string,
  grid: GPURasterMetadata,
  model: GPURasterNeuralFieldModel,
  tileSize: number,
  haloSize: number
) {
  validateRequirement(
    id,
    Array.isArray(grid?.affine),
    'grid.affine must contain six finite values'
  );
  const cellCount = validateNeuralFieldGrid(id, grid);
  validateCapacity(id, 'tileSize', tileSize, 2, MAXIMUM_TILE_SIZE);
  validateCapacity(id, 'haloSize', haloSize, 1, Math.floor(tileSize / 2));
  const tileColumnCount = Math.ceil(grid.width / tileSize);
  const tileRowCount = Math.ceil(grid.height / tileSize);
  const tileCount = tileColumnCount * tileRowCount;
  validateMaximumCount(id, 'tileCount', tileCount, MAXIMUM_TILE_COUNT);
  const field = planRasterNeuralField(id, model);
  validateCapacity(id, 'model.bandCount', field.bandCount, 1, 1);
  validateMaximumCount(
    id,
    'model.hiddenWidths.length',
    field.model.hiddenWidths.length,
    MAXIMUM_HIDDEN_LAYER_COUNT
  );
  for (const [index, width] of field.model.hiddenWidths.entries()) {
    validateMaximumCount(id, `model.hiddenWidths[${index}]`, width, MAXIMUM_HIDDEN_WIDTH);
  }
  validateMaximumCount(
    id,
    'model.encoding.frequencyCount',
    field.frequencyCount,
    MAXIMUM_FREQUENCY_COUNT
  );
  const {parameterCount, controlCount, frequencyValueCount} = field.layout;
  const modelWordsPerTile = 1 + Math.ceil(parameterCount / 4);
  const modelWordCount = tileCount * modelWordsPerTile;
  const validityWordCount = Math.ceil(cellCount / 32);
  const sourceByteLength = 4 * cellCount;
  const encodedByteLength =
    4 * (modelWordCount + validityWordCount + controlCount + frequencyValueCount);
  const layout: GPURasterNeuralTileCodecLayout = Object.freeze({
    tileColumnCount,
    tileRowCount,
    tileCount,
    parameterCount,
    denseControlCount: controlCount,
    frequencyValueCount,
    modelWordsPerTile,
    modelWordCount,
    validityWordCount,
    sourceByteLength,
    encodedByteLength,
    ratio: sourceByteLength / encodedByteLength
  });
  const tiles = Array.from({length: tileCount}, (_, index): NeuralCodecTile => {
    const column = (index % tileColumnCount) * tileSize;
    const row = Math.floor(index / tileColumnCount) * tileSize;
    const width = Math.min(tileSize, grid.width - column);
    const height = Math.min(tileSize, grid.height - row);
    const haloColumn = Math.max(0, column - haloSize);
    const haloRow = Math.max(0, row - haloSize);
    return {
      index,
      predecessor: column > 0 ? index - 1 : row > 0 ? index - tileColumnCount : undefined,
      core: {column, row, width, height},
      halo: {
        column: haloColumn,
        row: haloRow,
        width: Math.min(grid.width, column + width + haloSize) - haloColumn,
        height: Math.min(grid.height, row + height + haloSize) - haloRow
      }
    };
  });
  return {layout, field, tiles, cellCount};
}

export type NeuralTileCodecPlan = ReturnType<typeof planNeuralTileCodec>;

/**
 * Preflight the child fit on each distinct clipped sample count. These terms mirror the
 * single-band fit in GPURasterNeuralField, whose device-independent planner is constructor-local.
 */
export function validateNeuralCodecFitWindows(
  id: string,
  plan: NeuralTileCodecPlan,
  batchSize: number,
  maximumIterations: number
): number {
  const {field, layout, tiles} = plan;
  const {parameterCount} = layout;
  const rounds = maximumIterations + 1;
  const roundNodeAllowance = 29 + 14 * field.layers.length;
  const dispatchWords = 3 * (roundNodeAllowance + 1) * Math.ceil(rounds / 2);
  const activationWidthSum = field.layers.reduce((sum, layer) => sum + layer.width, 0);
  const maximumWidth = Math.max(
    field.layout.featureCount,
    ...field.layers.map(layer => layer.width)
  );
  const productsPerRow = field.denseLayout.layers.reduce(
    (sum, layer) => sum + layer.inputWidth * layer.width,
    0
  );
  const windowCounts = new Set(tiles.map(tile => tile.halo.width * tile.halo.height));
  let largestBindingWords = 0;
  for (const cellCount of windowCounts) {
    const batch = Math.min(batchSize, cellCount);
    const gradientTiles = Math.ceil(batch / 256);
    const preparatoryWords = 14 * cellCount + 5 * parameterCount + 2 * dispatchWords;
    const roundWords =
      batch * (16 + 2 * field.layout.featureCount + 12 * activationWidthSum) +
      (2 * gradientTiles + 3) * parameterCount +
      256;
    validateMaximumCount(
      id,
      'maximumIterations and batchSize logical fit scratch byteLength',
      4 * (preparatoryWords + rounds * roundWords),
      MAXIMUM_FIELD_FIT_SCRATCH_BYTES
    );
    validateMaximumCount(
      id,
      'maximumIterations and batchSize fit multiplyAccumulateCount',
      batch * rounds * (4 * productsPerRow + 4 * field.frequencyCount),
      GPU_FITTING_MAXIMUM_WORK
    );
    largestBindingWords = Math.max(
      largestBindingWords,
      2 * cellCount,
      batch * maximumWidth,
      gradientTiles * parameterCount,
      dispatchWords
    );
  }
  return largestBindingWords;
}

/** Float32-relative ticks of one epoch. The interval must be finite and positive in float32. */
export function getGPURasterNeuralTileCodecTimeParameterValues(
  lowerTime: number,
  upperTime: number,
  time: number
): Float32Array {
  const parameters = Float32Array.of(lowerTime, upperTime, time);
  const [lower, upper, query] = parameters;
  const span = Math.fround(upper - lower);
  validateRequirement(
    NEURAL_TILE_CODEC_ID,
    parameters.every(Number.isFinite) &&
      Number.isFinite(span) &&
      span >= MINIMUM_NORMAL_FLOAT &&
      query >= lower &&
      query <= upper,
    'temporal.parameters must hold finite float32 lowerTime <= time <= upperTime with a finite positive normal interval'
  );
  return parameters;
}

/** Resizes a grid without changing its outer cell edges, including the half-cell edges of point grids. */
export function resizeNeuralCodecGrid(
  id: string,
  grid: GPURasterMetadata,
  width: number,
  height: number
): GPURasterMetadata {
  validateCapacity(id, 'resolution.width', width, 1, MAXIMUM_AXIS_LENGTH);
  validateCapacity(id, 'resolution.height', height, 1, MAXIMUM_AXIS_LENGTH);
  validateMaximumCount(id, 'resolution cell count', width * height, MAXIMUM_DECODE_CELL_COUNT);
  if (width === grid.width && height === grid.height) return grid;
  const columnScale = grid.width / width;
  const rowScale = grid.height / height;
  const columnShift = grid.pixelInterpretation === 'point' ? (columnScale - 1) / 2 : 0;
  const rowShift = grid.pixelInterpretation === 'point' ? (rowScale - 1) / 2 : 0;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const resized: GPURasterMetadata = {
    width,
    height,
    pixelInterpretation: grid.pixelInterpretation,
    coordinateReferenceSystem: grid.coordinateReferenceSystem,
    affine: [
      columnX * columnScale,
      rowX * rowScale,
      originX + columnShift * columnX + rowShift * rowX,
      columnY * columnScale,
      rowY * rowScale,
      originY + columnShift * columnY + rowShift * rowY
    ]
  };
  validateNeuralFieldGrid(id, resized, 'outputGrid');
  return resized;
}

export function getNeuralCodecWindow(
  halo: Rectangle,
  sourceGrid: GPURasterMetadata,
  destinationGrid: GPURasterMetadata
): Rectangle {
  // First center at or to the right of an input edge, in exact integer arithmetic before division.
  const getEdge = (edge: number, sourceLength: number, outputLength: number) =>
    Math.ceil((2 * edge * outputLength - sourceLength) / (2 * sourceLength)) + 0;
  const column = getEdge(halo.column, sourceGrid.width, destinationGrid.width);
  const row = getEdge(halo.row, sourceGrid.height, destinationGrid.height);
  return {
    column,
    row,
    width: getEdge(halo.column + halo.width, sourceGrid.width, destinationGrid.width) - column,
    height: getEdge(halo.row + halo.height, sourceGrid.height, destinationGrid.height) - row
  };
}

export function getNeuralCodecWindowParameters(
  tileSize: number,
  tile: NeuralCodecTile,
  window: Rectangle,
  sourceGrid: GPURasterMetadata,
  destinationGrid: GPURasterMetadata
): Float32Array {
  const columnScale = sourceGrid.width / destinationGrid.width;
  const rowScale = sourceGrid.height / destinationGrid.height;
  return Float32Array.of(
    (2 * columnScale) / tileSize,
    0,
    (2 * ((window.column + 0.5) * columnScale - tile.core.column)) / tileSize - 1,
    0,
    (2 * rowScale) / tileSize,
    (2 * ((window.row + 0.5) * rowScale - tile.core.row)) / tileSize - 1
  );
}
