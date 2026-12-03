// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';

export const PRITHVI_ENCODER_ID = 'raster-prithvi-encoder';
export const PRITHVI_PATCH_SIZE = 16;
export const PRITHVI_EMBEDDING_WIDTH = 192;
export const PRITHVI_HEAD_COUNT = 3;
export const PRITHVI_BLOCK_COUNT = 12;
export const PRITHVI_FEED_FORWARD_WIDTH = 4 * PRITHVI_EMBEDDING_WIDTH;
// Native positional table and maximum global attention sequence: 4 * 14 * 14 + CLS.
export const PRITHVI_MAXIMUM_INPUT_SIZE = 224;
export const PRITHVI_MAXIMUM_FRAME_COUNT = 4;
export const PRITHVI_POSITION_GRID_SIZE = PRITHVI_MAXIMUM_INPUT_SIZE / PRITHVI_PATCH_SIZE;
export const PRITHVI_HLS_BANDS = ['blue', 'green', 'red', 'narrowNir', 'swir1', 'swir2'] as const;
export const PRITHVI_PATCH_AREA = PRITHVI_PATCH_SIZE ** 2;
export const PRITHVI_PATCH_ELEMENTS = PRITHVI_HLS_BANDS.length * PRITHVI_PATCH_AREA;
export const PRITHVI_BAND_MEANS = [1087, 1342, 1433, 2734, 1958, 1363] as const;
export const PRITHVI_BAND_DEVIATIONS = [2248, 2179, 2178, 1850, 1242, 1049] as const;
export const PRITHVI_LAYER_NORM_EPSILON = 1e-5;
// The shared final norm subtracts its anchor before scaling. Opposite endpoints must fit f32.
export const PRITHVI_MAXIMUM_FINAL_HIDDEN_MAGNITUDE = (2 - 2 ** -23) * 2 ** 126;

const WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;
// Start tensors on the graph storage binding boundary. A default shard holds the tiny encoder.
export const PRITHVI_WEIGHT_ALIGNMENT_BYTES = 256;
const WEIGHT_ALIGNMENT_WORDS = PRITHVI_WEIGHT_ALIGNMENT_BYTES / WORD_BYTES;
const DEFAULT_WEIGHT_BUFFER_BYTES = 32 * 1024 * 1024;

export type PrithviEncoderWeightLayout = {
  /** Exact float32 lengths of the generated shards, including internal alignment padding. */
  readonly bufferLengths: readonly number[];
  /** Encoder state-dictionary names with the `encoder.` prefix removed. */
  readonly tensors: Readonly<
    Record<
      string,
      {
        readonly buffer: number;
        /** Offset in float32 words. */
        readonly offset: number;
        /** Packed layout, with linear matrices [inputWidth, outputWidth]. */
        readonly shape: readonly number[];
      }
    >
  >;
};

export function capturePrithviFrames<Frame>(id: string, frames: readonly Frame[]): Frame[] {
  validateRequirement(id, Array.isArray(frames), 'frames must be an array of 1–4 acquisitions');
  const frameCount = frames.length;
  validateCapacity(id, 'frames.length', frameCount, 1, PRITHVI_MAXIMUM_FRAME_COUNT);
  // Capture every frame reference before reading even the first frame's band getters.
  return Array.from({length: frameCount}, (_, index) => frames[index]);
}

export function resolvePrithviGrid(id: string, grid: GPURasterMetadata, frameCount: number) {
  validateRequirement(
    id,
    grid !== null && typeof grid === 'object',
    'grid must supply raster metadata'
  );
  const fields = captureConstructionFields(grid, [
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
    Array.isArray(fields.affine) && fields.affine.length === 6,
    'grid.affine must contain six finite values'
  );
  if (fields.level !== undefined) {
    validateCapacity(id, 'grid.level', fields.level, 0, Number.MAX_SAFE_INTEGER);
  }
  let levelZeroOrigin: GPURasterMetadata['levelZeroOrigin'];
  let patchLevelZeroOrigin: GPURasterMetadata['levelZeroOrigin'];
  if (fields.levelZeroOrigin !== undefined) {
    const origin = fields.levelZeroOrigin;
    const originRequirement = 'grid.levelZeroOrigin must contain two finite coordinates';
    validateRequirement(id, Array.isArray(origin) && origin.length === 2, originRequirement);
    const [column, row] = [origin[0], origin[1]];
    validateRequirement(id, Number.isFinite(column) && Number.isFinite(row), originRequirement);
    levelZeroOrigin = [column, row];
    patchLevelZeroOrigin = [column / PRITHVI_PATCH_SIZE, row / PRITHVI_PATCH_SIZE];
  }
  const captured = snapshotRasterGrid({...fields, levelZeroOrigin});
  const {width, height, affine, pixelInterpretation} = captured;
  validateRasterGrid(id, captured);
  validateRequirement(
    id,
    [width, height].every(
      size => size <= PRITHVI_MAXIMUM_INPUT_SIZE && size % PRITHVI_PATCH_SIZE === 0
    ),
    `grid width and height must be multiples of ${PRITHVI_PATCH_SIZE} in [${PRITHVI_PATCH_SIZE}, ${PRITHVI_MAXIMUM_INPUT_SIZE}]`
  );
  validateRequirement(
    id,
    pixelInterpretation === 'area' || pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must be nonsingular with a finite determinant'
  );
  const patchColumns = width / PRITHVI_PATCH_SIZE;
  const patchRows = height / PRITHVI_PATCH_SIZE;
  const patchCount = patchColumns * patchRows;
  const dimensions = frameCount * PRITHVI_EMBEDDING_WIDTH;
  // Area affines address a cell corner. Point affines address its centre directly.
  const centerOffset = pixelInterpretation === 'point' ? (PRITHVI_PATCH_SIZE - 1) / 2 : 0;
  const embeddingGrid = snapshotRasterGrid({
    ...captured,
    // Each source overview has a corresponding patch overview. Origins use patch level-zero units.
    levelZeroOrigin: patchLevelZeroOrigin,
    width: patchColumns,
    height: patchRows,
    affine: [
      columnX * PRITHVI_PATCH_SIZE,
      rowX * PRITHVI_PATCH_SIZE,
      originX + (columnX + rowX) * centerOffset,
      columnY * PRITHVI_PATCH_SIZE,
      rowY * PRITHVI_PATCH_SIZE,
      originY + (columnY + rowY) * centerOffset
    ]
  });
  validateRasterGrid(id, embeddingGrid);
  return {
    width,
    height,
    patchColumns,
    patchRows,
    patchCount,
    dimensions,
    frameCount,
    inputGrid: captured,
    embeddingGrid
  };
}

export type PrithviEncoderShape = ReturnType<typeof resolvePrithviGrid>;

export function planPrithviEncoderWeights(
  id: string,
  maximumWeightBufferBytes = DEFAULT_WEIGHT_BUFFER_BYTES
): PrithviEncoderWeightLayout {
  validateCapacity(
    id,
    'maximumWeightBufferBytes',
    maximumWeightBufferBytes,
    WORD_BYTES,
    Number.MAX_SAFE_INTEGER
  );
  const maximumWords = Math.floor(maximumWeightBufferBytes / WORD_BYTES);
  const bufferLengths = [0];
  const tensors: Record<string, PrithviEncoderWeightLayout['tensors'][string]> = {};
  const add = (name: string, shape: readonly number[]) => {
    const length = shape.reduce((product, size) => product * size, 1);
    validateMaximumCount(
      id,
      `weights tensor ${name} bytes (maximumWeightBufferBytes)`,
      length * WORD_BYTES,
      maximumWeightBufferBytes,
      'maximumWeightBufferBytes'
    );
    let buffer = bufferLengths.length - 1;
    let offset = Math.ceil(bufferLengths[buffer] / WEIGHT_ALIGNMENT_WORDS) * WEIGHT_ALIGNMENT_WORDS;
    if (offset + length > maximumWords) {
      buffer++;
      offset = 0;
    }
    tensors[name] = {buffer, offset, shape};
    bufferLengths[buffer] = offset + length;
  };
  const linear = (name: string, inputWidth: number, outputWidth: number) => {
    add(`${name}.weight`, [inputWidth, outputWidth]);
    add(`${name}.bias`, [outputWidth]);
  };
  const norm = (name: string) => {
    add(`${name}.weight`, [PRITHVI_EMBEDDING_WIDTH]);
    add(`${name}.bias`, [PRITHVI_EMBEDDING_WIDTH]);
  };
  add('cls_token', [PRITHVI_EMBEDDING_WIDTH]);
  add('pos_embed', [
    1 + PRITHVI_MAXIMUM_FRAME_COUNT * PRITHVI_POSITION_GRID_SIZE ** 2,
    PRITHVI_EMBEDDING_WIDTH
  ]);
  add('temporal_embed_enc.scale', [1]);
  add('location_embed_enc.scale', [1]);
  linear('patch_embed.proj', PRITHVI_PATCH_ELEMENTS, PRITHVI_EMBEDDING_WIDTH);
  for (let blockIndex = 0; blockIndex < PRITHVI_BLOCK_COUNT; blockIndex++) {
    const block = `blocks.${blockIndex}`;
    norm(`${block}.norm1`);
    linear(`${block}.attn.qkv`, PRITHVI_EMBEDDING_WIDTH, 3 * PRITHVI_EMBEDDING_WIDTH);
    linear(`${block}.attn.proj`, PRITHVI_EMBEDDING_WIDTH, PRITHVI_EMBEDDING_WIDTH);
    norm(`${block}.norm2`);
    linear(`${block}.mlp.fc1`, PRITHVI_EMBEDDING_WIDTH, PRITHVI_FEED_FORWARD_WIDTH);
    linear(`${block}.mlp.fc2`, PRITHVI_FEED_FORWARD_WIDTH, PRITHVI_EMBEDDING_WIDTH);
  }
  norm('norm');
  return {bufferLengths, tensors};
}

/** Plans the packed float32 shards required by the published Tiny-TL encoder. */
export function getPrithviEncoderWeightLayout(
  maximumWeightBufferBytes?: number
): PrithviEncoderWeightLayout {
  return planPrithviEncoderWeights(PRITHVI_ENCODER_ID, maximumWeightBufferBytes);
}

/**
 * Packs caller-decoded, row-major float32 tensors from the Tiny-TL checkpoint. Accepts keys with
 * or without `encoder.`. Conv3d [out, band, 1, row, column] and Linear [out, in] are transposed
 * for matmul. The frozen positional table is generated from the published frequency schedule in
 * [CLS + time/row/column, channel] order. Decoder tensors are ignored. Callers own the returned
 * arrays and their uploads.
 */
export function packPrithviEncoderWeights(
  tensors: Readonly<Record<string, Float32Array>>,
  maximumWeightBufferBytes?: number
): Float32Array[] {
  const layout = getPrithviEncoderWeightLayout(maximumWeightBufferBytes);
  const entries = Object.entries(layout.tensors).map(([name, tensor]) => {
    if (name === 'pos_embed') return {name, tensor, source: getPrithviPositionTable()};
    const {shape} = tensor;
    const source = tensors[`encoder.${name}`] ?? tensors[name];
    validateRequirement(
      PRITHVI_ENCODER_ID,
      source instanceof Float32Array,
      `weights tensor ${name} must be a Float32Array`
    );
    validateViewLength(
      PRITHVI_ENCODER_ID,
      `weights tensor ${name}`,
      source,
      shape.reduce((product, size) => product * size, 1)
    );
    return {name, tensor, source};
  });
  const buffers = layout.bufferLengths.map(length => new Float32Array(length));
  for (const {
    name,
    tensor: {buffer, offset, shape},
    source
  } of entries) {
    const destination = buffers[buffer];
    if (shape.length === 2 && name !== 'pos_embed') {
      const [inputWidth, outputWidth] = shape;
      for (let column = 0; column < outputWidth; column++) {
        for (let row = 0; row < inputWidth; row++) {
          destination[offset + row * outputWidth + column] = source[column * inputWidth + row];
        }
      }
    } else {
      destination.set(source, offset);
    }
  }
  return buffers;
}

function getPrithviPositionTable(): Float32Array {
  const gridSize = PRITHVI_POSITION_GRID_SIZE;
  const spatialCount = gridSize ** 2;
  const patchTokenCount = PRITHVI_MAXIMUM_FRAME_COUNT * spatialCount;
  const positions = new Float32Array((1 + patchTokenCount) * PRITHVI_EMBEDDING_WIDTH);
  const spatialWidth = (PRITHVI_EMBEDDING_WIDTH * 6) / 16;
  const timeWidth = (PRITHVI_EMBEDDING_WIDTH * 4) / 16;
  const encodeAxis = (base: number, coordinate: number, width: number) => {
    const frequencyCount = width / 2;
    for (let index = 0; index < frequencyCount; index++) {
      const angle = coordinate / 10000 ** (index / frequencyCount);
      positions[base + index] = Math.sin(angle);
      positions[base + frequencyCount + index] = Math.cos(angle);
    }
  };
  for (let patchToken = 0; patchToken < patchTokenCount; patchToken++) {
    const base = (patchToken + 1) * PRITHVI_EMBEDDING_WIDTH;
    encodeAxis(base, patchToken % gridSize, spatialWidth);
    encodeAxis(base + spatialWidth, Math.floor(patchToken / gridSize) % gridSize, spatialWidth);
    encodeAxis(base + 2 * spatialWidth, Math.floor(patchToken / spatialCount), timeWidth);
  }
  return positions;
}
