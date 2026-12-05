// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureVideoFrameSize,
  VIDEO_FRAME_CROP_PIXEL_ORIGIN,
  type GPUVideoFrameCropTransform,
  type GPUVideoFrameCropOrigin
} from './video-frame-tensor-parameters';

export const SMOLVLM_FRAME_ID = 'smolvlm-frame-tiles';
const CHECKPOINT_LONGEST_EDGE = 2048;
export const SMOLVLM_FRAME_TILE_SIZE = 512;
export const SMOLVLM_MAXIMUM_FRAME_TILE_COUNT =
  (CHECKPOINT_LONGEST_EDGE / SMOLVLM_FRAME_TILE_SIZE) ** 2 + 1;
type FrameSize = readonly [width: number, height: number];

export type GPUSmolVLMFrameTile = Readonly<{
  kind: 'local' | 'global';
  /** Top-left corner in the split grid. The global tile samples the entire split grid. */
  origin: GPUVideoFrameCropOrigin;
  /** Source footprint and edge affine, usable with the video pixel-centre adapters. */
  cropTransform: GPUVideoFrameCropTransform;
}>;

export type GPUSmolVLMFramePlan = Readonly<{
  sourceSize: FrameSize;
  firstResizeSize: FrameSize;
  splitSize: FrameSize;
  tensorSize: FrameSize;
  /** Pass this to the image part of a SmolVLM chat message. */
  tileGrid: Readonly<{rows: number; columns: number}>;
  tiles: readonly GPUSmolVLMFrameTile[];
}>;

/** Plans the fixed SmolVLM-256M-Instruct processor geometry without a graph or device. */
export function getGPUSmolVLMFramePlan(
  sourceDimensions: FrameSize,
  id: string = SMOLVLM_FRAME_ID
): GPUSmolVLMFramePlan {
  const sourceSize = captureVideoFrameSize(id, 'sourceSize', sourceDimensions);
  const [sourceWidth, sourceHeight] = sourceSize;
  const aspect = sourceWidth / sourceHeight;
  const wide = sourceWidth >= sourceHeight;
  // The first resize truncates the proportional short edge and then rounds odd sizes up.
  const shortEdge = Math.floor(
    wide ? CHECKPOINT_LONGEST_EDGE / aspect : CHECKPOINT_LONGEST_EDGE * aspect
  );
  const roundedShortEdge = Math.max(1, shortEdge + (shortEdge % 2));
  const firstResizeSize = Object.freeze(
    wide
      ? ([CHECKPOINT_LONGEST_EDGE, roundedShortEdge] as const)
      : ([roundedShortEdge, CHECKPOINT_LONGEST_EDGE] as const)
  );
  // The long edge already divides evenly by the tile size. Only the short edge changes here.
  const side = SMOLVLM_FRAME_TILE_SIZE;
  const columns = Math.ceil(firstResizeSize[0] / side);
  const rows = Math.ceil(firstResizeSize[1] / side);
  const splitSize = Object.freeze([columns * side, rows * side] as const);
  const tensorSize = Object.freeze([side, side] as const);
  const tensorContent = Object.freeze({left: 0, top: 0, width: side, height: side});
  const makeTile = (
    kind: GPUSmolVLMFrameTile['kind'],
    left: number,
    top: number
  ): GPUSmolVLMFrameTile => {
    const global = kind === 'global';
    const scaleX = sourceWidth / (global ? side : splitSize[0]);
    const scaleY = sourceHeight / (global ? side : splitSize[1]);
    return Object.freeze({
      kind,
      origin: Object.freeze([left, top] as const),
      cropTransform: Object.freeze({
        pixelOrigin: VIDEO_FRAME_CROP_PIXEL_ORIGIN,
        // Every crop samples the first resized image; filter taps may cross a split boundary.
        sourceCrop: Object.freeze({left: 0, top: 0, width: sourceWidth, height: sourceHeight}),
        tensorContent,
        tensorToSource: Object.freeze([scaleX, scaleY, left * scaleX, top * scaleY] as const)
      })
    });
  };
  const tiles = Array.from({length: rows * columns}, (_, index) =>
    makeTile('local', (index % columns) * side, Math.floor(index / columns) * side)
  );
  tiles.push(makeTile('global', 0, 0));
  return Object.freeze({
    sourceSize,
    firstResizeSize,
    splitSize,
    tensorSize,
    tileGrid: Object.freeze({rows, columns}),
    tiles: Object.freeze(tiles)
  });
}
