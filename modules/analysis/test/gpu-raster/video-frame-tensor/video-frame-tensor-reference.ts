// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUVideoFrameFilter,
  GPUVideoFrameRGB,
  GPUVideoFrameRectangle
} from '../../../src/raster-analysis/video-frame-tensor/index';

export type VideoFrameReferenceFixture = {
  sourceSize: readonly [width: number, height: number];
  tensorSize: readonly [width: number, height: number];
  sourceCrop?: GPUVideoFrameRectangle;
  tensorContent?: GPUVideoFrameRectangle;
  resizedSize?: readonly [width: number, height: number];
  resizedOrigin?: readonly [column: number, row: number];
  layout?: 'NCHW' | 'NHWC';
  filter?: GPUVideoFrameFilter;
  antialias?: boolean;
};

/** Float64 sampler driven by fixture dimensions. Byte profiles use pinned processor bytes. */
export function prepareVideoFrameOnCPU(
  options: VideoFrameReferenceFixture & {
    rgba: Uint8Array;
    mean?: GPUVideoFrameRGB;
    standardDeviation?: GPUVideoFrameRGB;
    fillValue?: number;
  }
): {tensor: number[]; validity: number[]} {
  const {
    rgba,
    sourceSize: [sourceWidth, sourceHeight],
    tensorSize: [tensorWidth, tensorHeight],
    sourceCrop = {left: 0, top: 0, width: sourceWidth, height: sourceHeight},
    tensorContent = {left: 0, top: 0, width: tensorWidth, height: tensorHeight},
    resizedSize = [tensorContent.width, tensorContent.height],
    resizedOrigin = [0, 0],
    layout = 'NCHW',
    filter = 'bilinear',
    antialias = false,
    mean = [0, 0, 0],
    standardDeviation = [1, 1, 1],
    fillValue = 0
  } = options;
  if (rgba.length !== sourceWidth * sourceHeight * 4) {
    throw new Error('reference rgba must contain four bytes per source pixel');
  }
  const scaleX = sourceCrop.width / resizedSize[0];
  const scaleY = sourceCrop.height / resizedSize[1];
  const pixelCount = tensorWidth * tensorHeight;
  const tensor = Array<number>(pixelCount * 3).fill(fillValue);
  const validity = Array<number>(pixelCount).fill(0);
  for (let row = tensorContent.top; row < tensorContent.top + tensorContent.height; row++) {
    const sourceRow = (row - tensorContent.top + resizedOrigin[1] + 0.5) * scaleY - 0.5;
    const vertical = getReferenceWeights(filter, antialias, sourceRow, scaleY, sourceCrop.height);
    for (
      let column = tensorContent.left;
      column < tensorContent.left + tensorContent.width;
      column++
    ) {
      const sourceColumn = (column - tensorContent.left + resizedOrigin[0] + 0.5) * scaleX - 0.5;
      const horizontal = getReferenceWeights(
        filter,
        antialias,
        sourceColumn,
        scaleX,
        sourceCrop.width
      );
      const pixel = row * tensorWidth + column;
      validity[pixel] = 1;
      for (let channel = 0; channel < 3; channel++) {
        const bytes = vertical.reduce((sum, verticalWeight, tapRow) => {
          const sourceBase = ((tapRow + sourceCrop.top) * sourceWidth + sourceCrop.left) * 4;
          const rowValue = horizontal.reduce(
            (rowSum, horizontalWeight, tapColumn) =>
              rowSum + horizontalWeight * rgba[sourceBase + tapColumn * 4 + channel],
            0
          );
          return sum + verticalWeight * rowValue;
        }, 0);
        const value = bytes / 255;
        const element = layout === 'NCHW' ? channel * pixelCount + pixel : 3 * pixel + channel;
        tensor[element] = (value - mean[channel]) / standardDeviation[channel];
      }
    }
  }
  return {tensor, validity};
}

function getReferenceWeights(
  filter: GPUVideoFrameFilter,
  antialias: boolean,
  center: number,
  scale: number,
  length: number
): number[] {
  const dilation = antialias ? Math.max(scale, 1) : 1;
  const evaluate = (index: number) =>
    referenceKernel(filter, (index - center) / dilation, antialias);
  const weights = Array.from({length}, (_, index) => evaluate(index));
  if (!antialias) {
    // Each virtual sample outside the image contributes to the nearest real edge pixel.
    for (let distance = 1; distance <= 3; distance++) {
      weights[0] += evaluate(-distance);
      weights[length - 1] += evaluate(length - 1 + distance);
    }
  }
  const sum = weights.reduce((left, right) => left + right, 0);
  return weights.map(weight => weight / sum);
}

function referenceKernel(
  filter: GPUVideoFrameFilter,
  offset: number,
  isPillowCubic: boolean
): number {
  const distance = Math.abs(offset);
  if (filter === 'bilinear') return distance < 1 ? 1 - distance : 0;
  if (filter === 'lanczos3') {
    if (distance === 0) return 1;
    if (distance >= 3) return 0;
    return (
      (3 * Math.sin(Math.PI * offset) * Math.sin((Math.PI * offset) / 3)) / (Math.PI * offset) ** 2
    );
  }
  const slope = isPillowCubic ? -0.5 : -0.75;
  if (distance <= 1) return 1 - distance ** 2 * (slope + 3 - (slope + 2) * distance);
  if (distance < 2) return slope * (distance - 1) * (distance - 2) ** 2;
  return 0;
}

// Manually pinned from Pillow's 22-bit coefficient and 8-bit accumulator definitions.
// Source red is [0, 6]. At column 3 the right coefficient is 349525, below the rounding tie.
export const SAM_TIE_BYTES = [0, 0, 0, 0, 2, 3, 3, 5, 6, 6, 6, 6] as const;

export const ALPHA_CROP_SOURCE_SIZE = [4, 2] as const;
export const ALPHA_CROP_RGBA = Uint8Array.from(
  [
    // Row 0. Magenta halo.
    [255, 0, 255, 255],
    [255, 0, 255, 255],
    [255, 0, 255, 255],
    [255, 0, 255, 255],
    // Row 1. The crop samples opaque green at x=1 and half-alpha red at x=2.
    [40, 32, 200, 255],
    [0, 255, 0, 255],
    [255, 0, 0, 128],
    [0, 0, 255, 255]
  ].flat()
);
export const SMOLVLM_ALPHA_SETTINGS = {
  preset: 'smolvlm-single-view',
  sourceCrop: {left: 1, top: 1, width: 2, height: 1},
  tensorSize: [4, 1]
} as const;

export function getBlackSmolVLMAlphaCrop(): Uint8Array {
  const bytes = ALPHA_CROP_RGBA.slice();
  const {left, top} = SMOLVLM_ALPHA_SETTINGS.sourceCrop;
  // Black at alpha 128 isolates the resize's handling of the alpha lane.
  bytes[(top * ALPHA_CROP_SOURCE_SIZE[0] + left + 1) * 4] = 0;
  return bytes;
}
