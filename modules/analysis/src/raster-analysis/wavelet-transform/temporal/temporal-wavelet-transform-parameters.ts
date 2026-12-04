// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {RASTER_GRID_MAXIMUM_CELL_COUNT} from '../../raster-band-utils';
import {buildRasterWaveletLayout} from '../wavelet-transform-parameters';

export const TEMPORAL_WAVELET_TRANSFORM_ID = 'raster-temporal-wavelet-transform';

/** Frame-major layout of the samples and of the packed temporal coefficients. */
export type GPURasterTemporalWaveletLayout = Readonly<{
  /** Row stride within each frame, in signed 32-bit elements. */
  rowStride: number;
  /** Frame stride in signed 32-bit elements. */
  frameStride: number;
  /** Total number of frames, including both coefficient bands in forward output. */
  frameCount: number;
  /** Approximation frame count after the first level, even when further levels are selected. */
  lowFrameCount: number;
  /** Total number of signed 32-bit elements in either direction. */
  length: number;
}>;

/** Computes the sequence shape after the spatial metadata has been captured. @internal */
export function buildRasterTemporalWaveletLayout(
  id: string,
  grid: Readonly<GPURasterMetadata>,
  frameCount: number
): GPURasterTemporalWaveletLayout {
  const {rowStride, length: frameStride} = buildRasterWaveletLayout(id, grid, 0);
  // Leave all frame-major element indices within the same uint32 bound as the spatial atlas.
  validateCapacity(
    id,
    'frameCount',
    frameCount,
    1,
    Math.floor(RASTER_GRID_MAXIMUM_CELL_COUNT / frameStride)
  );
  return Object.freeze({
    rowStride,
    frameStride,
    frameCount,
    lowFrameCount: Math.ceil(frameCount / 2),
    length: frameStride * frameCount
  });
}

/** Records the frame extent and split of each pass, from the original stack inward. @internal */
export function buildRasterTemporalWaveletLevels(
  id: string,
  frameCount: number,
  levelCount: number
): readonly Pick<GPURasterTemporalWaveletLayout, 'frameCount' | 'lowFrameCount'>[] {
  // Stop at the first singleton approximation. Keep the historical singleton identity pass.
  const maximumLevelCount = Math.max(1, Math.ceil(Math.log2(frameCount)));
  validateCapacity(id, 'levelCount', levelCount, 1, maximumLevelCount);
  return Object.freeze(
    Array.from({length: levelCount}, (_, levelIndex) => {
      const extent = Math.ceil(frameCount / 2 ** levelIndex);
      return Object.freeze({frameCount: extent, lowFrameCount: Math.ceil(extent / 2)});
    })
  );
}
