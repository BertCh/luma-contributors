// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateFiniteNumber,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {resolveRasterMaskWarpGrid} from '../optical-flow/mask-warp/raster-mask-warp-parameters';

export const OBJECT_PROPAGATION_ID = 'object-propagation';
export const GPU_OBJECT_PROPAGATION_PARAMETER_LENGTH = 1;
export const OBJECT_PROPAGATION_STATUS_FIELDS = ['complete', 'unresolvedCount'] as const;

/** Bounds dense sort scratch while permitting a 1920 by 1080 frame. */
export const MAXIMUM_OBJECT_PROPAGATION_PIXELS = 2 ** 21;
/** Bounds status reduction and the size of the per-frame object dictionary. */
export const MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT = 4096;
/** No supported in-grid displacement can span more than twice the maximum pixel count. */
export const MAXIMUM_OBJECT_PROPAGATION_DRIFT_THRESHOLD = 2 * MAXIMUM_OBJECT_PROPAGATION_PIXELS;

export function resolveObjectPropagationGrid(
  id: string,
  grid: Pick<GPURasterMetadata, 'width' | 'height'>
) {
  const shape = resolveRasterMaskWarpGrid(id, grid);
  validateMaximumCount(id, 'grid pixel count', shape.pixelCount, MAXIMUM_OBJECT_PROPAGATION_PIXELS);
  return shape;
}

/** Packs the flow component spread threshold, in pixels. The default is two pixels. */
export function getGPUObjectPropagationParameterValues({
  driftThreshold = 2
}: {
  driftThreshold?: number;
} = {}): Float32Array {
  validateFiniteNumber(
    OBJECT_PROPAGATION_ID,
    'driftThreshold',
    driftThreshold,
    0,
    MAXIMUM_OBJECT_PROPAGATION_DRIFT_THRESHOLD
  );
  return Float32Array.of(driftThreshold);
}

// GPUGroupStatistics' packed estimate allows 11,867 nodes for one key and two scalar columns
// with order statistics. Round up so the parent can check its bound before allocating views.
const GROUPED_MOTION_NODE_ALLOWANCE = 12_000;

export function getObjectPropagationCommandNodeCount(
  pixelCount: number,
  objectCount: number
): number {
  const maskReductionLevels = Math.max(1, Math.ceil(Math.log2(pixelCount) / 8));
  const reductionLevels = Math.max(1, Math.ceil(Math.log2(objectCount) / 8));
  // The fixed allowance includes the gap check, history composition, both warps, and
  // reduction finalizers. The two level counts cover object status and optional mask status.
  return GROUPED_MOTION_NODE_ALLOWANCE + 25 + reductionLevels + maskReductionLevels;
}
