// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {GPU_FRAME_STAMP_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const OBJECT_TRACKS_3D_ID = 'gpu-object-tracks-3d';

// Bounds the fixed object-by-frame result, the prefix scan and the object-ID lookup.
export const MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT = 256;
export const MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT = 1024;
// Bounds the worst-case per-object visibility votes from point queries.
export const MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT = 16384;
// Pixel cells and their centres are exactly representable as float32 on these axes.
export const MAXIMUM_OBJECT_TRACKS_3D_IMAGE_AXIS = 16384;
// A packed XYZ geometry binding then uses at most 96 MiB, below the WebGPU core binding limit.
export const MAXIMUM_OBJECT_TRACKS_3D_PIXEL_COUNT = 2 ** 23;
// Limits each sort to a 16 MiB key or value binding and the lifted XYZ scratch to 48 MiB.
export const MAXIMUM_OBJECT_TRACKS_3D_SAMPLE_COUNT = 2 ** 22;
// The shader addresses mapping words with uint32, including up to 63 aligned prefix words.
export const MAXIMUM_OBJECT_TRACKS_3D_LABEL_SLOT_WORD_COUNT = 0xffffffff - 63;

// Bound the ray quotient below float32 overflow even at the largest supported pixel coordinates.
export const MINIMUM_OBJECT_TRACKS_3D_FOCAL_LENGTH = 2 ** -32;
export const MAXIMUM_OBJECT_TRACKS_3D_PRINCIPAL_MAGNITUDE = 2 ** 24;

// At the sample cap each radix digit uses a histogram, a scan of at most 262144 rows,
// and one scatter. The two- or three-level scan takes at most five commands per digit.
export const OBJECT_TRACKS_3D_SORT_NODE_ALLOWANCE = 8 * (2 + 5);
// The result scan has at most 262144 rows and at most three levels.
export const OBJECT_TRACKS_3D_SCAN_NODE_ALLOWANCE = 5;

export const OBJECT_TRACKS_3D_INVALID_IDS = 1;
export const OBJECT_TRACKS_3D_INVALID_STAMPS = 2;
export const OBJECT_TRACKS_3D_FRAME_MOTION_WORD_COUNT = GPU_FRAME_STAMP_LAYOUT.wordCount + 3;

export function resolveObjectTracks3DGrid(
  id: string,
  grid: Readonly<{width: number; height: number}>,
  frameCount: number
) {
  validateRequirement(id, Boolean(grid), 'grid must supply width and height');
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_OBJECT_TRACKS_3D_IMAGE_AXIS);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_OBJECT_TRACKS_3D_IMAGE_AXIS);
  validateCapacity(id, 'frameCount', frameCount, 1, MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT);
  const pixelsPerFrame = width * height;
  const pixelCount = pixelsPerFrame * frameCount;
  validateMaximumCount(
    id,
    'grid.width × grid.height × frameCount',
    pixelCount,
    MAXIMUM_OBJECT_TRACKS_3D_PIXEL_COUNT
  );
  return {width, height, pixelsPerFrame, pixelCount};
}
