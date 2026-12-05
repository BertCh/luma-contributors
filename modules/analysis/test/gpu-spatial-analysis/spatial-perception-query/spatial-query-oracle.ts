// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SpatialQueryPixel} from '../../../src/gpu-spatial-analysis/spatial-perception-query/spatial-perception-tools';

// For a 4 × 3 row-major image, label 7 occupies columns [110], [001], [000], [011].
// Reading down each column yields runs [0, 2, 3, 1, 4, 2]. Run deltas start at
// the fourth run, giving [0, 2, 3, -1, 1, 1], encoded as 023O11.
export const LABELS = new Uint32Array([7, 0, 2, 0, 7, 0, 0, 7, 0, 7, 0, 7]);
export const LABEL_RUNS = [0, 2, 3, 1, 4, 2] as const;
export const LABEL_RLE = {size: [3, 4], counts: '023O11'} as const;

// A 3 × 1 point map in the scene camera frame. The third row carries invalidity
// even though its XYZ is finite. The first two differ by (3, 4, 12), length 13.
export const POINTS = new Float32Array([1, 2, 3, 1, 4, 6, 15, 1, 1, 2, 3, 0]);
export const FIRST_PIXEL = {view: 'camera-a', x: 0, y: 0} as const;
export const SECOND_PIXEL = {view: 'camera-a', x: 1, y: 0} as const;
export const INVALID_PIXEL = {view: 'camera-a', x: 2, y: 0} as const;

export function oraclePointDistance(
  first: SpatialQueryPixel,
  second: SpatialQueryPixel
): number | null {
  if (first.x === INVALID_PIXEL.x || second.x === INVALID_PIXEL.x) return null;
  return first.x === second.x ? 0 : 13;
}

export const SCENE_OBJECTS = [
  {objectId: 27, className: 'chair'},
  {objectId: 5, className: 'table'},
  {objectId: 7, className: 'chair'}
] as const;

// Unit-half-extent boxes with centers separated by three metres along camera X.
export const OBJECT_PAIR = {
  distanceMeters: 1,
  relations: ['left']
} as const;
