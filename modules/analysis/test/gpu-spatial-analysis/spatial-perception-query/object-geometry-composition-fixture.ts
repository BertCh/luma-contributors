// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_BACKGROUND_LABEL} from '../../../src/analysis-core/contracts/camera-geometry';

export const GRID = {width: 12, height: 4};
export const MEDIA = {kind: 'image', mediaIndex: 0, ...GRID} as const;
export const OBJECT_COUNT = 2;
export const FIRST_BOX_PIXEL = GRID.width + 1;
export const POINT_LOCATIONS = [
  [5, 1],
  [6, 1]
] as const;
export const SAMPLE_POSITIONS = [
  [3, 0, 4],
  [0, 0, 4]
] as const;
export const FIRST_TRANSLATION = [1, 2, 2] as const;
export const SECOND_TRANSLATION = [1, 3, 2] as const;

export function makeBoxSamples() {
  const pixelCount = GRID.width * GRID.height;
  const pointMap = new Float32Array(pixelCount * 3);
  const normals = new Float32Array(pixelCount * 3);
  const validity = new Uint32Array(pixelCount);
  const labels = new Uint32Array(pixelCount).fill(GPU_BACKGROUND_LABEL);
  // The fit sees eight corners per box. Its 4, 2, 1 extents distinguish all three axes.
  for (let slot = 0; slot < OBJECT_COUNT; slot++) {
    for (let corner = 0; corner < 8; corner++) {
      const column = 1 + 6 * slot + (corner % 4);
      const row = 1 + Math.floor(corner / 4);
      const pixel = row * GRID.width + column;
      pointMap.set(
        [6 * slot + (corner & 1 ? 2 : -2), corner & 2 ? 1 : -1, corner & 4 ? 5 : 4],
        pixel * 3
      );
      normals.set([0, -1, 0], pixel * 3);
      validity[pixel] = 1;
      labels[pixel] = slot;
    }
  }
  for (const [index, [column, row]] of POINT_LOCATIONS.entries()) {
    const pixel = row * GRID.width + column;
    pointMap.set(SAMPLE_POSITIONS[index], pixel * 3);
    normals.set([0, -1, 0], pixel * 3);
    validity[pixel] = 1;
  }
  return {pointMap, normals, validity, labels};
}

/** Both poses are axis permutations, so the solid distance follows from three interval gaps. */
export function getCompositionReference({pointMap, labels}: ReturnType<typeof makeBoxSamples>) {
  const boxes = [FIRST_TRANSLATION, SECOND_TRANSLATION].map((translation, slot) => {
    const lower = [Infinity, Infinity, Infinity];
    const upper = [-Infinity, -Infinity, -Infinity];
    for (const [pixel, label] of labels.entries()) {
      if (label !== slot) continue;
      const [x, y, z] = pointMap.subarray(3 * pixel, 3 * pixel + 3);
      const transformed = [y + translation[0], -x + translation[1], z + translation[2]];
      for (const [axis, value] of transformed.entries()) {
        lower[axis] = Math.min(lower[axis], value);
        upper[axis] = Math.max(upper[axis], value);
      }
    }
    return {lower, upper, center: lower.map((value, axis) => (value + upper[axis]) / 2)};
  });
  const [first, second] = boxes;
  const gaps = first.lower.map((minimum, axis) =>
    Math.max(0, minimum - second.upper[axis], second.lower[axis] - first.upper[axis])
  );
  const [firstSample, secondSample] = SAMPLE_POSITIONS;
  return {
    boxes,
    clearance: Math.hypot(...gaps),
    sampleDepth: firstSample[2],
    sampleRange: Math.hypot(...firstSample),
    sampleDistance: Math.hypot(...firstSample.map((value, axis) => value - secondSample[axis]))
  };
}
