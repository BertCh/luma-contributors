// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const LOOP_IMAGE_SIZE = 11;
export const LOOP_IDENTITY_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0] as const;
export const LOOP_WORLD_TO_CANDIDATE = [0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0] as const;
export const LOOP_WORLD_TO_CURRENT = [1, 0, 0, 1, 0, 0, -1, 2, 0, 1, 0, 8] as const;

export const LOOP_CANDIDATE_POINTS = [
  [-1, 0, 4],
  [0, -1, 2],
  [1, 1, 4],
  [2, -1, 8],
  [-2, 1, 8],
  [1, -1, 4]
] as const;

// World (x, y, z) becomes candidate (-y, x, z), with focal 8 and principal point (5, 5).
export const LOOP_CANDIDATE_PIXELS = [
  [5, 3],
  [9, 5],
  [3, 7],
  [6, 7],
  [4, 3],
  [7, 7]
] as const;
export const LOOP_SUBPIXEL_SHIFT_METRES = 0.01;
export const LOOP_CANDIDATE_FEATURE_ORDER = [0, 6, 1, 2, 3, 4, 5] as const;
export const LOOP_MATCH_CAPACITY = LOOP_CANDIDATE_FEATURE_ORDER.length;
export const LOOP_HYPOTHESIS_COUNT = 128;

// A current pixel row is deliberately neither its candidate row nor simply the reverse.
export const LOOP_CURRENT_FEATURE_ORDER = [3, 1, 5, 2, 0, 4] as const;

export function getLoopCandidateSubpixel(feature: number): [number, number] {
  const [column, row] = LOOP_CANDIDATE_PIXELS[feature];
  return [column + (8 * LOOP_SUBPIXEL_SHIFT_METRES) / LOOP_CANDIDATE_POINTS[feature][2], row];
}

export const LOOP_MEASUREMENTS = {
  // Current (a,b,c) -> world (a-1,c-8,2-b) -> candidate (8-c,a-1,2-b).
  destinationToSource: [0, 0, -1, 8, 1, 0, 0, -1, 0, -1, 0, 2],
  // Candidate (a,b,c) -> world (b,-a,c) -> current (b+1,2-c,8-a).
  sourceToDestination: [0, 1, 0, 1, 0, 0, -1, 2, -1, 0, 0, 8]
} as const;

export function getLoopCurrentPixel(point: (typeof LOOP_CANDIDATE_POINTS)[number]) {
  const [x, y, z] = point;
  return [5 + (4 * (x + 1)) / (y + 8), 5 + (4 * (2 - z)) / (y + 8)];
}
