// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Box = readonly [number, number, number, number];
export type ConflictCandidate = {box: Box; featureId: number};
export type PackedConflictCandidates = {
  boxes: Float32Array<ArrayBuffer>;
  featureIds: Uint32Array<ArrayBuffer>;
};
type Pair = readonly [number, number];

export const CONFLICT_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'complete'
] as const;

/** Use these same arrays for GPU upload and the CPU oracle. */
export function packConflictCandidates(
  candidates: readonly ConflictCandidate[]
): PackedConflictCandidates {
  return {
    boxes: new Float32Array(candidates.flatMap(candidate => candidate.box)),
    featureIds: Uint32Array.from(candidates, candidate => candidate.featureId)
  };
}

/** Brute-force overlaps on packed input, independent of hash geometry and fallback. */
export function getConflictGraphOnCPU(
  {boxes, featureIds}: PackedConflictCandidates,
  maximumPairs: number,
  parametersValid = true
) {
  if (boxes.length !== 4 * featureIds.length) {
    throw new Error('boxes must contain four coordinates per featureIds row');
  }
  const candidates = Array.from(featureIds, (featureId, row) => {
    const coordinates = boxes.subarray(4 * row, 4 * row + 4);
    const [minX, minY, maxX, maxY] = coordinates;
    if (
      !parametersValid ||
      featureId === 0xffffffff ||
      !coordinates.every(Number.isFinite) ||
      minX >= maxX ||
      minY >= maxY
    ) {
      return undefined;
    }
    return {minX, minY, maxX, maxY, featureId};
  });
  const requiredPairs: Pair[] = [];
  for (const [left, leftCandidate] of candidates.entries()) {
    if (!leftCandidate) continue;
    for (let right = left + 1; right < candidates.length; right++) {
      const rightCandidate = candidates[right];
      if (!rightCandidate || leftCandidate.featureId === rightCandidate.featureId) continue;
      if (
        Math.max(leftCandidate.minX, rightCandidate.minX) <
          Math.min(leftCandidate.maxX, rightCandidate.maxX) &&
        Math.max(leftCandidate.minY, rightCandidate.minY) <
          Math.min(leftCandidate.maxY, rightCandidate.maxY)
      ) {
        requiredPairs.push([left, right]);
      }
    }
  }

  const pairs = requiredPairs.slice(0, maximumPairs);
  const rows: number[][] = candidates.map(() => []);
  for (const [left, right] of pairs) {
    rows[left].push(right);
    rows[right].push(left);
  }
  const offsets = [0];
  for (const row of rows) offsets.push(offsets[offsets.length - 1] + row.length);
  const invalidCount = candidates.filter(candidate => !candidate).length;
  return {
    leftRows: pairs.map(([left]) => left),
    rightRows: pairs.map(([, right]) => right),
    degrees: rows.map(row => row.length),
    offsets,
    neighbors: rows.flatMap(row => row.sort((first, second) => first - second)),
    count: pairs.length,
    requiredCount: requiredPairs.length,
    overflow: Number(requiredPairs.length > maximumPairs),
    invalidCount,
    complete: Number(parametersValid && requiredPairs.length <= maximumPairs && invalidCount === 0)
  };
}

export const BOUNDARY_CANDIDATES = [
  {box: [-0.75, -0.75, 2.25, 2.25], featureId: 10},
  {box: [0.25, 0.25, 3.25, 3.25], featureId: 11},
  {box: [0.5, 0.5, 1.5, 1.5], featureId: 10},
  {box: [2.25, -0.75, 3.25, 1.25], featureId: 12},
  {box: [3.25, 3.25, 4.25, 4.25], featureId: 13},
  {box: [12.25, 12.25, 13.25, 13.25], featureId: 14}
] as const satisfies readonly ConflictCandidate[];

export const SMALLEST_COORDINATE = 2 ** -149;
const largeNormalCell = 2 ** 20;
const farCoordinate = 2 ** 100;
const farCoordinateSpacing = 2 ** 77;

export const EXACT_PAIR_CASES = [
  {
    name: 'a footprint spanning five cells',
    cellSize: 1,
    fallbackCount: 1,
    rows: [
      {box: [0, 0, 4, 1], featureId: 1},
      {box: [1, 0, 2, 1], featureId: 2}
    ]
  },
  {
    name: 'a normalized endpoint below the normal float32 range',
    cellSize: largeNormalCell,
    fallbackCount: 1,
    rows: [
      {box: [-(2 ** -120), 0, 3 * largeNormalCell, largeNormalCell], featureId: 1},
      {box: [0, 0, largeNormalCell, largeNormalCell], featureId: 2}
    ]
  },
  {
    name: 'coordinates whose normalized magnitude would overflow float32',
    cellSize: 2 ** -60,
    fallbackCount: 2,
    rows: [
      {box: [farCoordinate, 0, farCoordinate + 4 * farCoordinateSpacing, 1], featureId: 1},
      {
        box: [farCoordinate + farCoordinateSpacing, 0, farCoordinate + 2 * farCoordinateSpacing, 1],
        featureId: 2
      }
    ]
  },
  {
    name: 'identical positive-width boxes with subnormal x endpoints',
    cellSize: 1,
    fallbackCount: 2,
    rows: [
      {box: [SMALLEST_COORDINATE, 0, 2 * SMALLEST_COORDINATE, 1], featureId: 1},
      {box: [SMALLEST_COORDINATE, 0, 2 * SMALLEST_COORDINATE, 1], featureId: 2}
    ]
  }
] as const satisfies readonly {
  name: string;
  cellSize: number;
  fallbackCount: number;
  rows: readonly ConflictCandidate[];
}[];
