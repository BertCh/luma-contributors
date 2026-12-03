// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];
type Quad = readonly [Point, Point, Point, Point];

/** Shared slanted edge, reversed winding on the right, and a third row with a padded BVH leaf. */
export const SLANTED_CELLS: readonly Quad[] = [
  [
    [0, 0],
    [0.5, 0],
    [1.5, 1],
    [0, 1]
  ],
  [
    [0.5, 0],
    [1.5, 1],
    [2, 1],
    [2, 0]
  ],
  [
    [1, 1],
    [2, 1],
    [2, 2],
    [1, 2]
  ]
];

/** A concave quad whose interior diagonal joins vertices 1 and 3, and an edge-touching cell. */
export const CONCAVE_CELLS: readonly Quad[] = [
  [
    [2, 0],
    [0.5, 0.25],
    [0, 1],
    [0, 0]
  ],
  [
    [2, 0],
    [3, 0],
    [3, 1],
    [2, 1]
  ]
];

export const SLANTED_VALUES = [4, 12, 20];

export const THIN_PARALLELOGRAM: Quad = [
  [0, 0],
  [8192 / 16384, 8191 / 16384],
  [8193 / 16384, 8192 / 16384],
  [1 / 16384, 1 / 16384]
];

export const CORNER_CONTACT: Quad = [
  [-1, 1],
  [40, -40],
  [40, -41],
  [-1, 0]
];
export const SLIVER_SHIFT = 2 ** -10;
export const NARROW_OVERLAP: Quad = [
  [-1, 1 + SLIVER_SHIFT],
  [40, -40 + SLIVER_SHIFT],
  [40, -41 + SLIVER_SHIFT],
  [-1, SLIVER_SHIFT]
];

export const CANCELLATION_STRIPS: readonly Quad[] = [
  [
    [0, 0],
    [0.25, 0],
    [0.25, 1],
    [0, 1]
  ],
  [
    [0.25, 0],
    [0.75, 0],
    [0.75, 1],
    [0.25, 1]
  ],
  [
    [0.75, 0],
    [1, 0],
    [1, 1],
    [0.75, 1]
  ]
];

/** Exact in real arithmetic: integrate the length of the even-odd vertical sections. */
export function getOverlapOnCPU(quad: Quad, column: number, row: number): number {
  const edges = quad
    .map((start, index) => {
      const end = quad[(index + 1) % quad.length];
      const [left, right] = start[0] <= end[0] ? [start, end] : [end, start];
      return {left, right};
    })
    .filter(({left, right}) => left[0] < right[0])
    .map(({left, right}) => {
      const slope = (right[1] - left[1]) / (right[0] - left[0]);
      return {
        left,
        right,
        slope,
        height: (position: number) => left[1] + (position - left[0]) * slope
      };
    });
  const breakpoints = new Set([column, column + 1]);
  const addBreakpoint = (position: number) => {
    if (column < position && position < column + 1) breakpoints.add(position);
  };
  for (const point of quad) addBreakpoint(point[0]);
  for (const {left, right, slope} of edges) {
    if (slope === 0) continue;
    for (const boundary of [row, row + 1]) {
      const crossing = left[0] + (boundary - left[1]) / slope;
      if (left[0] < crossing && crossing < right[0]) addBreakpoint(crossing);
    }
  }

  const ordered = [...breakpoints].sort((first, second) => first - second);
  let area = 0;
  for (let slab = 1; slab < ordered.length; slab++) {
    const left = ordered[slab - 1];
    const right = ordered[slab];
    const middle = (left + right) / 2;
    const crossed = edges
      .filter(edge => edge.left[0] < middle && middle < edge.right[0])
      .sort((first, second) => first.height(middle) - second.height(middle));
    // A simple polygon's edge order is fixed inside each slab. Clipped section lengths
    // are linear until a vertex or a crossing of a horizontal rectangle side.
    for (let pair = 0; pair + 1 < crossed.length; pair += 2) {
      const lower = crossed[pair];
      const upper = crossed[pair + 1];
      const sectionLength = (position: number) =>
        Math.max(
          0,
          Math.min(row + 1, upper.height(position)) - Math.max(row, lower.height(position))
        );
      area += ((sectionLength(left) + sectionLength(right)) * (right - left)) / 2;
    }
  }
  return area;
}

function getAreaOnCPU(quad: Quad): number {
  let signedTwiceArea = 0;
  for (let corner = 0; corner < quad.length; corner++) {
    const next = quad[(corner + 1) % quad.length];
    signedTwiceArea += quad[corner][0] * next[1] - quad[corner][1] * next[0];
  }
  return Math.abs(signedTwiceArea) / 2;
}

/** Float64 oracle for legal geometry. It evaluates all pairs and has no GPU capacity limits. */
export function remapCurvilinearOnCPU(props: {
  cells: readonly Quad[];
  width: number;
  height: number;
  destinationArea: number;
  values: readonly number[];
  mask?: readonly number[];
  normalization: 'destination-area' | 'covered-area' | 'extensive';
}) {
  const {cells, width, height, destinationArea, values, mask, normalization} = props;
  const result = {values: [] as number[], coveredArea: [] as number[], status: [] as number[]};
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      let numerator = 0;
      let correction = 0;
      let support = 0;
      for (const [sourceRow, quad] of cells.entries()) {
        const value = values[sourceRow];
        if (!Number.isFinite(value) || mask?.[sourceRow] === 0) continue;
        const overlap = getOverlapOnCPU(quad, column, row);
        support += overlap;
        const weight = normalization === 'extensive' ? overlap / getAreaOnCPU(quad) : overlap;
        const contribution = value * weight;
        const next = numerator + contribution;
        // JavaScript uses binary64 without shader reassociation. Neumaier correction retains
        // the small term in the hand-derived signed-total fixture even at binary64 precision.
        correction +=
          Math.abs(numerator) >= Math.abs(contribution)
            ? numerator - next + contribution
            : contribution - next + numerator;
        numerator = next;
      }
      const divisor = normalization === 'covered-area' ? support : 1;
      result.values.push(support > 0 ? (numerator + correction) / divisor : NaN);
      result.coveredArea.push(support * destinationArea);
      result.status.push(support > 0 ? 0 : 1);
    }
  }
  return result;
}
