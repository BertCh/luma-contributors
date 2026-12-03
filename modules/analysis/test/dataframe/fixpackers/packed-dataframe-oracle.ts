// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Largest finite binary32, written as its 24-bit significand times a power of two. */
export const MAXIMUM_FLOAT32 = (2 ** 24 - 1) * 2 ** 104;

/** Direct mixed BigInt/Number comparison uses the exact value of each operand. */
export function getWordWindowRows(
  rows: readonly bigint[],
  start: number | bigint,
  end: number | bigint
): number[] {
  return rows.flatMap((value, index) => (value >= start && value <= end ? [index] : []));
}

/** Rows are [0, 0], [1, 4], [2, 8] with opposite directions and opposite equal weights. */
export function getSignedCompositeScores(): number[] {
  return [0, 1, 2].map(row => (row / 2 - (1 - (4 * row) / 8)) / 2);
}

/** Both interior observations fall into the same 64-bin coarse cell. */
export function getWideRefinementFixture(): Float32Array {
  const scale = 2 ** 122;
  const values = new Float32Array(514);
  values.fill(-32 * scale, 0, 128);
  values.fill(-30 * scale, 128, 256);
  values.fill(32 * scale, 256, 512);
  values[512] = 0.25 * scale;
  values[513] = 0.75 * scale;
  return values;
}

/** Exhaustive contiguous partitions for small fixtures. Pairwise SSD uses float64 input units. */
export function getNaturalBreaksOracle(
  input: Float32Array,
  classCount: number
): {breaks: number[]; counts: number[]} {
  const values = Array.from(input).sort((left, right) => left - right);
  const boundaries = [0];
  let bestBoundaries: number[] = [];
  let bestCost = Infinity;
  const search = (start: number, remainingClasses: number, cost: number) => {
    const last = values.length - remainingClasses + 1;
    const first = remainingClasses === 1 ? last : start + 1;
    for (let end = first; end <= last; end++) {
      // A class edge cannot separate equal values.
      if (end < values.length && values[end - 1] === values[end]) continue;
      let squaredDifferences = 0;
      for (let left = start; left < end; left++) {
        for (let right = left + 1; right < end; right++) {
          squaredDifferences += (values[right] - values[left]) ** 2;
        }
      }
      const nextCost = cost + squaredDifferences / (end - start);
      boundaries.push(end);
      if (remainingClasses > 1) {
        search(end, remainingClasses - 1, nextCost);
      } else if (nextCost < bestCost) {
        bestCost = nextCost;
        bestBoundaries = [...boundaries];
      }
      boundaries.pop();
    }
  };
  search(0, classCount, 0);
  return {
    breaks: bestBoundaries.map(index => values[Math.min(index, values.length - 1)]),
    counts: bestBoundaries.slice(1).map((end, index) => end - bestBoundaries[index])
  };
}
