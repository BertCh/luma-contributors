// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Enumerates all legal partitions of a small fixture using direct float64 pairwise costs. */
export function enumerateJenksThresholds(values: Float32Array, classCount: number): number[] {
  const sorted = Array.from(values)
    .filter(Number.isFinite)
    .sort((first, second) => first - second);
  const splits = sorted.flatMap((value, row) =>
    row > 0 && value !== sorted[row - 1] ? [row] : []
  );
  const splitCount = Math.min(classCount - 1, splits.length);
  let best: number[] = [];
  let bestCost = Infinity;
  const path: number[] = [];
  const intervalCost = (start: number, end: number) => {
    // Each unordered pair contributes once. The identity is sum((x - mean)^2) =
    // sum((x_i - x_j)^2 for i < j) / number of observations.
    let sum = 0;
    for (let first = start; first < end; first++) {
      for (let second = first + 1; second < end; second++) {
        sum += (sorted[second] - sorted[first]) ** 2;
      }
    }
    return end > start ? sum / (end - start) : 0;
  };
  const hasEarlierLastSplit = () => {
    for (let index = path.length - 1; index >= 0; index--) {
      if (path[index] !== best[index]) return path[index] < best[index];
    }
    return false;
  };
  const visit = (next: number, start: number, cost: number) => {
    if (path.length === splitCount) {
      const total = cost + intervalCost(start, sorted.length);
      if (total < bestCost || (total === bestCost && hasEarlierLastSplit())) {
        bestCost = total;
        best = [...path];
      }
      return;
    }
    const remaining = splitCount - path.length;
    for (let candidate = next; candidate <= splits.length - remaining; candidate++) {
      const split = splits[candidate];
      path.push(split);
      visit(candidate + 1, split, cost + intervalCost(start, split));
      path.pop();
    }
  };
  visit(0, 0, 0);
  return best.map(row => sorted[row]);
}

/** The double-single low limb distinguishes the two near-unit differences. */
export const JENKS_PRECISION_OFFSET = -(2 ** -65);
