// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Exhaustive float64 DP for fixtures with few distinct values, with direct two-pass residuals. */
export function computeNaturalBreaksOracle(
  values: Float32Array,
  mask: Uint32Array,
  requestedClassCount: number,
  maximumClassCount: number
): {breaks: number[]; classCount: number; classCounts: number[]} {
  const selected = Array.from(values).filter(
    (value, index) => mask[index] !== 0 && !Number.isNaN(value)
  );
  const frequencies = new Map<number, number>();
  for (const value of selected) {
    if (Number.isFinite(value)) frequencies.set(value, (frequencies.get(value) ?? 0) + 1);
  }
  const groups = [...frequencies].sort(([first], [second]) => first - second);
  const groupCount = groups.length;
  const breaks = Array<number>(maximumClassCount + 1).fill(NaN);
  const classCounts = Array<number>(maximumClassCount).fill(0);
  const minimum = groups[0]?.[0];
  const maximum = groups[groupCount - 1]?.[0];
  if (groupCount === 0) {
    return {breaks, classCount: 0, classCounts};
  }
  const classCount = Math.min(requestedClassCount, groupCount);
  const costs = groups.map(([origin], start) => {
    const row = new Float64Array(groupCount + 1);
    for (let end = start + 1; end <= groupCount; end++) {
      const interval = groups.slice(start, end);
      const count = interval.reduce((sum, [, weight]) => sum + weight, 0);
      const mean =
        interval.reduce((sum, [value, weight]) => sum + weight * (value - origin), 0) / count;
      row[end] = interval.reduce(
        (sum, [value, weight]) => sum + weight * (value - origin - mean) ** 2,
        0
      );
    }
    return row;
  });
  const starts = Array.from({length: classCount + 1}, () => new Uint32Array(groupCount + 1));
  let previous = new Float64Array(groupCount + 1).fill(Infinity);
  previous[0] = 0;
  for (let layer = 1; layer <= classCount; layer++) {
    const current = new Float64Array(groupCount + 1).fill(Infinity);
    for (let end = layer; end <= groupCount; end++) {
      for (let start = layer - 1; start < end; start++) {
        const candidate = previous[start] + costs[start][end];
        if (candidate < current[end]) {
          current[end] = candidate;
          starts[layer][end] = start;
        }
      }
    }
    previous = current;
  }
  breaks[0] = minimum;
  breaks[classCount] = maximum;
  let end = groupCount;
  for (let layer = classCount; layer > 1; layer--) {
    end = starts[layer][end];
    breaks[layer - 1] = groups[end][0];
  }
  for (const value of selected) {
    let columnClass = 0;
    while (columnClass + 1 < classCount && value >= breaks[columnClass + 1]) columnClass++;
    classCounts[columnClass]++;
  }
  return {breaks, classCount, classCounts};
}
