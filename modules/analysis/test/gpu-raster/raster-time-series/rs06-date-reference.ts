// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

function mean(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/** Add the float32 observations exactly as integer multiples of the smallest subnormal. */
function exactFloat32Mean(values: readonly number[]): number {
  const words = new Uint32Array(Float32Array.from(values).buffer);
  let sum = 0n;
  for (const word of words) {
    const exponent = (word >>> 23) & 0xff;
    const fraction = (word & 0x7fffff) + (exponent > 0 ? 0x800000 : 0);
    const magnitude = BigInt(fraction) << BigInt(Math.max(exponent - 1, 0));
    sum += word >>> 31 ? -magnitude : magnitude;
  }
  return (Number(sum) * 2 ** -149) / values.length;
}

/** Use the entire history to distinguish warmup, missing observations and ring capacity loss. */
export function referenceRollingMean(
  dates: readonly bigint[],
  values: readonly number[],
  duration: bigint,
  capacity: number
): number[] {
  return dates.map((date, slice) => {
    const start = date - duration;
    const included = values.slice(0, slice + 1).filter((_, item) => dates[item] > start);
    return dates[0] <= start && included.length <= capacity && included.every(Number.isFinite)
      ? exactFloat32Mean(included)
      : NaN;
  });
}

/** Direct exact matching against a date lookup, followed by a binary64 Pearson correlation. */
export function referenceLaggedCorrelation(
  dates: readonly bigint[],
  reference: readonly number[],
  values: readonly number[],
  lag: bigint,
  minimumPairCount: number
): {correlation: number; status: number; pairCount: number} {
  const indexed = new Map(dates.map((date, slice) => [date, values[slice]]));
  const pairs = dates.flatMap((date, slice) => {
    const from = reference[slice];
    const to = indexed.get(date + lag);
    return Number.isFinite(from) && to !== undefined && Number.isFinite(to) ? [[from, to]] : [];
  });
  const pairCount = pairs.length;
  if (pairCount < minimumPairCount) return {correlation: NaN, status: 1, pairCount};
  const referenceMean = mean(pairs.map(pair => pair[0]));
  const cellMean = mean(pairs.map(pair => pair[1]));
  let crossProduct = 0;
  let referenceSquares = 0;
  let cellSquares = 0;
  for (const [from, to] of pairs) {
    crossProduct += (from - referenceMean) * (to - cellMean);
    referenceSquares += (from - referenceMean) ** 2;
    cellSquares += (to - cellMean) ** 2;
  }
  return referenceSquares > 0 && cellSquares > 0
    ? {correlation: crossProduct / Math.sqrt(referenceSquares * cellSquares), status: 0, pairCount}
    : {correlation: NaN, status: 2, pairCount};
}

/** Linear interval lookup is independent of the shader's binary search. */
export function referenceDateSlots(
  dates: readonly bigint[],
  boundaries: readonly bigint[],
  intervalSlots: readonly number[],
  slotCount: number
): number[] {
  return dates.map(date => {
    const interval = intervalSlots.findIndex(
      (_, index) => boundaries[index] <= date && date < boundaries[index + 1]
    );
    return interval >= 0 && intervalSlots[interval] < slotCount ? intervalSlots[interval] : -1;
  });
}

export function referenceClimatology(
  slots: readonly number[],
  values: readonly number[],
  slotCount: number
): {counts: number[]; means: number[]; deviations: number[]} {
  const groups = Array.from({length: slotCount}, (_, slot) =>
    values.filter((value, slice) => slots[slice] === slot && Number.isFinite(value))
  );
  return {
    counts: groups.map(group => group.length),
    means: groups.map(mean),
    deviations: groups.map(group => {
      const center = mean(group);
      return group.length < 2
        ? NaN
        : Math.sqrt(
            group.reduce((sum, value) => sum + (value - center) ** 2, 0) / (group.length - 1)
          );
    })
  };
}

/** Integrate each adjacent linear segment, then build the weighted data matrix explicitly. */
export function referenceSnapshotField(
  dates: readonly bigint[],
  values: readonly (readonly number[])[],
  areaWeights: readonly number[]
): {gram: number[]; field: number[][]} {
  const intervalWidths = dates.slice(1).map((date, slice) => Number(date - dates[slice]));
  const totalWidth = Number(dates[dates.length - 1] - dates[0]);
  const timeWeights = dates.map(
    (_, slice) =>
      ((intervalWidths[slice - 1] ?? 0) + (intervalWidths[slice] ?? 0)) / (2 * totalWidth)
  );
  const field = values.map((series, cell) => {
    if (!series.every(Number.isFinite) || !(areaWeights[cell] > 0 && areaWeights[cell] <= 1)) {
      return series.map(() => NaN);
    }
    const integral = intervalWidths.reduce(
      (sum, width, slice) => sum + width * ((series[slice] + series[slice + 1]) / 2),
      0
    );
    return series.map(
      (value, slice) =>
        Math.sqrt(areaWeights[cell] * timeWeights[slice]) * (value - integral / totalWidth)
    );
  });
  const gram = dates.flatMap((_, row) =>
    dates.map((_, column) =>
      field.reduce(
        (sum, series) => (Number.isFinite(series[row]) ? sum + series[row] * series[column] : sum),
        0
      )
    )
  );
  return {gram, field};
}
