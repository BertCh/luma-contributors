// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type PopulationRow = readonly [group: number, value: number];

export const POPULATION: readonly PopulationRow[] = [
  [0, -4],
  [1, 4],
  [0, -2],
  [0, 0],
  [2, 1],
  [1, 2],
  [0, 4],
  [2, -1]
];

function float32MagnitudeInUnits(bits: number): bigint {
  const exponent = bits >>> 23;
  const fraction = bits & 0x7fffff;
  const significand = exponent === 0 ? fraction : fraction | 0x800000;
  return BigInt(significand) << BigInt(Math.max(0, exponent - 1));
}

function sumFloat32Values(values: readonly number[]): bigint {
  const words = new Uint32Array(Float32Array.from(values).buffer);
  let sum = 0n;
  for (const bits of words) {
    const units = float32MagnitudeInUnits(bits & 0x7fffffff);
    sum += bits >>> 31 === 0 ? units : -units;
  }
  return sum;
}

// Search the representable float32 values by their integer encodings. Compare distances
// to the enclosing pair in integer units, independently of the GPU's limb division.
function roundFloat32Ratio(numerator: bigint, denominator: bigint): number {
  if (numerator === 0n) return 0;
  const magnitude = numerator < 0n ? -numerator : numerator;
  let lower = 0;
  let upper = 0x7f7fffff;
  while (upper - lower > 1) {
    const middle = lower + Math.floor((upper - lower) / 2);
    if (float32MagnitudeInUnits(middle) * denominator <= magnitude) lower = middle;
    else upper = middle;
  }
  const distanceBelow = magnitude - float32MagnitudeInUnits(lower) * denominator;
  const distanceAbove = float32MagnitudeInUnits(upper) * denominator - magnitude;
  const useUpper =
    distanceAbove < distanceBelow || (distanceAbove === distanceBelow && (upper & 1) === 0);
  const sign = numerator < 0n ? 0x80000000 : 0;
  return new Float32Array(Uint32Array.of(sign | (useUpper ? upper : lower)).buffer)[0];
}

export function computePrefixReference(
  rows: readonly PopulationRow[],
  prefixCount: number,
  groupCount: number,
  edges: readonly number[],
  confidence: number
) {
  const populationCount = rows.length;
  const binCount = edges.length - 1;
  const missing = populationCount - prefixCount;
  const scale = prefixCount > 0 ? populationCount / prefixCount : 0;
  const minimum = edges[0];
  const maximum = edges[binCount];
  const magnitude = Math.max(Math.abs(minimum), Math.abs(maximum));
  const span = maximum - minimum;
  const totalSpan = Math.max(0, maximum) - Math.min(0, minimum);
  const claimCount = Math.max(1, populationCount) * groupCount * (binCount + 3);
  const confidenceRadius = (observed: number) =>
    Math.sqrt(
      (Math.log((2 * claimCount) / (1 - confidence)) * (1 - (observed - 1) / populationCount)) /
        (2 * observed)
    );
  const totalRadius =
    prefixCount > 0
      ? Math.min(missing, populationCount * confidenceRadius(prefixCount))
      : populationCount;
  // Compare the public radii, including the documented float32 rounding cushion.
  const padding = 2 ** -18;
  const radius = (value: number, reference: number, minimumPadding = 0) =>
    missing === 0 ? 0 : value + (value + reference) * padding + minimumPadding;
  const observedRows = rows.slice(0, prefixCount);
  const groups = Array.from({length: groupCount}, (_, groupIndex) => {
    const groupValues = observedRows
      .filter(([group]) => group === groupIndex)
      .map(([, value]) => value);
    const count = groupValues.length;
    const sum = sumFloat32Values(groupValues);
    const meanRadius =
      count > 0 ? span * Math.min(1, missing / count, confidenceRadius(count)) : span;
    const histogram = edges
      .slice(0, -1)
      .map(
        (edge, bin) =>
          scale *
          groupValues.filter(
            value =>
              value >= edge &&
              (bin === binCount - 1 ? value <= edges[bin + 1] : value < edges[bin + 1])
          ).length
      );
    return {
      count: count * scale,
      sum:
        prefixCount > 0 ? roundFloat32Ratio(sum * BigInt(populationCount), BigInt(prefixCount)) : 0,
      mean: count > 0 ? roundFloat32Ratio(sum, BigInt(count)) : Number.NaN,
      validity: Number(count > 0),
      countErrorBound: radius(totalRadius, populationCount),
      sumErrorBound: radius(
        totalSpan * totalRadius,
        magnitude * populationCount,
        magnitude > 0 ? 2 ** -100 : 0
      ),
      meanErrorBound: radius(meanRadius, magnitude, magnitude > 0 ? 2 ** -124 : 0),
      histogram,
      histogramErrorBound: Array.from({length: binCount}, () =>
        radius(totalRadius, populationCount)
      )
    };
  });
  return {
    rowCount: [prefixCount],
    coverage: [populationCount === 0 ? 1 : prefixCount / populationCount],
    complete: [Number(missing === 0)],
    approximation: [Number(missing > 0)],
    invalidCount: [0],
    count: groups.map(group => group.count),
    sum: groups.map(group => group.sum),
    mean: groups.map(group => group.mean),
    validity: groups.map(group => group.validity),
    countErrorBound: groups.map(group => group.countErrorBound),
    sumErrorBound: groups.map(group => group.sumErrorBound),
    meanErrorBound: groups.map(group => group.meanErrorBound),
    histogram: groups.flatMap(group => group.histogram),
    histogramErrorBound: groups.flatMap(group => group.histogramErrorBound)
  };
}

// Test-only Fisher–Yates; rejection makes the selected index unbiased within the RNG word range.
export function shuffledRows(rows: readonly PopulationRow[], seed: number): PopulationRow[] {
  const shuffled = [...rows];
  let state = seed;
  const wordRange = 2 ** 32;
  for (let tail = shuffled.length - 1; tail > 0; tail--) {
    const indexCount = tail + 1;
    const ceiling = wordRange - (wordRange % indexCount);
    let word: number;
    do {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      word = state >>> 0;
    } while (word >= ceiling);
    const picked = word % indexCount;
    [shuffled[tail], shuffled[picked]] = [shuffled[picked], shuffled[tail]];
  }
  return shuffled;
}
