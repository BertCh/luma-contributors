// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Independent float64 oracle. Query rows and masks index the same place table. */
export type AnalogueSearchCase = {
  values: Float32Array;
  blocks: readonly {columnCount: number; metric: 'cosine' | 'euclidean'}[];
  queryIds: Uint32Array;
  resultCapacity: number;
  blockMask?: Uint32Array;
  mask?: Uint32Array;
  regionMask?: Uint32Array;
  positions?: Float32Array;
  geographicUnits?: 'meters' | 'kilometers';
  sphereRadius?: number;
};

type Score = {id: number; distance: number; contributions: number[]};
const MISSING_ID = 0xffffffff;
const EARTH_MEAN_RADIUS_METERS = 6371008.8;

/** Uses a direct two-pass population variance and a cancellation-resistant cosine identity. */
export function searchAnalogueReference(input: AnalogueSearchCase, parameters: Float32Array) {
  const {values, blocks, queryIds, resultCapacity, blockMask, mask, regionMask, positions} = input;
  const columnCount = blocks.reduce((total, block) => total + block.columnCount, 0);
  const rowCount = values.length / columnCount;
  const blockCount = blocks.length;
  const radius = parameters[0];
  const sphereRadius = input.geographicUnits
    ? (input.sphereRadius ??
      EARTH_MEAN_RADIUS_METERS / (input.geographicUnits === 'kilometers' ? 1000 : 1))
    : undefined;
  const complete =
    Array.from(parameters).every(
      value => value === 0 || (Number.isFinite(value) && value >= 2 ** -126)
    ) &&
    (radius === 0 || positions !== undefined);
  let columnOffset = 0;
  const rowsByBlock = blocks.map(({columnCount: width}, block) => {
    const start = columnOffset;
    columnOffset += width;
    return Array.from({length: rowCount}, (_, row) => {
      const rowStart = row * columnCount + start;
      const attributes = Array.from(values.subarray(rowStart, rowStart + width));
      return blockMask?.[row * blockCount + block] === 0 || !attributes.every(Number.isFinite)
        ? undefined
        : attributes;
    });
  });
  const deviations = rowsByBlock.map((rows, block) => {
    const available = rows.filter((row): row is number[] => row !== undefined);
    return Array.from({length: blocks[block].columnCount}, (_, column) => {
      if (!available.length || blocks[block].metric === 'cosine') return 0;
      const columnValues = available.map(row => row[column]);
      const mean = columnValues.reduce((sum, value) => sum + value, 0) / available.length;
      return Math.sqrt(
        columnValues.reduce((sum, value) => sum + (value - mean) ** 2, 0) / available.length
      );
    });
  });
  const ids = new Uint32Array(queryIds.length * resultCapacity).fill(MISSING_ID);
  const distances = new Float64Array(ids.length).fill(NaN);
  const validity = new Uint32Array(ids.length);
  const counts = new Uint32Array(queryIds.length);
  const contributions = new Float64Array(ids.length * blockCount).fill(NaN);
  if (complete) {
    for (const [query, queryRow] of queryIds.entries()) {
      const scored: Score[] = [];
      if (queryRow >= rowCount) continue;
      for (let candidate = 0; candidate < rowCount; candidate++) {
        if (
          candidate === queryRow ||
          mask?.[candidate] === 0 ||
          regionMask?.[query * rowCount + candidate] === 0 ||
          (radius > 0 && !outsideRadius(positions!, queryRow, candidate, sphereRadius, radius))
        )
          continue;
        const blockDistances = rowsByBlock.map((rows, block) => {
          const first = rows[queryRow];
          const second = rows[candidate];
          if (!first || !second || parameters[block + 1] === 0) return NaN;
          if (blocks[block].metric === 'euclidean') {
            return Math.hypot(
              ...first.map((value, column) =>
                deviations[block][column] === 0
                  ? 0
                  : (value - second[column]) / deviations[block][column]
              )
            );
          }
          return cosineDistance(first, second);
        });
        const weightSum = blockDistances.reduce(
          (sum, distance, block) => sum + (Number.isFinite(distance) ? parameters[block + 1] : 0),
          0
        );
        if (weightSum === 0) continue;
        const terms = blockDistances.map(
          (distance, block) => (parameters[block + 1] / weightSum) * distance
        );
        const distance = terms.reduce((sum, term) => sum + (Number.isNaN(term) ? 0 : term), 0);
        scored.push({id: candidate, distance, contributions: terms});
      }
      // The published key has float32 precision. Retain the float64 scores and terms for
      // numerical comparison. The tie fixtures control rounding of intermediate quantities.
      scored.sort(
        (first, second) =>
          Math.fround(first.distance) - Math.fround(second.distance) || first.id - second.id
      );
      counts[query] = Math.min(scored.length, resultCapacity);
      for (const [rank, score] of scored.slice(0, resultCapacity).entries()) {
        const slot = query * resultCapacity + rank;
        ids[slot] = score.id;
        distances[slot] = score.distance;
        validity[slot] = 1;
        contributions.set(score.contributions, slot * blockCount);
      }
    }
  }
  return {ids, distances, validity, counts, contributions, complete: Number(complete)};
}

function cosineDistance(first: number[], second: number[]): number {
  const firstNorm = Math.hypot(...first);
  const secondNorm = Math.hypot(...second);
  if (firstNorm === 0 || secondNorm === 0) return firstNorm === secondNorm ? 0 : 1;
  const normProduct = firstNorm * secondNorm;
  const dot = first.reduce((sum, value, column) => sum + value * second[column], 0);
  const cosine = dot / normProduct;
  if (cosine <= 0) return Math.min(2, 1 - cosine);
  // Lagrange's identity gives sin²(angle) from squared minors without subtracting nearly
  // equal norms or dot products. Then sin²(angle)/(1 + cos(angle)) gives the distance.
  let sineSquared = 0;
  for (let left = 0; left < first.length; left++) {
    for (let right = left + 1; right < first.length; right++) {
      const minor = first[left] * second[right] - first[right] * second[left];
      sineSquared += (minor / normProduct) ** 2;
    }
  }
  return sineSquared / (1 + cosine);
}

function outsideRadius(
  positions: Float32Array,
  firstRow: number,
  secondRow: number,
  sphereRadius: number | undefined,
  radius: number
): boolean {
  const firstX = positions[firstRow * 2];
  const firstY = positions[firstRow * 2 + 1];
  const secondX = positions[secondRow * 2];
  const secondY = positions[secondRow * 2 + 1];
  if (![firstX, firstY, secondX, secondY].every(Number.isFinite)) return false;
  if (sphereRadius === undefined) return Math.hypot(firstX - secondX, firstY - secondY) > radius;
  if (Math.abs(firstY) > 90 || Math.abs(secondY) > 90) return false;
  const radians = Math.PI / 180;
  const squareSine = (value: number) => Math.sin((value * radians) / 2) ** 2;
  const haversine =
    squareSine(secondY - firstY) +
    Math.cos(firstY * radians) * Math.cos(secondY * radians) * squareSine(secondX - firstX);
  return 2 * sphereRadius * Math.asin(Math.sqrt(Math.min(1, haversine))) > radius;
}

/** Filters, missing modality, z-score and deterministic ties in one hand-checkable fixture. */
export function createMultimodalCase(): AnalogueSearchCase {
  const rowCount = 10;
  const blockCount = 3;
  const queryIds = new Uint32Array([0, 6, MISSING_ID]);
  const regionMask = new Uint32Array(queryIds.length * rowCount);
  regionMask.fill(1, 0, rowCount);
  regionMask[7] = 0;
  for (const row of [1, 3, 7, 8]) regionMask[rowCount + row] = 1;
  const blockMask = new Uint32Array(rowCount * blockCount).fill(1);
  blockMask[4 * blockCount + 1] = 0;
  blockMask[4 * blockCount + 2] = 0;

  return {
    values: new Float32Array([
      1,
      0,
      0,
      100,
      7,
      2,
      0,
      0,
      100,
      7,
      3,
      0,
      0,
      100,
      7,
      0,
      1,
      2,
      100,
      7,
      -1,
      0,
      2,
      100,
      7,
      0,
      1,
      2,
      100,
      7,
      0,
      0,
      2,
      100,
      7,
      NaN,
      7,
      0,
      100,
      7,
      0,
      0,
      NaN,
      1234,
      NaN,
      0,
      1,
      0,
      100,
      7
    ]),
    queryIds,
    blocks: [
      {columnCount: 2, metric: 'cosine'},
      {columnCount: 2, metric: 'euclidean'},
      {columnCount: 1, metric: 'euclidean'}
    ],
    resultCapacity: 6,
    blockMask,
    mask: new Uint32Array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1]),
    regionMask,
    positions: new Float32Array([0, 0, 3, 0, 4, 0, 5, 0, 6, 0, 1, 0, 20, 0, 8, 0, 9, 0, NaN, 0])
  };
}

export function createGeographicCase(): AnalogueSearchCase {
  return {
    values: new Float32Array([1, 1, -1, 1, 1]),
    blocks: [{columnCount: 1, metric: 'cosine'}],
    queryIds: new Uint32Array([0]),
    resultCapacity: 4,
    positions: new Float32Array([179.5, 0, -179.75, 0, -178, 0, 170, 0, 179.5, 91]),
    geographicUnits: 'kilometers',
    sphereRadius: 1000
  };
}

export function createGeographicUnitsCase(units: 'meters' | 'kilometers'): AnalogueSearchCase {
  return {
    values: new Float32Array([1, 1]),
    blocks: [{columnCount: 1, metric: 'cosine'}],
    queryIds: new Uint32Array([0]),
    resultCapacity: 1,
    positions: new Float32Array([0, 0, 1, 0]),
    geographicUnits: units
  };
}

export function createRadixCase(): AnalogueSearchCase {
  const rowCount = 257;
  const values = new Float32Array(rowCount).fill(1);
  values[256] = -1;
  return {
    values,
    blocks: [{columnCount: 1, metric: 'cosine'}],
    queryIds: new Uint32Array([0, 256, MISSING_ID]),
    resultCapacity: 3
  };
}

export function createEuclideanCase(): AnalogueSearchCase {
  return {
    values: new Float32Array([0, 0, 2, 4, 4, 8]),
    blocks: [{columnCount: 2, metric: 'euclidean'}],
    queryIds: new Uint32Array([0]),
    resultCapacity: 2
  };
}

export function createEuclideanUnderflowCase(): AnalogueSearchCase {
  return {
    values: new Float32Array([0, 2 ** -80, 0, 1]),
    blocks: [{columnCount: 1, metric: 'euclidean'}],
    queryIds: new Uint32Array([0]),
    resultCapacity: 1
  };
}

export function createRoundedTieCase(): AnalogueSearchCase {
  return {
    values: new Float32Array([1, 1, -1, -1, -1, 1]),
    blocks: [
      {columnCount: 1, metric: 'cosine'},
      {columnCount: 1, metric: 'cosine'}
    ],
    queryIds: new Uint32Array([0]),
    resultCapacity: 1
  };
}

export function createCosinePrecisionCase(): AnalogueSearchCase {
  return {
    values: new Float32Array([1, 0, 1, 2 ** -27, 1, 0, 3, 4]),
    blocks: [{columnCount: 2, metric: 'cosine'}],
    queryIds: new Uint32Array([0]),
    resultCapacity: 3
  };
}

export function createFeatureReplayCase(): AnalogueSearchCase {
  return {
    values: new Float32Array([1, 0, 1, 2, -1, 0, -1, 4]),
    blocks: [
      {columnCount: 1, metric: 'cosine'},
      {columnCount: 1, metric: 'euclidean'}
    ],
    queryIds: new Uint32Array([0]),
    resultCapacity: 2,
    blockMask: new Uint32Array(8).fill(1),
    mask: new Uint32Array([1, 1, 1, 0])
  };
}
