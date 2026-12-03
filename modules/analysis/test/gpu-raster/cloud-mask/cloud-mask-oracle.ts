// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

export const SCENE_WIDTH = 48;
export const SCENE_HEIGHT = 32;
export const TILE_STARTS = [0, 16] as const;
export const TILE_WIDTH = 32;
export const TILE_HALO = 8;
export const MISSING_PIXEL = 4 * SCENE_WIDTH + 2;
export const PARTIALLY_MISSING_PIXEL = 8 * SCENE_WIDTH + 4;

export function createCloudScene() {
  const cellCount = SCENE_WIDTH * SCENE_HEIGHT;
  const red = Float32Array.from({length: cellCount}, (_, index) => 1 + (index % SCENE_WIDTH));
  const green = Float32Array.from(
    {length: cellCount},
    (_, index) => 1 + (index % SCENE_WIDTH) + (index % 5)
  );
  const nearInfrared = Float32Array.from(
    {length: cellCount},
    (_, index) => 3 + Math.floor(index / SCENE_WIDTH)
  );
  const redValidity = new Uint32Array(cellCount).fill(1);
  redValidity[MISSING_PIXEL] = 0;
  redValidity[PARTIALLY_MISSING_PIXEL] = 0;
  green[MISSING_PIXEL] = 0;
  nearInfrared[MISSING_PIXEL] = NaN;
  return {red, green, nearInfrared, redValidity};
}

export function softmaxOnCPU(logits: readonly number[]) {
  const maximum = Math.max(...logits);
  const exponentials = logits.map(value => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map(value => value / total);
}

export function normalizeCloudBandOnCPU(samples: readonly number[]) {
  const present = samples.filter(Number.isFinite);
  const count = present.length;
  if (count === 0) return samples.map(() => 0);
  const mean = present.reduce((sum, value) => sum + value, 0) / count;
  const deviation = Math.sqrt(present.reduce((sum, value) => sum + (value - mean) ** 2, 0) / count);
  return samples.map(value =>
    Number.isFinite(value) && deviation > 0 ? (value - mean) / deviation : 0
  );
}

/** Oracle for the sparse V4 test template, whose sole active graph path is the /2 stem skip. */
export function classifyCloudSceneOnCPU(scene: ReturnType<typeof createCloudScene>) {
  const pixelCount = SCENE_WIDTH * SCENE_HEIGHT;
  const logits = Array.from({length: pixelCount}, () => [0, 0, 0, 0]);
  const sums = new Float64Array(pixelCount);
  const probabilities = new Float64Array(pixelCount * 4).fill(NaN);
  const labels = new Uint32Array(pixelCount).fill(0xffff_ffff);
  const validity = new Uint32Array(pixelCount);
  const tileLogits: number[][] = [];
  for (const left of TILE_STARTS) {
    const rasterIndices = Array.from(
      {length: TILE_WIDTH * SCENE_HEIGHT},
      (_, index) => Math.floor(index / TILE_WIDTH) * SCENE_WIDTH + left + (index % TILE_WIDTH)
    );
    const red = normalizeCloudBandOnCPU(
      rasterIndices.map(index => (scene.redValidity[index] ? scene.red[index] : NaN))
    );
    const green = normalizeCloudBandOnCPU(rasterIndices.map(index => scene.green[index] || NaN));
    const nearInfrared = normalizeCloudBandOnCPU(
      rasterIndices.map(index => scene.nearInfrared[index])
    );
    for (const [tileIndex, index] of rasterIndices.entries()) {
      if (index === MISSING_PIXEL) continue;
      const column = tileIndex % TILE_WIDTH;
      const row = Math.floor(tileIndex / TILE_WIDTH);
      // Stem stride two samples the even local source coordinate. The last nearest
      // decoder stage replicates it over its 2×2 cell. All other live taps are centered.
      const source = (row - (row % 2)) * TILE_WIDTH + column - (column % 2);
      const prediction = [
        0.25,
        2 * Math.max(red[source], 0),
        1.25 * Math.max(green[source], 0),
        Math.max(nearInfrared[source], 0) - 0.5
      ];
      const internalDistance = left === 0 ? TILE_WIDTH - 1 - column : column;
      const weight = Math.min(1, (internalDistance + 1) / (TILE_HALO + 1));
      for (const [channel, value] of prediction.entries()) logits[index][channel] += weight * value;
      if (index === 28 * SCENE_WIDTH + 24) tileLogits.push(prediction);
      sums[index] += weight;
    }
  }
  for (let index = 0; index < pixelCount; index++) {
    if (sums[index] === 0) continue;
    const values = logits[index].map(value => value / sums[index]);
    const normalized = softmaxOnCPU(values);
    labels[index] = values.indexOf(Math.max(...values));
    validity[index] = 1;
    for (const [channel, probability] of normalized.entries()) {
      probabilities[channel * pixelCount + index] = probability;
    }
  }
  return {probabilities, labels, validity, weightSum: sums, tileLogits};
}

/** Cosine similarity over spatial samples, separately within each channel head. */
export function crossCovarianceOnCPU(
  queries: readonly number[][],
  keys: readonly number[][],
  values: readonly number[][],
  temperatures: readonly number[]
) {
  const headWidth = queries.length / temperatures.length;
  return queries.flatMap((query, queryChannel) => {
    const head = Math.floor(queryChannel / headWidth);
    const first = head * headWidth;
    const headKeys = keys.slice(first, first + headWidth);
    const headValues = values.slice(first, first + headWidth);
    const norm = (vector: readonly number[]) => Math.max(1e-12, Math.hypot(...vector));
    const logits = headKeys.map(key => {
      const cosine = query.reduce(
        (sum, component, index) => sum + (component / norm(query)) * (key[index] / norm(key)),
        0
      );
      return cosine * temperatures[head];
    });
    const attention = softmaxOnCPU(logits);
    return query.map((_, pixel) =>
      headValues.reduce((sum, vector, index) => sum + vector[pixel] * attention[index], 0)
    );
  });
}
