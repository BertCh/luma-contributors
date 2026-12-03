// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const NO_LABEL = 0xffffffff;

/** Float64 Gauss–Jordan inverse, checking positive pivots on the symmetric regularized system. */
export function getMahalanobisReference(
  vectors: readonly number[],
  mean: readonly number[],
  covariance: readonly number[],
  ridgeLambda = 0,
  mask?: readonly number[]
): {distance: number[]; modelValidity: number; notPositiveDefinite: number} {
  const dimensions = mean.length;
  const distance = new Array<number>(vectors.length / dimensions).fill(NaN);
  const invalid = {distance, modelValidity: 0, notPositiveDefinite: 0};
  if (
    !mean.every(Number.isFinite) ||
    !Number.isFinite(ridgeLambda) ||
    ridgeLambda < 0 ||
    covariance.some((value, index) => {
      const row = Math.floor(index / dimensions);
      const column = index % dimensions;
      return !Number.isFinite(value) || value !== covariance[column * dimensions + row];
    })
  )
    return invalid;

  const augmented = Array.from({length: dimensions}, (_, row) =>
    Array.from({length: 2 * dimensions}, (_, column) =>
      column < dimensions
        ? covariance[row * dimensions + column] + (row === column ? ridgeLambda : 0)
        : Number(row === column - dimensions)
    )
  );
  for (let column = 0; column < dimensions; column++) {
    const pivot = augmented[column][column];
    if (!(pivot > 0)) return {...invalid, notPositiveDefinite: 1};
    const pivotRow = augmented[column];
    for (let entry = 0; entry < pivotRow.length; entry++) pivotRow[entry] /= pivot;
    for (let row = 0; row < dimensions; row++) {
      if (row === column) continue;
      const multiplier = augmented[row][column];
      for (let entry = 0; entry < pivotRow.length; entry++) {
        augmented[row][entry] -= multiplier * pivotRow[entry];
      }
    }
  }
  for (let pixel = 0; pixel < distance.length; pixel++) {
    const residual = mean.map((value, band) => vectors[pixel * dimensions + band] - value);
    if (mask?.[pixel] === 0 || !residual.every(Number.isFinite)) continue;
    let quadraticForm = 0;
    for (let row = 0; row < dimensions; row++) {
      for (let column = 0; column < dimensions; column++) {
        quadraticForm += residual[row] * augmented[row][dimensions + column] * residual[column];
      }
    }
    distance[pixel] = Math.sqrt(quadraticForm);
  }
  return {distance, modelValidity: 1, notPositiveDefinite: 0};
}

/** Float64 exhaustive distances. Ties retain the first label row. */
export function getNearestLabelReference(
  vectors: readonly number[],
  dimensions: number,
  labelVectors: readonly number[],
  metric: 'euclidean' | 'cosine',
  mask?: readonly number[]
): {distance: number[]; nearestLabelIndex: number[]} {
  const pixelCount = vectors.length / dimensions;
  const distance = new Array<number>(pixelCount).fill(NaN);
  const nearestLabelIndex = new Array<number>(pixelCount).fill(NO_LABEL);
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    const vector = vectors.slice(pixel * dimensions, (pixel + 1) * dimensions);
    if (mask?.[pixel] === 0 || !vector.every(Number.isFinite)) continue;
    let bestDistance = Infinity;
    for (let label = 0; label < labelVectors.length / dimensions; label++) {
      const example = labelVectors.slice(label * dimensions, (label + 1) * dimensions);
      if (!example.every(Number.isFinite)) continue;
      const score =
        metric === 'euclidean'
          ? Math.hypot(...vector.map((value, band) => value - example[band]))
          : getCosineDistance(vector, example);
      if (score < bestDistance) {
        bestDistance = score;
        distance[pixel] = score;
        nearestLabelIndex[pixel] = label;
      }
    }
  }
  return {distance, nearestLabelIndex};
}

function getCosineDistance(vector: readonly number[], example: readonly number[]): number {
  const vectorScale = Math.max(...vector.map(Math.abs));
  const exampleScale = Math.max(...example.map(Math.abs));
  if (vectorScale === 0 || exampleScale === 0) return Number(vectorScale !== exampleScale);
  const scaledVector = vector.map(value => value / vectorScale);
  const scaledExample = example.map(value => value / exampleScale);
  const vectorLength = Math.hypot(...scaledVector);
  const exampleLength = Math.hypot(...scaledExample);
  return (
    scaledVector.reduce((sum, value, band) => {
      const difference = value / vectorLength - scaledExample[band] / exampleLength;
      return sum + difference * difference;
    }, 0) / 2
  );
}

export const NON_POSITIVE_DEFINITE_COVARIANCES = [
  {name: 'a rank-one covariance', covariance: [36, 30, 30, 25]},
  {name: 'a rank-one covariance with reversed bands', covariance: [25, 30, 30, 36]},
  {
    name: 'an indefinite covariance with an overflowing squared coupling',
    covariance: [1, 2 ** 100, 2 ** 100, 1]
  }
];

export function getWideEuclideanReferenceFixture() {
  const query = new Array<number>(1024).fill(0);
  const labels = [1, ...query.slice(1).fill(2 ** -12), 1 + 2 ** -16, ...query.slice(1)];
  return {query, labels};
}

/** Positive definite with coupling between widely separated components. */
export function getDistantBandReferenceFixture() {
  const dimensions = 65;
  const mean = new Array<number>(dimensions).fill(0);
  const covariance = new Array<number>(dimensions ** 2).fill(0);
  for (let diagonal = 0; diagonal < dimensions; diagonal++) {
    covariance[diagonal * dimensions + diagonal] = 2;
  }
  for (const [row, column, value] of [
    [0, 32, 1],
    [32, 64, 1],
    [0, 64, 0.5]
  ]) {
    covariance[row * dimensions + column] = value;
    covariance[column * dimensions + row] = value;
  }
  const vectors = [...mean, ...mean];
  for (const band of [0, 32, 64]) vectors[dimensions + band] = 2;
  return {dimensions, mean, covariance, vectors};
}

/** The last Schur pivot is exactly zero after 32 half-ULP terms and a final unit term. */
export function getSingularSchurReferenceFixture() {
  const dimensions = 34;
  const lastBand = dimensions - 1;
  const mean = new Array<number>(dimensions).fill(0);
  const covariance = new Array<number>(dimensions ** 2).fill(0);
  const shift = 2 ** -12;
  for (let band = 0; band < lastBand; band++) {
    const coupling = band < lastBand - 1 ? shift : 1;
    covariance[band * dimensions + band] = 1;
    covariance[band * dimensions + lastBand] = coupling;
    covariance[lastBand * dimensions + band] = coupling;
  }
  covariance[dimensions ** 2 - 1] = 1 + 2 ** -19;
  const offset = [...mean];
  offset[lastBand] = 1;
  return {dimensions, mean, covariance, vectors: [...mean, ...offset]};
}
