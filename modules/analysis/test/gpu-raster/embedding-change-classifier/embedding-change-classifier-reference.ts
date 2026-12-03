// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const MISSING_LABEL = 0xffffffff;
const BIN_COUNT = 256;

type Embeddings = {
  dimensions: number;
  before: readonly number[];
  after: readonly number[];
  beforeMask?: readonly number[];
  afterMask?: readonly number[];
};

type LearnedModel =
  | {kind: 'weights'; classCount: number; parameters: readonly number[]; hiddenWidth?: number}
  | {kind: 'fit'; classCount: number; pixelRows: readonly number[]; labels: readonly number[]};

type PixelResult = {changeProbability: number; label: number; validity: number};
const MISSING_PIXEL: PixelResult = {changeProbability: NaN, label: MISSING_LABEL, validity: 0};

const LARGE_COMPONENT = 2 ** 70;

/** These integer powers are exact float32 values. Their product, 2^140, is outside float32. */
export const embeddingChangeWeightRangeCases = [
  {
    name: 'a nonrepresentable lifted product invalidates that pixel only',
    embeddings: {dimensions: 1, before: [LARGE_COMPONENT, 0], after: [LARGE_COMPONENT, 0]},
    parameters: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    probability: [NaN, 0.5],
    labels: [MISSING_LABEL, 0],
    validity: [0, 1],
    complete: 1
  },
  {
    name: 'an overflowing logit invalidates the batch',
    embeddings: {dimensions: 1, before: [0, 0], after: [LARGE_COMPONENT, 0]},
    // One nonzero weight: after -> changed. All input features remain finite.
    parameters: [0, 0, 0, LARGE_COMPONENT, 0, 0, 0, 0, 0, 0],
    probability: [NaN, NaN],
    labels: [MISSING_LABEL, MISSING_LABEL],
    validity: [0, 0],
    complete: 0
  }
];

function isRepresentableFloat32(value: number): boolean {
  return Number.isFinite(Math.fround(value));
}

function getEmbeddingPairs({dimensions, before, after, beforeMask, afterMask}: Embeddings) {
  return Array.from({length: before.length / dimensions}, (_, pixel) => {
    if (beforeMask?.[pixel] === 0 || afterMask?.[pixel] === 0) return undefined;
    const start = pixel * dimensions;
    const first = before.slice(start, start + dimensions);
    const second = after.slice(start, start + dimensions);
    return [...first, ...second].every(Number.isFinite) ? ([first, second] as const) : undefined;
  });
}

function classify(logits: readonly number[]): PixelResult {
  const maximum = Math.max(...logits);
  const weights = logits.map(logit => Math.exp(logit - maximum));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return {
    changeProbability: weights.slice(1).reduce((sum, weight) => sum + weight, 0) / total,
    label: logits.indexOf(maximum),
    validity: 1
  };
}

function denseLayer(
  features: readonly number[],
  width: number,
  parameters: readonly number[],
  offset: number
) {
  return Array.from({length: width}, (_, channel) => {
    // Keep ordinary arithmetic in float64. Check the range of the accumulated product
    // before applying the bias or activation, as the GPU stores those stages separately.
    let product = 0;
    for (const [component, feature] of features.entries()) {
      product += feature * parameters[offset + component * width + channel];
      if (!isRepresentableFloat32(product)) return NaN;
    }
    const affine = product + parameters[offset + features.length * width + channel];
    return isRepresentableFloat32(affine) ? affine : NaN;
  });
}

/** Float64 oracle. For the fit, evaluate squared distances directly without packing a linear head. */
export function classifyEmbeddingsOnCPU(embeddings: Embeddings, model: LearnedModel) {
  const rows = getEmbeddingPairs(embeddings).map(pair => {
    if (!pair) return undefined;
    const [first, second] = pair;
    if (model.kind === 'fit' && [...first, ...second].some(value => Math.abs(value) > 32_768)) {
      return undefined;
    }
    const features = first.concat(
      second,
      first.map((value, band) => Math.abs(value - second[band])),
      first.map((value, band) => value * second[band])
    );
    return features.every(isRepresentableFloat32) ? features : undefined;
  });
  if (model.kind === 'weights') {
    const {parameters, classCount, hiddenWidth} = model;
    if (!parameters.every(isRepresentableFloat32)) {
      return {complete: 0, pixels: rows.map(() => MISSING_PIXEL)};
    }
    const zeroFeatures = new Array<number>(4 * embeddings.dimensions).fill(0);
    const logits = rows.map(row => {
      // Invalid pixels are zeroed before inference. The certificate still checks the whole batch.
      const features = row ?? zeroFeatures;
      if (hiddenWidth === undefined) return denseLayer(features, classCount, parameters, 0);
      const hidden = denseLayer(features, hiddenWidth, parameters, 0).map(value =>
        Math.max(0, value)
      );
      return denseLayer(hidden, classCount, parameters, (features.length + 1) * hiddenWidth);
    });
    if (logits.some(row => !row.every(Number.isFinite))) {
      return {complete: 0, pixels: rows.map(() => MISSING_PIXEL)};
    }
    return {
      complete: 1,
      pixels: rows.map((row, index) => (row ? classify(logits[index]) : MISSING_PIXEL))
    };
  }

  const exampleGroups: number[][][] = Array.from({length: model.classCount}, () => []);
  model.pixelRows.forEach((pixel, example) => {
    const vector = rows[pixel];
    const group = exampleGroups[model.labels[example]];
    if (vector && group) group.push(vector);
  });
  if (exampleGroups.some(group => group.length === 0)) {
    return {complete: 0, pixels: rows.map(() => MISSING_PIXEL)};
  }
  const centroids = exampleGroups.map(group =>
    group[0].map(
      (_, component) => group.reduce((sum, vector) => sum + vector[component], 0) / group.length
    )
  );
  return {
    complete: 1,
    pixels: rows.map(row =>
      row
        ? classify(
            centroids.map(
              centroid =>
                -0.5 *
                centroid.reduce(
                  (distance, value, component) => distance + (value - row[component]) ** 2,
                  0
                )
            )
          )
        : MISSING_PIXEL
    )
  };
}

export function classifyCosineOtsuOnCPU(embeddings: Embeddings) {
  const scores = getEmbeddingPairs(embeddings).map(pair => {
    if (!pair) return NaN;
    const [first, second] = pair;
    const firstNorm = Math.hypot(...first);
    const secondNorm = Math.hypot(...second);
    if (firstNorm === 0 || secondNorm === 0) return firstNorm === secondNorm ? 0 : 0.5;
    const cosine = first.reduce(
      (dot, value, band) => dot + (value / firstNorm) * (second[band] / secondNorm),
      0
    );
    return (1 - Math.max(-1, Math.min(1, cosine))) / 2;
  });
  const histogram = new Array<number>(BIN_COUNT).fill(0);
  for (const score of scores) {
    if (Number.isFinite(score)) histogram[Math.min(BIN_COUNT - 1, Math.floor(score * BIN_COUNT))]++;
  }
  const threshold = getOtsuThresholdOnCPU(histogram);
  return {
    threshold,
    pixels: scores.map(score =>
      Number.isFinite(score)
        ? {
            changeProbability: score,
            label: Number(threshold > 0 && score >= threshold),
            validity: 1
          }
        : MISSING_PIXEL
    )
  };
}

/** Recompute each side independently in float64 without subtracting a prefix moment. */
export function getOtsuThresholdOnCPU(histogram: readonly number[]): number {
  let bestBoundary = 0;
  let bestVariance = -1;
  for (let boundary = 1; boundary < histogram.length; boundary++) {
    let lowerCount = 0;
    let upperCount = 0;
    let lowerMoment = 0;
    let upperMoment = 0;
    for (const [bin, count] of histogram.entries()) {
      if (bin < boundary) {
        lowerCount += count;
        lowerMoment += bin * count;
      } else {
        upperCount += count;
        upperMoment += bin * count;
      }
    }
    if (lowerCount === 0 || upperCount === 0) continue;
    const separation = upperMoment / upperCount - lowerMoment / lowerCount;
    const variance = separation ** 2 * lowerCount * upperCount;
    if (variance > bestVariance) {
      bestVariance = variance;
      bestBoundary = boundary;
    }
  }
  return bestBoundary / histogram.length;
}

export function aggregateChangeZonesOnCPU(
  pixels: readonly PixelResult[],
  zoneRaster: readonly number[],
  zoneCount: number
) {
  const groups = Array.from({length: zoneCount}, (_, zone) =>
    pixels.filter((pixel, index) => pixel.validity === 1 && zoneRaster[index] === zone)
  );
  return {
    mean: groups.map(
      group => group.reduce((sum, pixel) => sum + pixel.changeProbability, 0) / group.length
    ),
    validCount: groups.map(group => group.length)
  };
}
