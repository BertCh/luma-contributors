// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Independent float64 scalar reductions for the deliberately sparse fixture checkpoint. */
function normalize(values: readonly number[], epsilon: number): number[] {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const centered = values.map(value => value - mean);
  const variance = centered.reduce((sum, value) => sum + value ** 2, 0) / values.length;
  return centered.map(value => value / Math.sqrt(variance + epsilon));
}

function gelu(value: number) {
  // Integrate the standard normal density independently of the shader's erf polynomial.
  const end = Math.abs(value);
  const intervals = 64;
  const step = end / intervals;
  const density = (position: number) => Math.exp(-(position ** 2) / 2) / Math.sqrt(2 * Math.PI);
  let integral = density(0) + density(end);
  for (let index = 1; index < intervals; index++)
    integral += (index % 2 ? 4 : 2) * density(index * step);
  return value * (0.5 + (Math.sign(value) * integral * step) / 3);
}

function sigmoid(value: number) {
  return 1 / (1 + Math.exp(-value));
}

function interpolate(
  source: readonly number[],
  side: number,
  destinationSide: number,
  column: number,
  row: number
) {
  const toSource = (coordinate: number) =>
    Math.min(side - 1, Math.max(0, ((coordinate + 0.5) * side) / destinationSide - 0.5));
  const sourceColumn = toSource(column);
  const sourceRow = toSource(row);
  const left = Math.floor(sourceColumn);
  const top = Math.floor(sourceRow);
  const right = Math.min(left + 1, side - 1);
  const bottom = Math.min(top + 1, side - 1);
  const horizontal = sourceColumn - left;
  const vertical = sourceRow - top;
  return (
    (1 - horizontal) * (1 - vertical) * source[top * side + left] +
    horizontal * (1 - vertical) * source[top * side + right] +
    (1 - horizontal) * vertical * source[bottom * side + left] +
    horizontal * vertical * source[bottom * side + right]
  );
}

export type FixtureMemory = {spatial: number[]; pointer: number[]};

function sinePosition(row: number, channel: number) {
  const axis = channel < 4 ? Math.floor(row / 2) : row % 2;
  const frequency = Math.floor((channel % 4) / 2);
  const phase = (2 * Math.PI * (axis + 1)) / ((2 + 1e-6) * 10000 ** (frequency / 2));
  return channel % 2 ? Math.cos(phase) : Math.sin(phase);
}

function readHistory(
  column: number,
  history: readonly FixtureMemory[],
  recentSpatialEmbeddings: readonly number[]
) {
  const terms: {value: number; score: number}[] = [];
  const add = (value: number, position: number, keyColumn: number) => {
    // Only the first complex pair is populated. RoPE converts the dot product of the
    // rotated vectors into the cosine of the difference in their x coordinates.
    terms.push({
      value,
      score: (1.5 * (value + position + 0.25) * Math.cos(column - keyColumn)) / Math.sqrt(8)
    });
  };
  const addSpatial = (memory: FixtureMemory, temporal: number) => {
    memory.spatial.forEach((value, pixel) => {
      const spatial = Math.sin((2 * Math.PI * (Math.floor(pixel / 2) + 1)) / (2 + 1e-6));
      add(value, spatial + temporal, pixel % 2);
    });
  };
  addSpatial(history[0], -0.5);
  for (let age = 1; age <= Math.min(6, history.length - 1); age++)
    addSpatial(history[history.length - age], recentSpatialEmbeddings[age - 1]);
  const addPointer = ({pointer}: FixtureMemory) => {
    add(pointer[0], 0, 0);
    add(pointer[4], 0, 0);
  };
  addPointer(history[0]);
  for (let age = 1; age <= Math.min(15, history.length - 1); age++)
    addPointer(history[history.length - age]);
  const largest = Math.max(...terms.map(term => term.score));
  const weights = terms.map(term => Math.exp(term.score - largest));
  return (
    terms.reduce((sum, term, index) => sum + term.value * weights[index], 0) /
    weights.reduce((sum, weight) => sum + weight, 0)
  );
}

export function computeFixtureFrame(
  red: Float32Array,
  history: readonly FixtureMemory[],
  prompt?: {labels: readonly number[]} | {mask: Uint32Array} | {box: true},
  backgroundScore = 1,
  recentSpatialEmbeddings: readonly [number, number, number, number, number, number] = [
    0.75, -0.25, 0, 0, 0, 0
  ]
) {
  const mask = prompt && 'mask' in prompt ? prompt.mask : undefined;
  const labels = prompt && 'labels' in prompt ? prompt.labels : [];
  const clickCount = prompt && 'box' in prompt ? 2 : labels.length;
  const vision = [red[0], red[16], red[16 * 32], red[16 * 32 + 16]].map(pixel => {
    const signal = (pixel - Math.fround(0.485)) / Math.fround(0.229);
    const original = [signal, -signal, 0, 0, 0, 0, 0, 0];
    return normalize(normalize(original, 1e-6), 1e-6);
  });
  const conditioned = vision.map((features, pixel) => {
    if (mask) return features;
    if (history.length === 0)
      return features.map((value, channel) => value + ([0.125, -0.125][channel] ?? 0));
    const response = readHistory(pixel % 2, history, recentSpatialEmbeddings);
    return normalize(
      features.map(
        (value, channel) =>
          value + 0.1 * sinePosition(pixel, channel) + ([response, -response][channel] ?? 0)
      ),
      1e-5
    );
  });
  const initialToken =
    labels.reduce((sum, label) => sum + (label ? 2 : -2), 0) / (6 + Math.max(1, clickCount) + 1);
  let query = [initialToken, 0, 0, 0, 0, 0, 0, 0];
  for (let norm = 0; norm < 4; norm++) query = normalize(query, 1e-5);
  const decoderObject = backgroundScore + Math.max(0, query[0]);
  const objectScoreLogit = mask ? (mask.some(Boolean) ? 10 : -10) : decoderObject;
  const iou = mask ? 1 : sigmoid(clickCount <= 1 ? 1 : -1);
  const coefficient = clickCount <= 1 ? 3 : 1;

  const features = conditioned.map(row => {
    const keys = normalize(row, 1e-5);
    return gelu(
      normalize(
        keys.slice(0, 2).map(value => value * 0.001),
        1e-6
      )[0]
    );
  });
  const nativeLogits = Array.from({length: 64}, (_, index) => {
    const column = index % 8;
    const row = Math.floor(index / 8);
    const feature = features[Math.floor(row / 4) * 2 + Math.floor(column / 4)];
    const child = 1 + 2 * (row % 2) + (column % 2);
    return decoderObject <= 0 ? -1024 : coefficient * gelu(child * feature);
  });

  const maskLogits = mask
    ? Array.from(mask, bit => (bit ? 10 : -10))
    : Array.from({length: 1024}, (_, index) =>
        interpolate(nativeLogits, 8, 32, index % 32, Math.floor(index / 32))
      );
  const lowResolutionLogits = mask
    ? Array.from({length: 64}, (_, index) => {
        const column = index % 8;
        const row = Math.floor(index / 8);
        // The scale-4 tent integrates nearby pixel centers and normalizes at the edges.
        let numerator = 0;
        let denominator = 0;
        for (let pixel = 0; pixel < mask.length; pixel++) {
          const horizontal = Math.max(0, 1 - Math.abs(((pixel % 32) + 0.5) / 4 - (column + 0.5)));
          const vertical = Math.max(
            0,
            1 - Math.abs((Math.floor(pixel / 32) + 0.5) / 4 - (row + 0.5))
          );
          const weight = horizontal * vertical;
          numerator += maskLogits[pixel] * weight;
          denominator += weight;
        }
        return numerator / denominator;
      })
    : nativeLogits;

  const spatial = vision.map((row, pixel) => {
    const highIndex = 16 * (pixel % 2) + 16 * 32 * Math.floor(pixel / 2);
    let response = 20 * sigmoid(maskLogits[highIndex]) - 10;
    for (const width of [4, 16, 64, 256]) {
      // For (a,0,...,0), the first centered statistic and variance are analytic.
      const centered = (response * (width - 1)) / width;
      response = gelu(centered / Math.sqrt((response ** 2 * (width - 1)) / width ** 2 + 1e-6));
    }
    return row[0] + 0.25 * response;
  });
  const pointer =
    decoderObject > 0 && objectScoreLogit > 0
      ? [0.5, 0, 0, 0, -0.25, 0, 0, 0]
      : [-2, 0, 0, 0, 2, 0, 0, 0];
  return {maskLogits, lowResolutionLogits, iou, objectScoreLogit, memory: {spatial, pointer}};
}
