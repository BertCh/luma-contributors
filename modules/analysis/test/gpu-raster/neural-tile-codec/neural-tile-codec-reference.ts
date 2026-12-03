// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** An independent scalar model for the direct single-frequency Fourier readout used in the specs. */
export type ReferenceModel = readonly [number, number, number];
export type ReferenceDimensions = {width: number; height: number};
export type ReferenceSlice = {
  models: readonly (ReferenceModel | undefined)[];
  validity: Uint32Array;
};

export function fitConstantFeatureTiles(
  source: ReferenceDimensions,
  tileSize: number,
  haloSize: number,
  samples: Float32Array,
  validity: Uint32Array,
  warmStart?: 'neighbor' | ReferenceSlice
): ReferenceSlice {
  const tileColumnCount = Math.ceil(source.width / tileSize);
  const tileRowCount = Math.ceil(source.height / tileSize);
  const models: (ReferenceModel | undefined)[] = [];
  for (let tileRow = 0; tileRow < tileRowCount; tileRow++) {
    for (let tileColumn = 0; tileColumn < tileColumnCount; tileColumn++) {
      const centerColumn = tileColumn * tileSize;
      const centerRow = tileRow * tileSize;
      const accepted = Array.from(samples).filter((_, index) => {
        const column = index % source.width;
        const row = Math.floor(index / source.width);
        return (
          !!validity[index] &&
          column >= centerColumn - haloSize &&
          column < centerColumn + tileSize + haloSize &&
          row >= centerRow - haloSize &&
          row < centerRow + tileSize + haloSize
        );
      });
      if (!accepted.length) {
        models.push(undefined);
        continue;
      }
      const seed =
        warmStart === 'neighbor'
          ? models[tileColumn > 0 ? models.length - 1 : models.length - tileColumnCount]
          : warmStart?.models[models.length];
      const bias = seed?.[2] ?? 0;
      const average = accepted.reduce((sum, value) => sum + value, 0) / accepted.length;
      // cos(0)=1 and sin(0)=0, so both bias and cosine coefficient have the same gradient.
      // One full Adam update with beta1=beta2=0, learningRate=epsilon=1 reduces to this formula.
      const gradient = 2 * (2 * bias - average);
      const weight = Math.fround(bias - gradient / (1 + Math.abs(gradient)));
      models.push([weight, 0, weight]);
    }
  }
  return {models, validity};
}

/** Test fixture encoder. DataView makes byte order and signed conversion explicit. */
export function packReferenceSlice(slice: ReferenceSlice) {
  const words = new Uint32Array(2 * slice.models.length);
  const bytes = new DataView(words.buffer);
  for (const [index, model] of slice.models.entries()) {
    const byteOffset = index * 8;
    if (!model) {
      bytes.setUint32(byteOffset, 0x7fc00000, true);
      continue;
    }
    words.set(packReferenceModel(model), byteOffset / 4);
  }
  const validity = new Uint32Array(Math.ceil(slice.validity.length / 32));
  for (const [cell, valid] of slice.validity.entries()) {
    if (valid) validity[Math.floor(cell / 32)] += 2 ** (cell % 32);
  }
  return {models: words, validity};
}

export function packReferenceModel(model: readonly number[]): Uint32Array {
  const words = new Uint32Array(1 + Math.ceil(model.length / 4));
  const bytes = new DataView(words.buffer);
  const maximum = Math.max(...model.map(Math.abs));
  if (maximum < 2 ** -126) return words;
  bytes.setFloat32(0, maximum, true);
  for (const [coefficient, weight] of model.entries()) {
    const magnitude =
      Math.abs(weight) < 2 ** -126 ? 0 : Math.round((Math.abs(weight) * 127) / maximum);
    bytes.setInt8(4 + coefficient, Math.sign(weight) * magnitude);
  }
  return words;
}

export function unpackReferenceModel(words: Uint32Array, parameterCount: number): number[] {
  const bytes = new DataView(words.buffer, words.byteOffset, words.byteLength);
  const magnitude = bytes.getFloat32(0, true);
  return Array.from(
    {length: parameterCount},
    (_, index) => (bytes.getInt8(4 + index) * magnitude) / 127
  );
}

/** Trigonometric features and the analytic Adam update for a single full-batch readout. */
export function fitFourierReadout(
  samples: readonly number[],
  basis: readonly number[],
  initialWeights: readonly number[]
) {
  const design = samples.map((_, column) => {
    const horizontal = (2 * column + 1) / samples.length - 1;
    const features: number[] = [];
    for (let frequency = 0; frequency < basis.length; frequency += 2) {
      const phase = 2 * Math.PI * horizontal * basis[frequency];
      features.push(Math.cos(phase), Math.sin(phase));
    }
    return [...features, 1];
  });
  const decode = (weights: readonly number[]) =>
    design.map(row => row.reduce((sum, value, parameter) => sum + value * weights[parameter], 0));
  const initial = decode(initialWeights);
  const fitted = initialWeights.map((weight, parameter) => {
    const gradient =
      (2 *
        initial.reduce(
          (sum, value, cell) => sum + (value - samples[cell]) * design[cell][parameter],
          0
        )) /
      samples.length;
    return Math.fround(weight - gradient / (Math.abs(gradient) + 1));
  });
  return {fitted, decode};
}

/** Decode direct Fourier weights and blend by interpolating across seams in source-cell units. */
export function decodeReferenceSlice(
  source: ReferenceDimensions,
  destination: ReferenceDimensions,
  tileSize: number,
  haloSize: number,
  slice: ReferenceSlice,
  frequency: readonly [number, number] = [0, 0]
): number[] {
  const tileColumnCount = Math.ceil(source.width / tileSize);
  const tileRowCount = Math.ceil(source.height / tileSize);
  const weightsForAxis = (
    position: number,
    extent: number,
    tileCount: number
  ): [number, number][] => {
    const core = Math.min(tileCount - 1, Math.floor(position / tileSize));
    const leftSeam = core * tileSize;
    const rightSeam = (core + 1) * tileSize;
    if (core > 0 && position < leftSeam + haloSize) {
      const neighbor = (leftSeam + haloSize - position) / (2 * haloSize);
      return [
        [core - 1, neighbor],
        [core, 1 - neighbor]
      ];
    }
    if (rightSeam < extent && position > rightSeam - haloSize) {
      const neighbor = (position - rightSeam + haloSize) / (2 * haloSize);
      return [
        [core, 1 - neighbor],
        [core + 1, neighbor]
      ];
    }
    return [[core, 1]];
  };
  return Array.from({length: destination.width * destination.height}, (_, index) => {
    const horizontal = (((index % destination.width) + 0.5) * source.width) / destination.width;
    const vertical =
      ((Math.floor(index / destination.width) + 0.5) * source.height) / destination.height;
    if (!slice.validity[Math.floor(vertical) * source.width + Math.floor(horizontal)]) return NaN;
    let sum = 0;
    let total = 0;
    for (const [tileRow, verticalWeight] of weightsForAxis(vertical, source.height, tileRowCount)) {
      for (const [tileColumn, horizontalWeight] of weightsForAxis(
        horizontal,
        source.width,
        tileColumnCount
      )) {
        const model = slice.models[tileRow * tileColumnCount + tileColumn];
        if (!model) continue;
        const normalizedHorizontal = 2 * (horizontal / tileSize - tileColumn) - 1;
        const normalizedVertical = 2 * (vertical / tileSize - tileRow) - 1;
        const phase =
          2 * Math.PI * (normalizedHorizontal * frequency[0] + normalizedVertical * frequency[1]);
        const weight = horizontalWeight * verticalWeight;
        sum += weight * (model[0] * Math.cos(phase) + model[1] * Math.sin(phase) + model[2]);
        total += weight;
      }
    }
    return total ? sum / total : NaN;
  });
}

export function interpolateReference(
  lower: readonly number[],
  upper: readonly number[],
  fraction: number
) {
  if (fraction === 0) return lower;
  if (fraction === 1) return upper;
  return lower.map((value, index) => (1 - fraction) * value + fraction * upper[index]);
}
