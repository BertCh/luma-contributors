// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Sparse, float64 oracle for an architecture-size synthetic checkpoint. It reasons in semantic
// tokens, axes and heads throughout and never reads a GPU layout, packed weight table or WGSL.
export const REFERENCE_WIDTH = 192;
export const REFERENCE_PATCH_SIZE = 16;
export const REFERENCE_BAND_MEANS = [1087, 1342, 1433, 2734, 1958, 1363];
export const REFERENCE_BAND_DEVIATIONS = [2248, 2179, 2178, 1850, 1242, 1049];
export const REFERENCE_TIME_SCALE = Math.fround(0.23);
export const REFERENCE_LOCATION_SCALE = Math.fround(-0.17);

export const PATCH_TERMS = [
  {band: 0, row: 1, column: 2, channel: 0, weight: 0.5},
  {band: 1, row: 13, column: 1, channel: 97, weight: 0.25},
  {band: 2, row: 3, column: 15, channel: 36, weight: -0.5},
  {band: 3, row: 4, column: 5, channel: 71, weight: 0.5},
  {band: 4, row: 6, column: 2, channel: 147, weight: -0.25},
  {band: 5, row: 2, column: 1, channel: 0, weight: -0.25}
] as const;

export const PATCH_BIAS = {channel: 23, value: 0.125};
export const CLASS_TOKEN_CHANNELS = [
  {channel: 4, value: 0.75},
  {channel: 67, value: -0.5}
];

export const ATTENTION_HEADS = [
  {
    head: 0,
    queryInput: 0,
    queryChannel: 2,
    keyInput: 36,
    valueInput: 48,
    valueChannel: 11,
    projectedChannel: 18,
    projectionWeight: 0.5
  },
  {
    head: 1,
    queryInput: 67,
    queryChannel: 31,
    keyInput: 71,
    valueInput: 97,
    valueChannel: 45,
    projectedChannel: 23,
    projectionWeight: -0.25
  },
  {
    head: 2,
    queryInput: 147,
    queryChannel: 1,
    keyInput: 23,
    valueInput: 18,
    valueChannel: 60,
    projectedChannel: 150,
    projectionWeight: 0.375
  }
] as const;

// Each MLP writes a different channel that the next block reads. Every block also has
// independent attention and two different normalization parameter sets.
export const REFERENCE_BLOCKS = Array.from({length: 12}, (_, index) => ({
  index,
  attentionScale: (index % 2 === 0 ? 1 : -1) * (0.5 + index / 32),
  queryBias: (index + 1) / 32,
  projectionScale: (3 + (index % 4)) / 16,
  expandedInput: index === 0 ? 18 : 25 + index,
  expandedChannel: 157 + 41 * index,
  expansionBias: 0.25 + index / 64,
  contractedChannel: 26 + index
}));

export function referenceNormGain(channel: number, normIndex = 0): number {
  return 1 + (((channel + normIndex) % 3) - 1) / 16 + normIndex / 256;
}

export function referenceNormShift(channel: number, normIndex = 0): number {
  return (((channel + normIndex) % 5) - 2) / 64 + normIndex / 512;
}

export function makeReferenceHls(
  width: number,
  height: number,
  frameCount: number
): Float32Array[][] {
  return Array.from({length: frameCount}, (_, frameIndex) =>
    REFERENCE_BAND_MEANS.map((mean, bandIndex) =>
      Float32Array.from({length: width * height}, (_, index) => {
        const row = Math.floor(index / width);
        const column = index % width;
        return (
          mean +
          REFERENCE_BAND_DEVIATIONS[bandIndex] *
            (0.09 * (frameIndex + 1) + 0.031 * bandIndex + 0.003 * row - 0.002 * column)
        );
      })
    )
  );
}

export function referenceSinCos(coordinate: number, width: number): number[] {
  const half = width / 2;
  const angles = Array.from({length: half}, (_, index) => coordinate / 10 ** ((4 * index) / half));
  return [...angles.map(Math.sin), ...angles.map(Math.cos)];
}

/** Evaluates the Hermite polynomial between two source centres, with clamped Catmull slopes. */
function referenceInterpolateAxis(coordinate: number, width: number): number[] {
  const left = Math.floor(coordinate);
  const fraction = coordinate - left;
  const previous = referenceSinCos(Math.max(0, left - 1), width);
  const start = referenceSinCos(left, width);
  const end = referenceSinCos(Math.min(13, left + 1), width);
  const following = referenceSinCos(Math.min(13, left + 2), width);
  const squared = fraction * fraction;
  const cubed = squared * fraction;
  return start.map((value, channel) => {
    const startSlope = 0.75 * (end[channel] - previous[channel]);
    const endSlope = 0.75 * (following[channel] - value);
    return (
      (2 * cubed - 3 * squared + 1) * value +
      (cubed - 2 * squared + fraction) * startSlope +
      (3 * squared - 2 * cubed) * end[channel] +
      (cubed - squared) * endSlope
    );
  });
}

export function referencePatchPosition(
  column: number,
  row: number,
  frame: number,
  columns: number,
  rows: number
): number[] {
  return [
    ...referenceInterpolateAxis(columns === 1 ? 0 : (13 * column) / (columns - 1), 72),
    ...referenceInterpolateAxis(rows === 1 ? 0 : (13 * row) / (rows - 1), 72),
    ...referenceSinCos(frame, 48)
  ];
}

export function referenceLayerNorm(values: readonly number[], normIndex = 0): number[] {
  const mean = values.reduce((total, value) => total + value, 0) / values.length;
  const variance = values.reduce((total, value) => total + (value - mean) ** 2, 0) / values.length;
  return values.map(
    (value, channel) =>
      ((value - mean) / Math.sqrt(variance + 1e-5)) * referenceNormGain(channel, normIndex) +
      referenceNormShift(channel, normIndex)
  );
}

export function referenceGelu(value: number): number {
  // Integrate the Taylor series for exp(-x²) to get erf on this fixture's bounded inputs.
  const angle = value / Math.SQRT2;
  let term = angle;
  let integral = angle;
  for (let order = 1; order <= 32; order++) {
    term *= -(angle ** 2) / order;
    integral += term / (2 * order + 1);
  }
  return value * (0.5 + integral / Math.sqrt(Math.PI));
}

export type PrithviReferenceInput = {
  width: number;
  height: number;
  frames: readonly (readonly Float32Array[])[];
  temporalCoordinates?: ArrayLike<number>;
  locationCoordinates?: ArrayLike<number>;
};

export function computePrithviReference(
  props: PrithviReferenceInput,
  blocks: readonly (typeof REFERENCE_BLOCKS)[number][] = REFERENCE_BLOCKS,
  swapBlockNorms = false
): Float64Array {
  const {width, height, frames, temporalCoordinates, locationCoordinates} = props;
  const patchColumns = width / REFERENCE_PATCH_SIZE;
  const patchRows = height / REFERENCE_PATCH_SIZE;
  const classToken = new Array<number>(REFERENCE_WIDTH).fill(0);
  for (const {channel, value} of CLASS_TOKEN_CHANNELS) classToken[channel] = value;
  let tokens = [classToken];
  const location = locationCoordinates && [
    ...referenceSinCos(locationCoordinates[0], 96),
    ...referenceSinCos(locationCoordinates[1], 96)
  ];
  for (const [frameIndex, frame] of frames.entries()) {
    const time = temporalCoordinates && [
      ...referenceSinCos(temporalCoordinates[2 * frameIndex], 96),
      ...referenceSinCos(temporalCoordinates[2 * frameIndex + 1], 96)
    ];
    for (let row = 0; row < patchRows; row++) {
      for (let column = 0; column < patchColumns; column++) {
        const signal = new Array<number>(REFERENCE_WIDTH).fill(0);
        signal[PATCH_BIAS.channel] = PATCH_BIAS.value;
        for (const term of PATCH_TERMS) {
          const pixelRow = row * REFERENCE_PATCH_SIZE + term.row;
          const pixelColumn = column * REFERENCE_PATCH_SIZE + term.column;
          const raw = frame[term.band][pixelRow * width + pixelColumn];
          const standardized =
            (raw - REFERENCE_BAND_MEANS[term.band]) / REFERENCE_BAND_DEVIATIONS[term.band];
          signal[term.channel] += standardized * term.weight;
        }
        const position = referencePatchPosition(column, row, frameIndex, patchColumns, patchRows);
        tokens.push(
          signal.map(
            (value, channel) =>
              value +
              position[channel] +
              (time ? REFERENCE_TIME_SCALE * time[channel] : 0) +
              (location ? REFERENCE_LOCATION_SCALE * location[channel] : 0)
          )
        );
      }
    }
  }

  for (const block of blocks) {
    const firstNorm = 2 * block.index + Number(swapBlockNorms);
    const secondNorm = 2 * block.index + Number(!swapBlockNorms);
    const normalized = tokens.map(token => referenceLayerNorm(token, firstNorm));
    const residual = tokens.map((token, tokenIndex) => {
      const result = [...token];
      for (const head of ATTENTION_HEADS) {
        const query =
          normalized[tokenIndex][head.queryInput] * block.attentionScale + block.queryBias;
        const logits = normalized.map(key => (query * key[head.keyInput] * 0.5) / 8);
        const maximum = Math.max(...logits);
        const unnormalized = logits.map(logit => Math.exp(logit - maximum));
        const total = unnormalized.reduce((sum, probability) => sum + probability, 0);
        const average = normalized.reduce(
          (sum, value, valueIndex) =>
            sum + (value[head.valueInput] * unnormalized[valueIndex]) / total,
          0
        );
        result[head.projectedChannel] += average * head.projectionWeight * block.projectionScale;
      }
      return result;
    });
    tokens = residual.map(token => {
      const normalizedToken = referenceLayerNorm(token, secondNorm);
      const hidden = referenceGelu(
        normalizedToken[block.expandedInput] * 0.1875 + block.expansionBias
      );
      const result = [...token];
      result[block.contractedChannel] += hidden * 0.5;
      return result;
    });
  }
  const normalized = tokens.map(token => referenceLayerNorm(token, 24)).slice(1);
  const patchCount = patchColumns * patchRows;
  return Float64Array.from(
    Array.from({length: patchCount}, (_, patch) =>
      frames.flatMap((_, frameIndex) => normalized[frameIndex * patchCount + patch])
    ).flat()
  );
}
