// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GalileoEncoderGroup,
  GalileoEncoderModel
} from '../../../src/raster-analysis/galileo-encoder/galileo-parameters';

export type GalileoReferenceBand = {
  values: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
};

export type GalileoReferenceInput = {
  width: number;
  patchSize: 1 | 8;
  resolution: number;
  months: readonly number[];
  groups: Partial<Record<GalileoEncoderGroup, readonly GalileoReferenceBand[]>>;
};

export function createGalileoTinyReferenceInput(): GalileoReferenceInput {
  return {
    width: 2,
    patchSize: 1,
    resolution: 12,
    months: [9, 12],
    groups: {
      S1: [
        {values: Float32Array.of(0.37, 3, 0.7, 4, -0.4, 5, NaN, 6)},
        {
          values: Float32Array.of(1.1, -7, -2, -8, 1.8, -9, 3.1, -10),
          validity: Uint32Array.of(1, 1, 0, 1, 1, 1, 1, 1)
        }
      ]
    }
  };
}

type SparseTensor = {
  shape: readonly number[];
  terms: readonly (readonly [number, number])[];
  defaultValue: number;
};
type ProjectionTerm = {output: number; band: number; row: number; column: number; value: number};

const GROUPS = {
  S1: ['space_time', 0, 2],
  S2_RGB: ['space_time', 1, 3],
  S2_Red_Edge: ['space_time', 2, 3],
  S2_NIR_10m: ['space_time', 3, 1],
  S2_NIR_20m: ['space_time', 4, 1],
  S2_SWIR: ['space_time', 5, 2],
  NDVI: ['space_time', 6, 1],
  SRTM: ['space', 0, 2],
  DW: ['space', 1, 9],
  WC: ['space', 2, 5],
  ERA5: ['time', 0, 2],
  TC: ['time', 1, 3],
  VIIRS: ['time', 2, 1],
  LS: ['static', 0, 1],
  location: ['static', 1, 3],
  DW_static: ['static', 2, 9],
  WC_static: ['static', 3, 5]
} as const;

// Distinct asymmetric filter taps make row/column swaps and band-order swaps observable.
const PROJECTIONS: Partial<Record<GalileoEncoderGroup, ProjectionTerm[]>> = {
  NDVI: [
    {output: 0, band: 0, row: 0, column: 1, value: 0.45},
    {output: 1, band: 0, row: 7, column: 0, value: -0.35}
  ],
  S1: [
    {output: 2, band: 1, row: 1, column: 2, value: 0.3},
    {output: 3, band: 0, row: 0, column: 0, value: -0.2}
  ],
  SRTM: [{output: 2, band: 0, row: 2, column: 5, value: 0.23}],
  ERA5: [
    {output: 1, band: 0, row: 0, column: 0, value: 0.57},
    {output: 3, band: 1, row: 0, column: 0, value: -0.4}
  ],
  LS: [{output: 0, band: 0, row: 0, column: 0, value: -0.6}]
};

const CHANNEL_NAMES = {
  space_time: 's_t_channel_embed',
  space: 'sp_channel_embed',
  time: 't_channel_embed',
  static: 'st_channel_embed'
} as const;

export function createGalileoReferenceCheckpoint(model: GalileoEncoderModel) {
  const width = model === 'nano' ? 128 : 192;
  const heads = model === 'nano' ? 8 : 3;
  const depth = model === 'nano' ? 4 : 12;
  const headWidth = width / heads;
  const quarter = width / 4;
  const tensors = new Map<string, SparseTensor>();
  const add = (
    name: string,
    shape: number[],
    terms: SparseTensor['terms'] = [],
    defaultValue = 0
  ) => tensors.set(name, {shape, terms, defaultValue});
  const linear = (
    name: string,
    inputWidth: number,
    outputWidth: number,
    terms: readonly (readonly [number, number, number])[] = [],
    bias: SparseTensor['terms'] = []
  ) => {
    add(
      `${name}.weight`,
      [outputWidth, inputWidth],
      terms.map(([output, input, value]) => [output * inputWidth + input, value])
    );
    add(`${name}.bias`, [outputWidth], bias);
  };
  const norm = (prefix: string, final = false) => {
    add(`${prefix}.weight`, [width], final ? [[0, 1.15]] : [], 1);
    add(`${prefix}.bias`, [width], final ? [[2, -0.24]] : []);
  };
  // The frozen tables deliberately use sparse values, so wrong quarter/order/month lookups
  // disagree without reimplementing their upstream initialization in the test.
  add(
    'pos_embed',
    [24, quarter],
    [
      [0, -0.25],
      [quarter, 0.8]
    ]
  );
  add(
    'month_embed.weight',
    [12, quarter],
    [
      [quarter, -0.7],
      [9 * quarter, 0.9]
    ]
  );
  add(
    's_t_channel_embed',
    [7, quarter],
    [
      [0, 0.13],
      [6 * quarter, -0.19]
    ]
  );
  add('sp_channel_embed', [3, quarter], [[0, 0.22]]);
  add('t_channel_embed', [3, quarter], [[0, 0.33]]);
  add('st_channel_embed', [4, quarter], [[0, -0.41]]);
  for (const name of Object.keys(GROUPS) as GalileoEncoderGroup[]) {
    const [family, groupIndex, bands] = GROUPS[name];
    const spatial = family === 'space_time' || family === 'space';
    const layer = `${family}_embed.${name}${spatial ? '.proj' : ''}`;
    const terms = PROJECTIONS[name] ?? [];
    const bias: SparseTensor['terms'] = [[(groupIndex + 3) % 8, 0.071 * (groupIndex + 1)]];
    if (spatial) {
      add(
        `${layer}.weight`,
        [width, bands, 8, 8],
        terms.map(({output, band, row, column, value}) => [
          ((output * bands + band) * 8 + row) * 8 + column,
          value
        ])
      );
      add(`${layer}.bias`, [width], bias);
    } else {
      linear(
        layer,
        bands,
        width,
        terms.map(({output, band, value}) => [output, band, value]),
        bias
      );
    }
  }
  for (let index = 0; index < depth; index++) {
    const block = `blocks.${index}`;
    const attention = `${block}.attn`;
    const strength = (index + 1) / depth;
    const factor = (index % 2 === 0 ? 1 : -1) * (0.5 + 0.5 * strength);
    const lastHead = width - headWidth;
    norm(`${block}.norm1`);
    norm(`${block}.norm2`);
    linear(
      `${attention}.q`,
      width,
      width,
      [
        [0, 0, factor * 0.68],
        [lastHead, 1, factor * -0.7]
      ],
      [[0, 0.45]]
    );
    linear(
      `${attention}.k`,
      width,
      width,
      [
        [0, 1, -0.52],
        [lastHead, 2, 0.73]
      ],
      [[lastHead, 0.3]]
    );
    linear(
      `${attention}.v`,
      width,
      width,
      [
        [0, 2, 0.31 + 0.1 * strength],
        [lastHead, 0, -0.82]
      ],
      [[lastHead, -0.22]]
    );
    linear(
      `${attention}.proj`,
      width,
      width,
      [
        [3, 0, 0.82],
        [1, lastHead, 0.44]
      ],
      [[4, -0.15]]
    );
    linear(
      `${block}.mlp.fc1`,
      width,
      4 * width,
      [[4 * width - 2, 3, 0.52]],
      [[4 * width - 2, 0.17]]
    );
    linear(
      `${block}.mlp.fc2`,
      4 * width,
      width,
      [[4, 4 * width - 2, -0.61]],
      [
        [0, 0.16],
        [5 + index, 0.09 + 0.1 * strength]
      ]
    );
  }
  norm('norm', true);
  return {width, heads, headWidth, depth, tensors};
}

export function serializeGalileoReferenceCheckpoint(tensors: ReadonlyMap<string, SparseTensor>) {
  const entries: Record<string, {dtype: string; shape: readonly number[]; data_offsets: number[]}> =
    {};
  let payloadLength = 0;
  for (const [name, {shape}] of tensors) {
    const end = payloadLength + 4 * shape.reduce((product, dimension) => product * dimension, 1);
    entries[name] = {dtype: 'F32', shape, data_offsets: [payloadLength, end]};
    payloadLength = end;
  }
  const header = new TextEncoder().encode(JSON.stringify(entries));
  const headerLength = Math.ceil(header.length / 8) * 8;
  const bytes = new Uint8Array(8 + headerLength + payloadLength);
  bytes.fill(32, 8, 8 + headerLength);
  bytes.set(header, 8);
  const file = new DataView(bytes.buffer);
  file.setBigUint64(0, BigInt(headerLength), true);
  for (const [name, {terms, defaultValue}] of tensors) {
    const [start, end] = entries[name].data_offsets;
    const base = 8 + headerLength + start;
    if (defaultValue) {
      for (let offset = base; offset < base + end - start; offset += 4) {
        file.setFloat32(offset, defaultValue, true);
      }
    }
    for (const [index, value] of terms) file.setFloat32(base + index * 4, value, true);
  }
  return bytes;
}

function getValue(tensor: SparseTensor, index: number): number {
  return Math.fround(
    tensor.terms.find(([element]) => element === index)?.[1] ?? tensor.defaultValue
  );
}

/** Exact 8→1 antialiased cubic result for one axis, from the four symmetric rational taps. */
export function getUnitPatchProjectionFactor(index: number): number {
  const taps = [5301, 6567, 7553, 8115, 8115, 7553, 6567, 5301];
  const norm = taps.reduce((total, tap) => total + tap ** 2, 0);
  // For the single-row resize A = taps / 55072, pinv(Aᵀ) = A / ||A||².
  return (taps[index] * 55072) / norm;
}

function normalize(values: Float64Array, gain: SparseTensor, bias: SparseTensor) {
  const average = values.reduce((sum, value) => sum + value, 0) / values.length;
  const variance = values.reduce((sum, value) => sum + (value - average) ** 2, 0) / values.length;
  return values.map(
    (value, index) =>
      ((value - average) / Math.sqrt(variance + 1e-5)) * getValue(gain, index) +
      getValue(bias, index)
  );
}

function gelu(value: number): number {
  if (value === 0) return 0;
  // Numerically integrate the standard-normal density with Simpson's rule.
  const width = Math.min(Math.abs(value), 10) / 256;
  let area = 1 + Math.exp(-0.5 * (256 * width) ** 2);
  for (let sampleIndex = 1; sampleIndex < 256; sampleIndex++) {
    area += (sampleIndex % 2 === 0 ? 2 : 4) * Math.exp(-0.5 * (sampleIndex * width) ** 2);
  }
  return value * (0.5 + (Math.sign(value) * width * area) / (3 * Math.sqrt(2 * Math.PI)));
}

export function computeGalileoReference(
  model: ReturnType<typeof createGalileoReferenceCheckpoint>,
  input: GalileoReferenceInput,
  omitBlock?: number
) {
  const {width: dimensions, heads, headWidth, depth, tensors} = model;
  const quarter = dimensions / 4;
  const {width, patchSize, resolution, months, groups} = input;
  const columns = width / patchSize;
  const patchCount = columns ** 2;
  const normalizeLayer = (prefix: string, values: Float64Array) =>
    normalize(values, tensors.get(`${prefix}.weight`)!, tensors.get(`${prefix}.bias`)!);
  const linear = (prefix: string, values: Float64Array) => {
    const matrix = tensors.get(`${prefix}.weight`)!;
    const bias = tensors.get(`${prefix}.bias`)!;
    const result = Float64Array.from({length: bias.shape[0]}, (_, index) => getValue(bias, index));
    for (const [index, value] of matrix.terms) {
      result[Math.floor(index / values.length)] +=
        Math.fround(value) * values[index % values.length];
    }
    return result;
  };
  const visibleTokens: {patch?: number; vector: Float64Array}[] = [];
  // Compact the visible rows before attention. The GPU instead retains fixed slots and masks keys.
  for (const [name, bands] of Object.entries(groups) as [
    GalileoEncoderGroup,
    readonly GalileoReferenceBand[]
  ][]) {
    const [family, groupIndex] = GROUPS[name];
    const spatial = family === 'space' || family === 'space_time';
    const temporal = family === 'time' || family === 'space_time';
    const prefix = `${family}_embed.${name}${spatial ? '.proj' : ''}`;
    const timeCount = temporal ? months.length : 1;
    for (let patch = 0; patch < (spatial ? patchCount : 1); patch++) {
      const patchColumn = patch % columns;
      const patchRow = Math.floor(patch / columns);
      for (let time = 0; time < timeCount; time++) {
        if (!(resolution >= 0.001 && resolution <= 1e6) || (temporal && months[time] > 11))
          continue;
        const readBand = (band: GalileoReferenceBand, row: number, column: number) => {
          const pixel = spatial
            ? (patchRow * patchSize + row) * width + patchColumn * patchSize + column
            : 0;
          const index = pixel * timeCount + time;
          const value = band.values[index];
          return band.validity?.[index] === 0 ||
            (band.noDataValue !== undefined && value === Math.fround(band.noDataValue))
            ? NaN
            : value;
        };
        const edge = spatial ? patchSize : 1;
        const usable = bands.every(band =>
          Array.from({length: edge ** 2}, (_, index) =>
            readBand(band, Math.floor(index / edge), index % edge)
          ).every(Number.isFinite)
        );
        if (!usable) continue;
        const bias = tensors.get(`${prefix}.bias`)!;
        const vector = Float64Array.from({length: dimensions}, (_, index) => getValue(bias, index));
        for (const {output, band, row, column, value} of PROJECTIONS[name] ?? []) {
          const coefficient =
            spatial && patchSize === 1
              ? Math.fround(
                  Math.fround(value) *
                    getUnitPatchProjectionFactor(row) *
                    getUnitPatchProjectionFactor(column)
                )
              : Math.fround(value);
          vector[output] +=
            coefficient *
            readBand(
              bands[band],
              spatial && patchSize === 8 ? row : 0,
              spatial && patchSize === 8 ? column : 0
            );
        }
        for (let feature = 0; feature < quarter; feature++) {
          vector[feature] += getValue(
            tensors.get(CHANNEL_NAMES[family])!,
            groupIndex * quarter + feature
          );
          if (temporal) {
            vector[quarter + feature] += getValue(
              tensors.get('pos_embed')!,
              time * quarter + feature
            );
            vector[2 * quarter + feature] += getValue(
              tensors.get('month_embed.weight')!,
              months[time] * quarter + feature
            );
          }
          if (spatial) {
            const quarterAxis = quarter / 2;
            const frequencyIndex = feature % (quarter / 4);
            const coordinate = feature < quarterAxis ? patchColumn : patchRow;
            const phase =
              (coordinate * resolution * patchSize) / (10 * 10000 ** (frequencyIndex / quarter));
            vector[3 * quarter + feature] +=
              feature % quarterAxis < quarter / 4 ? Math.sin(phase) : Math.cos(phase);
          }
        }
        visibleTokens.push({patch: spatial ? patch : undefined, vector});
      }
    }
  }
  let rows = visibleTokens.map(token => token.vector);
  for (let index = 0; index < depth; index++) {
    if (index === omitBlock) continue;
    const prefix = `blocks.${index}`;
    const normalized = rows.map(row => normalizeLayer(`${prefix}.norm1`, row));
    const query = normalized.map(row => linear(`${prefix}.attn.q`, row));
    const key = normalized.map(row => linear(`${prefix}.attn.k`, row));
    const values = normalized.map(row => linear(`${prefix}.attn.v`, row));
    rows = rows.map((row, queryIndex) => {
      const attended = new Float64Array(dimensions);
      for (let head = 0; head < heads; head++) {
        const first = head * headWidth;
        const logits = key.map(vector => {
          let sum = 0;
          for (let channel = first; channel < first + headWidth; channel++) {
            sum += query[queryIndex][channel] * vector[channel];
          }
          return sum / Math.sqrt(headWidth);
        });
        const maximum = Math.max(...logits);
        const probabilities = logits.map(logit => Math.exp(logit - maximum));
        const mass = probabilities.reduce((sum, value) => sum + value, 0);
        for (let channel = first; channel < first + headWidth; channel++) {
          attended[channel] = values.reduce(
            (sum, vector, valueIndex) => sum + (probabilities[valueIndex] / mass) * vector[channel],
            0
          );
        }
      }
      const attention = linear(`${prefix}.attn.proj`, attended);
      const residual = row.map((value, channel) => value + attention[channel]);
      const expansion = linear(
        `${prefix}.mlp.fc1`,
        normalizeLayer(`${prefix}.norm2`, residual)
      ).map(gelu);
      const contracted = linear(`${prefix}.mlp.fc2`, expansion);
      return residual.map((value, channel) => value + contracted[channel]);
    });
  }
  const normalized = rows.map(row => normalizeLayer('norm', row));
  const vectors = new Float32Array(patchCount * dimensions).fill(NaN);
  const validity = new Uint32Array(patchCount);
  for (let patch = 0; patch < patchCount; patch++) {
    const eligible = normalized.filter(
      (_, index) => visibleTokens[index].patch === undefined || visibleTokens[index].patch === patch
    );
    if (eligible.length === 0) continue;
    validity[patch] = 1;
    for (let channel = 0; channel < dimensions; channel++) {
      vectors[patch * dimensions + channel] =
        eligible.reduce((sum, row) => sum + row[channel], 0) / eligible.length;
    }
  }
  return {vectors, validity, complete: Number(validity.every(value => value === 1))};
}
