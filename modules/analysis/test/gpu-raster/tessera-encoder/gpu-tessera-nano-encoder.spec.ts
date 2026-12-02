// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPURasterEmbeddingDequantize} from '../../../src/raster-analysis/raster-embeddings/gpu-raster-embedding-dequantize';
import {GPUTesseraNanoEncoder} from '../../../src/raster-analysis/tessera-encoder/gpu-tessera-nano-encoder';
import {
  getTesseraNanoWeightLayout,
  type TesseraNanoWeightLayout
} from '../../../src/raster-analysis/tessera-encoder/tessera-nano-parameters';
import {GPUTesseraNanoEncoderOperation} from '../../../src/raster-analysis/tessera-encoder/gpu-tessera-nano-encoder-operation';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import checkpoint from './tessera-nano-checkpoint.json';
import synthetic from './tessera-nano-synthetic.json';

function createSyntheticWeights(layout: TesseraNanoWeightLayout): Float32Array {
  const values = new Float32Array(layout.elementCount);
  for (const [name, {offset, shape}] of Object.entries(layout.tensors)) {
    const length = shape.reduce((product, dimension) => product * dimension, 1);
    const gain =
      name.endsWith('Norm') || name.includes('Norm.weight') || name === 'fusion.norm.weight';
    const amplitude = shape.length === 2 ? 0.7 / Math.sqrt(shape[0]) : gain ? 0.15 : 0.08;
    for (let index = offset; index < offset + length; index++) {
      let counter = (index + synthetic.seed) >>> 0;
      counter = Math.imul(counter ^ (counter >>> 16), 0x7feb352d);
      counter = Math.imul(counter ^ (counter >>> 15), 0x846ca68b);
      counter ^= counter >>> 16;
      const noise = ((counter & 0xffff) - 0x8000) / 32768;
      values[index] = Number(gain) + amplitude * noise;
    }
  }
  return values;
}

function createLongInput() {
  const opticalCount = 295;
  const optical = new Float32Array(opticalCount * 11);
  for (let observation = 0; observation < opticalCount; observation++) {
    for (let band = 0; band < 10; band++) {
      let value = (((observation * 11 + band * 19) % 125) - 62) / 32;
      if (observation === 97 || observation === 195) value = 67 + band * 6;
      if (observation === 98 || observation === 196) value = -90 - band * 9;
      optical[observation * 11 + band] = value;
    }
    optical[observation * 11 + 10] = 1 + ((observation * 13) % 365);
  }
  return {opticalCount, optical};
}

async function runShortEncoder(
  weights: Float32Array,
  weightLayout: TesseraNanoWeightLayout,
  quantize: boolean
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const {
      pixelCount,
      opticalCount,
      optical,
      mask,
      ascendingCount,
      ascending,
      descendingCount,
      descending
    } = synthetic.inputs;
    return await harness.run(
      new GPUTesseraNanoEncoder({
        pixelCount,
        weightLayout,
        weights: harness.floats(weights),
        sentinel2: {
          observationCount: opticalCount,
          observations: harness.floats(optical),
          mask: harness.integers(mask)
        },
        sentinel1Ascending: {
          observationCount: ascendingCount,
          observations: harness.floats(ascending)
        },
        sentinel1Descending: {
          observationCount: descendingCount,
          observations: harness.floats(descending)
        },
        output: {
          vectors: harness.output('vectors', 'float32', pixelCount * 128),
          validity: harness.output('validity', 'uint32', pixelCount),
          status: {invalidCount: harness.output('invalidCount', 'uint32', 1)},
          ...(quantize
            ? {
                quantized: {
                  words: harness.output('words', 'uint32', pixelCount * 32),
                  scales: harness.output('scales', 'float32', pixelCount)
                }
              }
            : {})
        }
      })
    );
  } finally {
    harness.destroy();
  }
}

function expectEmbeddings(
  result: Record<string, number[]>,
  expected: {vectors: (number | null)[]; validity: number[]; invalidCount: number},
  tolerance: number
) {
  expect(result['validity']).toEqual(expected.validity);
  expect(result['invalidCount']).toEqual([expected.invalidCount]);
  const actual = result['vectors'];
  expect(actual).toHaveLength(expected.vectors.length);
  for (const [index, value] of expected.vectors.entries()) {
    if (value === null) {
      expect(actual[index], `invalid component ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `finite component ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `component ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

function getSignedByte(word: number, lane: number): number {
  return (word << (24 - lane * 8)) >> 24;
}

it('GN-NN-06 matches NumPy with QK normalization, mixed orbits, masked slots and a missing modality', async () => {
  const layout = getTesseraNanoWeightLayout(true);
  const result = await runShortEncoder(createSyntheticWeights(layout), layout, true);
  expectEmbeddings(result, synthetic.short, 2e-4);
  expect(result['scales']).toHaveLength(synthetic.short.scales.length);
  expect(result['words']).toHaveLength(synthetic.short.words.length);
  for (const [pixel, scale] of synthetic.short.scales.entries()) {
    if (!synthetic.short.validity[pixel]) {
      expect(result['scales'][pixel]).toBe(0);
      expect(result['words'].slice(pixel * 32, (pixel + 1) * 32)).toEqual(
        Array(32).fill(0x80808080)
      );
      continue;
    }
    expect(Math.abs(result['scales'][pixel] - scale)).toBeLessThanOrEqual(2e-6);
    const actualScale = result['scales'][pixel];
    expect(Number.isFinite(actualScale) && actualScale > 0).toBe(true);
    let maximumMagnitude = 0;
    for (let word = 0; word < 32; word++) {
      const wordIndex = pixel * 32 + word;
      for (let lane = 0; lane < 4; lane++) {
        const actual = getSignedByte(result['words'][wordIndex], lane);
        const vector = result['vectors'][pixel * 128 + word * 4 + lane];
        const quotient = Math.fround(vector / actualScale);
        const lower = Math.floor(quotient);
        const fraction = quotient - lower;
        const nearest = fraction > 0.5 || (fraction === 0.5 && lower % 2 !== 0) ? lower + 1 : lower;
        expect(actual).toBe(Math.min(127, Math.max(-127, nearest)) | 0);
        maximumMagnitude = Math.max(maximumMagnitude, Math.abs(actual));
      }
    }
    expect(maximumMagnitude).toBe(127);
  }
}, 90_000);

it('GN-NN-06 matches NumPy through graph operation lowering for the 256-token subsampling path', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {opticalCount, optical} = createLongInput();
  const weightLayout = getTesseraNanoWeightLayout();
  const outputs = await runOperationGraph(device, {
    inputs: {
      optical: {format: 'float32', values: optical},
      weights: {format: 'float32', values: createSyntheticWeights(weightLayout)}
    },
    operations: [
      new GPUTesseraNanoEncoderOperation({
        pixelCount: 1,
        standardize: false,
        weights: 'weights',
        weightLayout,
        sentinel2: {observationCount: opticalCount, observations: 'optical'},
        output: {vectors: 'vectors', validity: 'validity', status: {invalidCount: 'invalidCount'}}
      })
    ],
    outputs: ['vectors', 'validity', 'invalidCount']
  });
  const result = Object.fromEntries(
    Object.entries(outputs).map(([name, rows]) => [name, Array.from(rows)])
  );
  expectEmbeddings(result, synthetic.long, 6e-4);
}, 90_000);

it('GN-NN-06 publishes large finite embeddings for masked-in radar and rejects invalid days', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const validity = [1, 0, 1, 0, 0];
  const weightLayout = getTesseraNanoWeightLayout();
  const weights = new Float32Array(weightLayout.elementCount);
  const {offset, shape} = weightLayout.tensors['fusion.project.bias'];
  const expectedRow = Array.from({length: shape[0]}, (_, channel) => (channel % 2 === 0 ? 1 : -1));
  for (const [channel, sign] of expectedRow.entries()) {
    weights[offset + channel] = sign * 2 ** 61;
  }
  const radarRows = (days: number[]) => Float32Array.from(days.flatMap(day => [0, 0, day]));
  const outputs = await runOperationGraph(device, {
    inputs: {
      weights: {format: 'float32', values: weights},
      ascending: {format: 'float32', values: radarRows([100, 12.5, 0, 366, 0])},
      ascendingMask: {format: 'uint32', values: Uint32Array.of(1, 1, 0, 1, 0)},
      descending: {format: 'float32', values: radarRows([0, 0, 365, 0, 0])},
      descendingMask: {format: 'uint32', values: Uint32Array.of(0, 0, 1, 0, 0)}
    },
    operations: [
      new GPUTesseraNanoEncoderOperation({
        pixelCount: validity.length,
        standardize: false,
        weights: 'weights',
        weightLayout,
        sentinel1Ascending: {observationCount: 1, observations: 'ascending', mask: 'ascendingMask'},
        sentinel1Descending: {
          observationCount: 1,
          observations: 'descending',
          mask: 'descendingMask'
        },
        output: {vectors: 'vectors', validity: 'validity', status: {invalidCount: 'invalidCount'}}
      })
    ],
    outputs: ['vectors', 'validity', 'invalidCount']
  });
  const result = Object.fromEntries(
    Object.entries(outputs).map(([name, rows]) => [name, Array.from(rows)])
  );
  expectEmbeddings(
    result,
    {
      vectors: validity.flatMap(valid => (valid ? expectedRow : Array<null>(shape[0]).fill(null))),
      validity,
      invalidCount: 3
    },
    1e-6
  );
}, 90_000);

it('GN-NN-06 round-trips valid zero embeddings and missing pixels using the decoder mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const {pixelCount, opticalCount, optical, mask, bias, output: expected} = synthetic.edge;
    const layout = getTesseraNanoWeightLayout();
    const weights = new Float32Array(layout.elementCount);
    const {offset} = layout.tensors['fusion.project.bias'];
    weights.fill(bias, offset, offset + 128);
    const vectors = harness.output('vectors', 'float32', pixelCount * 128);
    const validity = harness.output('validity', 'uint32', pixelCount);
    const words = harness.output('words', 'uint32', pixelCount * 32);
    const scales = harness.output('scales', 'float32', pixelCount);
    const result = await harness.run([
      new GPUTesseraNanoEncoder({
        pixelCount,
        weights: harness.floats(weights),
        weightLayout: layout,
        sentinel2: {
          observationCount: opticalCount,
          observations: harness.floats(optical.map(value => value ?? Number.NaN)),
          mask: harness.integers(mask)
        },
        output: {
          vectors,
          validity,
          quantized: {words, scales},
          status: {invalidCount: harness.output('invalidCount', 'uint32', 1)}
        }
      }),
      new GPURasterEmbeddingDequantize({
        pixelCount,
        dimensions: 128,
        format: 'tessera-int8',
        quantized: words,
        scales,
        mask: validity,
        output: {
          vectors: harness.output('decodedVectors', 'float32', pixelCount * 128),
          validity: harness.output('decodedValidity', 'uint32', pixelCount)
        }
      })
    ]);
    expectEmbeddings(result, expected, 0);
    expect(result['words']).toEqual(expected.words);
    expect(result['scales']).toHaveLength(pixelCount);
    for (const [pixel, scale] of expected.scales.entries()) {
      if (scale === 0) expect(result['scales'][pixel]).toBe(0);
      else expect(Math.abs(result['scales'][pixel] - scale)).toBeLessThanOrEqual(scale * 3e-7);
    }
    expectEmbeddings(
      {...result, vectors: result['decodedVectors'], validity: result['decodedValidity']},
      expected,
      0
    );
  } finally {
    harness.destroy();
  }
}, 90_000);

const checkpointPath: string | undefined = import.meta.env['VITE_TESSERA_NANO_WEIGHTS'];

it.runIf(Boolean(checkpointPath))(
  'GN-NN-06 matches NumPy with the released Nano checkpoint',
  async () => {
    const path = checkpointPath!;
    const encodedPath = path.split('/').map(encodeURIComponent).join('/');
    const url = path.startsWith('/') ? `/@fs${encodedPath}` : `/${encodedPath}`;
    const response = await fetch(url);
    expect(response.ok, `fetch Nano weights at ${url}`).toBe(true);
    const contents = await response.arrayBuffer();
    const layout = getTesseraNanoWeightLayout(checkpoint.qkNorm);
    expect(contents.byteLength).toBe(layout.elementCount * 4);
    const digest = await crypto.subtle.digest('SHA-256', contents);
    const hash = Array.from(new Uint8Array(digest), value =>
      value.toString(16).padStart(2, '0')
    ).join('');
    expect(hash).toBe(checkpoint.sha256);
    const bytes = new DataView(contents);
    const weights = Float32Array.from({length: layout.elementCount}, (_, index) =>
      bytes.getFloat32(index * 4, true)
    );
    const result = await runShortEncoder(weights, layout, false);
    expectEmbeddings(result, checkpoint, 8e-4);
  },
  90_000
);
