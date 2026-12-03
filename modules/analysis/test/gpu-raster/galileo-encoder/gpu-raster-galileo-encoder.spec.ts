// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPURasterGalileoEncoder} from '../../../src/raster-analysis/galileo-encoder/gpu-raster-galileo-encoder';
import {GPURasterGalileoEncoderOperation} from '../../../src/raster-analysis/galileo-encoder/gpu-raster-galileo-encoder-operation';
import {
  getGPURasterGalileoEncoderParameterValues,
  type GalileoEncoderGroup
} from '../../../src/raster-analysis/galileo-encoder/galileo-parameters';
import {loadGalileoEncoderSafetensors} from '../../../src/raster-analysis/galileo-encoder/galileo-weights';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createRasterTimeSeriesHarness,
  getMaximumAbsoluteDifference
} from '../raster-time-series/raster-time-series-test-utils';
import {
  computeGalileoReference,
  createGalileoReferenceCheckpoint,
  createGalileoTinyReferenceInput,
  serializeGalileoReferenceCheckpoint,
  type GalileoReferenceBand,
  type GalileoReferenceInput
} from './galileo-reference';
import tinyUpstream from './galileo-tiny-upstream.json';

async function runNano(
  input: GalileoReferenceInput,
  model: ReturnType<typeof createGalileoReferenceCheckpoint>,
  withPixels = false
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, patchSize, months, resolution} = input;
  const patchCount = (width / patchSize) ** 2;
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const uploadBand = (
      band: GalileoReferenceBand,
      id: string
    ): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: harness.floats(band.values)},
      validity: band.validity === undefined ? undefined : harness.integers(band.validity),
      noDataValue: band.noDataValue
    });
    const groups: Partial<Record<GalileoEncoderGroup, GPURasterBufferBand<'float32'>[]>> = {};
    const inputGroups = Object.entries(input.groups) as [
      GalileoEncoderGroup,
      readonly GalileoReferenceBand[]
    ][];
    for (const [name, bands] of inputGroups) {
      groups[name] = bands.map((band, index) => uploadBand(band, `${name}-${index}`));
    }
    return await harness.run(
      new GPURasterGalileoEncoder({
        model: 'nano',
        patchSize,
        timeCount: Math.max(1, months.length),
        grid: {
          width,
          height: width,
          affine: [resolution, 0, 100, 0, -resolution, 200],
          pixelInterpretation: 'area'
        },
        months: months.length ? harness.integers(months) : undefined,
        groups,
        parameters: harness.floats(getGPURasterGalileoEncoderParameterValues(input.resolution)),
        weights: harness.floats(
          loadGalileoEncoderSafetensors(
            serializeGalileoReferenceCheckpoint(model.tensors),
            'nano',
            input.patchSize
          )
        ),
        output: {
          patches: {
            vectors: harness.output('patchVectors', 'float32', patchCount * 128),
            validity: harness.output('patchValidity', 'uint32', patchCount)
          },
          pixels: withPixels
            ? {
                vectors: harness.output('pixelVectors', 'float32', width ** 2 * 128),
                validity: harness.output('pixelValidity', 'uint32', width ** 2)
              }
            : undefined,
          status: {complete: harness.output('complete', 'uint32', 1)}
        }
      })
    );
  } finally {
    harness.destroy();
  }
}

it('matches compact CPU attention for two dates, four patches and mixed spatial and tile-wide groups', async () => {
  const model = createGalileoReferenceCheckpoint('nano');
  const width = 16;
  const timeCount = 2;
  const makeBand = (bandIndex: number) =>
    Float32Array.from(
      {length: width ** 2 * timeCount},
      (_, index) => (((index * 13 + bandIndex * 19) % 87) - 43) / (19 + bandIndex)
    );
  const vegetation = makeBand(2);
  vegetation[(15 * width + 15) * timeCount + 1] = -9999;
  const radarValidity = new Uint32Array(width ** 2 * timeCount).fill(1);
  radarValidity[(2 * width + 11) * timeCount] = 0;
  const input: GalileoReferenceInput = {
    width,
    patchSize: 8,
    resolution: 7.5,
    months: [1, 9],
    groups: {
      S1: [{values: makeBand(0), validity: radarValidity}, {values: makeBand(1)}],
      NDVI: [{values: vegetation, noDataValue: -9999}],
      SRTM: [
        {values: Float32Array.from({length: width ** 2}, (_, index) => (index % 19) / 15)},
        {values: Float32Array.from({length: width ** 2}, (_, index) => (index % 11) / 18)}
      ],
      ERA5: [{values: Float32Array.of(0.2, -0.7)}, {values: Float32Array.of(0.6, 0.15)}],
      LS: [{values: Float32Array.of(0.67)}]
    }
  };
  const expected = computeGalileoReference(model, input);
  const result = await runNano(input, model);
  expect(result['patchValidity']).toEqual([1, 1, 1, 1]);
  expect(result['complete']).toEqual([1]);
  expect(result['patchVectors'].every(Number.isFinite)).toBe(true);
  expect(getMaximumAbsoluteDifference(result['patchVectors'], expected.vectors)).toBeLessThan(4e-4);
}, 30_000);

it('broadcasts missing validity and NaNs across an entire 8×8 footprint and keeps its neighbors', async () => {
  const model = createGalileoReferenceCheckpoint('nano');
  const values = Float32Array.from({length: 256}, (_, index) => (index % 29) / 13);
  values[8] = 0.1;
  const input: GalileoReferenceInput = {
    width: 16,
    patchSize: 8,
    resolution: 10,
    months: [9],
    groups: {NDVI: [{values, noDataValue: 0.1}]}
  };
  const expected = computeGalileoReference(model, input);
  const result = await runNano(input, model, true);
  expect(result['patchValidity']).toEqual([1, 0, 1, 1]);
  expect(result['complete']).toEqual([0]);
  expect(getMaximumAbsoluteDifference(result['patchVectors'], expected.vectors)).toBeLessThan(4e-4);
  expect(result['pixelValidity']).toHaveLength(256);
  expect(result['pixelVectors']).toHaveLength(256 * 128);
  for (let row = 0; row < 16; row++) {
    for (let column = 0; column < 16; column++) {
      const pixel = row * 16 + column;
      const patch = (row < 8 ? 0 : 2) + (column < 8 ? 0 : 1);
      const vector = result['pixelVectors'].slice(pixel * 128, (pixel + 1) * 128);
      const valid = Number(patch !== 1);
      expect(result['pixelValidity'][pixel]).toBe(valid);
      if (valid) {
        expect(vector.every(Number.isFinite)).toBe(true);
        expect(
          getMaximumAbsoluteDifference(
            vector,
            expected.vectors.subarray(patch * 128, (patch + 1) * 128)
          )
        ).toBeLessThan(4e-4);
      } else {
        expect(vector.every(Number.isNaN)).toBe(true);
      }
    }
  }
}, 30_000);

it('runs Tiny through named graph values with resized filters and excludes invalid acquisitions and patches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const model = createGalileoReferenceCheckpoint('tiny');
  const input = createGalileoTinyReferenceInput();
  const [firstBand, secondBand] = input.groups.S1!;
  const weights = loadGalileoEncoderSafetensors(
    serializeGalileoReferenceCheckpoint(model.tensors),
    'tiny',
    1
  );
  const inputs: Record<string, OperationGraphInput> = {
    vv: {format: 'float32', values: firstBand.values},
    vh: {format: 'float32', values: secondBand.values},
    vhValidity: {format: 'uint32', values: secondBand.validity!},
    months: {format: 'uint32', values: Uint32Array.from(input.months)},
    parameters: {
      format: 'float32',
      values: getGPURasterGalileoEncoderParameterValues(input.resolution)
    },
    weights: {format: 'float32', values: weights}
  };
  const operation = new GPURasterGalileoEncoderOperation({
    model: 'tiny',
    grid: {width: 2, height: 2, affine: [12, 0, 0, 0, -12, 0], pixelInterpretation: 'area'},
    patchSize: 1,
    timeCount: 2,
    months: 'months',
    groups: {S1: [{values: 'vv'}, {values: 'vh', validity: 'vhValidity'}]},
    parameters: 'parameters',
    weights: 'weights',
    output: {
      patches: {vectors: 'vectors', validity: 'validity'},
      status: {complete: 'complete'}
    }
  });
  const result = await runOperationGraph(device, {
    inputs,
    operations: [operation],
    outputs: ['vectors', 'validity', 'complete']
  });
  expect(Array.from(result['validity'])).toEqual([1, 0, 1, 0]);
  expect(Array.from(result['complete'])).toEqual([0]);
  for (const [patch, expected] of tinyUpstream.vectors.entries()) {
    const row = result['vectors'].subarray(patch * 192, (patch + 1) * 192);
    expect(row.length).toBe(192);
    if (expected === null) {
      expect(row.every(Number.isNaN)).toBe(true);
    } else {
      expect(row.every(Number.isFinite)).toBe(true);
      expect(getMaximumAbsoluteDifference(row, expected)).toBeLessThan(4e-4);
    }
  }
}, 30_000);

it('propagates an overflowing visible attention score and ignores that failure on a masked query', async () => {
  const model = createGalileoReferenceCheckpoint('nano');
  const {tensors} = model;
  for (const [name, tensor] of tensors) {
    if (
      name.startsWith('blocks.') ||
      name === 'st_channel_embed' ||
      name === 'static_embed.LS.bias'
    ) {
      tensors.set(name, {...tensor, terms: []});
    }
  }
  const setTerms = (name: string, terms: readonly (readonly [number, number])[]) => {
    tensors.set(name, {...tensors.get(name)!, terms});
  };
  setTerms('static_embed.LS.weight', [
    [0, 1],
    [1, -1]
  ]);
  // Head width is 16, so a key of 32 multiplies the query by eight in the scaled score.
  // The masked all-zero hidden row has q = 2^126, so only its query overflows for LS = 1.
  // The visible LS row has normalized channel 1 close to -8. Flipping LS reverses its sign.
  setTerms('blocks.0.attn.q.weight', [[1, 2 ** 123]]);
  setTerms('blocks.0.attn.q.bias', [[0, 2 ** 126]]);
  setTerms('blocks.0.attn.k.bias', [[0, 32]]);
  setTerms('blocks.0.attn.proj.weight', [[0, 1]]);
  const input = (value: number): GalileoReferenceInput => ({
    width: 8,
    patchSize: 8,
    resolution: 10,
    months: [],
    groups: {
      LS: [{values: Float32Array.of(value)}],
      location: [
        {values: Float32Array.of(0), validity: Uint32Array.of(0)},
        {values: Float32Array.of(0)},
        {values: Float32Array.of(0)}
      ]
    }
  });
  const maskedFailure = await runNano(input(1), model);
  expect(maskedFailure['complete']).toEqual([1]);
  expect(maskedFailure['patchValidity']).toEqual([1]);
  expect(maskedFailure['patchVectors'].every(Number.isFinite)).toBe(true);

  const visibleFailure = await runNano(input(-1), model);
  expect(visibleFailure['complete']).toEqual([0]);
}, 30_000);

it('invalidates a patch when two finite token values overflow its float32 pooling sum', async () => {
  const model = createGalileoReferenceCheckpoint('nano');
  const {tensors} = model;
  const magnitude = 2 ** 127;
  const input: GalileoReferenceInput = {
    width: 8,
    patchSize: 8,
    resolution: 10,
    months: [],
    groups: {
      LS: [{values: Float32Array.of(1)}],
      location: [0, 0, 0].map(value => ({values: Float32Array.of(value)}))
    }
  };
  tensors.set('norm.weight', {...tensors.get('norm.weight')!, terms: [], defaultValue: 0});
  tensors.set('norm.bias', {...tensors.get('norm.bias')!, terms: [[0, magnitude]]});
  const mathematicalMean = computeGalileoReference(model, input);
  expect(mathematicalMean.vectors[0]).toBe(magnitude);
  expect(mathematicalMean.complete).toBe(1);
  const result = await runNano(input, model);
  expect(result['patchValidity']).toEqual([0]);
  expect(result['patchVectors'].every(Number.isNaN)).toBe(true);
  expect(result['complete']).toEqual([0]);
}, 30_000);
