// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import * as kepler from '@luma-contributors/kepler';
import {
  AnalysisStreamedPointWeights,
  choosePointWeightsPath,
  getStreamedWeightsSettings
} from '../../../examples/deck/kepler-compute/src/analysis5-streamed-weights';
import {requireKeplerWholePointWeights} from '../src/analysis/point-weights-chunked';

const limits = {maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456};
const band = {
  kind: 'distance-band' as const,
  longitudeColumn: 'longitude',
  latitudeColumn: 'latitude',
  coordinateSpace: 'longitude-latitude' as const,
  metric: 'great-circle' as const,
  units: 'meters' as const,
  radiusMeters: 1000,
  neighborCapacity: 1_000_000
};

test('streams only when the single CSR exceeds the storage binding limit (or is forced)', () => {
  expect(choosePointWeightsPath(limits, band).path).toBe('single-csr');
  // 4 bytes per slot: 20 million slots is 80 MB, above a 64 MiB binding.
  const smallLimits = {maxStorageBufferBindingSize: 67108864, maxBufferSize: 268435456};
  const large = choosePointWeightsPath(smallLimits, {...band, neighborCapacity: 20_000_000});
  expect(large).toMatchObject({path: 'streamed', reason: 'device-limit'});
  expect(large.maximumSlotsPerChunk).toBe(67108864 / 4);
  expect(choosePointWeightsPath(smallLimits, {...band, neighborCapacity: 16_000_000}).path).toBe(
    'single-csr'
  );
  const forced = choosePointWeightsPath(limits, band, {
    forceStreamed: true,
    maximumSlotsPerChunk: 500
  });
  expect(forced).toMatchObject({path: 'streamed', reason: 'forced', maximumSlotsPerChunk: 500});
  // kNN has no streamed build.
  expect(
    choosePointWeightsPath(limits, {
      kind: 'knn',
      k: 8,
      longitudeColumn: 'longitude',
      latitudeColumn: 'latitude',
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle',
      units: 'meters'
    }).path
  ).toBe('single-csr');
});

test('only chunk-aware point operations opt in to chunked weights', () => {
  expect(getStreamedWeightsSettings({kind: 'hot-spots-points', weights: band} as never)).toBe(band);
  // Quantile LISA, spatial rates and multivariate Geary became chunk-aware in WEIGHTS6.
  for (const kind of [
    'quantile-lisa-points',
    'spatial-rate-points',
    'multivariate-local-geary-points'
  ])
    expect(getStreamedWeightsSettings({kind, weights: band} as never)).toBe(band);
  expect(
    getStreamedWeightsSettings({kind: 'dbscan-points', weights: band} as never)
  ).toBeUndefined();
});

test('streamed preparation packs coordinate and validity words in source order', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const session = new kepler.KeplerComputeSession({device, memoryBudgetBytes: 1024});
  const buffers: Buffer[] = [];
  const makeVector = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    words: readonly number[]
  ) =>
    new GPUVector({
      name,
      type: 'data',
      format,
      data: [words.slice(0, 2), [], words.slice(2)].map(chunk => {
        const buffer = device.createBuffer({
          data: new Uint32Array([0xffffffff, ...chunk]),
          usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
        });
        buffers.push(buffer);
        return new GPUData({buffer, format, length: chunk.length, byteOffset: 4});
      })
    });
  // Pin raw words, including negative zero and a NaN payload, across the copies.
  const longitude = [0x80000000, 0x7fc01234, 0x3f000000];
  const latitude = [0x3f800000, 0x40000000, 0x40400000];
  const validity = [1, 0, 1];
  let packed: Uint32Array[] | undefined;
  const build = vi
    .spyOn(kepler, 'buildKeplerStreamedPointWeights')
    .mockImplementation(async ({firstCoordinate, secondCoordinate, coordinateValidityMask}) => {
      const words = await Promise.all(
        [firstCoordinate, secondCoordinate, coordinateValidityMask!].map(buffer =>
          buffer.readAsync()
        )
      );
      packed = words.map(
        bytes => new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
      );
      throw new Error('Stopped before the GPU weights build');
    });
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile');
  try {
    const dataset = session.adoptResidentDataset({
      id: 'coordinates',
      schema: [
        {name: 'longitude', format: 'float32'},
        {name: 'latitude', format: 'float32'}
      ],
      columns: {
        longitude: makeVector('longitude', 'float32', longitude),
        latitude: makeVector('latitude', 'float32', latitude)
      },
      validity: {longitude: makeVector('longitude-validity', 'uint32', validity)},
      request: session.registry.beginRequest('coordinates', []),
      cpuReservation: session.registry.reserveMemory(256, 'cpu'),
      gpuReservation: session.registry.reserveMemory(256, 'gpu'),
      destroy: () => buffers.forEach(buffer => buffer.destroy())
    });
    expect(dataset).toBeTruthy();
    const weights = new AnalysisStreamedPointWeights(session, dataset!);
    try {
      await weights.prepare(band);
      expect(weights.getFailure(band)).toBe('Stopped before the GPU weights build');
      expect(packed).toEqual([longitude, latitude, validity].map(words => new Uint32Array(words)));
      expect(compile).toHaveBeenCalledTimes(1);
      expect(compile.mock.results[0].value.stats.nodeOrder).toEqual([
        'kepler-streamed-weights-1-coordinate-0-0',
        'kepler-streamed-weights-1-coordinate-1-0',
        'kepler-streamed-weights-1-validity-0',
        'kepler-streamed-weights-1-coordinate-0-2',
        'kepler-streamed-weights-1-coordinate-1-2',
        'kepler-streamed-weights-1-validity-2'
      ]);
      expect(buffers.every(buffer => !buffer.destroyed)).toBe(true);
    } finally {
      weights.destroy();
    }
  } finally {
    compile.mockRestore();
    build.mockRestore();
    await session.destroy(Promise.resolve());
    buffers.filter(buffer => !buffer.destroyed).forEach(buffer => buffer.destroy());
    device.destroy();
  }
});

test('single-CSR-only consumers refuse chunked point weights', () => {
  expect(() => requireKeplerWholePointWeights({rowCount: 1, chunks: []} as never)).toThrow();
});
