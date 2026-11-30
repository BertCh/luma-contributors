// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import * as arrow from 'apache-arrow';
import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {getGPUSpatialWeightsChunks} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {AnalysisStreamedPointWeights} from '../../../examples/deck/kepler-compute/src/analysis5-streamed-weights';
import {addKeplerPointWeights} from '../src/analysis/point-weights';
import {
  buildKeplerStreamedPointWeights,
  importKeplerStreamedPointWeights
} from '../src/analysis/point-weights-streamed';
import {KeplerComputeSession} from '../src/session/compute-session';
import {importGraphBuffer} from '../../analysis/src/analysis-core/kernels/gpu-contributor-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32
} from '../../analysis/test/utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';

const settings = {
  kind: 'distance-band' as const,
  longitudeColumn: 'longitude',
  latitudeColumn: 'latitude',
  coordinateSpace: 'longitude-latitude' as const,
  metric: 'great-circle' as const,
  units: 'meters' as const,
  radiusMeters: 3000,
  neighborCapacity: 65536
};

test('streamed preparation preserves cross-batch neighbors and nullable coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 64 * 1024 * 1024});
  const schema = new arrow.Schema([
    new arrow.Field('longitude', new arrow.Float32(), true),
    new arrow.Field('latitude', new arrow.Float32(), false)
  ]);
  const makeBatch = (longitude: (number | null)[]) =>
    new arrow.Table(schema, {
      longitude: arrow.vectorFromArray(longitude, new arrow.Float32()),
      latitude: arrow.makeVector(new Float32Array(longitude.length))
    });
  const dataset = session.importArrowDataset({
    id: 'streamed-coordinate-batches',
    table: makeBatch([0, null]).concat(makeBatch([0.001, 2]))
  });
  const weights = new AnalysisStreamedPointWeights(session, dataset);
  try {
    expect(dataset.value.columns['longitude'].data.map(chunk => chunk.length)).toEqual([2, 2]);
    expect(dataset.value.analytics.validity['latitude']).toBeUndefined();
    await weights.prepare(settings, {maximumSlotsPerChunk: 2});
    expect(weights.getFailure(settings)).toBeUndefined();
    const lease = weights.acquire(new GPUCommandGraph(device), settings);
    try {
      expect(lease.path).toEqual({
        path: 'streamed',
        chunkCount: 4,
        neighborCount: 2,
        maximumSlotsPerChunk: 2,
        reason: 'forced'
      });
      const mask = lease.binding.coordinateMask.buffer.defaultBuffer;
      expect(mask).toBeInstanceOf(Buffer);
      expect(await readUint32(mask as Buffer, 4)).toEqual([1, 0, 1, 1]);
      const diagnostics = await Promise.all(lease.diagnostics.map(buffer => readUint32(buffer, 1)));
      expect(diagnostics.map(values => values[0])).toEqual([0, 2, 1]);

      const chunks = getGPUSpatialWeightsChunks(lease.binding.weights);
      const topology = await Promise.all(
        chunks.map(async ({rowStart, rowCount, weights: {offsets, neighbors}}) => {
          const [rowOffsets, neighborIds] = await Promise.all([
            readUint32(offsets.buffer.defaultBuffer as Buffer, offsets.length),
            readUint32(neighbors.buffer.defaultBuffer as Buffer, neighbors.length)
          ]);
          return {
            rowStart,
            offsets: rowOffsets,
            neighbors: neighborIds
              .slice(0, rowOffsets[rowCount])
              .sort((first, second) => first - second)
          };
        })
      );
      expect(topology).toEqual([
        {rowStart: 0, offsets: [0, 2], neighbors: [0, 2]},
        {rowStart: 1, offsets: [0, 0], neighbors: []},
        {rowStart: 2, offsets: [0, 2], neighbors: [0, 2]},
        {rowStart: 3, offsets: [0, 1], neighbors: [3]}
      ]);
    } finally {
      lease.release();
    }
  } finally {
    weights.destroy();
    await session.destroy(Promise.resolve());
  }
});

test('streamed distance-band chunks list the same neighbors as the whole build plus one self slot per row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = 200;
  const longitudes = Float32Array.from(
    {length: rowCount},
    (_, index) => -74 + 0.005 * (index % 20) + 0.0003 * Math.sin(index)
  );
  const latitudes = Float32Array.from(
    {length: rowCount},
    (_, index) => 40.7 + 0.005 * Math.floor(index / 20) + 0.0003 * Math.cos(index)
  );
  const longitudeBuffer = createInputBuffer(device, longitudes);
  const latitudeBuffer = createInputBuffer(device, latitudes);

  // Whole build.
  const graph = new GPUCommandGraph(device);
  const offsets = createOutputBuffer(device, rowCount + 1);
  const neighbors = createOutputBuffer(device, settings.neighborCapacity);
  const weights = createOutputBuffer(device, settings.neighborCapacity);
  const status = [0, 1, 2].map(() => createOutputBuffer(device, 1));
  const pointWeights = addKeplerPointWeights(graph, {
    source: {datasetId: 'points', revision: 1},
    settings,
    longitude: importGraphBuffer(graph, 'longitude', longitudeBuffer, 'float32', rowCount),
    latitude: importGraphBuffer(graph, 'latitude', latitudeBuffer, 'float32', rowCount),
    output: {
      offsets: importGraphBuffer(graph, 'offsets', offsets, 'uint32', rowCount + 1),
      neighbors: importGraphBuffer(
        graph,
        'neighbors',
        neighbors,
        'uint32',
        settings.neighborCapacity
      ),
      weights: importGraphBuffer(graph, 'weights', weights, 'float32', settings.neighborCapacity),
      status: {
        overflow: importGraphBuffer(graph, 'overflow', status[0], 'uint32', 1),
        requiredCount: importGraphBuffer(graph, 'required', status[1], 'uint32', 1),
        invalidCount: importGraphBuffer(graph, 'invalid', status[2], 'uint32', 1)
      }
    }
  });
  const compiled = graph.compile();
  const encoder = device.createCommandEncoder();
  compiled.encode(encoder, {parameters: undefined} as never);
  device.submit(encoder.finish());
  const wholeOffsets = await readUint32(offsets, rowCount + 1);
  const wholeNeighbors = await readUint32(neighbors, settings.neighborCapacity);
  expect((await readUint32(status[0], 1))[0]).toBe(0);
  pointWeights.destroyParameters();

  // Streamed build with chunks forced to a few hundred slots.
  const streamed = await buildKeplerStreamedPointWeights({
    device,
    rowCount,
    firstCoordinate: longitudeBuffer,
    secondCoordinate: latitudeBuffer,
    settings,
    maximumSlotsPerChunk: 600
  });
  expect(streamed.chunks.length).toBeGreaterThan(1);
  expect(streamed.neighborCount).toBe(wholeOffsets[rowCount]);
  for (const chunk of streamed.chunks) {
    const chunkOffsets = await readUint32(chunk.offsets, chunk.rowCount + 1);
    const chunkNeighbors = await readUint32(chunk.neighbors, chunk.slotCount);
    for (let row = 0; row < chunk.rowCount; row++) {
      const globalRow = chunk.rowStart + row;
      const expected = Array.from(
        wholeNeighbors.slice(wholeOffsets[globalRow], wholeOffsets[globalRow + 1])
      );
      const actual = Array.from(chunkNeighbors.slice(chunkOffsets[row], chunkOffsets[row + 1]));
      // The cross join also lists the row itself.
      expect(actual.filter(neighbor => neighbor !== globalRow)).toEqual(expected);
    }
  }
  const consumerGraph = new GPUCommandGraph(device);
  const chunked = importKeplerStreamedPointWeights(consumerGraph, streamed);
  expect(chunked.chunks).toHaveLength(streamed.chunks.length);
  expect(chunked.information?.hasSelfWeights).toBe(true);
  streamed.destroy();
  compiled.destroy();
  for (const buffer of [longitudeBuffer, latitudeBuffer, offsets, neighbors, weights, ...status])
    buffer.destroy();
});
