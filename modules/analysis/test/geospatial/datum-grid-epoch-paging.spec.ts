// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUDatumGridEpochParameterValues} from '../../src/geospatial-analysis/datum-grid-transform/datum-grid-epoch-parameters';
import {GPUDatumGridTransform} from '../../src/geospatial-analysis/datum-grid-transform/gpu-datum-grid-transform';
import {GPUDatumGridTileCache} from '../../src/geospatial-analysis/datum-grid-transform/gpu-datum-grid-tile-cache';
import {
  createInputBuffer,
  createOutputBuffer,
  createVectorView,
  readFloat32,
  readUint32,
  submitGraph
} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  BASE_SHIFT,
  computeEpochGridDisplacement,
  type DatumCoordinates,
  EPOCH_GRID,
  invertConstantDatumPage,
  RATE_SAMPLES
} from './datum-grid-epoch-reference';

it('replays one split-chunk transform for positive, negative, zero and sub-f32 epoch deltas', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const positions: readonly DatumCoordinates[] = [
    [100.25, 19.25, 20],
    [101.5, 19.25, 40],
    [102, 19, 10],
    [103, 19.5, 70]
  ];
  const lowWords: DatumCoordinates = [0, 0, 0.25];
  const buffers: Buffer[] = [];
  const samplesBuffer = createInputBuffer(
    device,
    new Float32Array([...Array.from({length: 6}, () => BASE_SHIFT).flat(), ...RATE_SAMPLES])
  );
  // At (102, 19) the masked upper-right velocity corner has exactly zero weight.
  const maskBuffer = createInputBuffer(device, Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1));
  buffers.push(samplesBuffer, maskBuffer);
  const parameters = new GPUParameterBuffer(device, {
    id: 'target-epoch',
    format: 'float32',
    length: 3
  });
  const epochParameters = graph.createDataView(parameters.importToGraph(graph).buffer, {
    format: 'float32',
    length: 2,
    byteOffset: 4
  });
  const lengths = [1, 3];
  const rows = <Format extends 'float32x3' | 'uint32'>(
    name: string,
    format: Format,
    input?: readonly number[]
  ) => {
    const componentCount = format === 'float32x3' ? 3 : 1;
    const chunks: {buffer: Buffer; prefix: number; componentLength: number}[] = [];
    let firstComponent = 0;
    const views = lengths.map((length, chunkIndex) => {
      const prefix = chunkIndex + 1;
      const componentLength = length * componentCount;
      const padded = new Float32Array(prefix + componentLength);
      if (input) padded.set(input.slice(firstComponent, firstComponent + componentLength), prefix);
      firstComponent += componentLength;
      const buffer = input
        ? createInputBuffer(device, padded)
        : createOutputBuffer(device, padded.length);
      buffers.push(buffer);
      chunks.push({buffer, prefix, componentLength});
      const backing = importGraphBuffer(graph, `${name}-${chunkIndex}`, buffer, 'uint32');
      return graph.createDataView(backing.buffer, {format, length, byteOffset: prefix * 4});
    });
    return {view: createVectorView(name, format, views), chunks};
  };
  const resultHigh = rows('result-high', 'float32x3');
  const resultLow = rows('result-low', 'float32x3');
  const resultStatus = rows('status', 'uint32');
  try {
    graph.add(
      new GPUDatumGridTransform({
        positions: rows('positions', 'float32x3', positions.flat()).view,
        positionsLow: rows(
          'positions-low',
          'float32x3',
          positions.flatMap(() => lowWords)
        ).view,
        samples: importGraphBuffer(graph, 'samples', samplesBuffer, 'float32x3'),
        mask: importGraphBuffer(graph, 'masks', maskBuffer, 'uint32'),
        grids: [EPOCH_GRID],
        epochParameters,
        operation: 'combined',
        sourceVerticalReference: 'source',
        targetVerticalReference: 'destination',
        heightUnitMeters: 0.5,
        output: {
          positions: resultHigh.view,
          positionsLow: resultLow.view,
          status: resultStatus.view
        }
      })
    );
    const compiled = graph.compile();
    try {
      const readChunks = async (field: typeof resultHigh.chunks, read: typeof readFloat32) =>
        (
          await Promise.all(
            field.map(async ({buffer, prefix, componentLength}) =>
              (await read(buffer, prefix + componentLength)).slice(prefix)
            )
          )
        ).flat();
      for (const targetEpoch of [2012, 2008, 2010, 2010.00001, NaN]) {
        // Simultaneously invalidate an epoch and a base corner of the western cell.
        if (Number.isNaN(targetEpoch)) maskBuffer.write(Uint32Array.of(0));
        parameters.write(
          Number.isFinite(targetEpoch)
            ? getGPUDatumGridEpochParameterValues(targetEpoch)
            : Float32Array.of(NaN, 0),
          1
        );
        submitGraph(device, compiled, undefined);
        const statuses = await readChunks(resultStatus.chunks, readUint32);
        expect(statuses).toEqual(
          Number.isNaN(targetEpoch)
            ? [1, 1, 1, 2]
            : targetEpoch === 2010
              ? [0, 0, 0, 2]
              : [0, 4, 4, 2]
        );
        const high = await readChunks(resultHigh.chunks, readFloat32);
        const low = await readChunks(resultLow.chunks, readFloat32);
        for (const [rowIndex, position] of positions.entries()) {
          const offset = rowIndex * 3;
          if (statuses[rowIndex] !== 0) {
            expect(high.slice(offset, offset + 3).every(Number.isNaN)).toBe(true);
            expect(low.slice(offset, offset + 3).every(Number.isNaN)).toBe(true);
            continue;
          }
          expect(high.slice(offset, offset + 3)).toEqual([...position]);
          const expected = computeEpochGridDisplacement(position, targetEpoch, 0.5);
          for (let axis = 0; axis < 3; axis++) {
            const actual = low[offset + axis];
            expect(Number.isFinite(actual)).toBe(true);
            expect(Math.abs(actual - (expected[axis] + lowWords[axis]))).toBeLessThan(
              axis < 2 ? 2e-8 : 2e-6
            );
          }
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

it.each([1, -1])('preserves a tiny cross-midpoint epoch delta in direction %s', async direction => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const earlier = 2010 + 2 ** -14;
  const later = earlier + 2 ** -38;
  const referenceEpoch = direction === 1 ? earlier : later;
  const targetEpoch = direction === 1 ? later : earlier;
  const positions = createInputBuffer(device, Float32Array.of(0.5, 0.5, 0));
  const packedSamples = new Float32Array(24);
  for (let component = 12; component < packedSamples.length; component += 3) {
    packedSamples[component] = 2 ** 34;
  }
  const samples = createInputBuffer(device, packedSamples);
  const mask = createInputBuffer(device, Uint32Array.of(1, 1, 1, 1, 0, 1, 1, 1));
  const result = createOutputBuffer(device, 3);
  const status = createOutputBuffer(device, 1);
  const epoch = new GPUParameterBuffer(device, {id: 'target-epoch', format: 'float32', length: 2});
  try {
    graph.add(
      new GPUDatumGridTransform({
        positions: importGraphBuffer(graph, 'positions', positions, 'float32x3'),
        samples: importGraphBuffer(graph, 'samples', samples, 'float32x3'),
        mask: importGraphBuffer(graph, 'mask', mask, 'uint32'),
        grids: [
          {
            width: 2,
            height: 2,
            sampleOffset: 0,
            origin: [0, 0],
            spacing: [1, 1],
            velocity: {sampleOffset: 4, referenceEpoch}
          }
        ],
        epochParameters: epoch.importToGraph(graph),
        operation: 'horizontal',
        output: {
          positions: importGraphBuffer(graph, 'result', result, 'float32x3'),
          status: importGraphBuffer(graph, 'status', status, 'uint32')
        }
      })
    );
    const compiled = graph.compile();
    try {
      epoch.write(getGPUDatumGridEpochParameterValues(referenceEpoch));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(status)).toEqual([0]);
      expect(await readFloat32(result)).toEqual([0.5, 0.5, 0]);

      epoch.write(getGPUDatumGridEpochParameterValues(targetEpoch));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(status)).toEqual([4]);
      expect((await readFloat32(result)).every(Number.isNaN)).toBe(true);

      mask.write(Uint32Array.of(1), 4 * Uint32Array.BYTES_PER_ELEMENT);
      submitGraph(device, compiled, undefined);
      expect(await readUint32(status)).toEqual([0]);
      expect(await readFloat32(result)).toEqual([0.5 + direction / 16, 0.5, 0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    epoch.destroy();
    for (const buffer of [positions, samples, mask, result, status]) buffer.destroy();
  }
});

it('packs variable-size pages, preserves priority and samples inverse height on the recovered page', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions: readonly DatumCoordinates[] = [
    [17 / 16, 0.5, 16],
    [1, 0.5, 16],
    [11 / 8, 0.5, 30],
    [7 / 4, 0.5, 30],
    [3, 0.5, 16]
  ];
  const reads: number[] = [];
  const cache = new GPUDatumGridTileCache({
    device,
    grids: [
      {width: 2, height: 2, origin: [0, 0], spacing: [1, 1], referenceEpoch: 2010},
      {width: 3, height: 2, origin: [1, 0], spacing: [0.5, 1], referenceEpoch: 2009}
    ],
    maximumResidentTiles: 2,
    maximumResidentBytes: 320,
    async readTile(tileIndex) {
      reads.push(tileIndex);
      const sampleCount = tileIndex === 0 ? 4 : 6;
      const constantSamples = (values: DatumCoordinates) =>
        new Float32Array(Array.from({length: sampleCount}, () => values).flat());
      const rateMask = new Uint32Array(sampleCount).fill(1);
      if (tileIndex === 1) rateMask[2] = 0;
      return {
        samples: constantSamples([1 / 16, 0, tileIndex === 0 ? 2 : 12]),
        mask: new Uint32Array(sampleCount).fill(1),
        velocity: {
          samples: constantSamples([tileIndex === 0 ? 1 / 16 : 3 / 64, 0, 1]),
          mask: rateMask
        }
      };
    }
  });
  const positionBuffer = createInputBuffer(device, new Float32Array(positions.flat()));
  const resultBuffer = createOutputBuffer(device, positions.length * 3);
  const statusBuffer = createOutputBuffer(device, positions.length);
  const parameters = new GPUParameterBuffer(device, {
    id: 'target-epoch',
    format: 'float32',
    length: 2,
    values: getGPUDatumGridEpochParameterValues(2011)
  });
  try {
    for (const indices of [[1], [1, 0], []]) {
      parameters.write(getGPUDatumGridEpochParameterValues(2011));
      const pages = await cache.acquireTiles(indices);
      try {
        const graph = new GPUCommandGraph(device);
        const gridInputs = pages.importToGraph(graph);
        graph.add(
          new GPUDatumGridTransform({
            ...gridInputs,
            epochParameters: parameters.importToGraph(graph),
            positions: importGraphBuffer(graph, 'positions', positionBuffer, 'float32x3'),
            operation: 'combined',
            direction: 'inverse',
            sourceVerticalReference: 'source',
            targetVerticalReference: 'destination',
            heightUnitMeters: 0.5,
            output: {
              positions: importGraphBuffer(graph, 'result', resultBuffer, 'float32x3'),
              status: importGraphBuffer(graph, 'status', statusBuffer, 'uint32')
            }
          })
        );
        const compiled = graph.compile();
        try {
          submitGraph(device, compiled, undefined);
          const statuses = await readUint32(statusBuffer);
          const output = await readFloat32(resultBuffer);
          if (indices.length === 2) {
            expect(statuses).toEqual([0, 0, 0, 4, 2]);
            for (let row = 0; row < 2; row++) {
              expect(output.slice(row * 3, row * 3 + 3)).toEqual([
                ...invertConstantDatumPage(positions[row], 2011, 0.5)
              ]);
            }
          } else {
            expect(statuses).toEqual([
              16,
              16,
              indices.length === 1 ? 0 : 16,
              indices.length === 1 ? 4 : 16,
              2
            ]);
            expect(output.slice(0, 6).every(Number.isNaN)).toBe(true);
          }
          if (indices.length > 0) expect(output.slice(6, 9)).toEqual([39 / 32, 0.5, 2]);
          else expect(output.slice(6, 9).every(Number.isNaN)).toBe(true);
          expect(output.slice(9).every(Number.isNaN)).toBe(true);

          if (indices.length === 2) {
            // The eastern reference epoch disables its masked velocity plane. Swapping the
            // packed masks would invalidate the base correction of this eastern-cell row.
            parameters.write(getGPUDatumGridEpochParameterValues(2009));
            submitGraph(device, compiled, undefined);
            expect((await readUint32(statusBuffer))[3]).toBe(0);
            expect((await readFloat32(resultBuffer)).slice(9, 12)).toEqual([27 / 16, 0.5, 6]);
          }
        } finally {
          compiled.destroy();
        }
      } finally {
        pages.release();
      }
    }
    expect(reads).toEqual([1, 0]);
    expect(cache.stats).toMatchObject({
      tileHits: 1,
      residentTiles: 2,
      gpuBytes: 320,
      pinnedTiles: 0
    });
  } finally {
    parameters.destroy();
    positionBuffer.destroy();
    resultBuffer.destroy();
    statusBuffer.destroy();
    cache.destroy();
  }
});

it('assigns points on either side of a tile edge by footprint and breaks the exact tie by priority', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const insideStep = 2 ** -18;
  const longitudes = [1 - insideStep, 1, 1 + insideStep, 2, 2 + insideStep];
  const positionBuffer = createInputBuffer(
    device,
    new Float32Array(longitudes.flatMap(longitude => [longitude, 0.5, 10]))
  );
  const resultBuffer = createOutputBuffer(device, longitudes.length * 3);
  const statusBuffer = createOutputBuffer(device, longitudes.length);
  const cache = new GPUDatumGridTileCache({
    device,
    grids: [0, 1].map(longitude => ({
      width: 2,
      height: 2,
      origin: [longitude, 0],
      spacing: [1, 1]
    })),
    maximumResidentTiles: 2,
    maximumResidentBytes: 128,
    async readTile(tileIndex) {
      return {
        samples: new Float32Array(
          Array.from({length: 4}, () => [0, 0, tileIndex === 0 ? 2 : 8]).flat()
        ),
        mask: new Uint32Array(4).fill(1)
      };
    }
  });
  try {
    for (const indices of [[1], [1, 0]]) {
      const pages = await cache.acquireTiles(indices);
      try {
        const graph = new GPUCommandGraph(device);
        graph.add(
          new GPUDatumGridTransform({
            ...pages.importToGraph(graph),
            positions: importGraphBuffer(graph, 'positions', positionBuffer, 'float32x3'),
            operation: 'vertical',
            sourceVerticalReference: 'source',
            targetVerticalReference: 'destination',
            output: {
              positions: importGraphBuffer(graph, 'result', resultBuffer, 'float32x3'),
              status: importGraphBuffer(graph, 'status', statusBuffer, 'uint32')
            }
          })
        );
        const compiled = graph.compile();
        try {
          submitGraph(device, compiled, undefined);
          const bothTiles = indices.length === 2;
          expect(await readUint32(statusBuffer)).toEqual(
            bothTiles ? [0, 0, 0, 0, 2] : [16, 16, 0, 0, 2]
          );
          const output = await readFloat32(resultBuffer);
          expect(output.slice(6, 12)).toEqual([1 + insideStep, 0.5, 18, 2, 0.5, 18]);
          if (bothTiles) expect(output.slice(0, 6)).toEqual([1 - insideStep, 0.5, 12, 1, 0.5, 12]);
          else expect(output.slice(0, 6).every(Number.isNaN)).toBe(true);
          expect(output.slice(12).every(Number.isNaN)).toBe(true);
        } finally {
          compiled.destroy();
        }
      } finally {
        pages.release();
      }
    }
  } finally {
    cache.destroy();
    positionBuffer.destroy();
    resultBuffer.destroy();
    statusBuffer.destroy();
  }
});

it.each([
  [2, 192],
  [3, 128]
])('evicts the least recent page under tile cap %s and byte budget %s while honoring fences', async (maximumResidentTiles, maximumResidentBytes) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const reads: number[] = [];
  const cache = new GPUDatumGridTileCache({
    device,
    grids: [0, 1, 2].map(longitude => ({
      width: 2,
      height: 2,
      origin: [longitude, 0],
      spacing: [1, 1]
    })),
    maximumResidentTiles,
    maximumResidentBytes,
    async readTile(tileIndex) {
      reads.push(tileIndex);
      return {samples: new Float32Array(12), mask: new Uint32Array(4).fill(1)};
    }
  });
  try {
    (await cache.acquireTiles([0, 1])).release();
    (await cache.acquireTiles([0])).release();
    (await cache.acquireTiles([2])).release();
    expect(cache.stats).toMatchObject({
      residentTiles: 2,
      cpuBytes: 128,
      gpuBytes: 128,
      tileEvictions: 1
    });
    // Tile 0 was touched after tile 1, so acquiring 0 and 2 again must cause zero decoder calls.
    const pinned = await cache.acquireTiles([0, 2]);
    expect(reads).toEqual([0, 1, 2]);
    let resolveFence!: () => void;
    const fence = new Promise<void>(resolve => {
      resolveFence = resolve;
    });
    const release = pinned.releaseAfter(fence);
    try {
      pinned.release();
      expect(cache.stats.pinnedTiles).toBe(2);
      await expect(cache.acquireTiles([1])).rejects.toThrow(/cannot evict pinned/);
    } finally {
      resolveFence();
      await release;
    }
    expect(cache.stats.pinnedTiles).toBe(0);
    (await cache.acquireTiles([1])).release();
    expect(reads).toEqual([0, 1, 2, 1, 1]);
    expect(cache.stats).toMatchObject({residentTiles: 2, gpuBytes: 128, tileEvictions: 2});
  } finally {
    cache.destroy();
  }
});
