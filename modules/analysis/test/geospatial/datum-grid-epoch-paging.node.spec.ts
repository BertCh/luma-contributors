// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getCoreDefaultBuffer} from '../../src/analysis-core/graph-support/buffer-identity';
import {readPackedBuffer} from '../../src/analysis-core/kernels/packed-readback';
import {decodeGPUDatumGridTransformStatus} from '../../src/geospatial-analysis/datum-grid-transform/decode-datum-grid-transform';
import {getGPUDatumGridEpochParameterValues} from '../../src/geospatial-analysis/datum-grid-transform/datum-grid-epoch-parameters';
import {
  GPUDatumGridTransform,
  GPU_DATUM_GRID_TILE_NOT_RESIDENT
} from '../../src/geospatial-analysis/datum-grid-transform/gpu-datum-grid-transform';
import {
  GPUDatumGridTileCache,
  type GPUDatumGridTilePayload
} from '../../src/geospatial-analysis/datum-grid-transform/gpu-datum-grid-tile-cache';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../utils/gpu-contributor-test-utils';
import {
  computeEpochGridDisplacement,
  EPOCH_GRID,
  invertConstantDatumPage
} from './datum-grid-epoch-reference';

it('uses signed elapsed years and bilinear rates, including the column-by-row term', () => {
  expect(computeEpochGridDisplacement([100.5, 19.5, 0], 2012, 0.5)).toEqual([
    0.0703125, -0.03125, 2.125
  ]);
  expect(computeEpochGridDisplacement([100.5, 19.5, 0], 2008, 0.5)).toEqual([
    -0.0390625, 0.015625, -0.125
  ]);
  expect(computeEpochGridDisplacement([100.25, 19.25, 0], 2012, 0.5)).toEqual([
    31 / 512,
    -9 / 256,
    67 / 32
  ]);
  expect(invertConstantDatumPage([17 / 16, 0.5, 16], 2011, 0.5)).toEqual([15 / 16, 0.5, 10]);
  const targetEpoch = 2010.00001;
  const [high, low] = getGPUDatumGridEpochParameterValues(targetEpoch);
  expect(high).toBe(2010);
  expect(high + low).toBeCloseTo(targetEpoch, 11);
  expect(() => getGPUDatumGridEpochParameterValues(Infinity)).toThrow(
    /^datum-grid-transform targetEpoch must be a finite number/
  );
});

it('encodes the tiny epoch difference on opposite sides of a float32 rounding midpoint', () => {
  const earlier = 2010 + 2 ** -14;
  const later = earlier + 2 ** -38;
  const earlierWords = getGPUDatumGridEpochParameterValues(earlier);
  const laterWords = getGPUDatumGridEpochParameterValues(later);
  expect([...earlierWords]).toEqual([2010, 2 ** -14]);
  expect([...laterWords]).toEqual([2010 + 2 ** -13, -(2 ** -14) + 2 ** -38]);
  const highDifference = laterWords[0] - earlierWords[0];
  const lowDifference = laterWords[1] - earlierWords[1];
  expect(highDifference + lowDifference).toBe(2 ** -38);
  expect(highDifference + Math.fround(lowDifference)).toBe(0);
});

it('refuses incomplete or out-of-range epoch inputs at construction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = {
    positions: createTransientView(graph, 'positions', 'float32x3', 1),
    samples: createTransientView(graph, 'samples', 'float32x3', 12),
    mask: createTransientView(graph, 'mask', 'uint32', 12),
    epochParameters: createTransientView(graph, 'epoch', 'float32', 2),
    grids: [EPOCH_GRID],
    operation: 'horizontal' as const,
    output: {
      positions: createTransientView(graph, 'output', 'float32x3', 1),
      status: createTransientView(graph, 'status', 'uint32', 1)
    }
  };
  try {
    expect(() => new GPUDatumGridTransform({...props, epochParameters: undefined})).toThrow(
      /^datum-grid-transform epochParameters must be given exactly when grids contain velocity planes/
    );
    expect(
      () => new GPUDatumGridTransform({...props, grids: [{...EPOCH_GRID, velocity: undefined}]})
    ).toThrow(
      /^datum-grid-transform epochParameters must be given exactly when grids contain velocity planes/
    );
    expect(
      () =>
        new GPUDatumGridTransform({
          ...props,
          epochParameters: createTransientView(graph, 'bad-epoch-length', 'float32', 1)
        })
    ).toThrow(/^datum-grid-transform epochParameters.length must be an integer in \[2, 2\]/);
    expect(
      () =>
        new GPUDatumGridTransform({
          ...props,
          epochParameters: createTransientView(graph, 'bad-epoch-format', 'uint32', 2) as never
        })
    ).toThrow(/^datum-grid-transform epochParameters.*float32/);
    expect(
      () =>
        new GPUDatumGridTransform({...props, grids: [{...EPOCH_GRID, resident: 'yes' as never}]})
    ).toThrow(/^datum-grid-transform grids\[0\].resident must be a boolean/);
    expect(
      () =>
        new GPUDatumGridTransform({
          ...props,
          grids: [{...EPOCH_GRID, resident: true, spacing: [3e38, -1]}]
        })
    ).toThrow(/^datum-grid-transform grids\[0\] extent endpoint\[0\] must be a finite number/);
    expect(
      () => new GPUDatumGridTransform({...props, grids: [{...EPOCH_GRID, velocity: null as never}]})
    ).toThrow(/^datum-grid-transform grids\[0\].velocity must be a velocity descriptor/);
    for (const [velocity, message] of [
      [{sampleOffset: -1, referenceEpoch: 2010}, /velocity.sampleOffset must be an integer/],
      [
        {sampleOffset: 7, referenceEpoch: 2010},
        /velocity.sampleOffset \+ width \* height must be at most 12/
      ],
      [{sampleOffset: 6, referenceEpoch: NaN}, /velocity.referenceEpoch must be a finite number/]
    ] as const) {
      expect(
        () => new GPUDatumGridTransform({...props, grids: [{...EPOCH_GRID, velocity}]})
      ).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('snapshots velocity descriptors and fits epoch and split chunks in eight storage bindings', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const rows = <Format extends 'float32x3' | 'uint32'>(name: string, format: Format) =>
    createVectorView(name, format, [createTransientView(graph, name, format, 1)]);
  const velocity: {sampleOffset: number; referenceEpoch: number} = {...EPOCH_GRID.velocity};
  const grid = {...EPOCH_GRID, velocity, resident: true};
  try {
    const contributor = new GPUDatumGridTransform({
      positions: rows('positions', 'float32x3'),
      positionsLow: rows('positions-low', 'float32x3'),
      samples: createTransientView(graph, 'samples', 'float32x3', 12),
      mask: createTransientView(graph, 'mask', 'uint32', 12),
      epochParameters: createTransientView(graph, 'epoch', 'float32', 2),
      grids: [grid],
      operation: 'horizontal',
      output: {
        positions: rows('output', 'float32x3'),
        positionsLow: rows('output-low', 'float32x3'),
        status: rows('status', 'uint32')
      }
    });
    velocity.sampleOffset = 99;
    velocity.referenceEpoch = 1920;
    grid.resident = false;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const [{source}] = getGPUCommandNodeKernelSources(nodes);
    expect(getStorageBindingCount(source)).toBe(8);
    expect(source).toContain('var<uniform> graphChunkGroupParameters');
    expect(source).toContain('rateCorners = localCorners + vec4u(6u)');
    expect(source).toContain('let referenceEpochWords = vec2f(2010.0, 0.0)');
    expect(source).toContain(
      'let sameEpoch = all(datumEpochWordBits(targetEpochWords) == datumEpochWordBits(referenceEpochWords))'
    );
    expect(source).toContain('if (!sameEpoch)');
    expect(GPU_DATUM_GRID_TILE_NOT_RESIDENT).toBe(16);
    expect(decodeGPUDatumGridTransformStatus(Uint32Array.of(16))).toMatchObject({
      complete: false,
      tileNotResident: true,
      noCoverage: false,
      nodata: false
    });
    expect(decodeGPUDatumGridTransformStatus(Uint32Array.of(0))).not.toHaveProperty(
      'tileNotResident'
    );
  } finally {
    device.destroy();
  }
});

it('packs only the decoded byte windows of typed arrays from another realm', async () => {
  const device = createNullWebGPUDevice();
  const payload: GPUDatumGridTilePayload = runInNewContext(`
    ({
      samples: Float32Array.of(999, 1, -2, 3, 4, -5, 6, 7, -8, 9, 10, -11, 12, 999).subarray(1, 13),
      mask: Uint32Array.of(999, 1, 0, 3, 1, 999).subarray(1, 5)
    })
  `);
  expect(payload.samples).not.toBeInstanceOf(Float32Array);
  expect(payload.mask).not.toBeInstanceOf(Uint32Array);
  const cache = new GPUDatumGridTileCache({
    device,
    grids: [{width: 2, height: 2, origin: [0, 0], spacing: [1, 1]}],
    maximumResidentTiles: 1,
    maximumResidentBytes: 64,
    readTile: async () => payload
  });
  try {
    const pages = await cache.acquireTiles([0]);
    try {
      const {samples, mask} = pages.importToGraph(new GPUCommandGraph(device));
      const buffer = getCoreDefaultBuffer(samples.buffer.defaultBuffer!);
      expect(buffer.byteLength).toBe(64);
      expect(Array.from(await readPackedBuffer(buffer, samples.byteOffset, 'float32', 12))).toEqual(
        [1, -2, 3, 4, -5, 6, 7, -8, 9, 10, -11, 12]
      );
      expect(Array.from(await readPackedBuffer(buffer, mask.byteOffset, 'uint32', 4))).toEqual([
        1, 0, 3, 1
      ]);
    } finally {
      pages.release();
    }
  } finally {
    cache.destroy();
    device.destroy();
  }
});

it('bounds cache requests before decoding and releases partial acquisitions after a failure', async () => {
  const device = createNullWebGPUDevice();
  const tiles = [0, 1, 2].map(longitude => ({
    width: 2,
    height: 2,
    origin: [longitude, 0] as const,
    spacing: [1, 1] as const
  }));
  const reads: number[] = [];
  const props = {
    device,
    grids: tiles,
    maximumResidentTiles: 2,
    maximumResidentBytes: 128,
    async readTile(tileIndex: number) {
      reads.push(tileIndex);
      return {samples: new Float32Array(tileIndex === 1 ? 9 : 12), mask: new Uint32Array(4)};
    }
  };
  let cache: GPUDatumGridTileCache | undefined;
  try {
    expect(() => new GPUDatumGridTileCache({...props, maximumResidentTiles: 0})).toThrow(
      /^datum-grid-transform maximumResidentTiles must be an integer in \[1, 512\]/
    );
    expect(() => new GPUDatumGridTileCache({...props, maximumResidentBytes: Infinity})).toThrow(
      /^datum-grid-transform maximumResidentBytes must be an integer/
    );
    expect(() => new GPUDatumGridTileCache({...props, maximumResidentBytes: 63})).toThrow(
      /^datum-grid-transform grids\[0\] tile byteLength must be an integer in \[1, 63\]/
    );
    expect(() => new GPUDatumGridTileCache({...props, grids: []})).toThrow(
      /^datum-grid-transform grids.length must be an integer in \[1, 512\]/
    );
    cache = new GPUDatumGridTileCache(props);
    await expect(cache.acquireTiles([0, 1, 2])).rejects.toThrow(
      /^datum-grid-transform tileIndices.length/
    );
    await expect(cache.acquireTiles([0, 0])).rejects.toThrow(
      /^datum-grid-transform tileIndices must be unique/
    );
    await expect(cache.acquireTiles([3])).rejects.toThrow(/^datum-grid-transform tileIndices\[0\]/);
    expect(reads).toEqual([]);
    await expect(cache.acquireTiles([0, 1])).rejects.toThrow(
      /^datum-grid-transform readTile\(1\).samples must be a Float32Array of length 12/
    );
    expect(reads).toEqual([0, 1]);
    expect(cache.stats.pinnedTiles).toBe(0);
    expect(cache.stats.residentTiles).toBe(1);
    const retry = await cache.acquireTiles([0, 2]);
    try {
      expect(reads).toEqual([0, 1, 2]);
      expect(cache.stats.pinnedTiles).toBe(2);
      expect(cache.stats.gpuBytes).toBe(128);
    } finally {
      retry.release();
    }
  } finally {
    cache?.destroy();
    device.destroy();
  }
});
