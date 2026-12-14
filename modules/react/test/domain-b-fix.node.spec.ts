// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {type CompiledGPUCommandGraph, GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import {expect, test, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../analysis/test/utils/gpu-contributor-test-utils';
import {
  createIDWSession,
  createKrigingSession,
  type InterpolationSetup,
  krigingPipeline
} from '../src/interpolation';
import {rasterSetupKey, validateGeographicInterpolationGrid} from '../src/raster/recipe';
import {createTerrainSession, terrainPipeline} from '../src/terrain/terrain';

const grid = {
  width: 3,
  height: 3,
  affine: [1, 0, 0, 0, -1, 3],
  pixelInterpretation: 'area'
} as const satisfies GPURasterMetadata;

function equalKey(first: readonly unknown[], second: readonly unknown[]) {
  return (
    first.length === second.length &&
    first.every((member, index) => Object.is(member, second[index]))
  );
}

test('raster and terrain keys preserve CRS content and distinguish absent metadata', () => {
  function makeGrid(name: string): GPURasterMetadata {
    return {...grid, coordinateReferenceSystem: {projectionJson: {datum: {name}}}};
  }
  const terrainKey = terrainPipeline.setupKey!;
  for (const key of [
    (grid: GPURasterMetadata) => rasterSetupKey({grid, stages: [{kind: 'conditional'}]}),
    (grid: GPURasterMetadata) => terrainKey({grid})
  ]) {
    expect(equalKey(key(makeGrid('local')), key(makeGrid('local')))).toBe(true);
    expect(equalKey(key(makeGrid('local')), key(makeGrid('other')))).toBe(false);
    expect(equalKey(key(grid), key({...grid, coordinateReferenceSystem: {}}))).toBe(false);
  }
});

test('raster rank topology keys use field names regardless of insertion order', () => {
  const first = {
    kind: 'rank',
    radius: 1,
    quantile: 0,
    borderMode: 'clamp',
    noDataPolicy: 'ignore'
  } as const;
  const reordered = {
    kind: 'rank',
    quantile: 0,
    radius: 1,
    borderMode: 'clamp',
    noDataPolicy: 'ignore'
  } as const;
  const different = {...reordered, quantile: 1, radius: 0};
  const originalKey = rasterSetupKey({grid, stages: [first]});
  expect(rasterSetupKey({grid, stages: [reordered]})).toEqual(originalKey);
  expect(rasterSetupKey({grid, stages: [different]})).not.toEqual(originalKey);
});

test('westward terrain columns fail before any graph allocation', async () => {
  const createBuffer = vi.fn();
  const device = {
    type: 'webgpu',
    limits: {maxStorageBufferBindingSize: 1024},
    createBuffer
  } as unknown as Device;
  await expect(
    createTerrainSession(device, {grid: {...grid, affine: [-1, 0, 3, 0, -1, 3]}})
  ).rejects.toThrow('columns to increase east');
  expect(createBuffer).not.toHaveBeenCalled();
});

test('kriging diagnostics select a distinct graph setup', () => {
  const setup: InterpolationSetup = {sampleCount: 2, width: 2, height: 2, bounds: [0, 0, 2, 2]};
  const setupKey = krigingPipeline.setupKey!;
  expect(equalKey(setupKey(setup), setupKey({...setup, diagnostics: false}))).toBe(true);
  expect(equalKey(setupKey(setup), setupKey({...setup, diagnostics: true}))).toBe(false);
});

test.each([
  {method: 'IDW', create: createIDWSession},
  {method: 'kriging', create: createKrigingSession}
])('$method rejects a collapsed geographic axis before allocating', async ({create}) => {
  const createBuffer = vi.fn();
  const device = {
    type: 'webgpu',
    limits: {maxStorageBufferBindingSize: 65536, maxBufferSize: 65536},
    createBuffer
  } as unknown as Device;
  const setup = {width: 48, height: 28, sampleCount: 4, geographic: true};
  for (const bounds of [
    [100, 32, 100 + 2 ** -17, 32 + 2 ** -18],
    [100, 32, 101, 32 + 2 ** -18],
    [100, 32, 100 + 2 ** -17, 33]
  ] as const) {
    await expect(create(device, {...setup, bounds})).rejects.toThrow(
      'Choose a coarser resolution or a larger extent'
    );
  }
  expect(createBuffer).not.toHaveBeenCalled();
});

test('both interpolators admit distinct centers at coarser geographic resolution', () => {
  const coarseGrid = makeGPURasterMetadata({
    width: 2,
    height: 2,
    cellSize: [2 ** -17, 2 ** -18],
    origin: [100, 32 + 2 ** -17]
  });
  for (const method of ['idw', 'kriging'] as const) {
    expect(() => validateGeographicInterpolationGrid(coarseGrid, method)).not.toThrow();
  }
});

test('a direct interpolation run preserves encoding and encoder cleanup failures', async () => {
  const device = createNullWebGPUDevice();
  const positions = device.createBuffer({usage: Buffer.STORAGE, byteLength: 8});
  const values = device.createBuffer({usage: Buffer.STORAGE, byteLength: 4});
  Object.defineProperty(positions, 'handle', {value: Symbol('positions'), writable: true});
  Object.defineProperty(values, 'handle', {value: Symbol('values'), writable: true});

  const encodingFailure = new Error('Interpolation encoding failed');
  const cleanupFailure = new Error('Encoder destruction failed');
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync').mockResolvedValue({
    encode() {
      throw encodingFailure;
    },
    destroy() {}
  } as unknown as CompiledGPUCommandGraph);
  const destroyEncoder = vi.fn(() => {
    throw cleanupFailure;
  });
  const finishEncoder = vi.fn();
  const createEncoder = vi.spyOn(device, 'createCommandEncoder').mockReturnValue({
    device,
    destroy: destroyEncoder,
    finish: finishEncoder
  } as unknown as CommandEncoder);

  try {
    const session = await createIDWSession(device, {
      sampleCount: 1,
      width: 1,
      height: 1,
      bounds: [0, 0, 1, 1]
    });
    try {
      expect(() => session.run({positions, values, settings: {searchRadius: 1}})).toThrow(
        expect.objectContaining({
          cause: encodingFailure,
          errors: [encodingFailure, expect.objectContaining({errors: [cleanupFailure]})]
        })
      );
      expect(destroyEncoder).toHaveBeenCalledOnce();
      expect(finishEncoder).not.toHaveBeenCalled();
    } finally {
      session.destroy();
    }
  } finally {
    createEncoder.mockRestore();
    compile.mockRestore();
    positions.destroy();
    values.destroy();
    device.destroy();
  }
});
