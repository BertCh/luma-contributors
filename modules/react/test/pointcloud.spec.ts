// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getRasterMetadataFromPointCloudGrid,
  GPU_POINT_CLOUD_COVERAGE_ANY_POINT,
  GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW,
  GPU_POINT_CLOUD_COVERAGE_GROUND,
  GPU_POINT_CLOUD_HEIGHT_STATUS_NONFINITE
} from '@luma-contributors/analysis/pointcloud-analysis';
import {createElement, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Analysis} from '../src/core/analysis';
import {
  createPointCloudSurfacesSession,
  PointCloudSurfaces,
  pointCloudSurfacesPipeline
} from '../src/pointcloud';
import {createTerrainSession} from '../src/terrain/terrain';

async function readBand(buffer: Buffer, integer = false) {
  const bytes = await buffer.readAsync();
  const ArrayType = integer ? Uint32Array : Float32Array;
  return Array.from(
    new ArrayType(bytes.buffer as ArrayBuffer, bytes.byteOffset, bytes.byteLength / 4)
  );
}

function fixture(device: Device, coordinates: number[], classes: number[]) {
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const positions = device.createBuffer({data: Float32Array.from(coordinates), usage});
  const classifications = device.createBuffer({data: Uint32Array.from(classes), usage});
  return {positions, classifications};
}

it('keeps zero ground, masks missing cells, samples relative heights and reuses all outputs on parameter and window changes', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Point cloud surfaces require WebGPU');
  const grid = {origin: [0, 0], cellSize: 1, width: 2, height: 2} as const;
  const session = await createPointCloudSurfacesSession(device, {
    pointCount: 5,
    grid,
    sampleHeights: true
  });
  const input = fixture(
    device,
    [0.25, 1.5, 0, 0.5, 1.25, 7, 1.5, 1.5, 5, 0.5, 0.5, -3, 2, 1, 100],
    [2, 5, 5, 2, 2]
  );
  const reads = vi.spyOn(input.positions, 'readAsync');
  const writes = vi.spyOn(input.classifications, 'write');
  try {
    const first = session.run(input);
    expect(first.isCurrent()).toBe(true);
    expect(first.grid.affine).toEqual([1, 0, 0, 0, -1, 2]);
    expect(first.flipY).toBe(false);
    expect(first.bounds).toEqual([0, 0, 2, 2]);
    expect(await readBand(first.terrain)).toEqual([0, Number.NaN, -3, Number.NaN]);
    expect(await readBand(first.surface)).toEqual([7, 5, -3, Number.NaN]);
    expect(await readBand(first.canopy)).toEqual([7, Number.NaN, 0, Number.NaN]);
    expect(await readBand(first.coverage, true)).toEqual([3, 1, 3, 0]);
    expect(await readBand(first.samples!.heights)).toEqual([0, 7, 0, 0, 0]);
    expect(await readBand(first.samples!.status, true)).toEqual([0, 0, 2, 0, 1]);

    const next = session.run({...input, groundClass: 5});
    expect(first.isCurrent()).toBe(false);
    expect(next.isCurrent()).toBe(true);
    expect(next.terrain).toBe(first.terrain);
    expect(next.samples?.heights).toBe(first.samples?.heights);
    expect(next.grid).toBe(first.grid);
    expect(await readBand(next.terrain)).toEqual([7, 5, Number.NaN, Number.NaN]);
    const shifted = session.run({...input, window: {origin: [1, 0], cellSize: 1}});
    expect(shifted.grid.affine).toEqual([1, 0, 1, 0, -1, 2]);
    expect(shifted.bounds).toEqual([1, 0, 3, 2]);
    expect(shifted.coverage).toBe(first.coverage);
    expect(next.isCurrent()).toBe(false);
    expect(shifted.isCurrent()).toBe(true);
    expect(shifted.revision).toBe(3);
    expect(await readBand(shifted.terrain)).toEqual([Number.NaN, 100, Number.NaN, Number.NaN]);
    expect(await readBand(shifted.surface)).toEqual([5, 100, Number.NaN, Number.NaN]);
    expect(reads).not.toHaveBeenCalled();
    expect(writes).not.toHaveBeenCalled();
    expect(() => session.run({...input, positions: input.classifications})).toThrow('positions');
    expect(() => session.run({...input, classifications: first.samples!.status})).toThrow('alias');
    expect(() => session.run({...input, groundClass: -1})).toThrow('groundClass');
    const release = shifted.retain();
    session.destroy();
    expect(shifted.isCurrent()).toBe(false);
    expect(first.terrain.destroyed).toBe(false);
    release();
    release();
    expect(first.terrain.destroyed).toBe(true);
    expect(first.samples?.heights.destroyed).toBe(true);
    expect(input.positions.destroyed).toBe(false);
    expect(input.classifications.destroyed).toBe(false);
  } finally {
    session.destroy();
    reads.mockRestore();
    writes.mockRestore();
    input.positions.destroy();
    input.classifications.destroy();
  }
}, 60000);

it.each([
  'nan',
  'coverage'
] as const)('preserves real zeros and handles canopy overflow with surfaceNoData %s', async surfaceNoData => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Point cloud surfaces require WebGPU');
  const grid = {origin: [0, 0], cellSize: 1, width: 3, height: 1} as const;
  const largestElevation = Math.fround(3.4028234663852886e38);
  const input = fixture(
    device,
    [0.5, 0.5, -largestElevation, 0.5, 0.5, largestElevation, 1.5, 0.5, 0],
    [2, 5, 2]
  );
  try {
    const session = await createPointCloudSurfacesSession(device, {
      pointCount: 3,
      grid,
      sampleHeights: true,
      surfaceNoData
    });
    try {
      const result = session.run(input);
      const missing = surfaceNoData === 'nan' ? NaN : 0;
      const coveredGround = GPU_POINT_CLOUD_COVERAGE_ANY_POINT | GPU_POINT_CLOUD_COVERAGE_GROUND;
      expect(await readBand(result.coverage, true)).toEqual([
        coveredGround | GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW,
        coveredGround,
        0
      ]);
      expect(await readBand(result.terrain)).toEqual([-largestElevation, 0, missing]);
      expect(await readBand(result.surface)).toEqual([largestElevation, 0, missing]);
      expect(await readBand(result.canopy)).toEqual([missing, 0, missing]);
      expect(await readBand(result.samples!.heights)).toEqual([0, 0, 0]);
      expect(await readBand(result.samples!.status, true)).toEqual([
        0,
        GPU_POINT_CLOUD_HEIGHT_STATUS_NONFINITE,
        0
      ]);
    } finally {
      session.destroy();
    }
  } finally {
    input.positions.destroy();
    input.classifications.destroy();
  }
}, 60000);

it.each([
  {control: 'grid', changed: {window: {origin: [1, 0], cellSize: 1}}},
  {control: 'ground-class', changed: {groundClass: 5}}
] as const)('restores the previous $control controls after a write that uploads and then throws', async ({
  control,
  changed
}) => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Point cloud surfaces require WebGPU');
  const grid = {origin: [0, 0], cellSize: 1, width: 2, height: 1} as const;
  const input = fixture(device, [0.5, 0.5, 0, 0.5, 0.5, 7, 1.5, 0.5, 12], [2, 5, 2]);
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const session = await createPointCloudSurfacesSession(device, {pointCount: 3, grid});
    try {
      const controlBuffer = allocate.mock.results.find(
        ({value}) => value?.id === `pointcloud-${control}`
      )?.value;
      if (!controlBuffer) throw new Error(`Expected point-cloud ${control} controls`);
      const first = session.run(input);
      expect(await readBand(first.terrain)).toEqual([0, 12]);
      const upload = controlBuffer.write.bind(controlBuffer);
      const write = vi.spyOn(controlBuffer, 'write').mockImplementationOnce(values => {
        upload(values);
        throw new Error('Point-cloud control upload failed');
      });
      try {
        expect(() => session.run({...input, ...changed})).toThrow(
          'Point-cloud control upload failed'
        );
        expect(first.isCurrent()).toBe(false);
        const retry = session.run(input);
        expect(write).toHaveBeenCalledTimes(2);
        expect(retry.bounds).toEqual([0, 0, 2, 1]);
        expect(retry.isCurrent()).toBe(true);
        expect(await readBand(retry.terrain)).toEqual([0, 12]);
      } finally {
        write.mockRestore();
      }
    } finally {
      session.destroy();
    }
  } finally {
    allocate.mockRestore();
    input.positions.destroy();
    input.classifications.destroy();
  }
}, 60000);

it('encodes a north-running surface into terrain derivatives without staging the intermediate grid', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Point cloud surfaces require WebGPU');
  const grid = {origin: [0, 0], cellSize: 1, width: 5, height: 5, rowDirection: 'north'} as const;
  const session = await createPointCloudSurfacesSession(device, {pointCount: 25, grid});
  const coordinates = Array.from({length: 25}, (_, index) => [
    (index % 5) + 0.5,
    Math.floor(index / 5) + 0.5,
    index % 5
  ]).flat();
  const input = fixture(device, coordinates, Array(25).fill(2));
  try {
    const terrain = await createTerrainSession(device, {
      grid: getRasterMetadataFromPointCloudGrid(grid)
    });
    try {
      const encoder = device.createCommandEncoder();
      const points = session.encode(encoder, input);
      expect(points.isCurrent()).toBe(true);
      expect(points.flipY).toBe(true);
      expect(points.samples).toBeUndefined();
      const reads = vi.spyOn(points.terrain, 'readAsync');
      const result = terrain.encode(encoder, {
        elevation: points.terrain,
        retainElevation: points.retain
      });
      device.submit(encoder.finish());
      session.destroy();
      expect(points.isCurrent()).toBe(false);
      expect(result.elevation).toBe(points.terrain);
      expect((await readBand(result.slope))[12]).toBeCloseTo(45, 2);
      expect(reads).not.toHaveBeenCalled();
      reads.mockRestore();
      terrain.destroy();
      expect(points.terrain.destroyed).toBe(true);
    } finally {
      terrain.destroy();
    }
  } finally {
    session.destroy();
    input.positions.destroy();
    input.classifications.destroy();
  }
}, 60000);

it('shares inline windows across consumers and reuses the compiled session while the tile moves', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Point cloud surfaces require WebGPU');
  const input = fixture(device, [0.5, 0.5, 1, 1.5, 0.5, 8], [2, 2]);
  const container = document.createElement('div');
  const root = createRoot(container);
  const create = vi.spyOn(pointCloudSurfacesPipeline, 'create');
  function render(west: number, palette: string) {
    function tile() {
      return createElement(PointCloudSurfaces, {
        ...input,
        pointCount: 2,
        grid: {origin: [west, 0], cellSize: 1, width: 1, height: 1},
        children: ({result, error}) => {
          if (error) throw error;
          return result ? palette + result.revision : null;
        }
      });
    }
    flushSync(() =>
      root.render(
        createElement(StrictMode, null, createElement(Analysis, {device}, tile(), tile()))
      )
    );
  }
  try {
    render(0, 'A');
    await vi.waitFor(() => expect(container.textContent).toBe('A1A1'), {timeout: 20000});
    render(0, 'B');
    expect(container.textContent).toBe('B1B1');
    render(1, 'B');
    await vi.waitFor(() => expect(container.textContent).toBe('B2B2'));
    expect(create).toHaveBeenCalledOnce();
  } finally {
    root.unmount();
    create.mockRestore();
    input.positions.destroy();
    input.classifications.destroy();
  }
}, 60000);
