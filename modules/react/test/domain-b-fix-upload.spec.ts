// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import {expect, it, vi} from 'vitest';
import {createIDWSession, createKrigingSession} from '../src/interpolation/session';
import {createRasterAnalysisSession} from '../src/raster';
import {createTerrainSession} from '../src/terrain/terrain';

const UPLOAD_FAILURE = 'Parameter upload wrote to storage and then failed';
type InterpolationSession = Awaited<
  ReturnType<typeof createIDWSession | typeof createKrigingSession>
>;

async function createWithControls<Session extends {destroy(): void}>(
  device: Device,
  parameterId: string,
  create: () => Promise<Session>
) {
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const session = await create();
    const controls = allocate.mock.results.find(({value}) => value?.id === parameterId)?.value;
    if (!controls) {
      session.destroy();
      throw new Error(`Expected the ${parameterId} parameter buffer`);
    }
    return {session, controls};
  } finally {
    allocate.mockRestore();
  }
}

function failNextUpload(controls: Buffer) {
  const upload = controls.write.bind(controls);
  return vi.spyOn(controls, 'write').mockImplementationOnce((values, byteOffset) => {
    upload(values, byteOffset);
    throw new Error(UPLOAD_FAILURE);
  });
}

async function readCell(buffer: Buffer, index = 0) {
  const bytes = await buffer.readAsync(index * 4, 4);
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat32(0, true);
}

it.each([
  {name: 'IDW', create: createIDWSession},
  {name: 'kriging', create: createKrigingSession}
])('$name restores previous parameters after a write that throws', async ({create}) => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Interpolation requires WebGPU');
  const {session, controls} = await createWithControls<InterpolationSession>(
    device,
    'interpolation-settings',
    () =>
      create(device, {
        sampleCount: 4,
        width: 1,
        height: 1,
        bounds: [1, 0, 2, 1],
        indexBounds: [0, -1, 3, 2],
        maximumNeighborCount: 4
      })
  );
  const positions = device.createBuffer({
    usage: Buffer.STORAGE,
    data: Float32Array.of(0.5, 0.5, 2.5, 0.5, 1.5, 1.5, 1.5, -0.5)
  });
  const values = device.createBuffer({usage: Buffer.STORAGE, data: Float32Array.of(2, 4, 8, 10)});
  const settings = {
    searchRadius: 5,
    variogram: {model: 'exponential', range: 2, sill: 1, nugget: 0}
  } as const;
  const input = {positions, values, settings};
  try {
    const first = session.run(input);
    expect(await readCell(first.values)).toBeCloseTo(6, 4);
    const write = failNextUpload(controls);
    try {
      expect(() => session.run({...input, settings: {...settings, searchRadius: 0.5}})).toThrow(
        UPLOAD_FAILURE
      );
      expect(first.isCurrent()).toBe(false);
      const restored = session.run(input);
      expect(restored.isCurrent()).toBe(true);
      expect(await readCell(restored.values)).toBeCloseTo(6, 4);
      expect(write).toHaveBeenCalledTimes(2);
    } finally {
      write.mockRestore();
    }
  } finally {
    session.destroy();
    positions.destroy();
    values.destroy();
  }
}, 60000);

it('restores raster arithmetic after a write that throws', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Raster analysis requires WebGPU');
  const grid = makeGPURasterMetadata({width: 1, height: 1});
  const steps = [{kind: 'arithmetic', operation: 'multiply', constantB: 2}] as const;
  const {session, controls} = await createWithControls(device, 'raster-settings-0', () =>
    createRasterAnalysisSession(device, {grid, steps})
  );
  const values = device.createBuffer({usage: Buffer.STORAGE, data: Float32Array.of(3)});
  try {
    const input = {values, steps};
    const first = session.run(input);
    expect(await readCell(first.values)).toBe(6);
    const write = failNextUpload(controls);
    try {
      expect(() => session.run({values, steps: [{...steps[0], constantB: 4}]})).toThrow(
        UPLOAD_FAILURE
      );
      expect(first.isCurrent()).toBe(false);
      expect(await readCell(session.run(input).values)).toBe(6);
      expect(write).toHaveBeenCalledTimes(2);
    } finally {
      write.mockRestore();
    }
  } finally {
    session.destroy();
    values.destroy();
  }
}, 60000);

it('restores terrain slope after a write that throws', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Terrain requires WebGPU');
  const grid = makeGPURasterMetadata({width: 3, height: 3});
  const {session, controls} = await createWithControls(device, 'terrain-parameters', () =>
    createTerrainSession(device, {grid})
  );
  const elevation = Float32Array.of(0, 1, 2, 0, 1, 2, 0, 1, 2);
  try {
    const input = {elevation, zFactor: 1};
    const first = session.run(input);
    expect(await readCell(first.slope, 4)).toBeCloseTo(45, 2);
    const write = failNextUpload(controls);
    try {
      expect(() => session.run({...input, zFactor: 2})).toThrow(UPLOAD_FAILURE);
      expect(first.isCurrent()).toBe(false);
      expect(await readCell(session.run(input).slope, 4)).toBeCloseTo(45, 2);
      expect(write).toHaveBeenCalledTimes(2);
    } finally {
      write.mockRestore();
    }
  } finally {
    session.destroy();
  }
}, 60000);
