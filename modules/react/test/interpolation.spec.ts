// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUKrigingParameterValues,
  GPUInverseDistanceWeighting
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createElement, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Analysis} from '../src/core/analysis';
import {
  createIDWSession,
  createKrigingSession,
  idwPipeline,
  type KrigingInput,
  useIDW
} from '../src/interpolation';

vi.mock(import('@luma-contributors/analysis/gpu-spatial-analysis'), async importOriginal => {
  const analysis = await importOriginal();
  return {
    ...analysis,
    getGPUKrigingParameterValues: vi.fn(analysis.getGPUKrigingParameterValues)
  };
});

async function readFixture(buffer: Buffer) {
  const bytes = await buffer.readAsync();
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

it.each([
  {name: 'IDW', create: createIDWSession},
  {name: 'kriging', create: createKrigingSession}
])('$name still accepts a narrow planar grid with distinct local offsets', async ({create}) => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Interpolation requires WebGPU');
  const session = await create(device, {
    width: 48,
    height: 28,
    sampleCount: 4,
    bounds: [100, 32, 100 + 2 ** -17, 32 + 2 ** -18]
  });
  session.destroy();
}, 60000);

function expectImmutableGrid(grid: {readonly affine: readonly number[]}) {
  expect(Reflect.set(grid, 'affine', [1, 0, 10, 0, -1, 2])).toBe(false);
  expect(Reflect.set(grid.affine, '2', 10)).toBe(false);
}

async function readCount(buffer: Buffer) {
  const bytes = await buffer.readAsync();
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
}

it('shares inline hook inputs across Strict Mode consumers and only reruns on analysis changes', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Interpolation requires WebGPU');
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const positions = device.createBuffer({usage, data: new Float32Array([0.5, 0.5, 3.5, 0.5])});
  const values = device.createBuffer({usage, data: new Float32Array([0, 12])});
  const container = document.createElement('div');
  const root = createRoot(container);
  const createSession = vi.spyOn(idwPipeline, 'create');
  function Surface({power, palette}: {power: number; palette: string}) {
    const {result, error} = useIDW(
      {width: 1, height: 1, sampleCount: 2, bounds: [1, 0, 2, 1], indexBounds: [0, 0, 4, 1]},
      {positions, values, settings: {searchRadius: 4, power}}
    );
    if (error) throw error;
    return result ? palette + result.revision : null;
  }
  function draw(power: number, palette: string) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(
            Analysis,
            {device},
            createElement(Surface, {power, palette}),
            createElement(Surface, {power, palette})
          )
        )
      )
    );
  }
  try {
    draw(2, 'blue');
    await vi.waitFor(() => expect(container.textContent).toBe('blue1blue1'), {timeout: 20000});
    draw(2, 'red');
    expect(container.textContent).toBe('red1red1');
    draw(1, 'red');
    await vi.waitFor(() => expect(container.textContent).toBe('red2red2'));
    expect(createSession).toHaveBeenCalledOnce();
  } finally {
    root.unmount();
    createSession.mockRestore();
    positions.destroy();
    values.destroy();
  }
}, 60000);

it('IDW computes north-up cells, rebinds GPU inputs and leases the same outputs across runs', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Interpolation requires WebGPU');
  const setup = {sampleCount: 2, width: 2, height: 2, bounds: [0, 0, 2, 2], masked: true} as const;
  await expect(createIDWSession(device, {...setup, height: 0})).rejects.toThrow('height');
  const session = await createIDWSession(device, setup);
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const positions = device.createBuffer({usage, data: new Float32Array([0.5, 1.5, 0.5, 0.5])});
  const values = device.createBuffer({usage, data: new Float32Array([0, 12])});
  const alternate = device.createBuffer({usage, data: new Float32Array([0, 30])});
  const mask = device.createBuffer({usage, data: new Uint32Array([1, 1])});
  const frame = {positions, values, mask, settings: {searchRadius: 3}};
  const pack = vi.spyOn(GPUInverseDistanceWeighting.prototype, 'getParameterValues');
  try {
    expect(() => session.run({...frame, mask: undefined})).toThrow('mask');
    expect(() => session.run({...frame, positions: values})).toThrow('positions');
    expect(() => session.run({...frame, settings: {searchRadius: 3, neighborCount: 1}})).toThrow(
      'neighborCount'
    );
    const first = session.run(frame);
    expect(first.isCurrent()).toBe(true);
    const predictions = await readFixture(first.values);
    // Two exact hits and two cells with squared distances 1 and 2.
    [0, 4, 12, 8].forEach((value, index) => expect(predictions[index]).toBeCloseTo(value, 4));
    const counts = await first.counts.readAsync();
    expect(new DataView(counts.buffer, counts.byteOffset).getUint32(4, true)).toBe(2);
    expectImmutableGrid(first.grid);
    const target = pack.mock.lastCall?.[2];
    expect(target).toBeInstanceOf(Float32Array);
    pack.mockClear();
    const unchangedEncoder = device.createCommandEncoder();
    const unchanged = session.encode(unchangedEncoder, {
      ...frame,
      settings: {
        searchRadius: 3,
        neighborCount: 0,
        minimumNeighborCount: 1,
        power: 2,
        taper: 'none'
      }
    });
    device.submit(unchangedEncoder.finish());
    expect(pack).not.toHaveBeenCalled();
    expect(first.isCurrent()).toBe(false);
    expect(unchanged.isCurrent()).toBe(true);
    expect(() => session.run({...frame, values: first.values})).toThrow('alias');
    expect(unchanged.isCurrent()).toBe(false);
    mask.write(new Uint32Array([0, 1]));
    const encoder = device.createCommandEncoder();
    const second = session.encode(encoder, {...frame, settings: {searchRadius: 1.1}});
    device.submit(encoder.finish());
    expect(second.values).toBe(first.values);
    expect(second.counts).toBe(first.counts);
    expect(second.revision).toBe(unchanged.revision + 1);
    expect(pack).toHaveBeenCalledOnce();
    expect(pack.mock.lastCall?.[2]).toBe(target);
    expect(Array.from(await readFixture(second.values))).toEqual([12, Number.NaN, 12, 12]);
    const rebound = session.run({...frame, values: alternate, settings: {searchRadius: 1.1}});
    expect(rebound.grid).toBe(first.grid);
    expect(rebound.isCurrent()).toBe(true);
    expect(Array.from(await readFixture(rebound.values))).toEqual([30, Number.NaN, 30, 30]);
    const release = second.retain();
    session.destroy();
    expect(rebound.isCurrent()).toBe(false);
    expect(second.values.destroyed).toBe(false);
    const destroyOutput = second.values.destroy.bind(second.values);
    const brokenDestroy = vi.spyOn(second.values, 'destroy').mockImplementation(() => {
      destroyOutput();
      throw new Error('prediction cleanup failed');
    });
    try {
      expect(release).toThrow('cleanup failed');
      expect(release).not.toThrow();
      expect(brokenDestroy).toHaveBeenCalledOnce();
    } finally {
      brokenDestroy.mockRestore();
    }
    expect(second.values.destroyed).toBe(true);
    expect(second.counts.destroyed).toBe(true);
    expect(values.destroyed).toBe(false);
    expect(() => session.run(frame)).toThrow('unavailable');
  } finally {
    pack.mockRestore();
    session.destroy();
    positions.destroy();
    values.destroy();
    alternate.destroy();
    mask.destroy();
  }
}, 60000);

it('geographic IDW wraps the index and filters candidates in meters', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Interpolation requires WebGPU');
  const session = await createIDWSession(device, {
    sampleCount: 2,
    width: 1,
    height: 1,
    geographic: true,
    bounds: [179.5, -0.25, 180, 0.25],
    indexBounds: [-180, -1, 180, 1],
    indexGridSize: [8, 1],
    maximumNeighborCount: 2
  });
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const positions = device.createBuffer({usage, data: new Float32Array([-179.75, 0, 178.75, 0])});
  const values = device.createBuffer({usage, data: new Float32Array([19, 3])});
  try {
    // At the equator the wrapped point is about 56 km away and the other point is 111 km away.
    const result = session.run({
      positions,
      values,
      settings: {searchRadius: 70000, neighborCount: 2}
    });
    expect((await readFixture(result.values))[0]).toBeCloseTo(19, 4);
  } finally {
    session.destroy();
    positions.destroy();
    values.destroy();
  }
}, 60000);

it('ordinary kriging reproduces observations, interpolates symmetric neighbors and reports variance', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Interpolation requires WebGPU');
  const session = await createKrigingSession(device, {
    sampleCount: 4,
    width: 3,
    height: 1,
    bounds: [0, 0, 3, 1],
    indexBounds: [0, -1, 3, 2],
    maximumNeighborCount: 4,
    diagnostics: true
  });
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const positions = device.createBuffer({
    usage,
    data: new Float32Array([0.5, 0.5, 2.5, 0.5, 1.5, 1.5, 1.5, -0.5])
  });
  const values = device.createBuffer({usage, data: new Float32Array([2, 4, 8, 10])});
  const settings = {
    searchRadius: 5,
    variogram: {model: 'exponential', range: 2, sill: 1, nugget: 0}
  } as const;
  const pack = vi.mocked(getGPUKrigingParameterValues);
  pack.mockClear();
  try {
    const result = session.run({positions, values, settings});
    const predictions = await readFixture(result.values);
    [2, 6, 4].forEach((value, index) => expect(predictions[index]).toBeCloseTo(value, 4));
    const variance = await readFixture(result.variance);
    expect(variance[0]).toBe(0);
    expect(variance[1]).toBeGreaterThan(0);
    expect(variance[2]).toBe(0);
    expectImmutableGrid(result.grid);
    expect(result.status).toBeDefined();
    const {invalidCount, unresolvedCount} = result.status!;
    expect(await readCount(invalidCount)).toBe(0);
    expect(await readCount(unresolvedCount)).toBe(0);
    const target = pack.mock.lastCall?.[2];
    expect(target).toBeInstanceOf(Float32Array);
    pack.mockClear();
    const variogram: KrigingInput['settings']['variogram'] = {...settings.variogram};
    session.run({
      positions,
      values,
      settings: {searchRadius: 5, neighborCount: 4, minimumNeighborCount: 3, variogram}
    });
    expect(pack).not.toHaveBeenCalled();
    variogram.range = -1;
    expect(() => session.run({positions, values, settings: {...settings, variogram}})).toThrow(
      'range'
    );
    expect(() =>
      session.run({positions, values, settings: {...settings, neighborCount: 5}})
    ).toThrow('neighborCount');
    const second = session.run({positions, values, settings: {...settings, searchRadius: 0.5}});
    expect(pack.mock.lastCall?.[2]).toBe(target);
    expect(second.variance).toBe(result.variance);
    expect((await readFixture(second.values))[1]).toBeNaN();
    expect((await readFixture(second.variance))[1]).toBeNaN();
    expect(second.status?.invalidCount).toBe(invalidCount);
    expect(second.status?.unresolvedCount).toBe(unresolvedCount);
    expect(await readCount(invalidCount)).toBe(1);
    expect(await readCount(unresolvedCount)).toBe(0);
    values.destroy();
    expect(() =>
      session.run({positions, values, settings: {...settings, searchRadius: 0.5}})
    ).toThrow('live');
    expect(second.isCurrent()).toBe(false);
  } finally {
    session.destroy();
    positions.destroy();
    values.destroy();
  }
}, 60000);
