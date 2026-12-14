// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {createWorkspaceState} from '../src/workspace/controller';
import {createMapBrush} from '../src/workspace/gpu-filter-brush';
import {createMapRangeSession} from '../src/workspace/gpu-filter';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {createLayer} from '../src/workspace/session';
import {provideSharedDevice} from '../src/workspace/processing/gpu/device';

test('brushing reuses resident source and result buffers and reads only requested compact IDs', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Range selection requires WebGPU.');
  const values = [1735689600001, NaN, 1735689600000, -0, -0.1, 0.1, 0.10000000000000002];
  const session = await createMapRangeSession(device, {
    values,
    rows: [8, 1, 3, 5, 100, 10, 7]
  });
  try {
    const initial = session.run({minimum: 1735689600001});
    const maskRead = vi.spyOn(initial.mask, 'readAsync');
    const rowRead = vi.spyOn(initial.rows, 'readAsync');
    expect(await initial.readRows()).toEqual(new Uint32Array([8]));
    expect(rowRead).toHaveBeenCalledWith(0, 4);
    const encoder = device.createCommandEncoder();
    const next = session.encode(encoder, {minimum: -0.1, maximum: 0.1});
    device.submit(encoder.finish());
    expect(initial.mask).toBe(next.mask);
    expect(initial.rows).toBe(next.rows);
    expect(initial.isCurrent()).toBe(false);
    await expect(initial.readRows()).rejects.toThrow(/changed/);
    expect(await next.readRows()).toEqual(new Uint32Array([5, 100, 10]));
    expect(maskRead).not.toHaveBeenCalled();
    const flags = await next.mask.readAsync();
    expect(Array.from(new Uint32Array(flags.buffer, flags.byteOffset, values.length))).toEqual([
      0, 0, 0, 1, 1, 1, 0
    ]);
    const empty = session.run({minimum: 0, maximum: 0, excludeMinimum: true});
    expect(await empty.readRows()).toEqual(new Uint32Array());
    expect(rowRead).toHaveBeenCalledTimes(2);
    await expect(empty.readRows(AbortSignal.abort())).rejects.toMatchObject({
      name: 'AbortError'
    });
    const release = empty.retain();
    session.destroy();
    expect(empty.mask.destroyed).toBe(false);
    release();
    expect(empty.mask.destroyed).toBe(true);
    await expect(createMapRangeSession(device, {values, secondaryValues: [1]})).rejects.toThrow(
      /secondary/
    );
  } finally {
    vi.restoreAllMocks();
    session.destroy();
  }
});

test('two independent float64 ranges and borrowed validity intersect before stable compaction', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Range selection requires WebGPU.');
  const start = 1735689600000;
  const original = [57, 19, 81, 23, 92, 43, 1, 7];
  const validity = device.createBuffer({
    usage: Buffer.STORAGE | Buffer.COPY_DST,
    data: new Uint32Array([1, 1, 0, 1, 1, 1, 1, 1])
  });
  try {
    const session = await createMapRangeSession(device, {
      values: new Float64Array([0.1, 0.10000000000000002, 1, NaN, 2, 3, 4, 5]),
      secondaryValues: new Float64Array([1, 1, 1, 1, 2, NaN, 0, 1].map(offset => start + offset)),
      rows: original,
      mask: validity
    });
    try {
      const primary = {minimum: 0.1, excludeMinimum: true};
      const first = session.run(primary);
      expect(await first.readRows()).toEqual(new Uint32Array([19, 92, 43, 1, 7]));
      const settings = {
        ...primary,
        secondary: {minimum: start, maximum: start + 2, excludeMinimum: true, excludeMaximum: true}
      };
      const encoder = device.createCommandEncoder();
      const filtered = session.encode(encoder, settings);
      device.submit(encoder.finish());
      expect(filtered.mask).toBe(first.mask);
      expect(await filtered.readRows()).toEqual(new Uint32Array([19, 7]));
      expect(await session.run({...primary, secondary: {}}).readRows()).toEqual(
        new Uint32Array([19, 92, 1, 7])
      );
      expect(await session.run(primary).readRows()).toEqual(new Uint32Array([19, 92, 43, 1, 7]));
      validity.write(new Uint32Array([1, 0, 1, 1, 1, 1, 1, 1]));
      expect(await session.run(settings).readRows()).toEqual(new Uint32Array([81, 7]));
      expect(() => session.run({secondary: {minimum: 2, maximum: 1}})).toThrow(/ordered/);
    } finally {
      session.destroy();
    }
    expect(validity.destroyed).toBe(false);
  } finally {
    validity.destroy();
  }
});

test('Atlas numeric filters preserve host comparison semantics and source order', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Range selection requires WebGPU.');
  const layer = createLayer(
    {
      name: 'Stations',
      features: [0.1, '0.10000000000000002', 'bad', '-2', null, '0.10'].map((reading, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [index, 0]},
        properties: {reading}
      }))
    },
    'sites'
  );
  const tool = processingTools.find(item => item.id === 'filter')!;
  for (const operator of ['above', 'below', 'atLeast', 'atMost']) {
    const input = {
      layer,
      layers: [layer],
      rows: [5, 4, 2, 1, 0, 3],
      kind: layer.kind,
      device,
      signal: new AbortController().signal,
      values: {operator, field: 'reading', value: '0.1'}
    };
    const expected = await runTool(tool, {...input, engine: 'CPU'});
    const actual = await runTool(tool, input);
    expect(actual.features).toEqual(expected.features);
    expect(actual.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  }
});

test('float32 range setup snapshots its unsigned row IDs and uses the precision of each column', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Map ranges require WebGPU.');
  const values = Float32Array.of(0.7, 0.1, 0.8);
  for (const invalid of [-1, 1.5, 2 ** 32]) {
    await expect(createMapRangeSession(device, {values, rows: [10, invalid, 30]})).rejects.toThrow(
      /unsigned 32-bit/
    );
  }
  const rows = [10, 20, 30];
  const opening = createMapRangeSession(device, {values, rows, secondaryValues: values});
  rows[0] = -1;
  const session = await opening;
  try {
    const selected = session.run({minimum: 0.7, maximum: 0.7, secondary: {maximum: 0.7}});
    expect(await selected.readRows()).toEqual(Uint32Array.of(10));
  } finally {
    session.destroy();
  }
}, 60000);

test('the real GPU numeric timeline and its withdrawn-loan fallback select the same row', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Map ranges require WebGPU.');
  const {present} = createWorkspaceState([
    {
      name: 'Numeric time',
      summary: [{label: 'float32Fields', value: '["time"]'}],
      features: Array.from({length: 65536}, (_, row) => ({
        type: 'Feature',
        properties: {time: row === 4 ? Math.fround(0.7) : row === 5 ? 0.7 : row},
        geometry: {type: 'Point', coordinates: [0, 0]}
      }))
    }
  ]);
  const withdraw = provideSharedDevice(device);
  const brush = createMapBrush();
  const submit = vi.spyOn(device, 'submit');
  const commit = vi.fn();
  const change = {timeField: 'time', time: [0.7, 0.7]} as const;
  try {
    brush.update(present.layers[0], present.filters, change, commit);
    await vi.waitFor(() => expect(commit).toHaveBeenCalledExactlyOnceWith(change, [4, 5]), {
      timeout: 20000
    });
    expect(submit).toHaveBeenCalled();
    const exact = {...change, timeExact: true};
    brush.update(present.layers[0], present.filters, exact, commit);
    await vi.waitFor(() => expect(commit).toHaveBeenLastCalledWith(exact, [5]));
    submit.mockClear();
    brush.update(present.layers[0], present.filters, exact, commit);
    withdraw();
    expect(commit).toHaveBeenCalledTimes(3);
    expect(commit).toHaveBeenLastCalledWith(exact, [5]);
    expect(submit).not.toHaveBeenCalled();
    expect(device.isLost).toBe(false);
  } finally {
    brush.destroy();
    withdraw();
    submit.mockRestore();
  }
}, 60000);
