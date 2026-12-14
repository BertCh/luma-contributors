// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {runResidentColumns} from '../src/workspace/processing/gpu/resident-columns';
import {readFloat32Buffer} from '../src/workspace/processing/gpu/pack';
import {createLayer} from '../src/workspace/session';

function getInput(device: Device, rows: number[]) {
  const layer = createLayer(
    {
      name: 'Stations',
      features: [null, 1, 1 + Number.EPSILON, -4, 1, 1000].map((value, index) => ({
        type: 'Feature' as const,
        geometry: {type: 'Point' as const, coordinates: [index, 0]},
        properties: {value}
      }))
    },
    'stations'
  );
  return {
    device,
    layer,
    layers: [layer],
    kind: layer.kind,
    values: {field: 'value'},
    rows,
    signal: new AbortController().signal
  };
}

test('rank feeds population z-scores in one submission with no intermediate mapping', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident columns require WebGPU.');
  const input = getInput(device, [4, 0, 2, 1, 3]);
  const submit = vi.spyOn(device, 'submit');
  const createBuffer = device.createBuffer.bind(device);
  const buffers: Buffer[] = [];
  vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    buffers.push(buffer);
    vi.spyOn(buffer, 'readAsync').mockRejectedValue(new Error('Unexpected readback.'));
    return buffer;
  });
  let result: Awaited<ReturnType<typeof runResidentColumns>> | undefined;
  try {
    try {
      result = await runResidentColumns(input, ['rank', 'standardize']);
      expect(submit).toHaveBeenCalledTimes(1);
      for (const buffer of buffers) expect(buffer.readAsync).not.toHaveBeenCalled();
    } finally {
      vi.restoreAllMocks();
    }
    const [ranks, scores] = result.outputs;
    expect(ranks).not.toBe(scores);
    for (const output of result.outputs) {
      expect(output.byteLength).toBe(input.rows.length * 4);
      expect(output.usage & Buffer.STORAGE).toBeTruthy();
      expect(output.usage & Buffer.VERTEX).toBeTruthy();
      expect(output.destroyed).toBe(false);
    }
    const standardized = await readFloat32Buffer(scores, input.signal);
    const expected = Math.sqrt(2);
    for (const [index, value] of [0, NaN, expected, 0, -expected].entries()) {
      if (Number.isNaN(value)) expect(standardized[index]).toBeNaN();
      else expect(standardized[index]).toBeCloseTo(value, 5);
    }
    expect([...(await readFloat32Buffer(ranks, input.signal))]).toEqual([2.5, NaN, 4, 2.5, 1]);
  } finally {
    result?.destroy();
    result?.destroy();
  }
  expect(result.outputs.every(output => output.destroyed)).toBe(true);
  expect(device.isLost).toBe(false);
}, 60000);

test('single-stage columns keep ties and missing rows and reject undefined transformations', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident columns require WebGPU.');
  const tied = getInput(device, [1, 0, 4]);
  const rank = await runResidentColumns(tied, ['rank']);
  try {
    expect([...(await readFloat32Buffer(rank.outputs[0], tied.signal))]).toEqual([1.5, NaN, 1.5]);
  } finally {
    rank.destroy();
  }
  const varied = getInput(device, [1, 0, 2]);
  const scores = await runResidentColumns(varied, ['standardize']);
  try {
    expect([...(await readFloat32Buffer(scores.outputs[0], varied.signal))]).toEqual([-1, NaN, 1]);
  } finally {
    scores.destroy();
  }
  const submit = vi.spyOn(device, 'submit');
  try {
    await expect(runResidentColumns(tied, [])).rejects.toThrow(/Choose rank/);
    await expect(runResidentColumns(tied, ['standardize', 'rank'])).rejects.toThrow(/Choose rank/);
    await expect(runResidentColumns(tied, ['rank', 'rank'])).rejects.toThrow(/Choose rank/);
    await expect(runResidentColumns(tied, ['standardize'])).rejects.toThrow(/different values/);
    await expect(runResidentColumns(tied, ['rank', 'standardize'])).rejects.toThrow(
      /different values/
    );
    await expect(runResidentColumns({...tied, rows: [0]}, ['rank'])).rejects.toThrow(/finite/);
    await expect(runResidentColumns({...tied, rows: []}, ['rank'])).rejects.toThrow(/at least one/);
    await expect(runResidentColumns({...tied, rows: [10]}, ['rank'])).rejects.toThrow(/indices/);
    expect(submit).not.toHaveBeenCalled();
  } finally {
    submit.mockRestore();
  }
}, 60000);

test('cancellation before submission releases both resident result columns', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident columns require WebGPU.');
  const input = getInput(device, [2, 3, 4]);
  const allocate = vi.spyOn(device, 'createBuffer');
  const submit = vi.spyOn(device, 'submit');
  try {
    const controller = new AbortController();
    const run = {...input, signal: controller.signal};
    const pending = runResidentColumns(run, ['rank', 'standardize']);
    controller.abort();
    await expect(pending).rejects.toMatchObject({name: 'AbortError'});
    const outputs = allocate.mock.results.filter(({value}) =>
      value?.id.startsWith('moran-column-')
    );
    expect(outputs).toHaveLength(2);
    for (const allocation of outputs) expect(allocation.value.destroyed).toBe(true);
    allocate.mockClear();
    await expect(runResidentColumns(run, ['rank'])).rejects.toMatchObject({name: 'AbortError'});
    expect(allocate).not.toHaveBeenCalled();
    expect(submit).not.toHaveBeenCalled();
    expect(device.isLost).toBe(false);
  } finally {
    vi.restoreAllMocks();
  }
}, 60000);
