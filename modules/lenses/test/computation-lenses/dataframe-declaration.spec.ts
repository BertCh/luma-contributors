// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {Buffer} from '@luma.gl/core';
import {createTransientView} from '@luma.gl/graph/api';
import {createFillNode} from '@luma-contributors/analysis/analysis-core';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {run as runTimeWindow} from '../../src/computation-lenses/scenarios/gpu-dataframe/time-window-filter.run';
import {runExample as declareTimeWindow} from '../../src/computation-lenses/scenarios/gpu-dataframe/time-window-filter.example';
import {
  capturePairStatisticsViews,
  createDataFrameLensGraph,
  preparePairStatisticsViews,
  runDataFrameContributorLens,
  runDataFrameLensRecord
} from '../../src/computation-lenses/scenarios/gpu-dataframe/dataframe-lens-support';

test('time window snapshots keep only the live source IDs without rounding the boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const start = 151 * 86_400;
  const end = 243 * 86_400;
  for (const {timestamp, expected} of [
    {timestamp: [start - 0.25, end, end + 0.25, start, null, start + 1], expected: [1, 3, 5]},
    {timestamp: [start - 0.25, end + 0.25], expected: []},
    {timestamp: [end, start], expected: [0, 1]}
  ]) {
    const result = await runTimeWindow(device, {
      datasetResolver: dataset => ({
        ...dataset,
        rowCount: timestamp.length,
        columns: {...dataset.columns, timestamp}
      })
    });
    const captures = result.captures!.snapshots;
    const values = (name: string) => captures.find(capture => capture.name === name)!.values;
    expect(Array.from(values('count'))).toEqual([expected.length]);
    expect(Array.from(values('outputMask'))).toEqual(
      timestamp.map((_, row) => Number(expected.includes(row)))
    );
    const rows = values('rows');
    expect(Array.from(rows)).toEqual(expected);
    expect(rows).toBeInstanceOf(Uint32Array);
    expect((rows as Uint32Array).buffer.byteLength).toBe(expected.length * 4);
    if (timestamp.includes(null)) expect(values('timestamps')[4]).toBeNaN();
  }
});

test('failed time window declaration releases timestamp and parameter buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = createDataFrameLensGraph<undefined>(device, 'failed-time-window');
  const createBuffer = vi.spyOn(device, 'createBuffer');
  const failure = new Error('graph declaration failed');
  vi.spyOn(graph, 'add').mockImplementationOnce(() => {
    throw failure;
  });
  try {
    await expect(
      declareTimeWindow(device, {
        graph,
        observations: {timestamp: Float64Array.of(1, 2)}
      })
    ).rejects.toBe(failure);
    const owned = createBuffer.mock.results.map(result => result.value as Buffer);
    expect(owned.map(buffer => buffer.id)).toEqual(['timestamps', 'time-window', 'timestampsLow']);
    expect(owned.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    createBuffer.mockRestore();
  }
});

test.each([
  'contributor',
  'pair-record',
  'capture-wrapper'
] as const)('%s retains real GPU readback after declaration is separated from execution', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenarioId = 'gpu-dataframe.declaration-fixture';
  const graph = createDataFrameLensGraph<undefined>(device, scenarioId);
  const values = createTransientView(
    graph,
    'values',
    'float32',
    3,
    Buffer.STORAGE | Buffer.COPY_SRC
  );
  graph.add(
    createFillNode(graph, {id: 'fill', operation: 'Fill', view: values, type: 'f32', value: '7.0'})
  );
  const specs = {values: {view: values, role: 'output' as const, keySpace: 'row'}};
  const keySpaces = [{id: 'row', label: 'row', size: 3, indexSpace: '1d' as const}];
  const captures =
    mode === 'capture-wrapper'
      ? (await capturePairStatisticsViews(device, graph, `${scenarioId}-compiled`, specs)).captures
      : (
          await (mode === 'contributor'
            ? runDataFrameContributorLens(device, {
                scenarioId,
                graph,
                element: 'GPUClassBreaks',
                specs,
                keySpaces,
                datumKeySpace: 'row',
                choices: [],
                datasetVersion: 'fixture'
              })
            : runDataFrameLensRecord({
                scenarioId,
                device,
                keySpaces,
                choices: [],
                prepared: preparePairStatisticsViews(device, graph, `${scenarioId}-compiled`, specs)
              }))
        ).captures!.snapshots;
  expect(captures.map(capture => capture.name)).toEqual(['values']);
  expect(Array.from(captures[0].values)).toEqual([7, 7, 7]);
  expect(captures[0].provenance).toBe('gpu-readback');
});

test('derived capture names are checked against actual GPU-derived captures', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenarioId = 'gpu-dataframe.derived-fixture';
  const graph = createDataFrameLensGraph<undefined>(device, scenarioId);
  const values = createTransientView(
    graph,
    'values',
    'float32',
    1,
    Buffer.STORAGE | Buffer.COPY_SRC
  );
  graph.add(
    createFillNode(graph, {id: 'fill', operation: 'Fill', view: values, type: 'f32', value: '7.0'})
  );
  await expect(
    runDataFrameContributorLens(device, {
      scenarioId,
      graph,
      element: 'GPUClassBreaks',
      specs: {values: {view: values, role: 'output', keySpace: 'row'}},
      keySpaces: [{id: 'row', label: 'row', size: 1, indexSpace: '1d'}],
      datumKeySpace: 'row',
      choices: [],
      datasetVersion: 'fixture',
      deriveCaptures: captures => captures.map(capture => ({...capture, name: 'renamed'})),
      derivedCaptureNames: ['wrong-name']
    })
  ).rejects.toThrow(/derivedCaptureNames must equal/);
});
