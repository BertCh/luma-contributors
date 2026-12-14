// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createElement, StrictMode, useLayoutEffect} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {Analysis} from '../src/core/analysis';
import {useResidentTool, type ResidentToolSnapshot} from '../src/workspace/use-resident-tool';
import {
  bindResidentMapColumn,
  runResidentTool,
  type ResidentMapColumn
} from '../src/workspace/resident-result';
import {createLayer, loadLayers, saveLayers} from '../src/workspace/session';
import {runMapOperation} from '../src/workspace/map-execution';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {provideSharedDevice} from '../src/workspace/processing/gpu/device';
import {preparePipeline} from '../src/workspace/processing/pipeline';
import {runWorkflow} from '../src/workspace/processing/workflow-model';
import {getResultEngine, processingTools, runTool} from '../src/workspace/processing/registry';

function makeSource() {
  const layer = createLayer(
    {
      name: 'Track',
      features: [3, 8, null, 3, 5].map((score, index) => ({
        type: 'Feature',
        properties: {score},
        geometry: {type: 'Point', coordinates: [index, 0]}
      }))
    },
    'track'
  );
  return {layer, layers: [layer], kind: layer.kind, rows: [4, 2, 3, 0, 1]};
}

test('resident tools expose the actual output buffer and read only requested rows before publishing', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU required');
  const source = makeSource();
  const input = {...source, device, signal: new AbortController().signal, values: {field: 'score'}};
  const tool = processingTools.find(item => item.id === 'rank')!;
  await expect(runResidentTool(tool, {...input, engine: 'CPU'})).rejects.toThrow(/WebGPU/);
  const result = await runResidentTool(tool, input);
  const read = vi.spyOn(result.values, 'readAsync');
  const release = result.retain();
  try {
    expect(result.overlay.resident?.buffer).toBe(result.values);
    expect(result.overlay.features[0]).toBe(source.layer.features[4]);
    source.rows.reverse();
    await expect(result.readRows(1, 2)).resolves.toEqual([
      {row: 2, value: null},
      {row: 3, value: 1.5}
    ]);
    expect(read).toHaveBeenCalledExactlyOnceWith(4, 8);
    await expect(result.readRows(-1, 2)).rejects.toThrow(RangeError);
    await expect(result.readRows(4, 2)).rejects.toThrow(RangeError);
    await expect(result.readRows(0, 1, AbortSignal.abort())).rejects.toMatchObject({
      name: 'AbortError'
    });
    await expect(result.readRows(5, 0)).resolves.toEqual([]);
    expect(read).toHaveBeenCalledOnce();
    const dataset = await result.materialize();
    expect(getResultEngine(dataset)).toBe('WebGPU');
    expect(dataset.features.map(feature => feature.properties[result.field])).toEqual([
      3,
      null,
      1.5,
      1.5,
      4
    ]);
    expect(read).toHaveBeenLastCalledWith(0, 20);
    result.destroy();
    expect(result.values.destroyed).toBe(false);
  } finally {
    result.destroy();
    release();
    release();
    read.mockRestore();
  }
  expect(result.values.destroyed).toBe(true);
  await expect(result.materialize()).rejects.toThrow(/no longer available/);
}, 60000);

test('a borrowed domain column survives owner retirement until the pending table read resolves', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU required');
  const {layer} = makeSource();
  const values = device.createBuffer({
    usage: Buffer.STORAGE | Buffer.COPY_SRC,
    data: Float32Array.of(3, NaN, 6)
  });
  const release = vi.fn();
  const column = {
    field: 'Pressure',
    values,
    rows: [2, 4, 3],
    retain: () => release,
    scale: {domain: [0, 6], colors: ['#222222', '#eeeeee']} as const
  };
  try {
    expect(() => bindResidentMapColumn(layer, {...column, field: 'score'})).toThrow(/new field/);
    expect(() => bindResidentMapColumn(layer, {...column, rows: [2]})).toThrow(/one GPU result/);
    expect(release).toHaveBeenCalledOnce();
    const result = bindResidentMapColumn(layer, column);
    const pending = result.readRows(1, 2);
    result.destroy();
    expect(release).toHaveBeenCalledOnce();
    await expect(pending).resolves.toEqual([
      {row: 4, value: null},
      {row: 3, value: 6}
    ]);
    expect(release).toHaveBeenCalledTimes(2);
    expect(values.destroyed).toBe(false);
  } finally {
    values.destroy();
  }
}, 60000);

test('a resident binding rejects stale reads and reopens with inherited and output precision', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU required');
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 2,
      height: 1,
      spacing: [1, 1],
      firstCenter: [0.5, 0.5],
      float32Cells: {mixed: [0]}
    })
  };
  const layer = createLayer(
    {
      name: 'Cells',
      summary: [grid, {label: 'float32Fields', value: '["score"]'}],
      features: [0, 1].map(row => ({
        type: 'Feature',
        geometry: gridPolygon([0, 0, 2, 1], 2, 1, row),
        properties: {score: Math.fround(0.1), mixed: Math.fround(0.7)}
      }))
    },
    'cells'
  );
  const values = device.createBuffer({
    usage: Buffer.STORAGE | Buffer.COPY_SRC,
    data: Float32Array.of(0.7, 0.1)
  });
  let generation = 1;
  const column: ResidentMapColumn = {
    field: 'Pressure',
    values,
    rows: [0, 1],
    retain: () => () => {},
    isCurrent() {
      return generation === 1 && this.values === values;
    },
    scale: {domain: [0, 1], colors: ['black', 'white']}
  };
  expect(() => bindResidentMapColumn(layer, {...column, rows: [0, 0, 1]})).toThrow(
    /distinct source rows/
  );
  const result = bindResidentMapColumn(layer, column);
  try {
    const published = await result.materialize();
    const [reopened] = loadLayers(saveLayers([createLayer(published, 'pressure')]));
    expect(reopened.summary).toContainEqual({
      label: 'float32Fields',
      value: '["score","Pressure"]'
    });
    expect(reopened.summary).toContainEqual(grid);
    const matching = await runMapOperation(
      reopened,
      {
        type: 'filter',
        field: 'Pressure',
        operator: 'atLeast',
        value: 0.7
      },
      undefined,
      {engine: 'CPU'}
    );
    expect(matching.features).toEqual([reopened.features[0]]);
    const inherited = await runMapOperation(
      reopened,
      {type: 'filter', field: 'mixed', operator: 'atLeast', value: 0.7},
      undefined,
      {engine: 'CPU'}
    );
    expect(inherited.features).toEqual(reopened.features);
    const tool = processingTools.find(item => item.id === 'rank')!;
    const ranks = await runResidentTool(tool, {
      layer,
      rows: [1, 0],
      layers: [layer],
      kind: layer.kind,
      signal: new AbortController().signal,
      values: {field: 'score'},
      device
    });
    try {
      const materialized = await ranks.materialize();
      expect(materialized.summary).toContainEqual(grid);
      const filtered = await runMapOperation(
        createLayer(materialized, 'ranks'),
        {
          type: 'filter',
          field: 'mixed',
          operator: 'atLeast',
          value: 0.7
        },
        undefined,
        {engine: 'CPU'}
      );
      expect(filtered.features).toEqual(materialized.features);
    } finally {
      ranks.destroy();
    }
    const pending = result.readRows(0, 1);
    generation = 2;
    column.rows = [1, 0];
    column.isCurrent = () => generation === 2;
    const newer = bindResidentMapColumn(layer, column);
    try {
      await expect(pending).rejects.toThrow(/no longer available/);
      await expect(newer.readRows(0, 1)).resolves.toEqual([{row: 1, value: Math.fround(0.7)}]);
      expect(result.isCurrent()).toBe(false);
      await expect(result.materialize()).rejects.toThrow(/no longer available/);
      expect(values.destroyed).toBe(false);
    } finally {
      newer.destroy();
    }
  } finally {
    result.destroy();
    values.destroy();
  }
}, 60000);

test('resident tools pass loan withdrawal into execution and retire published reads', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU required');
  const source = makeSource();
  const input = {...source, signal: new AbortController().signal, values: {field: 'score'}};
  const tool = processingTools.find(item => item.id === 'rank')!;
  const implementation = tool.engines!.WebGPU!;
  const original = implementation.resident!;
  const withdraw = provideSharedDevice(device);
  const result = await runResidentTool(tool, input);
  let finishRead!: (bytes: Uint8Array<ArrayBuffer>) => void;
  const read = vi.spyOn(result.values, 'readAsync').mockImplementationOnce(
    () =>
      new Promise(resolve => {
        finishRead = resolve;
      })
  );
  const lateRead = result.readRows(0, 1);
  withdraw();
  try {
    await expect(lateRead).rejects.toThrow(/withdrawn/);
    await expect(result.materialize()).rejects.toThrow(/withdrawn/);
    expect(result.isCurrent()).toBe(false);
    expect(device.isLost).toBe(false);
    result.destroy();
    expect(result.values.destroyed).toBe(false);
    finishRead(new Uint8Array(Float32Array.of(2).buffer));
    await vi.waitFor(() => expect(result.values.destroyed).toBe(true));
  } finally {
    finishRead(new Uint8Array());
    read.mockRestore();
    result.destroy();
  }

  const withdrawPending = provideSharedDevice(device);
  let outputBuffer: Buffer | undefined;
  let finishRun!: () => void;
  const stalled = new Promise<void>(resolve => {
    finishRun = resolve;
  });
  const run = vi.spyOn(implementation, 'resident').mockImplementationOnce(async settings => {
    const output = await original(settings);
    outputBuffer = output.buffer;
    await stalled;
    return output;
  });
  try {
    const result = runResidentTool(tool, input);
    await vi.waitFor(() => expect(outputBuffer).toBeDefined());
    withdrawPending();
    await expect(result).rejects.toThrow(/withdrawn/);
    expect(run.mock.calls[0][0].signal.aborted).toBe(true);
    expect(outputBuffer?.destroyed).toBe(false);
    finishRun();
    await vi.waitFor(() => expect(outputBuffer?.destroyed).toBe(true));
    expect(device.isLost).toBe(false);
  } finally {
    finishRun();
    withdrawPending();
    run.mockRestore();
  }
}, 60000);

test('the registered workflow shares a rank buffer only for the connected WebGPU consumer', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU required');
  const source = makeSource();
  const model = preparePipeline(source, [
    {toolId: 'rank', values: {field: 'score'}, engine: 'WebGPU'},
    {toolId: 'standardize', values: {field: 'Rank · score'}, engine: 'WebGPU'}
  ]);
  const submit = vi.spyOn(device, 'submit');
  const run = () =>
    runWorkflow(
      model,
      source,
      {
        processingTools,
        runTool: (tool, input) => runTool(tool, {...input, device})
      },
      {signal: new AbortController().signal}
    );
  try {
    const fused = await run();
    expect(submit).toHaveBeenCalledOnce();
    const output = fused.get('step-2')!.layer;
    expect(output.summary).toContainEqual({label: 'Input', value: 'GPU rank buffer'});
    model.steps[1].engine = 'CPU';
    const separate = (await run()).get('step-2')!.layer;
    expect(getResultEngine(separate)).toBe('CPU');
    for (const [index, feature] of output.features.entries()) {
      const value = feature.properties[output.style.field];
      const expected = separate.features[index].properties[output.style.field];
      if (expected === null) expect(value).toBeNull();
      else expect(value).toBeCloseTo(Number(expected), 5);
    }
  } finally {
    submit.mockRestore();
  }
}, 60000);

test('two committed React views share one tool column and release it after the final reader', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU required');
  const root = createRoot(document.createElement('div'));
  const input = makeSource();
  const tool = processingTools.find(item => item.id === 'rank')!;
  const run = vi.spyOn(tool.engines!.WebGPU!, 'resident');
  const results = new Map<string, ResidentToolSnapshot>();
  function View({name}: {name: string}) {
    const {result, error} = useResidentTool(
      tool,
      {...input, layers: [input.layer]},
      {field: 'score'}
    );
    useLayoutEffect(() => {
      if (result) results.set(name, result);
      return () => {
        results.delete(name);
      };
    }, [name, result]);
    if (error) throw error;
    return null;
  }
  function render(...names: string[]) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(
            Analysis,
            {device},
            ...names.map(name => createElement(View, {name, key: name}))
          )
        )
      )
    );
  }
  try {
    render('map', 'table');
    await vi.waitFor(() => expect(results.size).toBe(2), {timeout: 10000});
    const column = results.get('map')!;
    expect(column).toBe(results.get('table'));
    const read = vi.spyOn(column.values, 'readAsync');
    render('table');
    expect(results.get('table')).toBe(column);
    expect(run).toHaveBeenCalledOnce();
    expect(read).not.toHaveBeenCalled();
    const release = column.retain();
    try {
      render();
      await expect(column.readRows(0, 1)).resolves.toEqual([{row: 4, value: 3}]);
      expect(read).toHaveBeenCalledExactlyOnceWith(0, 4);
    } finally {
      release();
    }
    await vi.waitFor(() => expect(column.values.destroyed).toBe(true));
  } finally {
    root.unmount();
    run.mockRestore();
  }
}, 30000);
