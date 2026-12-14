// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {executePipeline, preparePipeline} from '../src/workspace/processing/pipeline';
import {getResultEngine, processingTools} from '../src/workspace/processing/registry';
import {readWorkflow, retainWorkflowResults} from '../src/workspace/processing/workflow-model';

test('engine choice survives serialization and changes invalidate consumers', async () => {
  const layer = createLayer(
    {
      name: 'Readings',
      features: [9, 3, 5].map((value, row) => ({
        type: 'Feature',
        properties: {value},
        geometry: {type: 'Point', coordinates: [row, 0]}
      }))
    },
    'readings'
  );
  const input = {layer, layers: [layer], rows: [0, 1, 2], kind: layer.kind};
  const rank = processingTools.find(tool => tool.id === 'rank')!;
  const direct = await rank.run({
    ...input,
    signal: new AbortController().signal,
    values: {field: 'value'}
  });
  expect(getResultEngine(direct)).toBe('CPU');
  expect(rank.engines?.CPU?.contributors).toBeUndefined();
  const model = preparePipeline(input, [
    {toolId: 'rank', engine: 'CPU', values: {field: 'value'}},
    {toolId: 'extract'}
  ]);
  const results = await executePipeline(input, model, new AbortController().signal, () => {});
  expect(getResultEngine(results.get('step-1')?.layer)).toBe('CPU');
  const next = readWorkflow(JSON.stringify(model), processingTools);
  expect(next.steps[0].engine).toBe('CPU');
  next.steps[0].engine = 'WebGPU';
  expect(retainWorkflowResults(model, next, results, processingTools).size).toBe(0);
  const cpuOnly = processingTools.map(tool =>
    tool.id === 'extract'
      ? {...tool, engine: 'CPU' as const, engines: {CPU: tool.engines?.CPU}}
      : tool
  );
  next.steps[1].engine = 'WebGPU';
  expect(() => readWorkflow(JSON.stringify(next), cpuOnly)).toThrow(/no WebGPU engine/);
  expect(() =>
    readWorkflow(JSON.stringify(model).replace('"CPU"', '"unknown"'), processingTools)
  ).toThrow();
});
