// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  describeGPUCommandGraph,
  GPUComputationRecorder
} from '@luma-contributors/analysis/computation-record';
import {requireTestDevice, submitGraph} from '@luma-contributors/analysis/testing';
import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test} from 'vitest';
import {summarizeRecordedBuildingBlocks} from '../../../../website/src/components/meta/pages/building-blocks/recorded-usage';
import {ExecutionFacts} from '../../../../website/src/components/meta/pages/recorded-execution/execution-facts';
import {extractRecordedExecution} from '../../../../website/src/components/meta/pages/recorded-execution/index';
import {makeRecordedExecutionOracle, RECORDED_SHADER} from './recorded-execution-oracle';

test('browser command inspection preserves shader downloads and distinguishes absent timings', async () => {
  const execution = extractRecordedExecution(makeRecordedExecutionOracle());
  const container = document.createElement('div');
  document.body.append(container);
  const root = createRoot(container);
  try {
    flushSync(() => root.render(createElement(ExecutionFacts, {execution})));
    const picker = container.querySelector('select')!;
    const selectCommand = (index: number) => {
      flushSync(() => {
        picker.selectedIndex = index;
        picker.dispatchEvent(new Event('change', {bubbles: true}));
      });
    };
    const timingValues = () =>
      Array.from(container.querySelectorAll('dd'), item => item.textContent);

    expect(timingValues()).toEqual(['0 ms', '125 ns', '1000 ns', '0.012345678901 ms']);
    expect(container.querySelector('pre code')?.textContent).toBe(RECORDED_SHADER);
    const download = container.querySelector<HTMLAnchorElement>('a[download]')!;
    const response = await fetch(download.href);
    expect(response.ok).toBe(true);
    expect(new Uint8Array(await response.arrayBuffer())).toEqual(
      new TextEncoder().encode(RECORDED_SHADER)
    );

    selectCommand(1);
    expect(container.textContent).toContain('WGSL source not recorded for this command.');
    expect(container.querySelector('pre')).toBeNull();
    expect(timingValues()).toEqual(Array(4).fill('Not recorded'));

    selectCommand(2);
    expect(container.textContent).toContain('Entry point main');
    expect(timingValues()).toEqual(['Not recorded', '1001 ns', '3142 ns', '0 ms']);

    const passOption = picker.querySelector<HTMLOptionElement>(
      'optgroup[label="passes (encoded)"] option'
    )!;
    expect(passOption.textContent).toBe('second-total');
    selectCommand(passOption.index);
    expect(timingValues()).toEqual(['Not recorded', 'Not recorded', 'Not recorded', '88 ms']);
  } finally {
    flushSync(() => root.unmount());
    container.remove();
  }
});

test('two annotated published reductions execute and count as four compiled kernels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'explanation-reductions'});
  const recorder = new GPUComputationRecorder();
  const storageUsage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;
  const input = device.createBuffer({data: Uint32Array.of(8, 2, 3), usage: storageUsage});
  const outputs = [
    device.createBuffer({byteLength: 4, usage: storageUsage}),
    device.createBuffer({byteLength: 4, usage: storageUsage})
  ];
  function importView(id: string, buffer: Buffer) {
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format: 'uint32', length: buffer.byteLength / 4});
  }

  try {
    const inputView = importView('values', input);
    const operations = ['sum', 'min'] as const;
    operations.forEach((operation, index) => {
      const reduction = new GPUReduction({
        id: operation === 'sum' ? 'total' : 'smallest',
        input: inputView,
        output: importView(operation, outputs[index]),
        operation
      });
      for (const node of reduction.getCommandNodes(graph)) {
        recorder.addNode(graph, node, {op: 'GPUReduction'});
      }
    });
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const values = await Promise.all(outputs.map(buffer => buffer.readAsync(0, 4)));
      expect(
        values.map(bytes => new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true))
      ).toEqual([13, 2]);
      const {graph: recordedGraph, sources} = describeGPUCommandGraph(compiled, {recorder});
      const record = {
        runId: 'untimed-reductions',
        graphs: [recordedGraph],
        refs: {formulas: [], sources}
      };
      const usage = summarizeRecordedBuildingBlocks([record]);
      // Three rows fit one reduction level and one finalization node per operation.
      expect(usage.uses.reduction).toEqual({kernelCount: 4, recordCount: 1, unknownRecordCount: 0});
      const commands = extractRecordedExecution(record).graphs[0].nodes;
      expect(commands.map(node => node.id).sort()).toEqual([
        'smallest-finalize',
        'smallest-level-0',
        'total-finalize',
        'total-level-0'
      ]);
      expect(commands.every(node => node.timing === undefined)).toBe(true);
    } finally {
      compiled.destroy();
    }
  } finally {
    input.destroy();
    outputs.forEach(buffer => buffer.destroy());
  }
});
