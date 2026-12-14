// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUMask} from '@luma.gl/graph/gpu-primitives';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {submitGraph} from './gpu-contributor-test-utils';
import {createOutputBuffer, readUint32} from './gpu-contributor-test-utils';
import {requireTestDevice} from './require-test-device';

it('GPUParameterBuffer updates contributor inputs between encodings without recompiling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);

  const graph = new GPUCommandGraph(device, {id: 'parameter-buffer'});
  const selection = new GPUParameterBuffer(device, {
    id: 'selection',
    format: 'uint32',
    length: 4,
    values: Uint32Array.from([1, 0, 1, 0])
  });
  const outputBuffer = createOutputBuffer(device, 4);
  const output = importGraphBuffer(graph, 'output', outputBuffer, 'uint32', 4);
  graph.add(
    new GPUMask({id: 'invert', inputs: [selection.importToGraph(graph)], output, operation: 'not'})
  );
  const compiled = graph.compile();

  submitGraph(device, compiled, undefined);
  expect(await readUint32(outputBuffer, 4)).toEqual([0, 1, 0, 1]);

  selection.write(Uint32Array.from([1, 1]), 2);
  submitGraph(device, compiled, undefined);
  expect(await readUint32(outputBuffer, 4), 'partial write at an element offset').toEqual([
    0, 1, 0, 0
  ]);

  compiled.destroy();
  selection.destroy();
  outputBuffer.destroy();
});
