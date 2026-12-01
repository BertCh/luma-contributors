// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraph, GPUUploadOperation} from '@luma.gl/graph/gpu-core';
import {GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {createCopyOperation} from './contributor-output-oracles-fixture';

it('generic lowering resolves each copy port to its literal graph value', async () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUGraph();
  const left = Uint32Array.of(7, 19, 31);
  const right = Uint32Array.of(3, 5, 11);
  for (const [output, data] of [
    ['leftInput', left],
    ['rightInput', right],
    ['poisonInput', Uint32Array.of(99, 99, 99)]
  ] as const) {
    graph.add(new GPUUploadOperation({output, format: 'uint32', data}));
  }
  const operation = createCopyOperation();
  graph.add(operation);
  let compiled: ReturnType<GPUGraph['compile']> | undefined;
  try {
    compiled = graph.compile(device, {outputs: ['firstResult', 'secondResult']});
    const results = await compiled.run({});
    for (const [name, expected] of [
      ['firstResult', left],
      ['secondResult', right]
    ] as const) {
      const vector = results[name];
      expect(vector).toBeInstanceOf(GPUVector);
      if (!(vector instanceof GPUVector)) throw new Error(`${name} must be a GPU vector`);
      try {
        const bytes = await vector.data[0].buffer.readAsync();
        expect(new Uint32Array(bytes.buffer, bytes.byteOffset, expected.length)).toEqual(expected);
      } finally {
        vector.destroy();
      }
    }
  } finally {
    compiled?.destroy();
    operation.destroy();
    device.destroy();
  }
});
