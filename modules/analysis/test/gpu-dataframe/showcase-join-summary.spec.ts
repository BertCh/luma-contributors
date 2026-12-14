// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUData, GPUTable, GPUVector} from '@luma.gl/graph/api';
import {GPUDataFrame} from '@luma.gl/graph/gpu-dataframe';
import {expect, it} from 'vitest';
import {getJoinSummaryWord} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/dataframe/join-summary';
import {requireTestDevice} from '../utils/require-test-device';

function createKeyFrame(device: Device, values: number[]) {
  const buffer = device.createBuffer({
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST,
    data: Uint32Array.from(values)
  });
  const key = new GPUVector<'uint32'>({
    name: 'key',
    type: 'data',
    format: 'uint32',
    ownsData: true,
    data: [new GPUData({buffer, format: 'uint32', length: values.length, bufferOwnership: 'adopt'})]
  });
  return new GPUDataFrame<{key: 'uint32'}>({
    table: new GPUTable({vectors: {key}}),
    ownership: 'owned'
  });
}

it('showcase joins publish counts and flags for the summary reader', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const left = createKeyFrame(device, [1, 2, 2, 3]);
  const right = createKeyFrame(device, [1, 2]);
  try {
    for (const [method, expected] of [
      ['innerJoin', 3],
      ['leftJoin', 4],
      ['semiJoin', 3],
      ['antiJoin', 1]
    ] as const) {
      const plan = left.query()[method](right, {leftOn: 'key', rightOn: 'key'});
      const graph = plan.createGraph({device});
      const outputs = graph.getContribution('query', plan);
      const compiled = graph.compile();
      try {
        const words = [
          outputs.requiredCounts.data[0],
          outputs.selectedCounts.data[0],
          outputs.overflows.data[0],
          outputs.contractViolation
        ].map(getJoinSummaryWord);
        const encoder = device.createCommandEncoder();
        compiled.encode(encoder, {parameters: {}});
        device.submit(encoder.finish());
        const actual = await Promise.all(
          words.map(
            async ({buffer, size}) => new Uint32Array((await buffer.readAsync(0, size)).buffer)[0]
          )
        );
        expect(actual, method).toEqual([expected, expected, 0, 0]);
      } finally {
        compiled.destroy();
      }
    }
  } finally {
    left.destroy();
    right.destroy();
  }
});
