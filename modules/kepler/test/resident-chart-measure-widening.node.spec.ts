// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {beforeAll, expect, test} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {backendRegistry} from '@luma.gl/graph/gpu-simple-graph';
import * as cpuBackend from '@luma.gl/graph/gpu-simple-graph-cpu';
import {widenResidentChartMeasure} from '../../../examples/deck/kepler-compute/src/resident-chart-measure-widening';
import {KeplerDatasetRegistry} from '../src/runtime/dataset-registry';

beforeAll(async () => {
  await backendRegistry.add('null', cpuBackend);
});

test.each([
  {format: 'sint32', values: [[-(2 ** 24), 4], [3]]},
  {format: 'uint32', values: [[2 ** 24, 4], [3]]}
] as const)('widens every $format measure chunk to exact Float32 values', async ({
  format,
  values
}) => {
  const device = new NullDevice({});
  const registry = new KeplerDatasetRegistry({memoryBudgetBytes: 1024});
  const vector =
    format === 'sint32'
      ? makeMeasureVector(
          device,
          format,
          values.map(chunk => Int32Array.from(chunk))
        )
      : makeMeasureVector(
          device,
          format,
          values.map(chunk => Uint32Array.from(chunk))
        );
  try {
    const widened = await widenResidentChartMeasure({session: {device, registry}, vector});
    try {
      expect(widened.vector.format).toBe('float32');
      expect(widened.vector.data.map(chunk => [chunk.format, chunk.length])).toEqual([
        ['float32', 2],
        ['float32', 1]
      ]);
      const result = await Promise.all(
        widened.vector.data.map(async chunk => {
          const bytes = await chunk.buffer.readAsync(chunk.byteOffset, chunk.length * 4);
          return Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, chunk.length));
        })
      );
      expect(result).toEqual(values);
      expect(registry.memoryUsage.reservedBytes.gpu).toBe(vector.length * 4);
    } finally {
      widened.destroy();
    }
    expect(registry.memoryUsage.reservedBytes.gpu).toBe(0);
  } finally {
    vector.destroy();
    device.destroy();
  }
});

function makeMeasureVector<Format extends 'sint32' | 'uint32'>(
  device: NullDevice,
  format: Format,
  values: readonly (Int32Array | Uint32Array)[]
): GPUVector<Format> {
  const data = values.map(
    chunk =>
      new GPUData<Format>({
        format,
        length: chunk.length,
        buffer: device.createBuffer({data: chunk, usage: Buffer.STORAGE | Buffer.COPY_SRC}),
        ownsBuffer: true
      })
  );
  return new GPUVector({type: 'data', name: 'measure', format, data, ownsData: true});
}
