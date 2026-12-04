// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUFocalStatistics} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-focal-statistics';
import {getGPUFocalStatisticsParameterValues} from '../../../src/gpu-spatial-analysis/spatial-interpolation/spatial-interpolation-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {FOCAL_OVERFLOW_CASES, getExactFocalMoments} from './focal-overflow-oracle';

it('publishes the exact replay sum and independently rounded mean for one clipped focal row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 11;
  const radius = 5;
  const center = 5;
  const noDataValue = -9999;
  const values = new Float32Array(width);
  const validity = new Uint32Array(width).fill(1);
  validity[width - 1] = 0;
  const valuesBuffer = createInputBuffer(device, values);
  const validityBuffer = createInputBuffer(device, validity);
  const sumBuffer = createOutputBuffer(device, width);
  const meanBuffer = createOutputBuffer(device, width);
  const deviationBuffer = createOutputBuffer(device, width);
  const countBuffer = createOutputBuffer(device, width);
  const parameters = new GPUParameterBuffer(device, {
    id: 'focal-overflow-parameters',
    format: 'float32',
    length: 4
  });
  const graph = new GPUCommandGraph(device);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPUFocalStatistics({
        grid: makeGPURasterMetadata({width, height: 1}),
        values: importGraphBuffer(graph, 'values', valuesBuffer, 'float32', width),
        validity: importGraphBuffer(graph, 'validity', validityBuffer, 'uint32', width),
        noDataValue,
        maximumRadius: radius,
        parameters: parameters.importToGraph(graph),
        output: {
          sum: importGraphBuffer(graph, 'sum', sumBuffer, 'float32', width),
          mean: importGraphBuffer(graph, 'mean', meanBuffer, 'float32', width),
          standardDeviation: importGraphBuffer(
            graph,
            'deviation',
            deviationBuffer,
            'float32',
            width
          ),
          counts: importGraphBuffer(graph, 'count', countBuffer, 'uint32', width)
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    const runFrame = (frame: readonly number[]) => {
      values.fill(noDataValue);
      values.set(frame);
      // This finite term would dominate the residual if the replay ignored validity.
      values[width - 1] = -(2 ** 127);
      valuesBuffer.write(values);
      submitGraph(device, compiledGraph);
    };

    parameters.write(getGPUFocalStatisticsParameterValues({radius}));
    for (const fixture of FOCAL_OVERFLOW_CASES) {
      const expected = getExactFocalMoments(Float32Array.from(fixture.values));
      runFrame(fixture.values);
      expect((await readUint32(countBuffer))[center], fixture.label).toBe(expected.count);
      expect((await readUint32(sumBuffer))[center], fixture.label).toBe(expected.sumWord);
      expect((await readUint32(meanBuffer))[center], fixture.label).toBe(expected.meanWord);
    }
    // The last replay fixture is two equal negative values with an unrepresentable sum.
    expect((await readUint32(deviationBuffer))[center]).toBe(0);

    const large = 2 ** 127;
    runFrame([large, large, -large, -large]);
    expect((await readUint32(countBuffer))[center]).toBe(4);
    expect((await readUint32(sumBuffer))[center]).toBe(0);
    expect((await readUint32(meanBuffer))[center]).toBe(0);
    // The exact deviation is 2^127. The scaled divide and square root use WGSL float32.
    expect(Math.abs((await readUint32(deviationBuffer))[center] - 0x7f000000)).toBeLessThanOrEqual(
      3
    );

    parameters.write(getGPUFocalStatisticsParameterValues({radius, propagateCenterNoData: true}));
    runFrame([-(2 ** 127), -(2 ** 127)]);
    expect((await readUint32(countBuffer))[center]).toBe(2);
    for (const buffer of [sumBuffer, meanBuffer, deviationBuffer]) {
      expect((await readUint32(buffer))[center] & 0x7fffffff).toBeGreaterThan(0x7f800000);
    }

    parameters.write(getGPUFocalStatisticsParameterValues({radius}));
    // The finite, ordinary left fold loses 1 at 2^24 before cancellation.
    runFrame([2 ** 24, 1, -(2 ** 24)]);
    expect((await readUint32(countBuffer))[center]).toBe(3);
    expect((await readUint32(sumBuffer))[center]).toBe(0);
    expect((await readUint32(meanBuffer))[center]).toBe(0);
  } finally {
    compiled?.destroy();
    parameters.destroy();
    for (const buffer of [
      countBuffer,
      deviationBuffer,
      meanBuffer,
      sumBuffer,
      validityBuffer,
      valuesBuffer
    ]) {
      buffer.destroy();
    }
  }
});
