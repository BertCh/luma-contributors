// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUCommandGraphNodeProducer} from '@luma.gl/graph/api';
import {expect} from 'vitest';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../src/raster-analysis/raster-grid';
import type {
  RasterCellOutput,
  RasterCellProps
} from '../../src/raster-analysis/raster-grid/raster-cell-kernel';
import {createRasterTimeSeriesHarness} from './raster-time-series/raster-time-series-test-utils';
import {requireTestDevice} from '../utils/require-test-device';

export async function checkRasterCell<Input extends string, Output extends string>(
  Contributor: new (
    props: RasterCellProps<Input, RasterCellOutput<Output>>
  ) => GPUCommandGraphNodeProducer,
  samples: Record<Input, readonly number[]>,
  expected: Record<Output, readonly number[]>,
  tolerance = 1e-4
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const results = Object.keys(expected) as Output[];
    const width = expected[results[0]].length;
    const grid = makeGPURasterMetadata({width, height: 1});
    const input = Object.fromEntries(
      (Object.keys(samples) as Input[]).map(name => [
        name,
        makeGPURasterBand(harness.floats(samples[name]), grid, {id: name})
      ])
    ) as RasterCellProps<Input, unknown>['input'];
    const output = {
      ...Object.fromEntries(results.map(name => [name, harness.output(name, 'float32', width)])),
      validity: harness.output('validity', 'uint32', width)
    } as RasterCellOutput<Output>;
    const actual = await harness.run(new Contributor({grid, input, output}));
    for (const name of results) {
      expect(actual['validity'], name).toEqual(
        expected[name].map(value => Number(Number.isFinite(value)))
      );
      expected[name].forEach((value, cell) => {
        const label = `${Contributor.name} ${name}[${cell}]`;
        if (Number.isNaN(value)) expect(actual[name][cell], label).toBeNaN();
        else expect(Math.abs(actual[name][cell] - value), label).toBeLessThanOrEqual(tolerance);
      });
    }
  } finally {
    harness.destroy();
  }
}
