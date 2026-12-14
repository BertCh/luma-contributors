// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPURasterForestFragmentation} from '../../../src/raster-analysis/landscape-windows/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {measureRasterCase, type BenchmarkCase} from '../remote-sensing/raster-performance-harness';

function forestCase(radius: number): BenchmarkCase {
  const width = 1024;
  const length = width * width;
  const grid = makeGPURasterMetadata({width, height: width});
  return {
    name: `forest-fragmentation-radius-${radius}`,
    shape: {width, height: width, radius},
    updateKind: 'invert the forest checkerboard',
    construct(scope) {
      const labels = Uint32Array.from(
        {length},
        (_, index) => (index + Math.floor(index / width)) % 2
      );
      const inverted = labels.map(value => 1 - value);
      const forest = makeGPURasterBand(scope.input('forest', labels, 'uint32', inverted), grid);
      scope.graph.add(
        new GPURasterForestFragmentation({
          grid,
          radius,
          input: {forest},
          output: {
            forestDensity: scope.output('density', length, 'float32'),
            forestConnectivity: scope.output('connectivity', length, 'float32'),
            fragmentationClass: scope.output('category', length, 'uint32'),
            validity: scope.output('validity', length, 'uint32')
          }
        })
      );
      return {
        reference: () => ({}),
        validate({density, connectivity, category, validity}, updated) {
          const current = updated ? inverted : labels;
          let mismatches = 0;
          for (let index = 0; index < length; index++) {
            if (!current[index]) {
              if (
                validity[index] !== 0 ||
                category[index] !== 0xffffffff ||
                !Number.isNaN(density[index]) ||
                !Number.isNaN(connectivity[index])
              )
                mismatches++;
              continue;
            }
            // No two forest cells share a side. Odd-area clips have one extra
            // cell of the color at the top left, even when that color is background.
            const column = index % width;
            const row = Math.floor(index / width);
            const left = Math.max(0, column - radius);
            const top = Math.max(0, row - radius);
            const area =
              (Math.min(width, column + radius + 1) - left) *
              (Math.min(width, row + radius + 1) - top);
            const count = Math.floor(area / 2) + (area % 2) * current[top * width + left];
            if (
              validity[index] !== 1 ||
              category[index] !== 2 ||
              connectivity[index] !== 0 ||
              !(Math.abs(density[index] - count / area) <= 1e-6)
            )
              mismatches++;
          }
          expect(mismatches).toBe(0);
        }
      };
    }
  };
}

it('measures forest windows at both radius limits on the same megapixel map', {
  timeout: 60000
}, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const radius of [1, 8]) {
    const result = await measureRasterCase(device, forestCase(radius));
    expect(result.graphNodes).toBe(1);
    expect(result.memory.graphPhysicalTransientBytes).toBe(0);
    console.log(
      JSON.stringify({
        adapter: device.info,
        workload: result.workload,
        shape: result.shape,
        graphNodes: result.graphNodes,
        memory: result.memory,
        warmMilliseconds: result.phases.repeatedWallClockMilliseconds
      })
    );
  }
});
