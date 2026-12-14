// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPURasterPrecipitationPhase} from '../../../src/raster-analysis/hydroclimate/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {measureRasterCase, type BenchmarkCase} from '../remote-sensing/raster-performance-harness';

// Same logical observations in both cases. Sharing the same mask across the four input
// bands lets the calculation fit eight storage bindings. Distinct masks need another pass.
function phaseCase(shared: boolean): BenchmarkCase {
  const width = 1024;
  const length = width * width;
  const grid = makeGPURasterMetadata({width, height: width});
  return {
    name: shared ? 'precipitation-shared-mask' : 'precipitation-independent-masks',
    shape: {width, height: width, masks: shared ? 1 : 4},
    updateKind: 'move the temperature through the transition interval',
    construct(scope) {
      const flags = Uint32Array.from({length}, (_, index) => Number(index % 11 !== 0));
      const common = shared ? scope.input('common', flags, 'uint32') : undefined;
      const band = (name: string, value: number, updated?: number) =>
        makeGPURasterBand(
          scope.input(
            name,
            new Float32Array(length).fill(value),
            'float32',
            updated === undefined ? undefined : new Float32Array(length).fill(updated)
          ),
          grid,
          {id: name, validity: common ?? scope.input(`${name}-mask`, flags, 'uint32')}
        );
      scope.graph.add(
        new GPURasterPrecipitationPhase({
          grid,
          input: {
            precipitation: band('precipitation', 20),
            temperature: band('temperature', 0, 2),
            snowThreshold: band('snow-threshold', -1),
            rainThreshold: band('rain-threshold', 3)
          },
          output: {
            rainfall: scope.output('rainfall', length, 'float32'),
            snowfall: scope.output('snowfall', length, 'float32'),
            validity: scope.output('validity', length, 'uint32')
          }
        })
      );
      return {
        // Compare every output outside the timed section without allocating a second grid.
        reference: () => ({}),
        validate({rainfall, snowfall, validity}, updated) {
          const rain = updated ? 15 : 5;
          let mismatches = 0;
          for (let index = 0; index < length; index++) {
            const expected =
              flags[index] === 1
                ? rainfall[index] === rain && snowfall[index] === 20 - rain
                : Number.isNaN(rainfall[index]) && Number.isNaN(snowfall[index]);
            if (!expected || validity[index] !== flags[index]) mismatches++;
          }
          expect(mismatches).toBe(0);
        }
      };
    }
  };
}

it('measures resident mask handling on a megapixel precipitation tile', {
  timeout: 60000
}, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const shared of [true, false]) {
    const result = await measureRasterCase(device, phaseCase(shared));
    expect(result.graphNodes).toBe(shared ? 1 : 2);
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
