// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPURasterZonalStatisticsParameterValues,
  GPURasterZonalStatistics
} from '../../../src/raster-analysis/raster-zonal-statistics/gpu-raster-zonal-statistics';
import {createParityGraph} from '../../oracles/parity-wp2-geodesic-harness';
import {readFloat32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it.each([
  'sorted',
  'atomic'
] as const)('retains both polar area weights and resets on replay (%s)', async sumOrder => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createParityGraph(device);
  const height = 8193;
  // The first/last row areas have a ratio near 1:16385. Their relative imbalance makes
  // the subtraction lose precision even though its rounded result is still positive.
  const grid = {
    width: 2,
    height,
    affine: [1, 0, 0, 0, -(2 ** -16), 90] as const,
    pixelInterpretation: 'area' as const
  };
  const zones = Array<number>(grid.width * height).fill(0xffffffff);
  zones[0] = zones[1] = zones[zones.length - 2] = 0;
  zones[2] = zones[3] = 1;
  const values = Array<number>(zones.length).fill(1);
  values[0] = 0;
  values[1] = -999;
  values[3] = 3;
  const zoneInput = rig.input('zones', zones, 'uint32');
  const variance = rig.output('variance', 2, 'float32');
  rig.graph.add(
    new GPURasterZonalStatistics({
      grid,
      sumOrder,
      cellSizeMode: 'geographic',
      zoneCapacity: 2,
      zones: zoneInput.view,
      values: {
        id: 'values',
        format: 'float32',
        storage: {kind: 'buffer', values: rig.input('values', values, 'float32').view},
        noDataValue: -999
      },
      parameters: rig.input(
        'parameters',
        Array.from(getGPURasterZonalStatisticsParameterValues(grid)),
        'float32'
      ).view,
      output: {sampleVariance: variance.view}
    })
  );
  const compiled = await rig.graph.compileAsync();
  try {
    submitGraph(device, compiled, undefined);
    // For two observations, reliability sample variance is half their squared difference.
    const first = await readFloat32(variance.buffer, 2);
    expect(first[0]).toBeCloseTo(0.5, 6);
    expect(first[1]).toBeCloseTo(2, 6);

    // The next encoding has only a singleton and an ordinary zone. The previous pair work
    // must neither publish a stale divisor nor change the ordinary zone's output word.
    zones[zones.length - 2] = 0xffffffff;
    zoneInput.buffer.write(Uint32Array.from(zones));
    submitGraph(device, compiled, undefined);
    const second = await readFloat32(variance.buffer, 2);
    expect(second[0]).toBeNaN();
    expect(second[1]).toBe(first[1]);
  } finally {
    compiled.destroy();
    rig.destroy();
  }
});
