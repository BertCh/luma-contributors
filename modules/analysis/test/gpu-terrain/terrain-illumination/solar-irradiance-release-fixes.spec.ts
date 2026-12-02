// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUSolarIrradianceParameterValues,
  GPUSolarIrradiance
} from '../../../src/gpu-terrain/terrain-illumination/gpu-solar-irradiance';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {readUint32} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createTerrainReviewFixture} from '../terrain-processing/terrain-review-fixture';

it('F9 publishes identical hours and insolation words across solar chunk sizes and replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createTerrainReviewFixture(device);
  const horizon = fixture.input('float32', new Float32Array(4));
  const grid = makeGPURasterMetadata({width: 1, height: 1});
  const rows = new Float32Array(12 * 4);
  for (let sample = 0; sample < 12; sample++) {
    rows.set([0, 90, 1 / 12, 1], sample * 4);
  }
  const sunTable = fixture.input('float32', rows);
  const parameters = fixture.input(
    'float32',
    getGPUSolarIrradianceParameterValues({sampleCount: 12})
  );
  const outputs = [12, 6, 1].map(samplesPerNode => {
    const sunHours = fixture.output('float32', 1);
    const insolation = fixture.output('float32', 1);
    fixture.graph.add(
      new GPUSolarIrradiance({
        id: `solar-${samplesPerNode}`,
        grid,
        directionCount: 4,
        horizon: horizon.view,
        sunTable: sunTable.view,
        sampleCapacity: 12,
        samplesPerNode,
        parameters: parameters.view,
        output: {sunHours: sunHours.view, insolation: insolation.view}
      })
    );
    return [sunHours.buffer, insolation.buffer];
  });
  const compiled = fixture.graph.compile();
  try {
    for (const sampleCount of [12, 5, 0]) {
      parameters.buffer.write(
        getGPUSolarIrradianceParameterValues({
          sampleCount,
          angularRadiusDegrees: 0,
          diffuseIrradiance: 1
        })
      );
      fixture.submit(compiled);
      const words = await Promise.all(
        outputs.map(buffers => Promise.all(buffers.map(buffer => readUint32(buffer, 1))))
      );
      expect(words[1]).toEqual(words[0]);
      expect(words[2]).toEqual(words[0]);
      const duration = Math.fround(1 / 12);
      let hours = 0;
      for (let sample = 0; sample < sampleCount; sample++) {
        hours = Math.fround(hours + duration);
      }
      expect(words[0][0]).toEqual(Array.from(new Uint32Array(new Float32Array([hours]).buffer)));
      if (sampleCount === 0) expect(words[0][1]).toEqual([0]);
    }
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});
