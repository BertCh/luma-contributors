// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUFiniteTimeLyapunovExponentParameterValues,
  GPUFiniteTimeLyapunovExponent
} from '../../../src/raster-analysis/lagrangian-diagnostics/gpu-finite-time-lyapunov-exponent';
import {GraphHarness} from '../../gpu-spatial-analysis/trajectory-staypoints/movement-spec-utils';
import {readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it.each([
  {xPower: 35, yPower: 0},
  {xPower: 127, yPower: 0},
  {xPower: -40, yPower: -41},
  {xPower: -80, yPower: -81}
])('publishes a valid FTLE for gradients 2^$xPower and 2^$yPower', async ({xPower, yPower}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = new GraphHarness(device, 'ftle-extreme-gradient');
  const gradientX = 2 ** xPower;
  const gradientY = 2 ** yPower;
  const positions = harness.input(
    'positions',
    Float32Array.of(0, 0, gradientX, 0, 0, gradientY, gradientX, gradientY),
    'float32x2',
    4
  );
  const parameters = harness.input(
    'parameters',
    getGPUFiniteTimeLyapunovExponentParameterValues({
      seedSpacingX: 1,
      seedSpacingY: 1,
      integrationTime: 1
    }),
    'float32',
    4
  );
  const ftle = harness.output('ftle', 'float32', 4);
  const validity = harness.output('validity', 'uint32', 4);
  harness.graph.add(
    new GPUFiniteTimeLyapunovExponent({
      positions,
      seedWidth: 2,
      seedHeight: 2,
      parameters,
      output: {ftle: ftle.view, validity: validity.view}
    })
  );
  await harness.run(async () => {
    const [exponents, flags] = await Promise.all([
      readFloat32(ftle.buffer, 4),
      readUint32(validity.buffer, 4)
    ]);
    expect(Array.from(flags)).toEqual([1, 1, 1, 1]);
    for (const exponent of exponents) {
      expect(exponent).toBeCloseTo(xPower * Math.LN2, 4);
    }
  });
});
