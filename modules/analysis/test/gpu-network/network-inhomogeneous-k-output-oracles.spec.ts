// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUNetworkInhomogeneousK} from '../../src/gpu-network/network-point-process/gpu-network-inhomogeneous-k';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {createOracleContext} from './adjacency-matrix/network-output-oracle-test-utils';

it('inhomogeneous network K publishes all three independently derived normalizers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // A single length-4 edge, one event at each end, intensities 1 and 2.
  // Sum inverse intensities=1+1/2=1.5; denominators are L=4, S=1.5, S²/L=0.5625.
  // Two ordered pairs contribute 1/(1*2) each at radius 4; numerator=1.
  for (const [normalization, denominator, expectedK] of [
    ['network-length', 4, 0.25],
    ['inverse-intensity', 1.5, 2 / 3],
    ['inverse-intensity-squared', 0.5625, 16 / 9]
  ] as const) {
    const context = createOracleContext(device);
    const {graph, input, output, read, write} = context;
    const result = {
      k: output('k', 'float32', 2),
      numerator: output('numerator', 'float32', 2),
      normalization: output('normalization', 'float32', 3),
      status: output('status', 'uint32', 2)
    };
    const capturedIntensity = input('intensity', 'float32', [1, 2]);
    let intensity = capturedIntensity;
    let intensityReads = 0;
    try {
      const contributor = new GPUNetworkInhomogeneousK({
        get intensity() {
          intensityReads++;
          return intensity;
        },
        eventNodeIds: input('events', 'uint32', [0, 1]),
        nodeCount: 2,
        nodeDistances: input('distances', 'float32', [0, 4, 4, 0]),
        edgeNodes: input('edges', 'uint32x2', [0, 1]),
        edgeLengths: input('lengths', 'float32', [4]),
        radii: input('radii', 'float32', [3, 4]),
        correction: 'none',
        normalization,
        output: result
      });
      // A live reread would use [2, 2] and publish a numerator of 1/2 instead of 1.
      intensity = input('replacement-intensity', 'float32', [2, 2]);
      graph.add(contributor);
      context.run();
      expect(await read(result.normalization)).toEqual([4, 1.5, denominator]);
      expect(await read(result.numerator)).toEqual([0, 1]);
      expect(intensityReads).toBe(1);
      expect(await read(result.status)).toEqual([0, 0]);
      const values = await read(result.k);
      expect(values[0]).toBe(0);
      expect(Number.isFinite(values[1])).toBe(true);
      // One float32 quotient, comfortably within two ulps.
      expect(values[1]).toBeCloseTo(expectedK, 6);
      // Replaying with [1, 4] in the captured buffer changes the two pair contributions to 1/4.
      write(capturedIntensity, [1, 4]);
      context.run();
      expect(await read(result.numerator)).toEqual([0, 0.5]);
      expect(await read(result.status)).toEqual([0, 0]);
      expect(intensityReads).toBe(1);
    } finally {
      context.destroy();
    }
  }
});
