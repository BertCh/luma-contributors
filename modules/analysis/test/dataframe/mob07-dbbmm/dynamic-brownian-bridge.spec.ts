// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {estimateDynamicBrownianMotionVariance} from '../../../src/gpu-spatial-analysis/trajectory-home-range/brownian-bridge-variance-estimation';
import {CPUBrownianBridgeUtilizationOperation} from '../../../src/gpu-spatial-analysis/trajectory-home-range/cpu-brownian-bridge-utilization-operation';
import {
  GPUBrownianBridgeUtilizationOperation,
  type BrownianBridgeUtilizationOperationProps
} from '../../../src/gpu-spatial-analysis/trajectory-home-range/gpu-brownian-bridge-utilization-operation';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {CHANGE_TRACK, getChangeTrackDensity} from './movement-oracle';

it('consumes the detected motion regimes in the utilization graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = {
    x: CHANGE_TRACK.x.slice(0, 9),
    y: CHANGE_TRACK.y.slice(0, 9),
    times: CHANGE_TRACK.times.slice(0, 9)
  };
  const fit = estimateDynamicBrownianMotionVariance(track, {windowSize: 9, margin: 3});
  expect(Array.from(fit.validity)).toEqual([0, 0, 1, 1, 1, 1, 0, 0]);
  const first = fit.validity.indexOf(1);
  const last = fit.validity.lastIndexOf(1) + 1;
  const times = Float32Array.from(track.times.slice(first, last + 1));
  const positions = Float32Array.from(
    track.x.slice(first, last + 1).flatMap((x, index) => [x, track.y[first + index]])
  );
  const motionVariances = new Float32Array(times.length);
  motionVariances.set(fit.motionVariances.subarray(first, last));
  const props: BrownianBridgeUtilizationOperationProps = {
    positions: 'positions',
    timestamps: 'times',
    trackOffsets: 'offsets',
    motionVariances: 'variances',
    locationErrors: 'errors',
    parameters: 'extent',
    rowCount: 5,
    gridSize: [3, 1],
    subStepCount: 1,
    tailPolicy: 'full',
    output: {density: 'density'}
  };
  for (const Operation of [
    GPUBrownianBridgeUtilizationOperation,
    CPUBrownianBridgeUtilizationOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs: {
        positions: {format: 'float32x2', values: positions},
        times: {format: 'float32', values: times},
        offsets: {format: 'uint32', values: Uint32Array.of(0, 5)},
        variances: {format: 'float32', values: motionVariances},
        errors: {format: 'float32', values: new Float32Array(5)},
        extent: {format: 'float32', values: Float32Array.of(0, -0.5, 3, 0.5)}
      },
      operations: [new Operation(props)],
      outputs: ['density']
    });
    expect(result['density']).toHaveLength(3);
    for (const center of [0.5, 1.5, 2.5]) {
      const density = result['density'][Math.floor(center)];
      expect(Number.isFinite(density)).toBe(true);
      expect(Math.abs(density - getChangeTrackDensity(center))).toBeLessThan(2e-6);
    }
  }
});
