// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  adaptCoupledSurfaceVelocitySource,
  type CoupledSurfaceVelocitySource
} from '../../src/physical-synthesis/index';
import {
  createSurfaceVelocitySource,
  SurfaceVelocityInjector3D
} from '../../src/wave-simulation/surface-velocity-injection-3d';

test('preserves captured samples and injects the hand-written piecewise linear motion', () => {
  const startTime = 0.025;
  const interval = 0.004;
  const capture: CoupledSurfaceVelocitySource = {
    sampleCount: 2,
    positions: Float32Array.of(0.25, 0, 0, 0, 0.25, 0),
    normals: Float32Array.of(1, 0, 0, 0, -1, 0),
    areas: Float32Array.of(0.0625, 0.125),
    startTime,
    frameRate: 1 / interval,
    frameCount: 3,
    normalVelocities: Float32Array.of(0.25, -0.125, 0.5, 0.375, -0.25, 0.125)
  };
  const reference = createSurfaceVelocitySource(capture, (time, target) => {
    const middle = startTime + interval;
    const end = startTime + 2 * interval;
    if (time < startTime || time > end) {
      target.fill(0);
    } else if (time < middle) {
      const elapsed = time - startTime;
      target[0] = 0.25 + (0.25 / interval) * elapsed;
      target[1] = -0.125 + (0.5 / interval) * elapsed;
    } else {
      const elapsed = time - middle;
      target[0] = 0.5 - (0.75 / interval) * elapsed;
      target[1] = 0.375 - (0.25 / interval) * elapsed;
    }
  });
  const source = adaptCoupledSurfaceVelocitySource(capture);
  expect(source.sampleCount).toBe(capture.sampleCount);
  expect(source.positions).toBe(capture.positions);
  expect(source.normals).toBe(capture.normals);
  expect(source.areas).toBe(capture.areas);
  const target = new Float32Array(capture.sampleCount);
  let maximumVelocityError = 0;
  for (let frameIndex = 0; frameIndex < capture.frameCount; frameIndex++) {
    source.computeNormalVelocities(startTime + frameIndex / capture.frameRate, target);
    for (let sampleIndex = 0; sampleIndex < target.length; sampleIndex++) {
      maximumVelocityError = Math.max(
        maximumVelocityError,
        Math.abs(
          target[sampleIndex] - capture.normalVelocities[frameIndex * target.length + sampleIndex]
        )
      );
    }
  }
  source.computeNormalVelocities(startTime + interval / 2, target);
  const midpoint = target.slice();
  source.computeNormalVelocities(startTime - interval, target);
  expect(target).toEqual(Float32Array.of(0, 0));
  source.computeNormalVelocities(startTime + 3 * interval, target);
  expect(target).toEqual(Float32Array.of(0, 0));

  const grid = {
    cellCountX: 5,
    cellCountY: 5,
    cellCountZ: 5,
    origin: [0, 0, 0] as const,
    cellSize: 0.25,
    waveSpeed: 100,
    timeStep: 0.000625
  };
  const adaptedInjector = new SurfaceVelocityInjector3D({grid, source});
  const referenceInjector = new SurfaceVelocityInjector3D({grid, source: reference});
  const adaptedTerms = new Float64Array(2);
  const referenceTerms = new Float64Array(2);
  let maximumPressureError = 0;
  for (let stepIndex = 32; stepIndex < 64; stepIndex++) {
    adaptedInjector.computeStepSources(stepIndex, adaptedTerms);
    referenceInjector.computeStepSources(stepIndex, referenceTerms);
    for (let sampleIndex = 0; sampleIndex < adaptedTerms.length; sampleIndex++) {
      maximumPressureError = Math.max(
        maximumPressureError,
        Math.abs(adaptedTerms[sampleIndex] - referenceTerms[sampleIndex])
      );
    }
  }
  console.log({maximumVelocityError, maximumPressureError});
  expect(maximumVelocityError).toBe(0);
  expect(midpoint).toEqual(Float32Array.of(0.375, 0.125));
  // The independent time callback fixes the signs, areas, and half-step timing of the input.
  expect(maximumPressureError).toBeLessThan(1e-12);
});
