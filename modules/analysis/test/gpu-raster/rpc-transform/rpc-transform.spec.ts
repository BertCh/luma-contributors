// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUContributorOperation} from '../../../src/analysis-core/operations/gpu-contributor-operation';
import {
  getGPURPC00BParameterValues,
  GPURPC00BForward
} from '../../../src/raster-analysis/rpc-model/index';
import {
  CPURPCGeographicToPixelOperation,
  CPURPCPixelToGeographicOperation
} from '../../../src/raster-analysis/rpc-transform/index';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  AXIS_MODEL,
  CAMERA_MODEL,
  GDAL_PAIRS,
  geographicToPixelOracle,
  IMAGE_ORIGIN,
  INVERSE_OUTPUT,
  makeCoefficients,
  pixelToGeographicOracle
} from './rpc-transform-oracle';

function makeGPUForwardOperation(pointCount: number, lineSample: string, validity: string) {
  return new GPUContributorOperation({
    id: 'rpc-transform-test-gpu-forward',
    inputs: {positions: 'normalized', parameters: 'parameters'},
    outputs: {
      lineSample: {value: lineSample, format: 'float32x2', length: pointCount},
      validity: {value: validity, format: 'uint32', length: pointCount}
    },
    createContributor: getView =>
      new GPURPC00BForward({
        positions: getView('positions', 'float32x3'),
        parameters: getView('parameters', 'float32'),
        output: {
          lineSample: getView<'float32x2'>('lineSample'),
          validity: getView<'uint32'>('validity')
        }
      })
  });
}

it.each([
  'point',
  'area'
] as const)('compares both forward routes and GPU-to-CPU inversion in %s mode', async pixelInterpretation => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pointCount = 5;
  const camera = {model: CAMERA_MODEL, imageOrigin: IMAGE_ORIGIN, pixelInterpretation};
  const centerShift = pixelInterpretation === 'area' ? 0.5 : 0;
  const forwardValidity = 'cpu-validity';
  const gpuValidity = 'gpu-validity';
  const cpuPixels = 'cpu-line-sample';
  const gpuPixels = 'gpu-line-sample';
  const serializedParameters = getGPURPC00BParameterValues(CAMERA_MODEL, camera);
  const inverseStatusNames = Object.values(INVERSE_OUTPUT.status);
  const maximumReprojectionResidual = 1e-4;
  const result = await runOperationGraph(device, {
    inputs: {
      ground: {
        format: 'float32x3',
        values: Float32Array.from([...GDAL_PAIRS.flatMap(({ground}) => ground), NaN, 34, 640])
      },
      normalized: {
        format: 'float32x3',
        values: Float32Array.of(
          0,
          0,
          0,
          0.5,
          -0.25,
          0.5,
          -0.75,
          0.5,
          -0.25,
          0.5,
          -0.25,
          0,
          NaN,
          0,
          0
        )
      },
      ellipsoidalHeights: {format: 'float32', values: Float32Array.of(640, 704, 608, 640, 640)},
      parameters: {format: 'float32', values: serializedParameters}
    },
    operations: [
      new CPURPCGeographicToPixelOperation({
        ...camera,
        pointCount,
        ground: 'ground',
        output: {lineSample: cpuPixels, validity: forwardValidity}
      }),
      makeGPUForwardOperation(pointCount, gpuPixels, gpuValidity),
      new CPURPCPixelToGeographicOperation({
        ...camera,
        pointCount,
        lineSample: gpuPixels,
        ellipsoidalHeights: 'ellipsoidalHeights',
        maximumReprojectionResidual,
        output: INVERSE_OUTPUT
      })
    ],
    outputs: [
      gpuPixels,
      cpuPixels,
      gpuValidity,
      forwardValidity,
      INVERSE_OUTPUT.ground,
      INVERSE_OUTPUT.reprojectionResidual,
      INVERSE_OUTPUT.validity,
      ...inverseStatusNames
    ]
  });
  for (const name of [
    forwardValidity,
    gpuValidity,
    INVERSE_OUTPUT.validity,
    INVERSE_OUTPUT.status.converged
  ]) {
    expect(result[name]).toEqual(Uint32Array.of(1, 1, 1, 1, 0));
  }
  for (const name of [
    INVERSE_OUTPUT.status.singularJacobian,
    INVERSE_OUTPUT.status.stalled,
    INVERSE_OUTPUT.status.iterationLimitReached
  ]) {
    expect(result[name]).toEqual(new Uint32Array(pointCount));
  }
  expect(result[INVERSE_OUTPUT.status.iterationCount][0]).toBe(0);
  expect(result[INVERSE_OUTPUT.status.iterationCount][1]).toBeGreaterThan(1);
  expect(result[INVERSE_OUTPUT.status.iterationCount][4]).toBe(0);

  const grounds = result[INVERSE_OUTPUT.ground];
  const residuals = result[INVERSE_OUTPUT.reprojectionResidual];
  GDAL_PAIRS.forEach(({ground}, pointIndex) => {
    const expectedPixel = geographicToPixelOracle(ground);
    for (const name of [gpuPixels, cpuPixels]) {
      for (const axis of [0, 1]) {
        const actual = result[name][2 * pointIndex + axis];
        expect(Number.isFinite(actual)).toBe(true);
        expect(Math.abs(actual - (expectedPixel[axis] + centerShift))).toBeLessThan(5e-5);
      }
    }
    const pixel: [number, number] = [
      result[gpuPixels][2 * pointIndex] - centerShift,
      result[gpuPixels][2 * pointIndex + 1] - centerShift
    ];
    const expectedGround = pixelToGeographicOracle(pixel, ground[2]);
    const estimate: [number, number, number] = [
      grounds[3 * pointIndex],
      grounds[3 * pointIndex + 1],
      grounds[3 * pointIndex + 2]
    ];
    // True ground coordinates are exactly representable at float32 for these synthetic points.
    expect(estimate).toEqual(ground);
    expect(Math.abs(estimate[0] - expectedGround[0])).toBeLessThan(2e-7);
    expect(Math.abs(estimate[1] - expectedGround[1])).toBeLessThan(2e-7);
    const reprojection = geographicToPixelOracle(estimate);
    const expectedResidual = Math.hypot(reprojection[0] - pixel[0], reprojection[1] - pixel[1]);
    expect(Number.isFinite(residuals[pointIndex])).toBe(true);
    expect(residuals[pointIndex]).toBeLessThanOrEqual(maximumReprojectionResidual);
    expect(Math.abs(residuals[pointIndex] - expectedResidual)).toBeLessThan(1e-9);
  });
  expect(Array.from(grounds.slice(12))).toEqual([NaN, NaN, NaN]);
  expect(residuals[4]).toBeNaN();
  expect(Array.from(result[gpuPixels].slice(8))).toEqual([NaN, NaN]);
  expect(Array.from(result[cpuPixels].slice(8))).toEqual([NaN, NaN]);
});

it('distinguishes host and publication singularity from a regular point in one mixed batch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const offset = 2 ** -20;
  const pointCount = 3;
  // line = P, sample = L² + (2 * offset + H) * L. The seed L=0 projects to zero on all rows.
  // Rounding to longitude 120 sets L=-offset, so the published sample derivative is H.
  const model = {
    ...AXIS_MODEL,
    groundOffset: [120 + offset, 0, 0] as const,
    sampleNumerator: makeCoefficients({1: 2 * offset, 5: 1, 7: 1})
  };
  const {ground, reprojectionResidual, validity, status} = INVERSE_OUTPUT;
  const result = await runOperationGraph(device, {
    inputs: {
      normalized: {
        format: 'float32x3',
        values: Float32Array.of(0, 0, 0, 0, 0, 1, 0, 0, -2 * offset)
      },
      parameters: {format: 'float32', values: getGPURPC00BParameterValues(model)},
      ellipsoidalHeights: {format: 'float32', values: Float32Array.of(0, 1, -2 * offset)}
    },
    operations: [
      makeGPUForwardOperation(pointCount, 'image', 'gpu-validity'),
      new CPURPCPixelToGeographicOperation({
        model,
        pointCount,
        lineSample: 'image',
        ellipsoidalHeights: 'ellipsoidalHeights',
        output: INVERSE_OUTPUT
      })
    ],
    outputs: [
      'image',
      'gpu-validity',
      ground,
      reprojectionResidual,
      validity,
      ...Object.values(status)
    ]
  });
  expect(Array.from(result['image'], Math.abs)).toEqual(Array(2 * pointCount).fill(0));
  expect(result['gpu-validity']).toEqual(Uint32Array.of(1, 1, 1));
  expect(result[ground]).toEqual(Float32Array.of(120, 0, 0, 120, 0, 1, 120, 0, -2 * offset));
  expect(result[reprojectionResidual]).toEqual(
    Float32Array.of(offset ** 2, offset + offset ** 2, offset ** 2)
  );
  expect(result[validity]).toEqual(Uint32Array.of(1, 1, 1));
  expect(result[status.converged]).toEqual(Uint32Array.of(0, 1, 0));
  expect(result[status.singularJacobian]).toEqual(Uint32Array.of(1, 0, 1));
  for (const name of [status.iterationCount, status.iterationLimitReached, status.stalled]) {
    expect(result[name]).toEqual(new Uint32Array(pointCount));
  }
});

it('preserves budget exhaustion and marks a lost solution when rounded points land on a pole', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const offset = 2 ** -20;
  // sample = L/(1 + L). At the seed L=0 the two targets exhaust the budget and converge,
  // respectively. Both estimates round to longitude 120, where L=-1 is a pole.
  const model = {
    ...AXIS_MODEL,
    groundOffset: [120 + offset, 0, 0] as const,
    groundScale: [offset, 1, 1] as const,
    sampleDenominator: makeCoefficients({0: 1, 1: 1})
  };
  const {ground, reprojectionResidual, validity, status} = INVERSE_OUTPUT;
  const result = await runOperationGraph(device, {
    inputs: {
      image: {format: 'float32x2', values: Float32Array.of(0, 1, 0, 0)},
      ellipsoidalHeights: {format: 'float32', values: Float32Array.of(0, 0)}
    },
    operations: [
      new CPURPCPixelToGeographicOperation({
        model,
        pointCount: 2,
        maximumIterations: 0,
        lineSample: 'image',
        ellipsoidalHeights: 'ellipsoidalHeights',
        output: INVERSE_OUTPUT
      })
    ],
    outputs: [ground, reprojectionResidual, validity, ...Object.values(status)]
  });
  expect(result[ground]).toEqual(new Float32Array(6).fill(NaN));
  expect(result[reprojectionResidual]).toEqual(Float32Array.of(NaN, NaN));
  expect(result[status.iterationLimitReached]).toEqual(Uint32Array.of(1, 0));
  expect(result[status.stalled]).toEqual(Uint32Array.of(0, 1));
  for (const name of [validity, status.iterationCount, status.converged, status.singularJacobian]) {
    expect(result[name]).toEqual(new Uint32Array(2));
  }
});

it('publishes the usable seed and separate budget flag on a zero-update graph run', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {ground, reprojectionResidual, validity, status} = INVERSE_OUTPUT;
  const result = await runOperationGraph(device, {
    inputs: {
      image: {format: 'float32x2', values: Float32Array.of(3, 4, 0, 0)},
      ellipsoidalHeights: {format: 'float32', values: Float32Array.of(10, 20)}
    },
    operations: [
      new CPURPCPixelToGeographicOperation({
        model: AXIS_MODEL,
        pointCount: 2,
        maximumIterations: 0,
        lineSample: 'image',
        ellipsoidalHeights: 'ellipsoidalHeights',
        output: INVERSE_OUTPUT
      })
    ],
    outputs: [ground, reprojectionResidual, validity, ...Object.values(status)]
  });
  expect(result[ground]).toEqual(Float32Array.of(0, 0, 10, 0, 0, 20));
  expect(result[reprojectionResidual]).toEqual(Float32Array.of(5, 0));
  expect(result[validity]).toEqual(Uint32Array.of(1, 1));
  expect(result[status.converged]).toEqual(Uint32Array.of(0, 1));
  expect(result[status.iterationLimitReached]).toEqual(Uint32Array.of(1, 0));
  for (const name of [status.iterationCount, status.singularJacobian, status.stalled]) {
    expect(result[name]).toEqual(new Uint32Array(2));
  }
});
