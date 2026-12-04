// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCPUVector} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createRPC00BReference,
  type RPC00BModel
} from '../../../src/raster-analysis/rpc-model/index';
import {
  CPURPCGeographicToPixelOperation,
  CPURPCPixelToGeographicOperation,
  RPC00BTransform,
  type CPURPCGeographicToPixelOperationProps,
  type CPURPCPixelToGeographicOperationProps,
  type RPC00BTransformProps
} from '../../../src/raster-analysis/rpc-transform/index';
import {
  AXIS_MODEL,
  CAMERA_MODEL,
  GDAL_PAIRS,
  gdalCornerToTileCenter,
  geographicToPixelOracle,
  IMAGE_ORIGIN,
  INVERSE_OUTPUT,
  makeCoefficients,
  pixelToGeographicOracle
} from './rpc-transform-oracle';

function expectWithin(
  actual: readonly number[],
  expected: readonly number[],
  tolerance: number
): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    expect(Number.isFinite(actual[index])).toBe(true);
    expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(tolerance);
  });
}

it('matches GDAL and the closed-form rational camera in both directions at different heights', () => {
  const camera = new RPC00BTransform({
    model: CAMERA_MODEL,
    imageOrigin: IMAGE_ORIGIN,
    maximumReprojectionResidual: 1e-9
  });
  for (const {ground, corner, inverse} of GDAL_PAIRS) {
    const pixel = gdalCornerToTileCenter(corner);
    const height = ground[2];
    const forward = camera.geographicToPixel(ground);
    expect(forward.validity).toBe(1);
    expectWithin(forward.lineSample, pixel, 1e-10);
    expectWithin(forward.lineSample, geographicToPixelOracle(ground), 1e-10);

    const result = camera.pixelToGeographic(pixel, height);
    expect(result.validity).toBe(1);
    expect(result.status).toMatchObject({
      converged: 1,
      singularJacobian: 0,
      iterationLimitReached: 0,
      stalled: 0
    });
    expectWithin(result.ground, [...inverse, height], 1e-11);
    expectWithin(result.ground, pixelToGeographicOracle(pixel, height), 1e-11);
    const reprojection = geographicToPixelOracle(result.ground);
    const expectedResidual = Math.hypot(reprojection[0] - pixel[0], reprojection[1] - pixel[1]);
    expectWithin([result.reprojectionResidual], [expectedResidual], 1e-12);
    expect(result.reprojectionResidual).toBeLessThanOrEqual(1e-9);
  }
  const samePixel = gdalCornerToTileCenter(GDAL_PAIRS[1].corner);
  const otherHeight = GDAL_PAIRS[3].ground[2];
  const otherGround = camera.pixelToGeographic(samePixel, otherHeight);
  expect(otherGround.status.converged).toBe(1);
  expectWithin(otherGround.ground, pixelToGeographicOracle(samePixel, otherHeight), 1e-11);
  expect(Math.abs(otherGround.ground[0] - GDAL_PAIRS[1].ground[0])).toBeGreaterThan(0.01);
});

it('projects and inverts tile-relative GDAL corner coordinates in area mode', () => {
  const options = {imageOrigin: IMAGE_ORIGIN, pixelInterpretation: 'area'} as const;
  const camera = new RPC00BTransform({
    model: CAMERA_MODEL,
    ...options,
    maximumReprojectionResidual: 1e-9
  });
  const reference = createRPC00BReference(CAMERA_MODEL, options);
  for (const {ground, corner} of GDAL_PAIRS) {
    const lineSample = [corner[0] - IMAGE_ORIGIN[0], corner[1] - IMAGE_ORIGIN[1]] as const;
    const forward = camera.geographicToPixel(ground);
    expect(forward.validity).toBe(1);
    expectWithin(forward.lineSample, lineSample, 1e-10);
    expect(forward).toEqual(reference(ground));
    const inverse = camera.pixelToGeographic(lineSample, ground[2]);
    expect(inverse.status.converged).toBe(1);
    expectWithin(inverse.ground, ground, 1e-9);
  }
});

it('uses the camera longitude branch across the antimeridian', () => {
  const camera = new RPC00BTransform({model: {...AXIS_MODEL, groundOffset: [179.75, 0, 0]}});
  expect(camera.geographicToPixel([-179.75, -0.25, 12])).toEqual({
    lineSample: [-0.25, 0.5],
    validity: 1
  });
  const result = camera.pixelToGeographic([-0.25, 0.5], 12);
  expect(result.ground).toEqual([180.25, -0.25, 12]);
  expect(result.status).toEqual({
    iterationCount: 1,
    converged: 1,
    iterationLimitReached: 0,
    singularJacobian: 0,
    stalled: 0
  });
});

it('counts accepted updates, backtracks an overshoot, and checks the last allowed iterate', () => {
  // sample = L + L². At L = 0 the full Newton step for sample = 2 is 2, which
  // projects to 6. The half step goes to L = 1 and projects to the exact solution.
  const model = {...AXIS_MODEL, sampleNumerator: makeCoefficients({1: 1, 7: 1})};
  const camera = new RPC00BTransform({model, maximumIterations: 1});
  const result = camera.pixelToGeographic([0, 2], 8);
  expect(result).toEqual({
    ground: [1, 0, 8],
    validity: 1,
    reprojectionResidual: 0,
    status: {
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      singularJacobian: 0,
      stalled: 0
    }
  });

  const limited = new RPC00BTransform({model, maximumIterations: 0});
  expect(limited.pixelToGeographic([3, 4], 8)).toEqual({
    ground: [0, 0, 8],
    validity: 1,
    reprojectionResidual: 5,
    status: {
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      singularJacobian: 0,
      stalled: 0
    }
  });
  expect(limited.pixelToGeographic([0, 0], 8).status).toMatchObject({
    iterationCount: 0,
    converged: 1,
    iterationLimitReached: 0
  });
});

it('includes the denominator derivative in the latitude column of the Jacobian', () => {
  // line = P, sample = (1 + L) / (1 + P). The requested sample equals the
  // seed's sample, so the cross derivative is what moves L in the sole update.
  const camera = new RPC00BTransform({
    model: {
      ...AXIS_MODEL,
      sampleNumerator: makeCoefficients({0: 1, 1: 1}),
      sampleDenominator: makeCoefficients({0: 1, 2: 1})
    },
    maximumIterations: 1
  });
  const result = camera.pixelToGeographic([0.5, 1], 0);
  expectWithin(result.ground, [0.5, 0.5, 0], 1e-14);
  expect(result.status).toMatchObject({iterationCount: 1, converged: 1, iterationLimitReached: 0});
});

it('differentiates a mixed cubic term at the second Newton iterate', () => {
  // line = L + P, sample = L + L²P. From the seed, pixel [2, 1] gives [L, P] = [1, 1].
  // At [1, 1], the Newton equations are dL + dP = 0 and 3dL + dP = -1.
  // The next point is [1/2, 3/2], so the sample is 7/8 and the residual is 1/8.
  const camera = new RPC00BTransform({
    model: {
      ...AXIS_MODEL,
      lineNumerator: makeCoefficients({1: 1, 2: 1}),
      sampleNumerator: makeCoefficients({1: 1, 14: 1})
    },
    maximumIterations: 2,
    maximumReprojectionResidual: 0
  });
  const result = camera.pixelToGeographic([2, 1], 0);
  expectWithin(result.ground, [0.5, 1.5, 0], 1e-14);
  expectWithin([result.reprojectionResidual], [1 / 8], 1e-14);
  expect(result.status).toEqual({
    iterationCount: 2,
    converged: 0,
    iterationLimitReached: 1,
    singularJacobian: 0,
    stalled: 0
  });
});

it('distinguishes rank deficiency, stalled precision, and unavailable projection', () => {
  const singular = new RPC00BTransform({
    model: {
      ...AXIS_MODEL,
      lineNumerator: makeCoefficients({1: 1, 2: 1}),
      sampleNumerator: makeCoefficients({1: 1, 2: 1 + 1e-8})
    }
  });
  expect(singular.pixelToGeographic([0, 1], 9)).toEqual({
    ground: [0, 0, 9],
    validity: 1,
    reprojectionResidual: 1,
    status: {
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      singularJacobian: 1,
      stalled: 0
    }
  });
  expect(singular.pixelToGeographic([0, 0], 9).status.converged).toBe(0);

  const stalled = new RPC00BTransform({
    model: {...AXIS_MODEL, groundScale: [Number.MIN_VALUE, 1, 1]}
  });
  expect(stalled.pixelToGeographic([0, 0.25], 9)).toEqual({
    ground: [0, 0, 9],
    validity: 1,
    reprojectionResidual: 0.25,
    status: {
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      singularJacobian: 0,
      stalled: 1
    }
  });

  const pole = new RPC00BTransform({
    model: {...AXIS_MODEL, sampleDenominator: makeCoefficients({1: 1})}
  });
  const invalid = {
    ground: [NaN, NaN, NaN],
    validity: 0,
    reprojectionResidual: NaN,
    status: {
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      singularJacobian: 0,
      stalled: 0
    }
  };
  expect(pole.pixelToGeographic([1, 1], 9)).toEqual(invalid);
  const camera = new RPC00BTransform({model: AXIS_MODEL});
  expect(camera.pixelToGeographic([1, NaN], 9)).toEqual(invalid);
  expect(camera.pixelToGeographic([1, 1], Infinity)).toEqual(invalid);
  expect(camera.geographicToPixel([0, 0, NaN])).toEqual({lineSample: [NaN, NaN], validity: 0});
});

it('rejects relative denominator cancellation while accepting negative denominators', () => {
  const model = {...AXIS_MODEL, sampleDenominator: makeCoefficients({0: 1, 1: -1})};
  const camera = new RPC00BTransform({model});
  const nearPole = 1 - 2 ** -22;
  expect(camera.geographicToPixel([nearPole, 0, 0]).validity).toBe(0);
  expect(camera.geographicToPixel([2, 3, 0])).toEqual({lineSample: [3, -2], validity: 1});
  const zeroTolerance = new RPC00BTransform({model, denominatorTolerance: 0});
  expect(zeroTolerance.geographicToPixel([nearPole, 0, 0]).validity).toBe(1);
  expect(zeroTolerance.geographicToPixel([1, 0, 0]).validity).toBe(0);
});

it('reports invalidity when the unscaled binary64 RPC quotient overflows', () => {
  const tinyScale = 2 ** -1024;
  const camera = new RPC00BTransform({
    model: {
      ...AXIS_MODEL,
      imageScale: [1, tinyScale],
      sampleNumerator: makeCoefficients({0: 1}),
      sampleDenominator: makeCoefficients({0: tinyScale})
    }
  });
  // The scale and denominator cancel mathematically to give one pixel.
  expect(tinyScale / tinyScale).toBe(1);
  expect(1 / tinyScale).toBe(Infinity);
  expect(camera.geographicToPixel([0, 0, 0])).toEqual({lineSample: [NaN, NaN], validity: 0});
});

it('snapshots camera arrays and options and retains precision around large image offsets', () => {
  const sampleNumerator = makeCoefficients({0: 2 ** -44, 1: 1});
  const imageOrigin: [number, number] = [40000, 35000];
  const model: RPC00BModel = {...AXIS_MODEL, imageOffset: [40000, 35000], sampleNumerator};
  const settings = {model, imageOrigin, maximumIterations: 1, maximumReprojectionResidual: 0};
  const camera = new RPC00BTransform(settings);
  sampleNumerator[0] = 9;
  imageOrigin[1] = 0;
  settings.maximumIterations = 0;
  expect(camera.geographicToPixel([0, 0, 0]).lineSample).toEqual([0, 2 ** -44]);
  const inverse = camera.pixelToGeographic([2, 0.5 + 2 ** -44], 0);
  expect(inverse.ground).toEqual([0.5, 2, 0]);
  expect(inverse.status.converged).toBe(1);
});

it('validates finite model values, fixed camera convention, and inverse budgets under its ID', () => {
  const expectRefusal = (props: Partial<RPC00BTransformProps>, reason: RegExp) =>
    expect(() => new RPC00BTransform({id: 'camera-refusal', model: AXIS_MODEL, ...props})).toThrow(
      reason
    );
  expectRefusal(
    {maximumIterations: -1},
    /^camera-refusal maximumIterations must be an integer in \[0, 64\]/
  );
  expectRefusal(
    {maximumIterations: 65},
    /^camera-refusal maximumIterations must be an integer in \[0, 64\]/
  );
  expectRefusal(
    {maximumIterations: 1.5},
    /^camera-refusal maximumIterations must be an integer in \[0, 64\]/
  );
  expectRefusal(
    {maximumReprojectionResidual: Infinity},
    /^camera-refusal maximumReprojectionResidual must be finite and greater than or equal to zero pixels/
  );
  expectRefusal({imageOrigin: [0.5, 0]}, /^camera-refusal imageOrigin\[0\] must be a safe integer/);
  expectRefusal(
    {denominatorTolerance: 1},
    /^camera-refusal denominatorTolerance must be finite in \[0, 1\)/
  );
  expectRefusal(
    {spatialContext: {coordinateSpace: 'planar', metric: 'native'}},
    /^camera-refusal spatialContext does not support planar coordinates/
  );
  expectRefusal(
    {model: null as unknown as RPC00BModel},
    /^camera-refusal model must be an RPC00B model/
  );
  expectRefusal(
    {model: {...AXIS_MODEL, groundOffset: [NaN, 0, 0]}},
    /^camera-refusal groundOffset\[0\] must be finite/
  );
  expectRefusal(
    {model: {...AXIS_MODEL, groundScale: [0, 1, 1]}},
    /^camera-refusal groundScale\[0\] must be finite and greater than zero/
  );
  expectRefusal(
    {model: {...AXIS_MODEL, imageOffset: [0, NaN]}},
    /^camera-refusal imageOffset\[1\] must be finite/
  );
  expectRefusal(
    {model: {...AXIS_MODEL, imageScale: [1, 0]}},
    /^camera-refusal imageScale\[1\] must be finite and greater than zero/
  );
  expectRefusal(
    {model: {...AXIS_MODEL, lineNumerator: [1]}},
    /^camera-refusal lineNumerator must contain exactly 20 values/
  );
  expectRefusal(
    {model: {...AXIS_MODEL, lineDenominator: makeCoefficients({})}},
    /^camera-refusal lineDenominator must contain at least one nonzero coefficient/
  );
  expectRefusal(
    {model: {...AXIS_MODEL, sampleNumerator: makeCoefficients({3: Infinity})}},
    /^camera-refusal sampleNumerator\[3\] must be finite/
  );
  expectRefusal(
    {model: {...AXIS_MODEL, sampleDenominator: makeCoefficients({})}},
    /^camera-refusal sampleDenominator must contain at least one nonzero coefficient/
  );
});

it('refuses malformed graph declarations before output names can collide or disappear', () => {
  const forward = {
    pointCount: 1,
    model: AXIS_MODEL,
    ground: 'ground',
    output: {lineSample: 'pixel', validity: 'validity'}
  };
  const inverse = {
    pointCount: 1,
    model: AXIS_MODEL,
    lineSample: 'pixel',
    ellipsoidalHeights: 'ellipsoidalHeights',
    output: INVERSE_OUTPUT
  };
  expect(() => new CPURPCGeographicToPixelOperation({...forward, pointCount: -1})).toThrow(
    /^rpc-geographic-to-pixel pointCount must be an integer in \[0, 1048576\]/
  );
  expect(() => new CPURPCPixelToGeographicOperation({...inverse, pointCount: 1048577})).toThrow(
    /^rpc-pixel-to-geographic pointCount must be an integer in \[0, 1048576\]/
  );
  expect(
    () =>
      new CPURPCGeographicToPixelOperation({
        ...forward,
        output: {...forward.output, lineSample: 'ground'}
      })
  ).toThrow(/^rpc-geographic-to-pixel outputs.lineSample must name a graph value/);
  expect(
    () =>
      new CPURPCGeographicToPixelOperation({...forward, output: {...forward.output, validity: ''}})
  ).toThrow(/^rpc-geographic-to-pixel outputs.validity.value must be a non-empty graph value name/);
  expect(() => new CPURPCPixelToGeographicOperation({...inverse, ellipsoidalHeights: ''})).toThrow(
    /^rpc-pixel-to-geographic inputs.ellipsoidalHeights must be a non-empty graph value name/
  );
  expect(
    () => new CPURPCPixelToGeographicOperation({...inverse, ellipsoidalHeights: inverse.lineSample})
  ).toThrow(
    /^rpc-pixel-to-geographic inputs.lineSample and inputs.ellipsoidalHeights must name distinct graph values/
  );
  expect(
    () =>
      new CPURPCGeographicToPixelOperation({
        ...forward,
        output: undefined as unknown as CPURPCGeographicToPixelOperationProps['output']
      })
  ).toThrow(/^rpc-geographic-to-pixel output must supply lineSample and validity graph names/);
  expect(
    () =>
      new CPURPCPixelToGeographicOperation({
        ...inverse,
        output: undefined as unknown as CPURPCPixelToGeographicOperationProps['output']
      })
  ).toThrow(
    /^rpc-pixel-to-geographic output must supply ground, reprojectionResidual, validity and status graph names/
  );
  expect(
    () =>
      new CPURPCPixelToGeographicOperation({
        ...inverse,
        output: {
          ...INVERSE_OUTPUT,
          status: undefined as unknown as CPURPCPixelToGeographicOperationProps['output']['status']
        }
      })
  ).toThrow(/^rpc-pixel-to-geographic output.status must supply iterationCount,/);
  expect(
    () =>
      new CPURPCPixelToGeographicOperation({
        ...inverse,
        output: {
          ...INVERSE_OUTPUT,
          status: {...INVERSE_OUTPUT.status, singularJacobian: INVERSE_OUTPUT.status.converged}
        }
      })
  ).toThrow(/^rpc-pixel-to-geographic outputs.singularJacobian must name a graph value/);
  const unsupportedStatus = {...INVERSE_OUTPUT.status, complete: 'rpc-complete'};
  expect(
    () =>
      new CPURPCPixelToGeographicOperation({
        ...inverse,
        output: {...INVERSE_OUTPUT, status: unsupportedStatus}
      })
  ).toThrow(/^rpc-pixel-to-geographic output.status.complete has no writer; supported fields:/);
});

function makeRows(format: 'float32' | 'float32x2', ...values: number[]): GPUCPUVector {
  const rows = Float32Array.from(values);
  const length = rows.length / (format === 'float32' ? 1 : 2);
  return {format, length, chunks: [{length, values: rows}], pack: () => rows.slice()};
}

it('recomputes graph residual on the published float32 position and clears convergence after rounding', async () => {
  const operation = new CPURPCPixelToGeographicOperation({
    pointCount: 1,
    model: {...AXIS_MODEL, groundOffset: [-120, 34, 0]},
    lineSample: 'pixel',
    ellipsoidalHeights: 'ellipsoidalHeights',
    output: INVERSE_OUTPUT
  });
  const result = await operation.execute({
    inputs: {
      lineSample: makeRows('float32x2', 0, 2 ** -19),
      ellipsoidalHeights: makeRows('float32', 7)
    }
  });
  expect(result[INVERSE_OUTPUT.ground]).toEqual(new Float32Array([-120, 34, 7]));
  expect(result[INVERSE_OUTPUT.reprojectionResidual]).toEqual(new Float32Array([2 ** -19]));
  expect(result[INVERSE_OUTPUT.validity]).toEqual(new Uint32Array([1]));
  expect(result[INVERSE_OUTPUT.status.iterationCount]).toEqual(new Uint32Array([1]));
  expect(result[INVERSE_OUTPUT.status.converged]).toEqual(new Uint32Array([0]));
  expect(result[INVERSE_OUTPUT.status.stalled]).toEqual(new Uint32Array([1]));
  expect(result[INVERSE_OUTPUT.status.singularJacobian]).toEqual(new Uint32Array([0]));
  expect(result[INVERSE_OUTPUT.status.iterationLimitReached]).toEqual(new Uint32Array([0]));
  expect(() =>
    operation.execute({
      inputs: {lineSample: makeRows('float32x2', 0, 0), ellipsoidalHeights: makeRows('float32')}
    })
  ).toThrow(/^rpc-pixel-to-geographic ellipsoidalHeights must contain pointCount float32 rows/);
  expect(() =>
    operation.execute({
      inputs: {lineSample: makeRows('float32x2'), ellipsoidalHeights: makeRows('float32', 7)}
    })
  ).toThrow(/^rpc-pixel-to-geographic lineSample must contain pointCount float32x2 rows/);
});

it.each([
  'up',
  'down'
] as const)('requires the actual and stored residual to meet tolerance when float32 rounds %s', async direction => {
  const offset = 2 ** -20;
  const longitudeOffset = direction === 'up' ? 2 * offset : offset;
  const residual = Math.hypot(offset, longitudeOffset);
  const storedResidual = Math.fround(residual);
  const maximumReprojectionResidual = Math.min(residual, storedResidual);
  const operation = new CPURPCPixelToGeographicOperation({
    pointCount: 1,
    model: {...AXIS_MODEL, groundOffset: [120 + longitudeOffset, 34 + offset, 0]},
    lineSample: 'pixel',
    ellipsoidalHeights: 'ellipsoidalHeights',
    maximumReprojectionResidual,
    output: INVERSE_OUTPUT
  });
  if (direction === 'up') expect(storedResidual).toBeGreaterThan(residual);
  else expect(storedResidual).toBeLessThan(residual);

  const result = await operation.execute({
    inputs: {lineSample: makeRows('float32x2', 0, 0), ellipsoidalHeights: makeRows('float32', 0)}
  });
  expect(result[INVERSE_OUTPUT.ground]).toEqual(Float32Array.of(120, 34, 0));
  expect(result[INVERSE_OUTPUT.reprojectionResidual]).toEqual(Float32Array.of(storedResidual));
  expect(result[INVERSE_OUTPUT.validity]).toEqual(Uint32Array.of(1));
  expect(result[INVERSE_OUTPUT.status.iterationCount]).toEqual(Uint32Array.of(0));
  expect(result[INVERSE_OUTPUT.status.converged]).toEqual(Uint32Array.of(0));
  expect(result[INVERSE_OUTPUT.status.stalled]).toEqual(Uint32Array.of(1));
  expect(result[INVERSE_OUTPUT.status.singularJacobian]).toEqual(Uint32Array.of(0));
  const outputByteCount = Object.values(result).reduce(
    (total, value) => total + (ArrayBuffer.isView(value) ? value.byteLength : 0),
    0
  );
  expect(outputByteCount).toBe(40);
});
