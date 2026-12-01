// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  type GPUSplatOrthographicCamera
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import oracle from './fixtures/splat-ray-oracle.json';
import {
  castSplatRayOnCPU,
  computeSplatRayGridOnCPU,
  getErrorFunctionOnCPU,
  getSplatRayDepthsOnCPU,
  getSplatRayResponseOnCPU,
  packSplatRayGridReferenceForGPU,
  type SplatReferenceRay
} from './reference/splat-ray-reference';
import {
  compositeSplatPositionOnCPU,
  computeSplatFrameOnCPU,
  getSplatRayOnCPU,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  makeSplatTestRandomScene,
  SPLAT_TEST_EMPTY_SCENE,
  SPLAT_TEST_INVALID_SCENE,
  SPLAT_TEST_ISOTROPIC_SCENE,
  SPLAT_TEST_NADIR_CAMERA
} from './reference/splat-test-scenes';

const CENTRAL_RAY: SplatReferenceRay = {origin: [0, 0, 0], direction: [0, 7, 0]};
const FULL_LINE = {tMin: -Infinity, tMax: Infinity};
const CLOSED_FORM_TOLERANCE = 1e-12;

function expectNear(
  actual: number,
  expected: number,
  absoluteTolerance: number,
  label: string
): void {
  expect(Number.isFinite(actual), `${label}: got ${actual}`).toBe(true);
  expect(
    Math.abs(actual - expected),
    `${label}: got ${actual}, expected ${expected} within ${absoluteTolerance}`
  ).toBeLessThanOrEqual(absoluteTolerance);
}

function readVector(values: readonly number[]): [number, number, number] {
  return [values[0], values[1], values[2]];
}

function makeRayDepthScene(depths: number[], opacities: ArrayLike<number>): SplatReferenceScene {
  return {
    positions: depths.flatMap(depth => [0, depth, 0]),
    scales: depths.flatMap(() => [1, 1, 1]),
    rotations: depths.flatMap(() => [1, 0, 0, 0]),
    opacities
  };
}

it('integrates an isotropic Gaussian through its centre, one sigma away and on a half-line', () => {
  const scene = SPLAT_TEST_ISOTROPIC_SCENE;
  const fullIntegral = 0.8 * 0.25 * Math.sqrt(2 * Math.PI);
  const course = {...CENTRAL_RAY, ...FULL_LINE};
  const onAxis = getSplatRayResponseOnCPU(scene, 0, course);
  expect(onAxis).toBeDefined();
  expect(onAxis?.t).toBe(2);
  expect(onAxis?.mahalanobisSquared).toBe(0);
  expect(onAxis?.alpha).toBe(0.8);
  expect(onAxis?.weight).toBe(0.8);
  expect(onAxis?.transmittanceBefore).toBe(1);
  expectNear(onAxis?.lineIntegral ?? NaN, fullIntegral, CLOSED_FORM_TOLERANCE, 'full line');

  const shifted = getSplatRayResponseOnCPU(scene, 0, {...course, origin: [0.25, 0, 0]});
  expect(shifted?.t).toBe(2);
  expect(shifted?.mahalanobisSquared).toBe(1);
  const attenuation = Math.exp(-0.5);
  expectNear(shifted?.alpha ?? NaN, 0.8 * attenuation, CLOSED_FORM_TOLERANCE, 'offset alpha');
  expectNear(
    shifted?.lineIntegral ?? NaN,
    fullIntegral * attenuation,
    CLOSED_FORM_TOLERANCE,
    'offset line integral'
  );

  const half = castSplatRayOnCPU(scene, {...CENTRAL_RAY, origin: [0, 2, 0]});
  expect(half.responses[0]?.t).toBe(0);
  expectNear(half.densityIntegral, fullIntegral / 2, CLOSED_FORM_TOLERANCE, 'half-line');
});

it('caps response alpha while retaining the original opacity in density', () => {
  const scene = {...SPLAT_TEST_ISOTROPIC_SCENE, opacities: [1]};
  const cast = castSplatRayOnCPU(scene, {...CENTRAL_RAY, ...FULL_LINE});
  expect(cast.responses[0]?.alpha).toBe(0.99);
  expect(cast.transmittance).toBe(0.01);
  expect(cast.segmentTransmittance).toBe(0.01);
  expectNear(
    cast.densityIntegral,
    0.25 * Math.sqrt(2 * Math.PI),
    CLOSED_FORM_TOLERANCE,
    'uncapped density'
  );
});

it('reaches the packed decimal cap at equality and uses the same cap for weight and attenuation', () => {
  const packedCap = Math.fround(0.99);
  const capped = castSplatRayOnCPU(makeRayDepthScene([2], [1]), CENTRAL_RAY, {
    minimumAlpha: packedCap
  });
  expect(capped.responses[0]?.weight).toBe(0.99);
  expect(
    getSplatRayDepthsOnCPU(capped, {firstSurfaceOpacity: packedCap, minimumOpacity: packedCap})
  ).toEqual({expected: 2, median: 2, firstSurface: 2, maximumWeight: 2});

  // The exact prefix is 3/256. Its capped weight is 297/25600. Multiplying by the
  // binary64 encoding of 0.99 instead rounds the weight one float64 step lower.
  const partial = castSplatRayOnCPU(makeRayDepthScene([2, 5], [253 / 256, 1]), CENTRAL_RAY);
  expect(partial.responses[1]?.weight).toBe(297 / 25600);
  expect(partial.transmittance).toBe(3 / 25600);
  expect(partial.segmentTransmittance).toBe(3 / 25600);
});

it('keeps the first row as maximum weight in the shared capped three-row scene', () => {
  const scene = makeRayDepthScene([2, 5, 9], Float32Array.of(0.4375, 0.2143658846616745, 1));
  const cast = castSplatRayOnCPU(scene, CENTRAL_RAY);
  // The last row's decimal-capped weight is lower, though both weights round to 0.4375 in f32.
  expect(cast.responses[2]?.weight).toBe(0.43749999797903);
  expect(Math.fround(cast.responses[2].weight)).toBe(cast.responses[0].weight);
  const depths = getSplatRayDepthsOnCPU(cast);
  expect(depths.firstSurface).toBe(5);
  expect(depths.median).toBe(5);
  expect(depths.maximumWeight).toBe(2);
});

it('continues at the decimal transmittance floor after two capped rows', () => {
  const cast = castSplatRayOnCPU(makeRayDepthScene([2, 5, 9], [1, 1, 1]), CENTRAL_RAY);
  expect(cast.responses.map(({row}) => row)).toEqual([0, 1, 2]);
  expect(cast.responses[2]?.transmittanceBefore).toBe(0.0001);
  expect(cast.segmentTransmittance).toBe(0.000001);
});

it('gates every selected depth on final opacity and allows equality', () => {
  const cast = castSplatRayOnCPU(makeRayDepthScene([2], [0.75]), CENTRAL_RAY);
  expect(getSplatRayDepthsOnCPU(cast, {minimumOpacity: 0.875})).toEqual({});
  expect(getSplatRayDepthsOnCPU(cast, {minimumOpacity: 0.75})).toEqual({
    expected: 2,
    median: 2,
    firstSurface: 2,
    maximumWeight: 2
  });
  const zero = castSplatRayOnCPU(makeRayDepthScene([2], [0]), CENTRAL_RAY, {minimumAlpha: 0});
  expect(getSplatRayDepthsOnCPU(zero, {minimumOpacity: 0, firstSurfaceOpacity: 0})).toEqual({});
});

it('never reaches opacity one even when rounded transparency underflows', () => {
  const depths = Array.from({length: 180}, (_, row) => row + 1);
  const cast = castSplatRayOnCPU(
    makeRayDepthScene(
      depths,
      depths.map(() => 1)
    ),
    CENTRAL_RAY,
    {transmittanceFloor: 0}
  );
  expect(cast.transmittance).toBe(0);
  expect(cast.opacity).toBe(1);
  expect(getSplatRayDepthsOnCPU(cast, {minimumOpacity: 1})).toEqual({});
  expect(getSplatRayDepthsOnCPU(cast, {firstSurfaceOpacity: 1}).firstSurface).toBeUndefined();
  expect(getSplatRayDepthsOnCPU(cast, {firstSurfaceOpacity: 1}).maximumWeight).toBe(1);
});

it('accepts alpha equal to the cutoff before and after capping', () => {
  for (const [opacity, minimumAlpha] of [
    [0.5, 0.5],
    [1, 0.99]
  ]) {
    const scene = {...SPLAT_TEST_ISOTROPIC_SCENE, opacities: [opacity]};
    const options = {minimumAlpha};
    const cast = castSplatRayOnCPU(scene, CENTRAL_RAY, options);
    expect(cast.responses.map(({row, alpha}) => [row, alpha])).toEqual([[0, minimumAlpha]]);
    expect(cast.opacity).toBe(minimumAlpha);
    expect(getSplatRayResponseOnCPU(scene, 0, CENTRAL_RAY, options)?.alpha).toBe(minimumAlpha);
  }
});

it('keeps a half-opacity response under an axial symmetry rotation', () => {
  const scene: SplatReferenceScene = {
    positions: [1, 1.1774100065231323, 0.0001940594956977293],
    scales: [2, 1, 1],
    rotations: [1, 0, 0, 0],
    opacities: [1]
  };
  const ray: SplatReferenceRay = {origin: [0, 0, 0], direction: [1, 0, 0]};
  const options = {minimumAlpha: 0.5};
  const base = castSplatRayOnCPU(scene, ray, options);
  const rotated = castSplatRayOnCPU({...scene, rotations: [3, 5, 0, 0]}, ray, options);
  expect(base.responses.map(({row}) => row)).toEqual([0]);
  expect(rotated.responses).toEqual(base.responses);
  expectNear(rotated.opacity, 0.5, 2e-16, 'axially symmetric response opacity');
});

it('preserves opacity from a single retained faint response', () => {
  const scene: SplatReferenceScene = {
    positions: [1, 9, 0],
    scales: [1, 1, 1],
    rotations: [1, 0, 0, 0],
    opacities: [1]
  };
  const ray: SplatReferenceRay = {origin: [0, 0, 0], direction: [1, 0, 0]};
  const cast = castSplatRayOnCPU(scene, ray, {supportSigma: 9, minimumAlpha: 0});
  const alpha = Math.exp(-81 / 2);
  expect(cast.responses.map(({row}) => row)).toEqual([0]);
  expect(cast.responses[0].weight).toBe(alpha);
  expect(cast.opacity).toBe(alpha);
});

it('keeps density outside the peak interval and below the alpha threshold, up to support', () => {
  const scene = SPLAT_TEST_ISOTROPIC_SCENE;
  const frontHalf = castSplatRayOnCPU(scene, {...CENTRAL_RAY, tMin: -Infinity, tMax: 2});
  expect(frontHalf.responses[0]?.t).toBe(2);
  const behindOrigin = castSplatRayOnCPU(scene, {...CENTRAL_RAY, tMin: 2.125});
  expect(behindOrigin.responses).toEqual([]);
  // A half-line minus its central strip gives the tail beyond 0.5 standard deviations.
  // Phi(-0.5) = 0.3085375387259869.
  expectNear(
    behindOrigin.densityIntegral,
    0.8 * 0.25 * Math.sqrt(2 * Math.PI) * 0.3085375387259869,
    CLOSED_FORM_TOLERANCE,
    'density past the peak'
  );

  const fullIntegral = 0.8 * 0.25 * Math.sqrt(2 * Math.PI);
  const fullLine = {...CENTRAL_RAY, ...FULL_LINE};
  const belowThreshold = castSplatRayOnCPU(scene, fullLine, {minimumAlpha: 0.81});
  expect(belowThreshold.allResponses).toEqual([]);
  expectNear(
    belowThreshold.densityIntegral,
    fullIntegral,
    CLOSED_FORM_TOLERANCE,
    'below threshold'
  );
  const boundary = {...fullLine, origin: [0.75, 0, 0] as const};
  expect(
    castSplatRayOnCPU(scene, boundary, {supportSigma: 3}).responses[0]?.mahalanobisSquared
  ).toBe(9);
  const outside = castSplatRayOnCPU(scene, boundary, {supportSigma: 2.99, minimumAlpha: 0});
  expect(outside.allResponses).toEqual([]);
  expect(outside.densityIntegral).toBe(0);
  expect(castSplatRayOnCPU(scene, {...CENTRAL_RAY, tMin: 2, tMax: 2}).densityIntegral).toBe(0);
});

it('preserves far-tail density when both endpoint erf values round to one', () => {
  const scene = {...SPLAT_TEST_ISOTROPIC_SCENE, scales: [1, 1, 1]};
  // Independent quadrature of 0.8 exp(-x²/2) over [10, 11], and the reflected interval.
  const expected = 1.527972808604966e-23;
  for (const [tMin, tMax] of [
    [12, 13],
    [-9, -8]
  ]) {
    const cast = castSplatRayOnCPU(scene, {...CENTRAL_RAY, tMin, tMax});
    expect(cast.allResponses).toEqual([]);
    expectNear(cast.densityIntegral, expected, 2e-36, `far tail [${tMin}, ${tMax}]`);
  }
});

it('integrates a very short segment using its positive local density', () => {
  const scene: SplatReferenceScene = {
    positions: [0.78125, 0, 0],
    scales: [0.5, 0.5, 0.5],
    rotations: [1, 0, 0, 0],
    opacities: [0.5]
  };
  const width = 2 ** -52;
  const ray: SplatReferenceRay = {origin: [0, 0, 0], direction: [1, 0, 0], tMax: width};
  const localDensity = 0.5 * Math.exp(-0.5 * (0.78125 / 0.5) ** 2);
  // The density differs from its value at zero by less than 1e-15 relative across the interval.
  expectNear(
    castSplatRayOnCPU(scene, ray).densityIntegral,
    width * localDensity,
    4e-32,
    'tiny segment'
  );
});

it('retains a non-axis-aligned support-boundary peak and rejects the next point outside', () => {
  const ray: SplatReferenceRay = {origin: [0, 0, 0], direction: [5, 12, 0], ...FULL_LINE};
  const options = {supportSigma: 1};
  const scene: SplatReferenceScene = {
    positions: [-7, 17, 0],
    scales: [13, 13, 13],
    rotations: [1, 0, 0, 0],
    opacities: [1]
  };
  // [-7, 17] = [5, 12] + [-12, 5]. Both summands have length 13 and are perpendicular.
  for (const scales of [
    [13, 13, 13],
    [13, 13, 2]
  ]) {
    const label = `scales ${scales}`;
    const cast = castSplatRayOnCPU({...scene, scales}, ray, options);
    const response = cast.responses[0];
    expect(response?.t).toBe(13);
    expect(response?.mahalanobisSquared).toBe(1);
    expectNear(response?.alpha ?? NaN, Math.exp(-0.5), CLOSED_FORM_TOLERANCE, label);
    expectNear(
      cast.densityIntegral,
      13 * Math.sqrt(2 * Math.PI) * Math.exp(-0.5),
      CLOSED_FORM_TOLERANCE,
      label
    );
    const outside = castSplatRayOnCPU(
      {...scene, scales, positions: [-7, 17 + 2 ** -48, 0]},
      ray,
      options
    );
    expect(outside.allResponses, label).toEqual([]);
    expect(outside.densityIntegral, label).toBe(0);
  }
});

it('approaches the ray-plane intersection for an oblique ray through a thin disc', () => {
  const ray: SplatReferenceRay = {origin: [1, 0, 0], direction: [3, 0, 4]};
  const planeDistance = 3 / 0.8;
  for (const thickness of [0.08, 0.008, 0.0008]) {
    const scene: SplatReferenceScene = {
      positions: [0, 0, 3],
      scales: [2, 2, thickness],
      rotations: [1, 0, 0, 0],
      opacities: [0.8]
    };
    // Minimize (1 + 0.6t)^2/4 + (0.8t - 3)^2/thickness^2. The normal term dominates,
    // with |t* - t_plane| <= (0.6 * (1 + 0.6t_plane) / (4 * 0.8^2)) * thickness^2.
    // Euclidean projection of the centre gives 1.8 at every thickness and fails this bound.
    const response = getSplatRayResponseOnCPU(scene, 0, ray);
    expectNear(response?.t ?? NaN, planeDistance, 0.77 * thickness ** 2, `disc ${thickness}`);
    // The stationary point also differs from the exact plane hit at every finite thickness.
    const squaredThickness = thickness ** 2;
    const stationaryPoint = (2.4 - 0.15 * squaredThickness) / (0.64 + 0.09 * squaredThickness);
    expectNear(response?.t ?? NaN, stationaryPoint, 2e-14, `finite thickness ${thickness}`);
  }
});

it('computes the worked depth example from three sheets in distance order', () => {
  const scene: SplatReferenceScene = {
    positions: [0, 10, 0, 0, 3, 0, 0, 6, 0],
    scales: [8, 0.05, 8, 8, 0.05, 8, 8, 0.05, 8],
    rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    opacities: [0.5, 0.3, 0.75]
  };
  const result = castSplatRayOnCPU(scene, CENTRAL_RAY);
  const {responses, opacity} = result;
  expect(responses.map(response => response.row)).toEqual([1, 2, 0]);
  expect(responses.map(response => response.t)).toEqual([3, 6, 10]);
  for (const [index, weight] of [0.3, 0.525, 0.0875].entries()) {
    expectNear(responses[index].weight, weight, CLOSED_FORM_TOLERANCE, `weight ${index}`);
  }
  expectNear(opacity, 0.9125, CLOSED_FORM_TOLERANCE, 'opacity');
  expectNear(result.segmentTransmittance, 0.0875, CLOSED_FORM_TOLERANCE, 'segment transmittance');
  const {expected: expectation = NaN, median} = getSplatRayDepthsOnCPU(result);
  const deviation = Math.sqrt(
    responses.reduce((sum, {weight, t}) => sum + weight * (t - expectation) ** 2, 0) / opacity
  );
  expectNear(expectation, 4.925 / 0.9125, CLOSED_FORM_TOLERANCE, 'expected distance (5.397 m)');
  expect(median).toBe(6);
  expectNear(
    deviation,
    Math.sqrt(30.35 / 0.9125 - (4.925 / 0.9125) ** 2),
    CLOSED_FORM_TOLERANCE,
    'standard deviation (2.03 m)'
  );
});

it('breaks distance ties by row and terminates only the ordered traversal', () => {
  const scene: SplatReferenceScene = {
    positions: [0, 2, 0, 0, 3, 0, 0, 2, 0],
    scales: [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
    rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    opacities: [0.5, 0.5, 0.5]
  };
  const cast = castSplatRayOnCPU(scene, {...CENTRAL_RAY, ...FULL_LINE}, {transmittanceFloor: 0.5});
  expect(cast.responses.map(({row}) => row)).toEqual([0, 2]);
  expect(cast.allResponses.map(({row}) => row)).toEqual([0, 2, 1]);
  expect(cast.allResponses.map(({weight}) => weight)).toEqual([0.5, 0.25, 0.125]);
  expect(cast.allResponses.map(({transmittanceBefore}) => transmittanceBefore)).toEqual([
    1, 0.5, 0.25
  ]);
  expect(cast.opacity).toBe(0.75);
  expect(cast.transmittance).toBe(0.25);
  expect(cast.segmentTransmittance).toBe(0.125);
  expectNear(
    cast.densityIntegral,
    3 * 0.5 * 0.25 * Math.sqrt(2 * Math.PI),
    CLOSED_FORM_TOLERANCE,
    'full density'
  );
});

it('keeps coincident peaks in row order at an inclusive endpoint and separates nearby peaks', () => {
  const ray: SplatReferenceRay = {origin: [0, 0, 0], direction: [1, 0, 0]};
  const scene: SplatReferenceScene = {
    positions: [5, 0, 0, 5, 0, 0],
    scales: [3, 3, 3, 1, 1, 1],
    rotations: [1, 0, 0, 0, 1, 0, 0, 0],
    opacities: [0.75, 0.5]
  };
  for (const bounds of [{}, {tMax: 5}, {tMin: 5, tMax: 5}]) {
    const cast = castSplatRayOnCPU(scene, {...ray, ...bounds});
    expect(cast.responses.map(({row, t, weight}) => [row, t, weight])).toEqual([
      [0, 5, 0.75],
      [1, 5, 0.125]
    ]);
    expect(cast.opacity).toBe(0.875);
  }

  const earlier = 5 - 2 ** -50;
  const near = {
    ...scene,
    positions: [5, 0, 0, earlier, 0, 0],
    scales: [3, 3, 3, 3, 2, 1],
    rotations: [1, 0, 0, 0, 1, 2, 3, 4]
  };
  const cast = castSplatRayOnCPU(near, {...ray, tMax: 5});
  expect(cast.responses.map(({row, t}) => [row, t])).toEqual([
    [1, earlier],
    [0, 5]
  ]);
  expect(getSplatRayResponseOnCPU(near, 0, {...ray, tMax: earlier})).toBeUndefined();
});

it('uses the unrounded off-axis metric projection at a tie and segment endpoints', () => {
  const scene: SplatReferenceScene = {
    positions: [4, -2.75, 0, 3, 4, 0],
    scales: [4, 12, 4, 1, 1, 1],
    rotations: [1, 0, 0, 0, 1, 0, 0, 0],
    opacities: [0.75, 0.5]
  };
  const ray: SplatReferenceRay = {origin: [0, 0, 0], direction: [3, 4, 0]};
  // At t=5 the ellipsoid's residual is [1,-6.75,0] and the metric dot is 3/16 - 27/144 = 0.
  const weight = 0.75 * Math.exp(-0.5 * (1 / 16 + (6.75 / 12) ** 2));
  for (const bounds of [{}, {tMax: 5}, {tMin: 5}, {tMin: 5, tMax: 5}]) {
    const cast = castSplatRayOnCPU(scene, {...ray, ...bounds});
    expect(cast.responses.map(({row, t}) => [row, t])).toEqual([
      [0, 5],
      [1, 5]
    ]);
    expectNear(cast.responses[0].weight, weight, 2e-16, 'first weight in the tie');
    expectNear(cast.opacity, weight + (1 - weight) * 0.5, 2e-16, 'ordered opacity');
  }
  expect(getSplatRayResponseOnCPU(scene, 0, {...ray, tMax: 5 - 2 ** -50})).toBeUndefined();
  expect(getSplatRayResponseOnCPU(scene, 0, {...ray, tMin: 5 + 2 ** -50})).toBeUndefined();
  // Reverse the ray to exercise the signed comparison at a negative endpoint.
  expect(
    getSplatRayResponseOnCPU(scene, 0, {...ray, direction: [-3, -4, 0], tMin: -5, tMax: -5})?.t
  ).toBe(-5);
});

it('terminates below a floor hidden by rounding the intermediate product', () => {
  const scene: SplatReferenceScene = {
    positions: [1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0],
    scales: Array<number>(12).fill(1),
    rotations: Array.from({length: 4}, () => [1, 0, 0, 0]).flat(),
    opacities: [1 / 32 + 2 ** -27, 1 / 32 - 2 ** -27, 31 / 64, 3 / 4]
  };
  const ray: SplatReferenceRay = {origin: [0, 0, 0], direction: [1, 0, 0]};
  const floor = (31 / 32) ** 2 * (33 / 64);
  const cast = castSplatRayOnCPU(scene, ray, {transmittanceFloor: floor});
  // The exact product is floor - 2^-54 * 33/64, which rounds one binary64 step below floor.
  expect(cast.transmittance).toBe(floor - 2 ** -54);
  expect(cast.responses.map(({row}) => row)).toEqual([0, 1, 2]);
  expect(cast.allResponses.map(({row}) => row)).toEqual([0, 1, 2, 3]);
  expectNear(cast.opacity, 1 - floor, 2e-16, 'opacity before row 3');
});

it('returns the empty product for invalid rays, masked rows, and empty scenes', () => {
  const empty = {
    responses: [],
    allResponses: [],
    opacity: 0,
    transmittance: 1,
    segmentTransmittance: 1,
    densityIntegral: 0
  };
  for (const ray of [
    {...CENTRAL_RAY, direction: [0, 0, 0]},
    {...CENTRAL_RAY, direction: [Infinity, 0, 0]},
    {...CENTRAL_RAY, direction: [0, NaN, 0]},
    {...CENTRAL_RAY, origin: [0, Infinity, 0]},
    {...CENTRAL_RAY, tMin: 3, tMax: 2},
    {...CENTRAL_RAY, tMin: NaN}
  ] satisfies SplatReferenceRay[]) {
    expect(castSplatRayOnCPU(SPLAT_TEST_ISOTROPIC_SCENE, ray)).toEqual(empty);
    expect(getSplatRayResponseOnCPU(SPLAT_TEST_ISOTROPIC_SCENE, 0, ray)).toBeUndefined();
  }
  expect(castSplatRayOnCPU(SPLAT_TEST_INVALID_SCENE, CENTRAL_RAY)).toEqual(empty);
  expect(castSplatRayOnCPU(SPLAT_TEST_EMPTY_SCENE, CENTRAL_RAY)).toEqual(empty);
});

it('rejects incomplete columns before reading a packed scene', () => {
  const settings = {origin: [0, 0, 0] as const, cellSize: 1};
  for (const [column, contents, length] of [
    ['mask', new Uint32Array(0), 1],
    ['scales', [1, 1], 3],
    ['rotations', [1, 0, 0, 0, 0], 4],
    ['colors', [1, 1, 1], 4],
    ['semanticIds', [1, 2], 1]
  ] as const) {
    const scene = {...SPLAT_TEST_ISOTROPIC_SCENE, [column]: contents};
    const message = `splat-ray-reference scene.${column} must have ${length} values`;
    expect(() => getSplatRayResponseOnCPU(scene, 0, CENTRAL_RAY)).toThrow(message);
    expect(() => castSplatRayOnCPU(scene, CENTRAL_RAY)).toThrow(message);
    expect(() => computeSplatRayGridOnCPU(scene, settings, [1, 1, 1])).toThrow(message);
  }
});

it('agrees per row with a zero-low-pass orthographic frame at seeded scene pixel centres', () => {
  const scene = makeSplatTestRandomScene();
  const camera = {...SPLAT_TEST_NADIR_CAMERA, pixelSize: [0.25, 0.2] as const};
  const frame = computeSplatFrameOnCPU(scene, camera, {width: 32, height: 48, lowPassVariance: 0});
  let comparisons = 0;
  for (let vertical = 0; vertical < frame.height; vertical += 2) {
    for (let horizontal = 0; horizontal < frame.width; horizontal += 2) {
      const pixel = [horizontal + 0.5, vertical + 0.5] as const;
      const frameRows = compositeSplatPositionOnCPU(frame, pixel, {
        clipToSupport: false,
        ordered: false
      }).contributions.sort((first, second) => first.row - second.row);
      // The response threshold limits every accepted row to sqrt(2 ln 255) < 4 sigma,
      // so both references compare the same rows independent of frame tile support.
      const ray = {...getSplatRayOnCPU(camera, pixel), ...FULL_LINE};
      const rayRows = castSplatRayOnCPU(scene, ray, {supportSigma: 4}).allResponses.sort(
        (first, second) => first.row - second.row
      );
      expect(
        rayRows.map(({row}) => row),
        `pixel ${pixel}`
      ).toEqual(frameRows.map(({row}) => row));
      for (const [index, response] of rayRows.entries()) {
        expectNear(
          response.alpha,
          frameRows[index].alpha,
          1e-9,
          `pixel ${pixel}, row ${response.row}`
        );
        comparisons++;
      }
    }
  }
  expect(comparisons).toBeGreaterThan(500);
});

it('keeps a tile candidate at two sigma but rejects its ray response at one-sigma support', () => {
  const scene: SplatReferenceScene = {
    positions: [0.5, 0.5, 1],
    scales: [1, 1, 1],
    rotations: [1, 0, 0, 0],
    opacities: [1]
  };
  const camera: GPUSplatOrthographicCamera = {
    kind: 'orthographic',
    viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    pixelSize: [1, 1],
    principalPoint: [0, 0],
    near: 0,
    far: 4
  };
  const supportSigma = 1;
  const frame = computeSplatFrameOnCPU(scene, camera, {
    width: 16,
    height: 16,
    tileSize: 16,
    supportSigma,
    lowPassVariance: 0
  });
  // The same coarse grid cell lists the row for both rays, so candidate availability agrees.
  const grid = computeSplatRayGridOnCPU(
    scene,
    {origin: [0, 0, 0], cellSize: 4, supportSigma},
    [1, 1, 1]
  );
  expect(frame.tileOffsets).toEqual(Uint32Array.of(0, 1));
  expect(frame.sceneRows).toEqual(Uint32Array.of(0));
  expect(grid.cellOffsets).toEqual(Uint32Array.of(0, 1));
  expect(grid.sceneRows).toEqual(Uint32Array.of(0));
  expect([frame.overflow, grid.overflow]).toEqual([0, 0]);

  const centre = [0.5, 0.5] as const;
  const centreRay = {...getSplatRayOnCPU(camera, centre), tMax: camera.far};
  expect(compositeSplatPositionOnCPU(frame, centre).contributions[0]?.alpha).toBe(0.99);
  expect(castSplatRayOnCPU(scene, centreRay, {supportSigma}).responses[0]?.alpha).toBe(0.99);

  const offset = [2.5, 0.5] as const;
  const pixel = compositeSplatPositionOnCPU(frame, offset);
  expect(pixel.contributions.map(({row, depth}) => [row, depth])).toEqual([[0, 1]]);
  expectNear(pixel.opacity, Math.exp(-2), CLOSED_FORM_TOLERANCE, 'listed tile opacity');
  const offsetRay = {...getSplatRayOnCPU(camera, offset), tMax: camera.far};
  const outside = castSplatRayOnCPU(scene, offsetRay, {supportSigma});
  expect(outside.allResponses).toEqual([]);
  expect(outside.segmentTransmittance).toBe(1);
  expect(outside.densityIntegral).toBe(0);
  const tangent = castSplatRayOnCPU(scene, offsetRay, {supportSigma: 2});
  expect(tangent.responses[0]?.mahalanobisSquared).toBe(4);
  expect(tangent.responses[0]?.alpha).toBe(Math.exp(-2));
});

it('preserves the zero thin-axis projection for both unequal square-pair quaternions', () => {
  const thin = 2 ** -20;
  for (const {rotation, position, scales, direction} of [
    {rotation: [1, 5, 5, 7], position: [thin, 0, 1], scales: [1, 1, thin], direction: [0, 0, 1]},
    {rotation: [1, 7, 5, 5], position: [1, thin, 0], scales: [thin, 1, 1], direction: [1, 0, 0]}
  ] as const) {
    // The thin axis has zero component along the ray and component 4/5 along the offset.
    // The other axes have unit scale and carry the remaining 9/25 of the offset squared.
    const expectedSquaredDistance = 16 / 25 + (9 / 25) * thin ** 2;
    const scene = {positions: position, scales, rotations: rotation, opacities: [0.75]};
    const ray: SplatReferenceRay = {origin: [0, 0, 0], direction, tMin: 1, tMax: 1};
    const response = getSplatRayResponseOnCPU(scene, 0, ray, {supportSigma: 1});
    expect(response?.t, `quaternion ${rotation}`).toBe(1);
    expectNear(
      response?.mahalanobisSquared ?? NaN,
      expectedSquaredDistance,
      CLOSED_FORM_TOLERANCE,
      `quaternion ${rotation} metric`
    );
    expectNear(
      response?.alpha ?? NaN,
      0.75 * Math.exp(-expectedSquaredDistance / 2),
      CLOSED_FORM_TOLERANCE,
      `quaternion ${rotation} alpha`
    );
  }
});

it('distinguishes support equality from a positive perpendicular residual of 2^-44', () => {
  const scene = {positions: [0, 0, 1], scales: [1, 1, 1], rotations: [1, 0, 0, 0], opacities: [1]};
  const options = {supportSigma: 1};
  const outside = castSplatRayOnCPU(
    scene,
    {origin: [1, 2 ** -22, 0], direction: [0, 0, 1], tMax: 2},
    options
  );
  expect(outside.allResponses).toEqual([]);
  expect(outside.segmentTransmittance).toBe(1);
  expect(outside.densityIntegral).toBe(0);
  const tangent = castSplatRayOnCPU(
    scene,
    {origin: [1, 0, 0], direction: [0, 0, 1], tMax: 2},
    options
  );
  expect(tangent.responses[0]?.mahalanobisSquared).toBe(1);
  expect(tangent.responses[0]?.alpha).toBe(Math.exp(-0.5));
});

it('keeps the two-layer opacity below half until the third positive visit', () => {
  const scene = {
    positions: [0, 0, 1, 0, 0, 2, 0, 0, 3],
    scales: [1, 1, 1, 1, 1, 1, 1, 1, 1],
    rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    opacities: Float32Array.of(0.009999999776482582, 0.49494948983192444, 0.75)
  };
  const cast = castSplatRayOnCPU(scene, {origin: [0, 0, 0], direction: [0, 0, 1], tMax: 4});
  const {responses} = cast;
  const opacityBeforeThird = 1 - responses[2].transmittanceBefore;
  const threshold = GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY;
  // The exact encoded prefix is below the threshold even though its opacity rounds to 0.5 in f32.
  expectNear(opacityBeforeThird, 0.49999999482071766, 2e-16, 'two-layer opacity');
  expect(Math.fround(opacityBeforeThird)).toBe(threshold);
  expect(getSplatRayDepthsOnCPU(cast).firstSurface).toBe(3);
});

it('matches NumPy closest approaches and SciPy quadrature on 20 rays and 20 splats', () => {
  expect(oracle.rays).toHaveLength(20);
  expect(oracle.scene.opacities).toHaveLength(20);
  for (const [index, entry] of oracle.rays.entries()) {
    const ray: SplatReferenceRay = {
      origin: readVector(entry.origin),
      direction: readVector(entry.direction),
      tMin: entry.tMin,
      tMax: entry.tMax
    };
    const cast = castSplatRayOnCPU(oracle.scene, ray, oracle.options);
    expectNear(cast.densityIntegral, entry.densityIntegral, 2e-12, `ray ${index} density`);
    expect(
      cast.allResponses.map(({row}) => row),
      `ray ${index} rows`
    ).toEqual(entry.responseRows);
    for (const {row, lineIntegral} of cast.allResponses) {
      expectNear(lineIntegral, entry.closest[row][2], 2e-12, `ray ${index} row ${row} density`);
    }
    // Widen the bounds and support to inspect each stationary point, including nonresponders.
    const full = castSplatRayOnCPU(
      oracle.scene,
      {...ray, ...FULL_LINE},
      {
        supportSigma: 100,
        minimumAlpha: 0
      }
    );
    expect(full.allResponses, `ray ${index} full-line rows`).toHaveLength(20);
    for (const response of full.allResponses) {
      const [distance, squaredDistance] = entry.closest[response.row];
      const label = `ray ${index} row ${response.row}`;
      expectNear(response.t, distance, 2e-12, `${label} distance`);
      expectNear(
        response.mahalanobisSquared,
        squaredDistance,
        2e-12,
        `${label} Mahalanobis squared`
      );
    }
  }
});

it('matches SciPy erf on both sides of the series boundary and at small and large arguments', () => {
  for (const [argument, expected] of oracle.errorFunction) {
    expectNear(getErrorFunctionOnCPU(argument), expected, 2e-15, `erf(${argument})`);
  }
  expect(getErrorFunctionOnCPU(Infinity)).toBe(1);
  expect(getErrorFunctionOnCPU(-Infinity)).toBe(-1);
  expect(getErrorFunctionOnCPU(-0)).toBe(-0);
  expect(Number.isNaN(getErrorFunctionOnCPU(NaN))).toBe(true);
});

it('builds x-fastest cell lists across the centre planes and truncates in scene row order', () => {
  const scene: SplatReferenceScene = {
    positions: [1, 0.5, 0.5, 0.5, 0.5, 0.5, 1, 1, 1, 2.4, 0.5, 0.5, 1, NaN, 1, 1, NaN, 1],
    scales: Array<number>(18).fill(0.1),
    rotations: Array.from({length: 6}, () => [1, 0, 0, 0]).flat(),
    opacities: Array<number>(6).fill(0.8),
    mask: [1, 1, 1, 1, 1, 0]
  };
  const settings = {origin: [0, 0, 0] as const, cellSize: 1};
  expect(computeSplatRayGridOnCPU(scene, settings, [2, 2, 2])).toEqual({
    cellOffsets: Uint32Array.of(0, 3, 5, 6, 7, 8, 9, 10, 11),
    sceneRows: Uint32Array.of(0, 1, 2, 0, 2, 2, 2, 2, 2, 2, 2),
    count: 11,
    requiredCount: 11,
    overflow: 0,
    invalidCount: 1
  });
  expect(computeSplatRayGridOnCPU(scene, settings, [2, 2, 2], {pairCapacity: 4})).toEqual({
    cellOffsets: Uint32Array.of(0, 3, 4, 4, 4, 4, 4, 4, 4),
    sceneRows: Uint32Array.of(0, 1, 2, 0),
    count: 4,
    requiredCount: 11,
    overflow: 1,
    invalidCount: 1
  });
  expect(computeSplatRayGridOnCPU(scene, settings, [2, 2, 2], {pairCapacity: 0})).toEqual({
    cellOffsets: new Uint32Array(9),
    sceneRows: new Uint32Array(0),
    count: 0,
    requiredCount: 11,
    overflow: 1,
    invalidCount: 1
  });
});

it('rotates the support box of an anisotropic splat before binning', () => {
  const scene: SplatReferenceScene = {
    positions: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    scales: [0.3, 0.1, 0.1, 0.3, 0.1, 0.1],
    rotations: [1, 0, 0, 0, 1, 0, 0, 1],
    opacities: [0.8, 0.8]
  };
  const grid = computeSplatRayGridOnCPU(scene, {origin: [0, 0, 0], cellSize: 1}, [2, 2, 2]);
  // Row 0 reaches +x. The quarter turn about z makes row 1 reach +y.
  expect(grid.cellOffsets).toEqual(Uint32Array.of(0, 2, 3, 4, 4, 4, 4, 4, 4));
  expect(grid.sceneRows).toEqual(Uint32Array.of(0, 1, 0, 1));
});

it('includes an exactly touching rotated support face and preserves truncation evidence', () => {
  const scene: SplatReferenceScene = {
    positions: [0.5, 0.5, 0.5],
    scales: [0.5, 0.25, 0.25],
    rotations: [1, 0, 0, 1],
    opacities: [0.5]
  };
  const settings = {origin: [0, 0, 0] as const, cellSize: 1, supportSigma: 1};
  expect(computeSplatRayGridOnCPU(scene, settings, [1, 2, 1])).toEqual({
    cellOffsets: Uint32Array.of(0, 1, 2),
    sceneRows: Uint32Array.of(0, 0),
    count: 2,
    requiredCount: 2,
    overflow: 0,
    invalidCount: 0
  });
  expect(computeSplatRayGridOnCPU(scene, settings, [1, 2, 1], {pairCapacity: 1})).toEqual({
    cellOffsets: Uint32Array.of(0, 1, 1),
    sceneRows: Uint32Array.of(0),
    count: 1,
    requiredCount: 2,
    overflow: 1,
    invalidCount: 0
  });

  // Adding 0.5 to this next smaller float64 scale alone rounds the upper face up to one.
  const below = {...scene, scales: [0.5 - 2 ** -54, 0.25, 0.25]};
  const grid = computeSplatRayGridOnCPU(below, settings, [1, 2, 1]);
  expect(grid.cellOffsets).toEqual(Uint32Array.of(0, 1, 1));
  expect(grid.requiredCount).toBe(1);
  expect(grid.overflow).toBe(0);
});

it('packs scene and settings before building the CSR for GPU upload', () => {
  const scene: SplatReferenceScene = {
    positions: [0.7, 0.5, 0.5],
    scales: [0.3, 0.3, 0.3],
    rotations: [1, 0, 0, 0],
    opacities: [1]
  };
  const settings = {origin: [0, 0, 0] as const, cellSize: 1, supportSigma: 1};
  const dimensions = [2, 1, 1] as const;
  expect(computeSplatRayGridOnCPU(scene, settings, dimensions).cellOffsets).toEqual(
    Uint32Array.of(0, 1, 1)
  );
  for (const supportSigma of [1, 1 - 2 ** -25]) {
    const packed = packSplatRayGridReferenceForGPU(scene, {...settings, supportSigma}, dimensions);
    expect(packed.scene.positions[0] + packed.scene.scales[0]).toBe(1);
    expect(packed.settings.supportSigma).toBe(1);
    expect(packed.parameters[4]).toBe(1);
    expect(packed.lists.cellOffsets).toEqual(Uint32Array.of(0, 1, 2));
    expect(packed.lists.sceneRows).toEqual(Uint32Array.of(0, 0));
    expect(packed.lists.requiredCount).toBe(2);
    const ray: SplatReferenceRay = {
      origin: [1, 0, 0.5],
      direction: [0, 1, 0],
      tMin: 0,
      tMax: 1
    };
    const cast = castSplatRayOnCPU(packed.scene, ray, packed.settings);
    expect(cast.responses.map(({row, t}) => [row, t])).toEqual([[0, 0.5]]);
    expectNear(cast.opacity, Math.exp(-0.5), CLOSED_FORM_TOLERANCE, 'packed boundary ray');
  }
});
