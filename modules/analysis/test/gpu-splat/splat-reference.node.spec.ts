// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  getSplatNadirCamera,
  type GPUSplatCamera
} from '../../src/splat-analysis/operations/splat-camera';
import oracle from './fixtures/splat-reference-covariance.json';
import {
  compositeSplatImageOnCPU,
  compositeSplatPositionOnCPU,
  computeSplatFrameOnCPU,
  getSplatRayOnCPU,
  packSplatReferenceFrameForGPU,
  unprojectSplatPositionOnCPU,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  makeSplatTestRandomScene,
  packSplatTestColorsAsUnorm8,
  packSplatTestScene,
  SPLAT_TEST_ANISOTROPIC_SCENE,
  SPLAT_TEST_EMPTY_SCENE,
  SPLAT_TEST_IMAGE_SIZE,
  SPLAT_TEST_INVALID_SCENE,
  SPLAT_TEST_ISOTROPIC_SCENE,
  SPLAT_TEST_PERSPECTIVE_CAMERA,
  SPLAT_TEST_TERRAIN_GRID,
  SPLAT_TEST_TERRAIN_NADIR_CAMERA,
  SPLAT_TEST_TERRAIN_SCENE,
  SPLAT_TEST_TWO_SHEETS_SCENE,
  SPLAT_TEST_VERTICAL_SECTION
} from './reference/splat-test-scenes';

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const ORTHOGRAPHIC_CAMERA = {
  kind: 'orthographic',
  viewMatrix: IDENTITY,
  pixelSize: [1, 1],
  principalPoint: [0, 0],
  near: -10,
  far: 10
} as const;

it('projects, unprojects and forms rays from the camera basis repaired by packing', () => {
  const camera = {
    ...ORTHOGRAPHIC_CAMERA,
    viewMatrix: [Math.fround(1.00004), ...ORTHOGRAPHIC_CAMERA.viewMatrix.slice(1)],
    principalPoint: [-8191, 0.5] as const
  };
  const scene = unitScene([8191.5, 0, 2]);
  const frame = computeSplatFrameOnCPU(scene, camera, {width: 1, height: 1});
  expect([...frame.recordsFloat64.slice(0, 3)]).toEqual([0.5, 0.5, 2]);
  expect([...packSplatReferenceFrameForGPU(frame).records.slice(0, 3)]).toEqual([0.5, 0.5, 2]);
  expect(unprojectSplatPositionOnCPU(camera, [0.5, 0.5], 2)).toEqual([8191.5, 0, 2]);
  expect(getSplatRayOnCPU(camera, [0.5, 0.5])).toEqual({
    origin: [8191.5, 0, 0],
    direction: [0, 0, 1]
  });
});
const CENTRE = [16.5, 16.5] as const;

function unitScene(positions: number[], scales = [1, 1, 1]): SplatReferenceScene {
  const rowCount = positions.length / 3;
  return {
    positions,
    scales: Array.from({length: rowCount}, () => scales).flat(),
    rotations: Array.from({length: rowCount}, () => [1, 0, 0, 0]).flat(),
    opacities: new Float64Array(rowCount).fill(1)
  };
}

// Absolute tolerance 1e-12 for hand-derived values in ordinary-scale fixtures.
function expectClose(received: number, expected: number, label: string, tolerance = 1e-12) {
  expect(Number.isFinite(received), `${label}: expected ${expected}, received ${received}`).toBe(
    true
  );
  expect(
    Math.abs(received - expected),
    `${label}: expected ${expected}, received ${received}`
  ).toBeLessThanOrEqual(tolerance);
}

it('projects the isotropic splat and recovers its on-axis ray maximum', () => {
  const camera = SPLAT_TEST_PERSPECTIVE_CAMERA;
  const frame = computeSplatFrameOnCPU(SPLAT_TEST_ISOTROPIC_SCENE, camera, SPLAT_TEST_IMAGE_SIZE);
  const [meanX, meanY, depth, conicX, conicCross, conicY, amplitude, radius] = frame.recordsFloat64;
  // Omitting the low pass, scaling by depth instead of depth squared, and half-pixel shifts fail.
  const variance = ((16.5 * 0.25) / 2) ** 2 + 0.3;
  expect([meanX, meanY, depth, radius]).toEqual([16.5, 16.5, 2, 7]);
  expectClose(conicX, 1 / variance, 'conic A');
  expectClose(conicY, 1 / variance, 'conic C');
  expectClose(conicCross, 0, 'conic B');
  expect(amplitude).toBe(0.8);
  expect(frame.records).toEqual(Float32Array.from(frame.recordsFloat64));
  const sample = compositeSplatPositionOnCPU(frame, CENTRE);
  expectClose(sample.opacity, 0.8, 'centre opacity');
  expectClose(sample.contributions[0].depth, 2, 'centre depth');

  const ray = getSplatRayOnCPU(camera, CENTRE);
  // Precision is I / 0.25², so the ray maximum is the dot product with centre minus eye.
  const rayMaximum = ray.direction.reduce(
    (distance, component, axis) =>
      distance + component * (SPLAT_TEST_ISOTROPIC_SCENE.positions[axis] - ray.origin[axis]),
    0
  );
  expectClose(rayMaximum, depth, 'ray maximum');
  expect(unprojectSplatPositionOnCPU(camera, CENTRE, rayMaximum)).toEqual([0, 2, 0]);
  const image = compositeSplatImageOnCPU(frame);
  expect(image[16 * frame.width + 16]).toEqual(sample);
  expect(image[0]).toEqual({contributions: [], opacity: 0, transmittance: 1});
});

it('sorts the two sheets by depth, blends their opacity, and yields expected and median depth', () => {
  const frame = computeSplatFrameOnCPU(
    SPLAT_TEST_TWO_SHEETS_SCENE,
    SPLAT_TEST_PERSPECTIVE_CAMERA,
    SPLAT_TEST_IMAGE_SIZE
  );
  // The back sheet is scene row 0. Walking in input order would overweight depth 5.
  const sample = compositeSplatPositionOnCPU(frame, CENTRE);
  expect(sample.contributions.map(contribution => contribution.row)).toEqual([1, 0]);
  expectClose(sample.opacity, 0.94, 'two-sheet opacity');
  expectClose(sample.contributions[1].transmittanceBefore, 0.6, 'incoming transmittance');
  const weightedDepth = sample.contributions.reduce(
    (total, contribution) => total + contribution.weight * contribution.depth,
    0
  );
  expectClose(weightedDepth / sample.opacity, (0.4 * 2 + 0.54 * 5) / 0.94, 'expected depth');
  const median = sample.contributions.find(
    contribution => contribution.transmittanceBefore * (1 - contribution.alpha) <= 0.5
  );
  expect(median?.depth).toBe(5);
});

it('swaps the diagonal conic entries of an anisotropic splat under a quarter-turn', () => {
  const frame = computeSplatFrameOnCPU(
    SPLAT_TEST_ANISOTROPIC_SCENE,
    SPLAT_TEST_PERSPECTIVE_CAMERA,
    SPLAT_TEST_IMAGE_SIZE
  );
  const nearConic = 1 / (((16.5 * 0.5) / 3) ** 2 + 0.3);
  const farConic = 1 / (((16.5 * 0.125) / 3) ** 2 + 0.3);
  expectClose(frame.recordsFloat64[3], nearConic, 'unrotated A');
  expectClose(frame.recordsFloat64[5], farConic, 'unrotated C');
  expectClose(frame.recordsFloat64[11], farConic, 'rotated A');
  expectClose(frame.recordsFloat64[13], nearConic, 'rotated C');
  expect(compositeSplatPositionOnCPU(frame, CENTRE).contributions.map(value => value.row)).toEqual([
    0, 1
  ]);
});

it('restricts a tilted Gaussian to the slice, shifting the mean and omitting the low pass', () => {
  const camera: GPUSplatCamera = {
    kind: 'slice',
    viewMatrix: IDENTITY,
    principalPoint: [4, 4],
    pixelSize: [2, 0.5]
  };
  const angle = Math.PI / 8;
  const frame = computeSplatFrameOnCPU(
    {
      positions: [0, 0, 1, 0, 0, 1],
      scales: [1, 1, 1, 2, 1, 1],
      rotations: [1, 0, 0, 0, Math.cos(angle), 0, Math.sin(angle), 0],
      opacities: [0.8, 0.8]
    },
    camera,
    {width: 8, height: 8, lowPassVariance: 20}
  );
  expectClose(frame.recordsFloat64[6], 0.8 * Math.exp(-0.5), 'one-sigma amplitude');
  expectClose(frame.recordsFloat64[3], 4, 'isotropic slice A');
  expectClose(frame.recordsFloat64[5], 0.25, 'isotropic slice C');
  // Rotation gives scene x/z covariance -1.5 and both variances 2.5.
  // A projection would leave x at zero. The slice mean shifts by 1.5 / 2.5.
  expectClose(frame.recordsFloat64[8], 4 + 1.5 / 2.5 / 2, 'shifted mean x');
  expectClose(frame.recordsFloat64[11], 4 / (2.5 - 1.5 ** 2 / 2.5), 'conditioned conic A');
  expectClose(frame.recordsFloat64[14], 0.8 * Math.exp(-1 / 5), 'off-plane amplitude');
});

it('caps alpha at 0.99, uses a strict termination floor, and visits every slice sample', () => {
  const scene: SplatReferenceScene = {
    positions: [2, 2, 3, 2, 2, 1, 2, 2, 2, 2, 2, 4],
    scales: new Float64Array(12).fill(1),
    rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    opacities: [1, 1, 1, 1]
  };
  const frame = computeSplatFrameOnCPU(scene, ORTHOGRAPHIC_CAMERA, {width: 4, height: 4});
  const ordered = compositeSplatPositionOnCPU(frame, [2, 2], {transmittanceFloor: 1 - 0.99});
  expect(ordered.contributions.map(value => value.row)).toEqual([1, 2]);
  expect(ordered.contributions.map(value => value.alpha)).toEqual([0.99, 0.99]);
  expectClose(ordered.transmittance, 0.01 ** 2, 'ordered transmittance');
  // In float64, (1 - 0.99)^2 is slightly above the default floor of 1e-4.
  expect(compositeSplatPositionOnCPU(frame, [2, 2]).contributions.map(value => value.row)).toEqual([
    1, 2, 0
  ]);
  const unordered = compositeSplatPositionOnCPU(frame, [2, 2], {
    ordered: false,
    transmittanceFloor: 0.5
  });
  expect(unordered.contributions.map(value => value.weight)).toEqual([0.99, 0.99, 0.99, 0.99]);
  expectClose(unordered.opacity, 1 - 0.01 ** 4, 'unordered occupancy');
});

it('uses conservative tile coverage, includes right-hand tangencies and ignores CSR overflow in composites', () => {
  const scene: SplatReferenceScene = {
    positions: [1, 1, 2, 2, 2, -1, 7, 0, 0],
    scales: [0.5, 0.5, 0.5, 1, 1, 1, 1, 1, 1],
    rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    opacities: [1, 1, 1]
  };
  const settings = {width: 6, height: 6, tileSize: 3, lowPassVariance: 0, supportSigma: 1};
  const full = computeSplatFrameOnCPU(scene, ORTHOGRAPHIC_CAMERA, settings);
  // Row 1 ends exactly at x = y = 3, so it belongs to all four tiles.
  // Row 2 begins at x = 6 and is entirely outside the image.
  expect([...full.tileOffsets]).toEqual([0, 2, 3, 4, 5]);
  expect([...full.sceneRows]).toEqual([1, 0, 1, 1, 1]);
  expect(full.recordsFloat64[23]).toBe(0);
  const bounded = computeSplatFrameOnCPU(scene, ORTHOGRAPHIC_CAMERA, {
    ...settings,
    pairCapacity: 2
  });
  expect([bounded.count, bounded.requiredCount, bounded.overflow]).toEqual([2, 5, 1]);
  expect([...bounded.tileOffsets]).toEqual([0, 2, 2, 2, 2]);
  expect([...bounded.sceneRows]).toEqual([1, 0]);

  const position = [3, 1] as const;
  const options = {minimumAlpha: 0.0001};
  expect(
    compositeSplatPositionOnCPU(bounded, position, options).contributions.map(value => value.row)
  ).toEqual([1]);
  const unclipped = compositeSplatPositionOnCPU(full, position, {...options, clipToSupport: false});
  expect(unclipped.contributions.map(value => value.row)).toEqual([1, 0]);
  expectClose(unclipped.contributions[1].alpha, Math.exp(-8), 'discarded tail');
  // The tile includes row 0 even at x = 2.5, beyond that row's support square.
  expect(
    compositeSplatPositionOnCPU(full, [2.5, 1], options).contributions.map(value => value.row)
  ).toEqual([1, 0]);
  expect(compositeSplatPositionOnCPU(full, [6, 1]).contributions).toEqual([]);
});

it('handles masks, invalid rows, depth culling, empty inputs and zero capacity', () => {
  const camera = SPLAT_TEST_PERSPECTIVE_CAMERA;
  const options = {...SPLAT_TEST_IMAGE_SIZE, pairCapacity: 0};
  const maskedInvalid = {...SPLAT_TEST_INVALID_SCENE, mask: [0, 1, 1, 1, 1, 0]};
  const invalid = computeSplatFrameOnCPU(SPLAT_TEST_INVALID_SCENE, camera, options);
  expect([invalid.invalidCount, invalid.count, invalid.requiredCount, invalid.overflow]).toEqual([
    5, 0, 0, 0
  ]);
  expect(invalid.recordsFloat64).toEqual(new Float64Array(48));
  expect(computeSplatFrameOnCPU(maskedInvalid, camera, options).invalidCount).toBe(4);
  const empty = computeSplatFrameOnCPU(SPLAT_TEST_EMPTY_SCENE, camera, options);
  expect([empty.records.length, empty.requiredCount, empty.invalidCount]).toEqual([0, 0, 0]);
  expect(empty.tileOffsets).toEqual(new Uint32Array(10));
  const valid = computeSplatFrameOnCPU(SPLAT_TEST_ISOTROPIC_SCENE, camera, options);
  expect([valid.count, valid.requiredCount, valid.overflow]).toEqual([0, 4, 1]);
  const culled = computeSplatFrameOnCPU(SPLAT_TEST_ISOTROPIC_SCENE, {...camera, near: 3}, options);
  expect([culled.requiredCount, culled.invalidCount, culled.recordsFloat64[7]]).toEqual([0, 0, 0]);
  expect(() =>
    computeSplatFrameOnCPU({...SPLAT_TEST_ISOTROPIC_SCENE, scales: []}, camera, options)
  ).toThrow(/^splat-reference scene.scales must have 3 values/);
});

it('unprojects position and camera depth for perspective, nadir and vertical sections', () => {
  const camera = SPLAT_TEST_PERSPECTIVE_CAMERA;
  const point = unprojectSplatPositionOnCPU(camera, [24.75, 8.25], 4);
  for (const [axis, expected] of [2, 4, 2].entries()) {
    expectClose(point[axis], expected, `perspective scene coordinate ${axis}`);
  }
  const nadir = getSplatRayOnCPU(SPLAT_TEST_TERRAIN_NADIR_CAMERA, [2.5, 4.5]);
  expect(nadir).toEqual({origin: [2.5, 3.5, 8], direction: [0, 0, -1]});
  expect(unprojectSplatPositionOnCPU(SPLAT_TEST_TERRAIN_NADIR_CAMERA, [2.5, 4.5], 3.5)).toEqual([
    2.5, 3.5, 4.5
  ]);
  const section = getSplatRayOnCPU(SPLAT_TEST_VERTICAL_SECTION.camera, [2, 4]);
  expect(section).toEqual({origin: [0, 0.5, 2], direction: [-1, 0, 0]});
  const frame = computeSplatFrameOnCPU(
    SPLAT_TEST_TERRAIN_SCENE,
    SPLAT_TEST_TERRAIN_NADIR_CAMERA,
    SPLAT_TEST_TERRAIN_GRID
  );
  expect(compositeSplatPositionOnCPU(frame, [2.5, 4.5]).contributions[0].depth).toBe(3.5);
});

it('packs deterministic scenes in the decoded GPU column formats', () => {
  const packed = packSplatTestScene(makeSplatTestRandomScene());
  expect(packed).toEqual(packSplatTestScene(makeSplatTestRandomScene()));
  expect(packed.positions).not.toEqual(packSplatTestScene(makeSplatTestRandomScene(42)).positions);
  expect(packed.opacities).toHaveLength(200);
  expect(packed.positions).toHaveLength(600);
  expect(packed.scales).toHaveLength(600);
  expect(packed.rotations).toHaveLength(800);
  expect(packed.colors).toHaveLength(800);
  expect(packed.semanticIds).toBeInstanceOf(Uint32Array);
  expect(packed.mask).toEqual(new Uint32Array(200).fill(1));
  expect(packSplatTestColorsAsUnorm8([0, 0.5, 1, 1])).toEqual(new Uint8Array([0, 128, 255, 255]));
});

it('matches NumPy projected covariance for 20 off-axis Gaussians in a rotated camera', () => {
  const camera: GPUSplatCamera = {
    ...oracle.camera,
    kind: 'perspective',
    focalLength: [oracle.camera.focalLength[0], oracle.camera.focalLength[1]],
    principalPoint: [oracle.camera.principalPoint[0], oracle.camera.principalPoint[1]]
  };
  const frame = computeSplatFrameOnCPU(
    {
      positions: oracle.entries.flatMap(entry => entry.position),
      scales: oracle.entries.flatMap(entry => entry.scales),
      rotations: oracle.entries.flatMap(entry => entry.rotation),
      opacities: oracle.entries.map(() => 0.75)
    },
    camera,
    {...oracle.options, cameraPrecision: 'authored'}
  );
  expect(frame.invalidCount).toBe(0);
  for (const [row, entry] of oracle.entries.entries()) {
    const [conicA, conicB, conicC, , radius] = frame.recordsFloat64.subarray(
      row * 8 + 3,
      row * 8 + 8
    );
    expect(radius, `NumPy row ${row} should be visible`).toBeGreaterThan(0);
    const determinant = conicA * conicC - conicB ** 2;
    const actual = [conicC / determinant, -conicB / determinant, conicA / determinant];
    for (const [entryIndex, expected] of entry.covariance.entries()) {
      // Relative tolerance 2e-12, with a 2e-12 absolute floor for cross-covariance near zero.
      expectClose(
        actual[entryIndex],
        expected,
        `NumPy row ${row} covariance ${entryIndex}`,
        2e-12 * Math.max(1, Math.abs(expected))
      );
    }
  }
});

it('keeps a sphere on the same side of a tile boundary under rotation', () => {
  const options = {width: 16, height: 16, tileSize: 8, lowPassVariance: 0, pairCapacity: 1};
  const scene = unitScene([4, 4, 1]);
  const base = computeSplatFrameOnCPU(scene, ORTHOGRAPHIC_CAMERA, options);
  const rotated = computeSplatFrameOnCPU(
    {...scene, rotations: [0, 1, 1, 1]},
    ORTHOGRAPHIC_CAMERA,
    options
  );
  expect(rotated.recordsFloat64).toEqual(base.recordsFloat64);
  expect([rotated.recordsFloat64[7], rotated.requiredCount, rotated.overflow]).toEqual([3, 1, 0]);
  expect([...rotated.tileOffsets]).toEqual([0, 1, 1, 1, 1]);

  // A genuine change in extent must still round up, even very close to the integer.
  const scale = 1 + 2 ** -24;
  const larger = computeSplatFrameOnCPU(
    {...scene, scales: [scale, scale, scale], rotations: [0, 1, 1, 1]},
    ORTHOGRAPHIC_CAMERA,
    options
  );
  expect([larger.recordsFloat64[7], larger.requiredCount, larger.overflow]).toEqual([4, 4, 1]);
});

it('keeps float64 depth order and rebuilds packed pair order when uploaded depths tie', () => {
  const camera = {
    ...ORTHOGRAPHIC_CAMERA,
    viewMatrix: IDENTITY.map((value, word) => (word === 14 ? 1000 : value)),
    near: 0,
    far: 1001
  };
  const scene = {...unitScene([0.5, 0.5, 2 ** -16, 0.5, 0.5, 0]), opacities: [0.75, 0.75]};
  const frame = computeSplatFrameOnCPU(scene, camera, {width: 1, height: 1});
  const packed = packSplatReferenceFrameForGPU(frame);
  expect([packed.records[2], packed.records[10]]).toEqual([1000, 1000]);
  expect([...frame.sceneRows]).toEqual([1, 0]);
  expect([...packed.sceneRows]).toEqual([0, 1]);
  expect([...packed.tileOffsets]).toEqual([0, 2]);
  expect(compositeSplatPositionOnCPU(frame, [0.5, 0.5]).contributions[0].row).toBe(1);
});

it('retains a rotated thin Gaussian in float64 and rejects a misleading float32 upload', () => {
  const camera = {
    kind: 'slice',
    viewMatrix: IDENTITY,
    pixelSize: [1, 1],
    principalPoint: [0, 0]
  } as const;
  const scene = {...unitScene([0.5, 0.5, 0], [100, 1 / 1024, 1]), rotations: [3, 0, 0, 1]};
  const frame = computeSplatFrameOnCPU(scene, camera, {width: 64, height: 64});
  const position = [40.5, 30.5] as const;
  // The displacement travels 50 pixels along the major axis. The closed form Q is (50/100)^2.
  expectClose(
    compositeSplatPositionOnCPU(frame, position).opacity,
    Math.exp(-0.125),
    'float64 slice opacity',
    2e-7
  );
  const [conicA, conicB, conicC] = frame.records.slice(3, 6);
  expect(conicA * 40 ** 2 + 2 * conicB * 40 * 30 + conicC * 30 ** 2).toBe(37.5);
  expect(() => packSplatReferenceFrameForGPU(frame)).toThrow(
    /^splat-reference row 0 conic cannot preserve the quadratic in float32/
  );
});

it('addresses an asymmetric image in row-major order', () => {
  const frame = computeSplatFrameOnCPU(
    unitScene([2.5, 0.5, 1], [0.125, 0.125, 0.125]),
    ORTHOGRAPHIC_CAMERA,
    {width: 3, height: 2, lowPassVariance: 0}
  );
  expect(compositeSplatImageOnCPU(frame).map(sample => sample.opacity)).toEqual([
    0, 0, 0.99, 0, 0, 0
  ]);
});

it('rejects a nonrigid camera before projecting, unprojecting or forming a ray', () => {
  const camera = {...ORTHOGRAPHIC_CAMERA, viewMatrix: [2, ...IDENTITY.slice(1)]};
  const message = /^splat-reference camera.viewMatrix must be a rigid transform/;
  expect(() =>
    computeSplatFrameOnCPU(unitScene([0.5, 0.5, 1]), camera, {width: 3, height: 2})
  ).toThrow(message);
  expect(() => unprojectSplatPositionOnCPU(camera, [0.5, 0.5], 1)).toThrow(message);
  expect(() => getSplatRayOnCPU(camera, [0.5, 0.5])).toThrow(message);
});

it('rebuilds the tile sentinel when packing rounds a record outside the image', () => {
  const frame = computeSplatFrameOnCPU(
    unitScene([2 - 2 ** -25, 0.5, 1], [0.125, 0.125, 0.125]),
    ORTHOGRAPHIC_CAMERA,
    {width: 1, height: 1, tileSize: 1, lowPassVariance: 0}
  );
  expect([frame.count, ...frame.tileOffsets]).toEqual([1, 0, 1]);
  expect(frame.records[0]).toBe(2);
  const packed = packSplatReferenceFrameForGPU(frame);
  expect([packed.count, packed.requiredCount, packed.overflow, ...packed.tileOffsets]).toEqual([
    0, 0, 0, 0, 0
  ]);
  expect(packed.records).toEqual(new Float32Array(8));
});

it('preserves the integer support of a circular flat splat rotated about its normal', () => {
  const options = {
    width: 16,
    height: 16,
    tileSize: 8,
    lowPassVariance: 0,
    supportSigma: 3,
    pairCapacity: 1
  };
  const base = unitScene([4, 4, 1], [1, 1, 0.25]);
  const rotated = {...base, rotations: [1, 0, 0, 6]};
  const expected = computeSplatFrameOnCPU(base, ORTHOGRAPHIC_CAMERA, options);
  const frame = computeSplatFrameOnCPU(rotated, ORTHOGRAPHIC_CAMERA, options);
  expect([frame.recordsFloat64[7], frame.requiredCount, frame.overflow]).toEqual([3, 1, 0]);
  expect(frame.recordsFloat64).toEqual(expected.recordsFloat64);
  expect([...frame.tileOffsets]).toEqual([0, 1, 1, 1, 1]);
  const wider = {...rotated, scales: [1 + 2 ** -24, 1 + 2 ** -24, 0.25]};
  const larger = computeSplatFrameOnCPU(wider, ORTHOGRAPHIC_CAMERA, options);
  expect([larger.recordsFloat64[7], larger.requiredCount, larger.overflow]).toEqual([4, 4, 1]);
});

it('keeps a tilted circular splat at its exact integer support radius', () => {
  const scene = {...unitScene([4, 4, 1], [1, 1, 0.25]), rotations: [1, 1, -6, 6]};
  const options = {width: 16, height: 16, tileSize: 8, pairCapacity: 1, lowPassVariance: 0};
  const frame = packSplatReferenceFrameForGPU(
    computeSplatFrameOnCPU(scene, ORTHOGRAPHIC_CAMERA, options)
  );
  expect([frame.records[7], frame.count, frame.requiredCount, frame.overflow]).toEqual([
    3, 1, 1, 0
  ]);
  expect([...frame.tileOffsets]).toEqual([0, 1, 1, 1, 1]);
});

it('decodes camera words even when packing only rounds the rotation or clip bounds', () => {
  const zRounded = {
    ...ORTHOGRAPHIC_CAMERA,
    viewMatrix: IDENTITY.map((value, word) => (word === 10 ? 1 - 2 ** -26 : value)),
    principalPoint: [0.5, 0.5] as const,
    near: 1,
    far: 2
  };
  const options = {width: 1, height: 1};
  const centred = unitScene([0, 0, 1]);
  expect(
    computeSplatFrameOnCPU(centred, zRounded, {...options, cameraPrecision: 'authored'}).count
  ).toBe(0);
  const kept = packSplatReferenceFrameForGPU(computeSplatFrameOnCPU(centred, zRounded, options));
  expect([kept.count, ...kept.records.slice(0, 3)]).toEqual([1, 0.5, 0.5, 1]);

  const xRounded = {
    ...ORTHOGRAPHIC_CAMERA,
    viewMatrix: [1 + 2 ** -25, ...IDENTITY.slice(1)],
    principalPoint: [-8191, 0.5] as const,
    far: 2
  };
  const offset = unitScene([8191.5, 0, 2]);
  expect(
    computeSplatFrameOnCPU(offset, xRounded, {...options, cameraPrecision: 'authored'}).records[0]
  ).toBe(0.500244140625);
  const retained = packSplatReferenceFrameForGPU(
    computeSplatFrameOnCPU(offset, {...xRounded, far: 2 - 2 ** -25}, options)
  );
  expect([retained.count, ...retained.records.slice(0, 3)]).toEqual([1, 0.5, 0.5, 2]);
});

it('keeps a sphere on the translated packed far plane', () => {
  const scene = unitScene([0, 0, 1]);
  const camera = {
    ...ORTHOGRAPHIC_CAMERA,
    viewMatrix: IDENTITY.map((value, word) => (word === 14 ? 0.4 : value)),
    principalPoint: [0.5, 0.5] as const,
    near: 0,
    far: 1.4
  };
  const options = {width: 1, height: 1};
  const packed = packSplatReferenceFrameForGPU(computeSplatFrameOnCPU(scene, camera, options));
  expect([packed.count, packed.records[2]]).toEqual([1, Math.fround(1.4)]);
  expect(
    computeSplatFrameOnCPU(scene, camera, {...options, cameraPrecision: 'authored'}).count
  ).toBe(1);
  const belowAuthoredDepth = {...camera, far: 1.4 - 2 ** -26};
  expect(
    computeSplatFrameOnCPU(scene, belowAuthoredDepth, {...options, cameraPrecision: 'authored'})
      .count
  ).toBe(0);
});

it.each([
  1 / 255,
  2 ** -55
])('retains the exact opacity of a single accepted contribution %s', alpha => {
  const frame = computeSplatFrameOnCPU(
    {...unitScene([0.5, 0.5, 1]), opacities: [alpha]},
    ORTHOGRAPHIC_CAMERA,
    {width: 1, height: 1}
  );
  for (const ordered of [true, false]) {
    const sample = compositeSplatPositionOnCPU(frame, [0.5, 0.5], {
      ordered,
      minimumAlpha: alpha === 1 / 255 ? undefined : 0
    });
    expect(sample.contributions).toHaveLength(1);
    expect(sample.contributions[0].alpha).toBe(alpha);
    expect(sample.opacity).toBe(alpha);
    expect(sample.opacity >= alpha).toBe(true);
  }
});

it('distinguishes a tile tangency from the immediately preceding float64 centre', () => {
  const scene = unitScene([2, 0.5, 1], [2, 2, 2]);
  const options = {width: 16, height: 1, tileSize: 8, lowPassVariance: 0, pairCapacity: 1};
  const camera = {
    ...ORTHOGRAPHIC_CAMERA,
    viewMatrix: IDENTITY.map((value, word) => (word === 12 ? -(2 ** -52) : value))
  };
  const belowEdge = computeSplatFrameOnCPU(scene, camera, options);
  expect(belowEdge.recordsFloat64[0]).toBe(2 - 2 ** -52);
  expect([belowEdge.recordsFloat64[7], belowEdge.requiredCount, belowEdge.overflow]).toEqual([
    6, 1, 0
  ]);
  expect(compositeSplatPositionOnCPU(belowEdge, [8.5, 0.5]).contributions).toEqual([]);
  const tangent = computeSplatFrameOnCPU(scene, ORTHOGRAPHIC_CAMERA, options);
  expect([tangent.requiredCount, tangent.overflow]).toEqual([2, 1]);
  // The point is outside the square but in a conservatively listed tile.
  expectClose(
    compositeSplatPositionOnCPU(tangent, [8.5, 0.5]).opacity,
    Math.exp(-0.5 * (6.5 / 2) ** 2),
    'tangent tile opacity'
  );
});

it('grows an uncapped upload when packed support adds a pair and preserves an explicit cap', () => {
  const scene = unitScene([7, 0.5, 1]);
  const camera = {
    ...ORTHOGRAPHIC_CAMERA,
    viewMatrix: IDENTITY.map((value, word) => (word === 12 ? -(2 ** -25) : value))
  };
  const options = {width: 16, height: 1, tileSize: 8, lowPassVariance: 0, supportSigma: 1};
  const uncapped = computeSplatFrameOnCPU(scene, camera, options);
  expect([uncapped.count, uncapped.requiredCount, uncapped.overflow]).toEqual([1, 1, 0]);
  const packed = packSplatReferenceFrameForGPU(uncapped);
  expect(packed.records[0]).toBe(7);
  expect([packed.count, packed.requiredCount, packed.overflow]).toEqual([2, 2, 0]);
  expect([...packed.tileOffsets]).toEqual([0, 1, 2]);
  const capped = packSplatReferenceFrameForGPU(
    computeSplatFrameOnCPU(scene, camera, {...options, pairCapacity: 1})
  );
  expect([capped.count, capped.requiredCount, capped.overflow]).toEqual([1, 2, 1]);
  expect([...capped.tileOffsets]).toEqual([0, 1, 1]);
});

it('compares nadir elevations directly at the collapsed float32 depth boundary', () => {
  const grid = {width: 1, height: 1, westEdge: 0, northEdge: 1, cellSize: 1};
  const camera = getSplatNadirCamera(grid, {topElevation: 1000, bottomElevation: 100});
  const retained = computeSplatFrameOnCPU(unitScene([0.5, 0.5, 100]), camera, grid);
  const culled = computeSplatFrameOnCPU(unitScene([0.5, 0.5, 100 - 2 ** -17]), camera, grid);
  expect([retained.count, retained.records[2], culled.count]).toEqual([1, 900, 0]);
});
