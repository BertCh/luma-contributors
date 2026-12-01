// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUSplatRayGridParameterValues,
  getGPUSplatSkyViewFactorParameterValues,
  getSplatSkyDirectionOnCPU,
  GPUSplatRaycast,
  GPUSplatRayGrid,
  GPUSplatSkyViewFactor,
  GPU_SPLAT_SKY_VIEW_STATUS,
  type GPUSplatRayGridSettings,
  type GPUSplatSkyViewFactorProps
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  expectRaycastNumber,
  uploadRaycastGrid,
  uploadRaycastScene
} from './gpu-splat-raycast-test-utils';
import oracle from './gpu-splat-sky-view-factor-oracle.json';
import {castSplatRayOnCPU} from './reference/splat-ray-reference';
import {packSplatTestScene} from './reference/splat-test-scenes';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;
type Vector = readonly [number, number, number];
type SplatRow = {position: Vector; scale: Vector; opacity: number};

function makeScene(rows: readonly SplatRow[]) {
  return packSplatTestScene({
    positions: rows.flatMap(row => row.position),
    scales: rows.flatMap(row => row.scale),
    rotations: rows.flatMap(() => [1, 0, 0, 0]),
    opacities: rows.map(row => row.opacity)
  });
}

function uploadScene(
  fixture: SpatialFixture,
  rows: readonly SplatRow[],
  gridSettings: GPUSplatRayGridSettings = {
    origin: [-50000, -50000, -10],
    cellSize: 100000,
    supportSigma: 0.1
  }
) {
  const scene = makeScene(rows);
  const grid = uploadRaycastGrid(fixture, scene, gridSettings, [1, 1, 1]);
  return {scene: uploadRaycastScene(fixture, scene), rayGrid: grid.port, grid};
}

function addSkyView(
  fixture: SpatialFixture,
  scene: Pick<GPUSplatSkyViewFactorProps, 'scene' | 'rayGrid'>,
  settings: Pick<
    GPUSplatSkyViewFactorProps,
    | 'id'
    | 'directionCount'
    | 'weighting'
    | 'sectorCount'
    | 'startOffset'
    | 'maximumDistance'
    | 'minimumAlpha'
  > & {uploadLiteralSettings?: boolean},
  targetValues: readonly Vector[] = [[0, 0, 0]],
  normalValues?: readonly Vector[]
) {
  const targets = fixture.view('float32x3', Float32Array.from(targetValues.flat()));
  const normals = normalValues
    ? fixture.view('float32x3', Float32Array.from(normalValues.flat()))
    : undefined;
  const targetCount = targetValues.length;
  const sky = fixture.view('float32', new Float32Array(targetCount).fill(-123));
  const rose = settings.sectorCount
    ? fixture.view('float32', new Float32Array(targetCount * settings.sectorCount).fill(-123))
    : undefined;
  const validity = fixture.view('uint32', new Uint32Array(targetCount).fill(0xffffffff));
  const targetStatus = fixture.view('uint32', new Uint32Array(targetCount).fill(0xffffffff));
  const loss = fixture.view('uint32', Uint32Array.of(0xffffffff));
  const invalid = fixture.view('uint32', Uint32Array.of(0xffffffff));
  const approximation = fixture.view('uint32', Uint32Array.of(0xffffffff));
  const {uploadLiteralSettings, ...skySettings} = settings;
  const raySettings = {maximumDistance: 50000, ...skySettings};
  const parameters = fixture.view('float32', getGPUSplatSkyViewFactorParameterValues(raySettings));
  fixture.graph.add(
    new GPUSplatSkyViewFactor({
      ...scene,
      ...raySettings,
      targets: targets.view,
      normals: normals?.view,
      parameters: uploadLiteralSettings ? undefined : parameters.view,
      output: {
        skyViewFactors: sky.view,
        openness: rose?.view,
        validity: validity.view,
        targetStatus: targetStatus.view,
        status: {
          candidateOverflow: loss.view,
          invalidCount: invalid.view,
          approximation: approximation.view
        }
      }
    })
  );
  return {
    targets,
    normals,
    parameters,
    approximation,
    async read() {
      const [factors, openness, valid, codes, overflow, invalidCount, approximationFlag] =
        await Promise.all([
          readFloats(sky.buffer),
          rose && readFloats(rose.buffer),
          readIntegers(validity.buffer),
          readIntegers(targetStatus.buffer),
          readIntegers(loss.buffer),
          readIntegers(invalid.buffer),
          readIntegers(approximation.buffer)
        ]);
      return {factors, openness, valid, codes, overflow, invalidCount, approximationFlag};
    }
  };
}

it('normalizes either open-sky weighting exactly and includes half the projected hemisphere of a wall', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadScene(fixture, []);
    const positions = [
      [0, 0, 0],
      [1, 0, 2],
      [1, 0, 3],
      [1, 0, 4]
    ] as const;
    const normals = [
      [0, 0, 1],
      [2, 0, 0],
      [0, 0, -1],
      [2, 0, 7]
    ] as const;
    const cosine = addSkyView(
      fixture,
      scene,
      {id: 'cosine', directionCount: 31},
      positions,
      normals
    );
    const uniform = addSkyView(
      fixture,
      scene,
      {id: 'uniform', directionCount: 31, weighting: 'uniform'},
      positions,
      normals
    );
    const grazing = addSkyView(
      fixture,
      scene,
      {id: 'grazing-sky', directionCount: 1},
      [
        [0, 0, 0],
        [0, 0, 0]
      ],
      [
        [2 ** -13, 0, -1],
        [0, 0, -1]
      ]
    );
    await fixture.run();
    // All T equal one. Uniform folds 31 exact ones / 31. Cosine uses the identical
    // projected sums in numerator and denominator, then scales by (1 + n.z) / 2. The tilted
    // normal pins the float32 result from the power-of-two normalization in 8a7fbbd7f.
    // Renormalizing only to the visible part of the local sky gives the
    // wall a wrong factor of one; it projects half of the hemisphere of a horizontal plane.
    expect(await cosine.read()).toMatchObject({
      factors: [1, 0.5, 0, 0.9807619452476501],
      valid: [1, 1, 1, 1],
      codes: [0, 0, 0, 0],
      overflow: [0],
      invalidCount: [0]
    });
    expect(await uniform.read()).toMatchObject({
      factors: [1, 1, 1, 1],
      valid: [1, 1, 1, 1],
      codes: [0, 0, 0, 0],
      overflow: [0],
      invalidCount: [0]
    });
    const grazingResult = await grazing.read();
    expect(grazingResult).toMatchObject({valid: [1, 1], codes: [0, 0]});
    const normalLength = Math.hypot(2 ** -13, 1);
    const expectedGrazing = Math.fround(2 ** -26 / (2 * normalLength * (normalLength + 1)));
    // The direct subtraction rounds the z component to -1 and returns zero. Allow 1e-14
    // on the rationalized 3.72529e-9 result for float32 normal normalization and division.
    expectRaycastNumber(grazingResult.factors[0], expectedGrazing, 1e-14, 'near-downward normal');
    expect(grazingResult.factors[1]).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes projected and solid-angle sky fractions of an opaque infinite-strip canyon', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // The opening is an infinite strip at height h and width w. A ray sees the strip if
    // z >= (2h/w)|x| on the unit hemisphere. The cosine measure projects to uniform area on
    // the xy disk. In the disk the visible strip becomes the ellipse
    // (1+(2h/w)^2)x^2 + y^2 <= 1, hence its view factor is cos(atan(2h/w)).
    // For w = 2 and h = 1, the solid-angle measure instead keeps half of the angles in
    // the xz plane (independently of y), giving 0.5. Using it for cosine fails by 0.207.
    const walls: SplatRow[] = [-1, 1].flatMap(east =>
      Array.from({length: 2}, () => ({
        position: [east, 0, 0],
        scale: [0.01, 1e7, 10],
        opacity: 1
      }))
    );
    const scene = uploadScene(fixture, walls);
    const {
      directionCount,
      cosine: exactCosine,
      uniform: exactUniform,
      sampledCosine,
      sampledUniform
    } = oracle.canyon;
    const cosine = addSkyView(fixture, scene, {id: 'canyon-cosine', directionCount});
    const uniform = addSkyView(fixture, scene, {
      id: 'canyon-uniform',
      directionCount,
      weighting: 'uniform'
    });
    await fixture.run();
    const cosineResult = await cosine.read();
    const uniformResult = await uniform.read();
    expect(cosineResult).toMatchObject({valid: [1], codes: [0], overflow: [0], invalidCount: [0]});
    expect(uniformResult).toMatchObject({valid: [1], codes: [0], overflow: [0], invalidCount: [0]});
    // SciPy/NumPy find quadrature errors 0.00035 (cosine) and 0.00122 (uniform).
    // Allow 0.001 beyond the ideal sampled result for finite thickness, finite length and
    // residual (at most 0.0001) transmission of two capped responses.
    expectRaycastNumber(
      cosineResult.factors[0],
      exactCosine,
      Math.abs(sampledCosine - exactCosine) + 0.001,
      'canyon cosine fraction'
    );
    expectRaycastNumber(
      uniformResult.factors[0],
      exactUniform,
      Math.abs(sampledUniform - exactUniform) + 0.001,
      'canyon solid-angle fraction'
    );
  } finally {
    fixture.destroy();
  }
});

it('returns near zero under opaque sheets and half the sky under a one-sided ceiling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const full = uploadScene(
      fixture,
      Array.from({length: 4}, () => ({
        position: [0, 0, 1],
        scale: [1e7, 1e7, 0.01],
        opacity: 1
      }))
    );
    const half = uploadScene(
      fixture,
      Array.from({length: 4}, () => ({
        position: [1000, 0, 1],
        scale: [10000, 1e7, 0.01],
        opacity: 1
      }))
    );
    const opaque = addSkyView(fixture, full, {id: 'opaque', directionCount: 64});
    const oneSided = addSkyView(fixture, half, {
      id: 'one-sided',
      directionCount: oracle.halfPlane.directionCount,
      sectorCount: 4
    });
    await fixture.run();
    const fullResult = await opaque.read();
    const halfResult = await oneSided.read();
    expect(fullResult).toMatchObject({valid: [1], codes: [0], overflow: [0], invalidCount: [0]});
    expect(halfResult).toMatchObject({valid: [1], codes: [0], overflow: [0], invalidCount: [0]});
    // Four layers of the 0.99 alpha cap leave 0.01^4. A single opaque-response
    // implementation would leave 0.01 and fail this closed form.
    expectRaycastNumber(fullResult.factors[0], 1e-8, 2e-10, 'four capped layers');
    expectRaycastNumber(
      halfResult.factors[0],
      0.5,
      Math.abs(oracle.halfPlane.sampledCosine - 0.5) + 0.001,
      'half-plane sky'
    );
    const sectorValues = halfResult.openness!;
    for (const [sectorIndex, expected] of [1e-8, 1, 1, 1e-8].entries()) {
      expectRaycastNumber(
        sectorValues[sectorIndex],
        expected,
        2e-7,
        `sector ${sectorIndex}, observed rose ${sectorValues}`
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('replays changed targets, start offset, distance and grid loss on the same compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadScene(fixture, [
      {position: [0, 0, 1], scale: [1e7, 1e7, 0.01], opacity: 0.5}
    ]);
    const result = addSkyView(fixture, scene, {directionCount: 64, sectorCount: 4}, [
      [0, 0, 0],
      [100000, 0, 0],
      [NaN, 0, 0]
    ]);
    await fixture.run();
    let values = await result.read();
    expect(values).toMatchObject({
      valid: [1, 0, 0],
      codes: [0, GPU_SPLAT_SKY_VIEW_STATUS.outsideGrid, GPU_SPLAT_SKY_VIEW_STATUS.invalidTarget],
      overflow: [0],
      invalidCount: [0],
      approximationFlag: [1]
    });
    expectRaycastNumber(values.factors[0], 0.5, 2e-6, 'half-opacity ceiling');
    expect(
      values.factors.slice(1).every(Number.isNaN),
      `expected missing invalid factors: ${values.factors}`
    ).toBe(true);
    expect(
      values.openness!.slice(4).every(Number.isNaN),
      `expected missing invalid rose entries: ${values.openness}`
    ).toBe(true);

    result.targets.buffer.write(new Float32Array([0, 0, 2, 0, 0, 0, 0, 0, 2]));
    await fixture.run();
    values = await result.read();
    expect(values).toMatchObject({
      valid: [1, 1, 1],
      codes: [0, 0, 0],
      overflow: [0],
      invalidCount: [0]
    });
    expect(values.factors[0]).toBe(1);
    expectRaycastNumber(values.factors[1], 0.5, 2e-6, 'moved beneath ceiling');
    expect(values.factors[2]).toBe(1);

    result.parameters.buffer.write(getGPUSplatSkyViewFactorParameterValues({maximumDistance: 0.5}));
    await fixture.run();
    expect((await result.read()).factors).toEqual([1, 1, 1]);

    result.parameters.buffer.write(
      getGPUSplatSkyViewFactorParameterValues({maximumDistance: 50000, startOffset: 150})
    );
    await fixture.run();
    expect((await result.read()).factors).toEqual([1, 1, 1]);

    scene.grid.complete.buffer.write(Uint32Array.of(0));
    result.approximation.buffer.write(Uint32Array.of(0xffffffff));
    await fixture.run();
    values = await result.read();
    expect(values).toMatchObject({
      valid: [0, 0, 0],
      codes: [4, 4, 4],
      overflow: [1],
      invalidCount: [0],
      approximationFlag: [1]
    });
    expect(
      values.factors.every(Number.isNaN),
      `expected missing truncated factors: ${values.factors}`
    ).toBe(true);
    scene.grid.complete.buffer.write(Uint32Array.of(1));
    await fixture.run();
    expect(await result.read()).toMatchObject({
      factors: [1, 1, 1],
      valid: [1, 1, 1],
      codes: [0, 0, 0],
      overflow: [0],
      invalidCount: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('rejects collapsed and overflowing live ray intervals and recovers on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadRaycastScene(fixture, makeScene([]));
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
    const grid = new GPUSplatRayGrid({
      scene,
      dimensions: [1, 1, 1],
      parameters: fixture.view(
        'float32',
        getGPUSplatRayGridParameterValues({origin: [-2, -2, -2], cellSize: 4})
      ).view,
      output: {
        cellOffsets: fixture.view('uint32', new Uint32Array(2)).view,
        sceneRows: fixture.view('uint32', new Uint32Array()).view,
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar(),
          complete: scalar(),
          invalidCount: scalar()
        }
      }
    });
    fixture.graph.add(grid);
    const result = addSkyView(
      fixture,
      {scene, rayGrid: grid.port},
      {directionCount: 1, sectorCount: 1}
    );
    const valid = {
      factors: [1],
      openness: [1],
      valid: [1],
      codes: [0],
      overflow: [0],
      invalidCount: [0]
    };
    await fixture.run();
    expect(await result.read()).toMatchObject(valid);

    const maximumFloat32 = Math.fround(3.4028234663852886e38);
    for (const [startOffset, maximumDistance] of [
      [1, 2 ** -25],
      [maximumFloat32, maximumFloat32]
    ]) {
      result.parameters.buffer.write(Float32Array.of(startOffset, maximumDistance, 0));
      await fixture.run();
      expect(await result.read(), `start ${startOffset}, length ${maximumDistance}`).toMatchObject({
        factors: [NaN],
        openness: [NaN],
        valid: [0],
        codes: [GPU_SPLAT_SKY_VIEW_STATUS.invalidTarget],
        overflow: [0],
        invalidCount: [0]
      });
    }

    // One float32 step above 1 is a valid segment and rewrites both missing outputs.
    result.parameters.buffer.write(
      getGPUSplatSkyViewFactorParameterValues({startOffset: 1, maximumDistance: 2 ** -23})
    );
    await fixture.run();
    expect(await result.read()).toMatchObject(valid);
  } finally {
    fixture.destroy();
  }
});

it('propagates each grid loss word independently on replay, including without targets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadScene(fixture, [
      {position: [0, 0, -1], scale: [0.25, 0.25, 0.25], opacity: 0.5},
      {position: [0, 0, 1], scale: [0, 1, 1], opacity: 1}
    ]);
    const unresolvedCount = fixture.view('uint32', Uint32Array.of(0));
    const sceneInvalidCount = fixture.view('uint32', Uint32Array.of(1));
    const rayGrid = {
      ...scene.rayGrid,
      status: {
        ...scene.rayGrid.status,
        unresolvedCount: unresolvedCount.view,
        invalidCount: sceneInvalidCount.view
      }
    };
    const input = {scene: scene.scene, rayGrid};
    const target = addSkyView(fixture, input, {directionCount: 1, sectorCount: 1});
    const empty = addSkyView(fixture, input, {id: 'empty-grid-loss', directionCount: 1}, []);
    const expectClear = async (invalidCount: number) => {
      expect(await target.read()).toMatchObject({
        factors: [1],
        openness: [1],
        valid: [1],
        codes: [0],
        overflow: [0],
        invalidCount: [invalidCount]
      });
      expect(await empty.read()).toMatchObject({overflow: [0], invalidCount: [invalidCount]});
    };
    await fixture.run();
    await expectClear(1);

    for (const [name, {buffer}, loss, clear] of [
      ['overflow', scene.grid.overflow, 1, 0],
      ['candidateOverflow', scene.grid.candidateOverflow, 1, 0],
      ['unresolvedCount', unresolvedCount, 1, 0],
      ['complete', scene.grid.complete, 0, 1]
    ] as const) {
      buffer.write(Uint32Array.of(loss));
      await fixture.run();
      expect(await target.read(), name).toMatchObject({
        factors: [NaN],
        openness: [NaN],
        valid: [0],
        codes: [GPU_SPLAT_SKY_VIEW_STATUS.truncatedWalk],
        overflow: [1],
        invalidCount: [1]
      });
      expect(await empty.read(), name).toMatchObject({overflow: [1], invalidCount: [1]});
      buffer.write(Uint32Array.of(clear));
      await fixture.run();
      await expectClear(1);
    }

    // Change only the supplied diagnostic to distinguish reusing the view from classifying rows.
    sceneInvalidCount.buffer.write(Uint32Array.of(0));
    await fixture.run();
    await expectClear(0);
  } finally {
    fixture.destroy();
  }
});

it('preserves the self-occlusion offset after translating targets by 8192 scene units', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const settings = {
      directionCount: 1,
      startOffset: 0.0005,
      maximumDistance: 1,
      uploadLiteralSettings: true
    };
    const results = [0, 8192].map(translation => {
      const position = [translation, translation, translation] as const;
      const scene = uploadScene(fixture, [{position, scale: [0.001, 0.001, 0.001], opacity: 0.5}], {
        origin: [translation - 1, translation - 1, translation - 1],
        cellSize: 4
      });
      return addSkyView(fixture, scene, {...settings, id: `offset-${translation}`}, [position]);
    });
    const direction = getSplatSkyDirectionOnCPU(1, 0);
    expect(
      direction.map(component => Math.fround(8192 + settings.startOffset * component))
    ).toEqual([8192, 8192, 8192]);
    // The peak is at t = 0. Starting at t = 0.0005 excludes it at either translation,
    // while rounding a translated absolute origin back to the centre would admit it.
    await fixture.run();
    for (const [index, result] of results.entries()) {
      const values = await result.read();
      expect(values, `translated case ${index}: ${JSON.stringify(values)}`).toMatchObject({
        factors: [1],
        valid: [1],
        codes: [0],
        overflow: [0],
        invalidCount: [0]
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps only lower grid faces inclusive, even when the absolute upper corner rounds out', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rounded = uploadScene(fixture, [], {origin: [1000, 0, 0], cellSize: Math.fround(0.2)});
    const roundedTarget = 1000.20001220703125;
    expect(Math.fround(1000 + Math.fround(0.2))).toBe(roundedTarget);
    const roundedResult = addSkyView(fixture, rounded, {id: 'rounded-face', directionCount: 1}, [
      [roundedTarget, 0.1, 0.1],
      [1000, 0.1, 0.1]
    ]);
    const tangent = uploadScene(
      fixture,
      [{position: [0.5, 1.125, 0.25], scale: [0.125, 0.125, 0.125], opacity: 0.5}],
      {origin: [0, 0, 0], cellSize: 1, supportSigma: 1}
    );
    // This splat only touches the excluded upper y face. Classifying the tangent target
    // as inside would publish an apparently clear value for an unindexed obstruction.
    const tangentResult = addSkyView(fixture, tangent, {id: 'tangent-face', directionCount: 1}, [
      [0.5, 1, 0.25]
    ]);
    const interior = uploadScene(fixture, [], {origin: [-1, -1, -1], cellSize: 1});
    const nearInside = -(2 ** -25);
    expect(Math.fround(nearInside + 1)).toBe(1);
    const interiorResult = addSkyView(fixture, interior, {id: 'inside-face', directionCount: 1}, [
      [nearInside, -0.5, -0.5]
    ]);
    const empty = addSkyView(fixture, rounded, {id: 'empty-approximation', directionCount: 1}, []);
    await fixture.run();
    const roundedValues = await roundedResult.read();
    const tangentValues = await tangentResult.read();
    const outside = GPU_SPLAT_SKY_VIEW_STATUS.outsideGrid;
    expect(roundedValues).toMatchObject({
      valid: [0, 1],
      codes: [outside, 0],
      overflow: [0],
      invalidCount: [0]
    });
    expect(tangentValues).toMatchObject({
      valid: [0],
      codes: [outside],
      overflow: [0],
      invalidCount: [0]
    });
    expect(roundedValues.factors).toEqual([NaN, 1]);
    expect(tangentValues.factors).toEqual([NaN]);
    expect(await interiorResult.read()).toMatchObject({
      factors: [1],
      valid: [1],
      codes: [0],
      overflow: [0],
      invalidCount: [0]
    });
    expect(await empty.read()).toMatchObject({
      approximationFlag: [1],
      overflow: [0],
      invalidCount: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('ignores an east blocker when the sampled ray is behind a west-facing wall', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadScene(
      fixture,
      [{position: [Math.sqrt(3), 0, 1], scale: [0.1, 0.1, 0.1], opacity: 0.5}],
      {origin: [-1, -1, -1], cellSize: 4}
    );
    const opacity = fixture.view('float32', Float32Array.of(0.5));
    const result = addSkyView(
      fixture,
      {...scene, scene: {...scene.scene, opacities: opacity.view}},
      {directionCount: 1, sectorCount: 1},
      [[0, 0, 0]],
      [[-1, 0, 0]]
    );
    await fixture.run();
    const blocked = await result.read();
    expect(blocked).toMatchObject({factors: [0.5], valid: [1], codes: [0]});
    expectRaycastNumber(blocked.openness![0], 0.5, 2e-6, 'back-facing ray transmission');
    opacity.buffer.write(Float32Array.of(0));
    await fixture.run();
    expect(await result.read()).toMatchObject({
      factors: [0.5],
      openness: [1],
      valid: [1],
      codes: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('publishes the same float32 transmission as Raycast for a single sky sample', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const opacities = Float32Array.of(0.01, 0.24);
    const scene = uploadRaycastScene(
      fixture,
      makeScene(
        Array.from(opacities, opacity => ({position: [0, 0, 0], scale: [1, 1, 1], opacity}))
      )
    );
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
    const grid = new GPUSplatRayGrid({
      scene,
      dimensions: [1, 1, 1],
      parameters: fixture.view(
        'float32',
        getGPUSplatRayGridParameterValues({origin: [-4, -4, -4], cellSize: 8})
      ).view,
      output: {
        cellOffsets: fixture.view('uint32', new Uint32Array(2)).view,
        sceneRows: fixture.view('uint32', new Uint32Array(2)).view,
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar()
        }
      }
    });
    fixture.graph.add(grid);
    const sky = addSkyView(
      fixture,
      {scene, rayGrid: grid.port},
      {
        directionCount: 1,
        weighting: 'uniform',
        sectorCount: 1,
        startOffset: 0,
        maximumDistance: 4
      }
    );
    const transmittances = fixture.view('float32', Float32Array.of(-123));
    fixture.graph.add(
      new GPUSplatRaycast({
        scene,
        rayGrid: grid.port,
        origins: sky.targets.view,
        directions: fixture.view('float32x3', Float32Array.from(getSplatSkyDirectionOnCPU(1, 0)))
          .view,
        tMin: 0,
        tMax: 4,
        output: {transmittances: transmittances.view}
      })
    );

    await fixture.run();
    // Both peaks lie at the origin, so each response equals its packed opacity.
    const transmission = (1 - opacities[0]) * (1 - opacities[1]);
    const expected = Math.fround(transmission);
    expect(Math.fround(1 - Math.fround(1 - transmission))).toBe(0.7524000406265259);
    expect(expected).toBe(0.7523999810218811);
    const rayWords = await readFloats(transmittances.buffer);
    expect(rayWords).toEqual([expected]);
    expect(await sky.read()).toMatchObject({
      factors: rayWords,
      openness: rayWords,
      valid: [1],
      codes: [0],
      overflow: [0],
      invalidCount: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('preserves the combined attenuation of 128 individually sub-ulp responses', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const opacity = 2 ** -26;
    const scene = uploadScene(
      fixture,
      Array.from(
        {length: 128},
        (): SplatRow => ({
          position: [0, 0, 0],
          scale: [1, 1, 1],
          opacity
        })
      ),
      {origin: [-4, -4, -4], cellSize: 8}
    );
    const result = addSkyView(fixture, scene, {directionCount: 1, minimumAlpha: 0});
    await fixture.run();
    const values = await result.read();
    // Each complement rounds to one on its own. Their product rounds to 32 floats below one.
    expect(Math.fround(1 - opacity)).toBe(1);
    expect(values).toMatchObject({
      factors: [Math.fround((1 - opacity) ** 128)],
      valid: [1],
      codes: [0],
      overflow: [0],
      invalidCount: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('matches individual generated sky rays against the float64 reference', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rows: SplatRow[] = [
      {position: [0, 0, 2], scale: [20, 20, 0.1], opacity: 0.7},
      {position: [-1.44858265, 1.32702041, 0.375], scale: [0.02, 0.02, 0.02], opacity: 0.5},
      {position: [1, 0, 1], scale: [0, 0.1, 0.2], opacity: 1}
    ];
    const scene = uploadScene(fixture, rows);
    const settings = {directionCount: 8, sectorCount: 8};
    const result = addSkyView(fixture, scene, settings);
    await fixture.run();
    const values = await result.read();
    expect(values).toMatchObject({valid: [1], codes: [0], overflow: [0], invalidCount: [1]});
    // These eight Fibonacci azimuths occupy the eight sectors once each, in this order.
    // Each sector therefore exposes a single ray's transmittance without a diagnostic API.
    const sectors = [0, 3, 6, 1, 4, 7, 2, 5];
    const referenceScene = makeScene(rows);
    const expected = sectors.map((_, directionIndex) => {
      const direction = getSplatSkyDirectionOnCPU(settings.directionCount, directionIndex);
      return castSplatRayOnCPU(
        referenceScene,
        {
          origin: [0, 0, 0],
          direction,
          tMax: 50000
        },
        {supportSigma: 0.1}
      ).segmentTransmittance;
    });
    expect(
      expected.some(value => value < 0.9),
      `reference transmissions ${expected}`
    ).toBe(true);
    expect(
      expected.some(value => value === 1),
      `reference transmissions ${expected}`
    ).toBe(true);
    for (const [directionIndex, sector] of sectors.entries()) {
      expectRaycastNumber(
        values.openness![sector],
        expected[directionIndex],
        3e-5,
        `generated ray ${directionIndex} in sector ${sector}, rose ${values.openness}`
      );
    }
    // Only ray 1 crosses the small northern splat. Mirroring y would leave sector 3 clear.
    expectRaycastNumber(values.openness![3], 0.5, 3e-5, 'northern splat in sector 3');
  } finally {
    fixture.destroy();
  }
});
