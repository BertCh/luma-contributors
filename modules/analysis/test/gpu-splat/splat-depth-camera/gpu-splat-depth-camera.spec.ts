// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSplatRaycast,
  GPU_SPLAT_RAYCAST_STATUS
} from '../../../src/splat-analysis/operations/gpu-splat-raycast';
import {GPUSplatDepthCamera} from '../../../src/splat-analysis/operations/splat-depth-camera/gpu-splat-depth-camera';
import {GPUSplatDepthCameraOperation} from '../../../src/splat-analysis/operations/splat-depth-camera/gpu-splat-depth-camera-operation';
import {
  getGPUSplatDepthCameraParameterValues,
  type GPUSplatDepthCameraSettings
} from '../../../src/splat-analysis/operations/splat-depth-camera/splat-depth-camera-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  expectRaycastNumber,
  uploadRaycastGrid,
  uploadRaycastScene
} from '../gpu-splat-raycast-test-utils';
import {
  BACK_PLANE,
  CAMERA_QUANTISATION_BOUNDARY,
  CAMERA_RAYS,
  FRONT_PLANE,
  getCameraBoxMullerRadius,
  getCameraRandomWords,
  measureCameraReturn,
  traceCameraPlanes
} from './splat-depth-camera-reference';

// For atan(3/4), the WGSL atan2 bound is 4096 float32 ULP. The remainder covers
// normalization, dot and cross rounding on these well-conditioned vectors.
const OBLIQUE_ANGLE_TOLERANCE = 4096 * 2 ** -24 + 2e-6;

function makeCameraOutput(
  fixture: ReturnType<typeof makeSpatialFixture>,
  count: number,
  offset = 0
) {
  const rangeSentinels = new Float32Array(count).fill(-123);
  const validitySentinels = new Uint32Array(count).fill(23);
  const range = fixture.view('float32', rangeSentinels, offset);
  const angle = fixture.view(
    'float32',
    Float32Array.from({length: count}, () => -123),
    offset
  );
  const validity = fixture.view('uint32', validitySentinels, offset);
  const loss = fixture.view('uint32', Uint32Array.of(23), offset);
  const complete = fixture.view('uint32', Uint32Array.of(23), offset);
  return {
    output: {
      range: range.view,
      incidenceAngle: angle.view,
      validity: validity.view,
      status: {candidateOverflow: loss.view, complete: complete.view}
    },
    async read() {
      const [ranges, angles, valid, lossWords, completeWords] = await Promise.all([
        readFloats(range.buffer, offset),
        readFloats(angle.buffer, offset),
        readIntegers(validity.buffer, offset),
        readIntegers(loss.buffer, offset),
        readIntegers(complete.buffer, offset)
      ]);
      return {ranges, angles, valid, loss: lossWords[0], complete: completeWords[0]};
    },
    readRangeWords() {
      return readIntegers(range.buffer, offset);
    },
    prefillRangeAndValidity() {
      range.buffer.write(rangeSentinels, offset);
      validity.buffer.write(validitySentinels, offset);
    }
  };
}

type CameraReadback = Awaited<ReturnType<ReturnType<typeof makeCameraOutput>['read']>>;

function expectMissingCameraRow(values: CameraReadback, row: number) {
  expect(values.valid[row], `row ${row} validity`).toBe(0);
  expect(values.ranges[row], `row ${row} range`).toBeNaN();
  expect(values.angles[row], `row ${row} incidence`).toBeNaN();
}

it.each([
  {label: 'one plane', planes: [FRONT_PLANE], cleanRanges: [4, 5, NaN, NaN]},
  {label: 'two occluding planes', planes: [BACK_PLANE, FRONT_PLANE], cleanRanges: [4, 5, 10, NaN]}
])('measures $label against analytic ranges and independent seeded draws', async ({
  planes,
  cleanRanges
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const raycastFixture = makeSpatialFixture(device);
  const sensorFixture = makeSpatialFixture(device);
  try {
    const positions = planes.flatMap(({height, centers}) =>
      centers.flatMap(([x, y]) => [x, y, height])
    );
    const splatCount = positions.length / 3;
    const scene = {
      positions,
      scales: Array.from({length: splatCount}, () => [0.22, 0.22, 0.05]).flat(),
      rotations: Array.from({length: splatCount}, () => [1, 0, 0, 0]).flat(),
      opacities: new Array<number>(splatCount).fill(0.9)
    };
    const grid = uploadRaycastGrid(
      raycastFixture,
      scene,
      {origin: [-1, -1, -1], cellSize: 1},
      [10, 8, 12]
    );
    const count = CAMERA_RAYS.length;
    const directions = raycastFixture.view(
      'float32x3',
      Float32Array.from(CAMERA_RAYS.flatMap(ray => ray.direction))
    );
    const origins = raycastFixture.view(
      'float32x3',
      Float32Array.from(CAMERA_RAYS.flatMap(ray => ray.origin))
    );
    const hitDistances = raycastFixture.view('float32', new Float32Array(count));
    const hitNormals = raycastFixture.view('float32x3', new Float32Array(count * 3));
    const rowStatus = raycastFixture.view('uint32', new Uint32Array(count));
    const raycastLoss = raycastFixture.view('uint32', Uint32Array.of(0));
    raycastFixture.graph.add(
      new GPUSplatRaycast({
        scene: uploadRaycastScene(raycastFixture, grid.scene),
        rayGrid: grid.port,
        origins: origins.view,
        directions: directions.view,
        tMax: 16,
        hitMode: 'first-surface',
        maximumRayCells: 32,
        maximumCellResponses: 8,
        maximumCellSplats: 8,
        output: {
          hitDistances: hitDistances.view,
          hitNormals: hitNormals.view,
          rowStatus: rowStatus.view,
          status: {candidateOverflow: raycastLoss.view}
        }
      })
    );

    // Capture raycast-only output before declaring any sensor work. Import the same physical
    // buffers into the sensor graph so a sensor replay cannot hide an overwrite by recasting.
    const readInputWords = () =>
      Promise.all(
        [directions, hitDistances, hitNormals, rowStatus, raycastLoss].map(({buffer}) =>
          readIntegers(buffer)
        )
      );
    await raycastFixture.run();
    const cleanWords = await readInputWords();
    const cleanDistances = await readFloats(hitDistances.buffer);
    expect(await readIntegers(raycastLoss.buffer)).toEqual([0]);

    const graph = sensorFixture.graph;
    const parameters = sensorFixture.view('uint32', getGPUSplatDepthCameraParameterValues());
    const camera = makeCameraOutput(sensorFixture, count);
    graph.add(
      new GPUSplatDepthCamera({
        directions: importGraphBuffer(
          graph,
          'ray-directions',
          directions.buffer,
          'float32x3',
          count
        ),
        raycast: {
          hitDistances: importGraphBuffer(
            graph,
            'clean-distances',
            hitDistances.buffer,
            'float32',
            count
          ),
          hitNormals: importGraphBuffer(
            graph,
            'clean-normals',
            hitNormals.buffer,
            'float32x3',
            count
          ),
          rowStatus: importGraphBuffer(graph, 'ray-status', rowStatus.buffer, 'uint32', count),
          status: {
            candidateOverflow: importGraphBuffer(graph, 'ray-loss', raycastLoss.buffer, 'uint32', 1)
          }
        },
        parameters: parameters.view,
        output: camera.output
      })
    );
    const analyticHits = CAMERA_RAYS.map(ray => traceCameraPlanes(ray, planes));
    expect(analyticHits.map(hit => hit?.range ?? NaN)).toEqual(cleanRanges);

    await sensorFixture.run();
    expect(await readInputWords()).toEqual(cleanWords);
    const measuredClean = await camera.read();
    expect(measuredClean.complete).toBe(1);
    expect(measuredClean.loss).toBe(0);
    cleanRanges.forEach((range, pixel) => {
      const hit = analyticHits[pixel];
      if (!hit) {
        expect(cleanDistances[pixel]).toBeNaN();
        expectMissingCameraRow(measuredClean, pixel);
        return;
      }
      // At most two supported, axis-aligned Gaussians on each ray. Allow a few float32 roundings.
      expectRaycastNumber(cleanDistances[pixel], range, 1e-5, `clean ray ${pixel}`);
      expect(measuredClean.ranges[pixel]).toBe(cleanDistances[pixel]);
      expect(measuredClean.valid[pixel]).toBe(1);
      expectRaycastNumber(
        measuredClean.angles[pixel],
        Math.acos(hit.incidenceCosine),
        OBLIQUE_ANGLE_TOLERANCE,
        `angle ${pixel}`
      );
    });

    const seedWithUpperBits = 0xffffabcd;
    const noisySettings: GPUSplatDepthCameraSettings = {
      rangeSigmaIntercept: 0.125,
      rangeSigmaSlope: 0.03125,
      incidenceDropout: 0.75
    };
    let firstMeasurement: CameraReadback | undefined;
    for (const [replay, seed] of [seedWithUpperBits, 0xabcd, seedWithUpperBits].entries()) {
      const settings = {...noisySettings, seed};
      parameters.buffer.write(getGPUSplatDepthCameraParameterValues(settings));
      await sensorFixture.run();
      const measured = await camera.read();
      // Comparing uint32 words also checks missing-return NaN payloads.
      expect(await readInputWords()).toEqual(cleanWords);
      expect(measured.loss).toBe(0);
      expect(measured.complete).toBe(1);
      if (replay === 0) firstMeasurement = measured;
      if (replay === 2) expect(measured).toEqual(firstMeasurement);
      for (const [pixel, hit] of analyticHits.entries()) {
        const expected = measureCameraReturn(pixel, hit, settings);
        if (!hit || expected.validity === 0) {
          expectMissingCameraRow(measured, pixel);
        } else {
          expect(measured.valid[pixel]).toBe(1);
          const radius = getCameraBoxMullerRadius(getCameraRandomWords(pixel, seed)[0]);
          const sigma =
            (settings.rangeSigmaIntercept ?? 0) + (settings.rangeSigmaSlope ?? 0) * hit.range;
          // The WGSL cosine absolute error is 2^-11. Scale it through Box–Muller and
          // calibration, with a separate allowance for the clean range, log, sqrt and FMA.
          const rangeTolerance = 2e-5 + 2 ** -11 * radius * sigma;
          expectRaycastNumber(
            measured.ranges[pixel],
            expected.range,
            rangeTolerance,
            `seed ${seed}, pixel ${pixel}`
          );
          expectRaycastNumber(
            measured.angles[pixel],
            expected.incidenceAngle,
            OBLIQUE_ANGLE_TOLERANCE,
            `seed ${seed}, angle ${pixel}`
          );
        }
      }
    }

    grid.candidateOverflow.buffer.write(Uint32Array.of(1));
    await raycastFixture.run();
    await sensorFixture.run();
    const lost = await camera.read();
    expect([lost.complete, lost.loss]).toEqual([0, 1]);
    CAMERA_RAYS.forEach((_, pixel) => expectMissingCameraRow(lost, pixel));
    grid.candidateOverflow.buffer.write(Uint32Array.of(0));
    parameters.buffer.write(getGPUSplatDepthCameraParameterValues());
    await raycastFixture.run();
    await sensorFixture.run();
    expect(await camera.read()).toEqual(measuredClean);
  } finally {
    sensorFixture.destroy();
    raycastFixture.destroy();
  }
});

it('rewrites packed subviews on clipping, dropout, partial loss and malformed settings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const offset = 4;
    const clean = Float32Array.of(
      1.25,
      1.25 - 2 ** -23,
      2.75,
      0.75,
      1,
      3,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2.125
    );
    const directionRows = Array.from({length: clean.length}, () => [0, 0, 2]);
    directionRows[9] = [0, 0, NaN];
    directionRows[11] = [2 ** -126, 2 ** -127, 0];
    directionRows[13] = [0, 0, 2 ** -127];
    directionRows[14] = [1, 2 ** -149, 0];
    const normalRows = Array.from({length: clean.length}, () => [0, 0, -1]);
    normalRows[8] = [0, 0, 0];
    normalRows[10] = [1, 0, 0];
    normalRows[11] = [0, 1, 0];
    normalRows[12] = [2 ** -126, 2 ** -127, 0];
    normalRows[13] = [0, 0, -(2 ** -127)];
    normalRows[14] = [-1, 0, 0];
    const codes = new Uint32Array(clean.length);
    codes[6] = GPU_SPLAT_RAYCAST_STATUS.TRUNCATED;
    codes[7] = GPU_SPLAT_RAYCAST_STATUS.NO_HIT;
    const settings = {minimumRange: 1, maximumRange: 3, rangeResolution: 0.5};
    const parameters = fixture.view(
      'uint32',
      getGPUSplatDepthCameraParameterValues(settings),
      offset
    );
    const loss = fixture.view('uint32', Uint32Array.of(1), offset);
    const statuses = fixture.view('uint32', codes, offset);
    const hitDistances = fixture.view('float32', clean, offset);
    const directions = fixture.view('float32x3', Float32Array.from(directionRows.flat()), offset);
    const hitNormals = fixture.view('float32x3', Float32Array.from(normalRows.flat()), offset);
    const camera = makeCameraOutput(fixture, clean.length, offset);
    fixture.graph.add(
      new GPUSplatDepthCamera({
        directions: directions.view,
        raycast: {
          hitDistances: hitDistances.view,
          hitNormals: hitNormals.view,
          rowStatus: statuses.view,
          status: {candidateOverflow: loss.view}
        },
        parameters: parameters.view,
        output: camera.output
      })
    );

    await fixture.run();
    const partial = await camera.read();
    expect([partial.complete, partial.loss]).toEqual([0, 1]);
    expect(partial.valid).toEqual([1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
    expect(partial.ranges).toEqual([1.5, 1, 3, NaN, 1, 3, NaN, NaN, NaN, NaN, 2, 2, 2, 2, 2]);
    [3, 6, 7, 8, 9].forEach(row => expectMissingCameraRow(partial, row));
    // Scaling row 11's direction gives the ratio 2:1, measured from the Y-axis normal.
    // Its incidence is above one radian, where the atan2 allowance is 4096 * 2^-23.
    expectRaycastNumber(
      partial.angles[11],
      Math.atan(2),
      2 ** -11 + 2e-6,
      'mixed direction incidence'
    );
    expectRaycastNumber(partial.angles[12], Math.PI / 2, 2e-6, 'mixed normal incidence');
    expectRaycastNumber(partial.angles[13], 0, 2e-6, 'subnormal axial incidence');
    expectRaycastNumber(partial.angles[0], 0, 2e-6, 'head-on incidence');
    expectRaycastNumber(partial.angles[10], Math.PI / 2, 2e-6, 'grazing incidence');

    codes[6] = 0;
    statuses.buffer.write(codes, offset);
    loss.buffer.write(Uint32Array.of(0), offset);
    parameters.buffer.write(
      getGPUSplatDepthCameraParameterValues({...settings, rangeResolution: 2, incidenceDropout: 1}),
      offset
    );
    await fixture.run();
    const retuned = await camera.read();
    expect([retuned.complete, retuned.loss]).toEqual([1, 0]);
    expect(retuned.ranges).toEqual([2, 2, 2, NaN, 2, NaN, 2, NaN, NaN, NaN, NaN, NaN, NaN, 2, 2]);
    expect(retuned.valid[6]).toBe(1);
    expectMissingCameraRow(retuned, 5); // Clean far limit rounds above the far limit.
    expectMissingCameraRow(retuned, 10); // Grazing dropout is certain at strength one.
    // The unit direction has Y component 1/sqrt(5). The draw (~0.2912) is below
    // 1 - 1/sqrt(5), so this previously valid mixed-direction return drops out.
    expectMissingCameraRow(retuned, 11);

    parameters.buffer.write(
      getGPUSplatDepthCameraParameterValues({minimumRange: 1, maximumRange: 3}),
      offset
    );
    await fixture.run();
    const withoutNoise = await camera.read();
    expect(withoutNoise.valid[14]).toBe(1);
    expect(withoutNoise.ranges[14]).toBe(2.125);
    expectRaycastNumber(withoutNoise.angles[14], 0, 2e-6, 'dominant-axis incidence');

    // The pinned stage-3 draw moves ray 0 from 1.25 to about 1.46676 before rounding.
    parameters.buffer.write(
      getGPUSplatDepthCameraParameterValues({
        ...settings,
        seed: 0xffffabcd,
        rangeSigmaIntercept: 0.125,
        rangeSigmaSlope: 0.0625,
        rangeResolution: 0.25
      }),
      offset
    );
    await fixture.run();
    const noisyQuantised = await camera.read();
    expect(noisyQuantised.valid[0]).toBe(1);
    expect(noisyQuantised.ranges[0]).toBe(1.5);

    // At grazing incidence the dropout probability equals the setting. The exact Philox draw
    // must pass the strict comparison at equality and fail one representable draw step higher.
    const seed = 0xfedcba98;
    const grazingDraw = (getCameraRandomWords(10, seed)[2] >>> 8) / 2 ** 24;
    parameters.buffer.write(
      getGPUSplatDepthCameraParameterValues({...settings, seed, incidenceDropout: grazingDraw}),
      offset
    );
    await fixture.run();
    expect((await camera.read()).valid[10]).toBe(1);
    parameters.buffer.write(
      getGPUSplatDepthCameraParameterValues({
        ...settings,
        seed,
        incidenceDropout: grazingDraw + 2 ** -24
      }),
      offset
    );
    await fixture.run();
    expectMissingCameraRow(await camera.read(), 10);

    // Float32 0.2 is above decimal 0.2. Exact 0.5 is below the half-bin boundary,
    // although a float32 quotient rounds to 2.5 and would incorrectly round up.
    hitDistances.buffer.write(Float32Array.of(0.5), offset);
    parameters.buffer.write(
      getGPUSplatDepthCameraParameterValues({minimumRange: 0.1, rangeResolution: 0.2}),
      offset
    );
    await fixture.run();
    expect((await camera.read()).ranges[0]).toBe(Math.fround(0.4));

    // Five represented 0.2 steps give 1 + 2^-26. Twenty-five represented 0.04
    // steps give 1 - 6 * 2^-28, whose rounded significand carries into the exponent.
    // With either resolution the nearest float32 word lies on the inclusive far plane.
    hitDistances.buffer.write(Float32Array.of(1), offset);
    for (const rangeResolution of [0.2, 0.04]) {
      parameters.buffer.write(
        getGPUSplatDepthCameraParameterValues({
          minimumRange: 0.5,
          maximumRange: 1,
          rangeResolution
        }),
        offset
      );
      await fixture.run();
      const atFarPlane = await camera.read();
      expect(atFarPlane.valid[0]).toBe(1);
      expect(atFarPlane.ranges[0]).toBe(1);
    }

    // Three steps give a product halfway between float32 words. One tie
    // increments the significand to an even word and the other keeps it.
    hitDistances.buffer.write(Float32Array.of(0.75), offset);
    for (const [rangeResolution, expectedRange] of [
      [0.25 + 2 ** -25, 0.75 + 2 * 2 ** -24],
      [0.25 + 3 * 2 ** -25, 0.75 + 4 * 2 ** -24]
    ] as const) {
      parameters.buffer.write(
        getGPUSplatDepthCameraParameterValues({
          minimumRange: 0.5,
          maximumRange: 1,
          rangeResolution
        }),
        offset
      );
      await fixture.run();
      const tie = await camera.read();
      expect(tie.valid[0]).toBe(1);
      expect(tie.ranges[0]).toBe(expectedRange);
    }

    const boundary = CAMERA_QUANTISATION_BOUNDARY;
    const boundaryRanges = Float32Array.from(boundary.ranges);
    hitDistances.buffer.write(boundaryRanges, offset);
    parameters.buffer.write(getGPUSplatDepthCameraParameterValues(boundary.settings), offset);
    await fixture.run();
    const quantised = await camera.read();
    const expected = boundary.ranges.map((range, pixel) =>
      measureCameraReturn(pixel, {range, incidenceCosine: 1}, boundary.settings)
    );
    expect(quantised.ranges.slice(0, boundaryRanges.length)).toEqual(
      expected.map(row => row.range)
    );
    expect(quantised.valid.slice(0, boundaryRanges.length)).toEqual(
      expected.map(row => row.validity)
    );

    parameters.buffer.write(
      getGPUSplatDepthCameraParameterValues({...boundary.settings, rangeResolution: 0}),
      offset
    );
    camera.prefillRangeAndValidity();
    await fixture.run();
    const unquantised = await camera.read();
    expect(unquantised.valid.slice(0, boundaryRanges.length)).toEqual([1, 1, 1]);
    const cleanRangeWords = new Uint32Array(boundaryRanges.buffer);
    expect((await camera.readRangeWords()).slice(0, cleanRangeWords.length)).toEqual(
      Array.from(cleanRangeWords)
    );
    hitDistances.buffer.write(clean, offset);

    const malformed = getGPUSplatDepthCameraParameterValues(settings);
    malformed[1] = 0x7fc00000;
    parameters.buffer.write(malformed, offset);
    await fixture.run();
    const unusable = await camera.read();
    expect([unusable.complete, unusable.loss]).toEqual([0, 0]);
    clean.forEach((_, row) => expectMissingCameraRow(unusable, row));
    expect(await readFloats(hitDistances.buffer, offset)).toEqual(Array.from(clean));
  } finally {
    fixture.destroy();
  }
});

it('publishes scalar status on an empty batch and clears it on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = makeCameraOutput(fixture, 0);
    const loss = fixture.view('uint32', Uint32Array.of(1));
    const parameters = fixture.view('uint32', getGPUSplatDepthCameraParameterValues());
    fixture.graph.add(
      new GPUSplatDepthCamera({
        directions: fixture.view('float32x3', new Float32Array()).view,
        raycast: {
          hitDistances: fixture.view('float32', new Float32Array()).view,
          hitNormals: fixture.view('float32x3', new Float32Array()).view,
          rowStatus: fixture.view('uint32', new Uint32Array()).view,
          status: {candidateOverflow: loss.view}
        },
        parameters: parameters.view,
        output: camera.output
      })
    );
    await fixture.run();
    const lost = await camera.read();
    expect([lost.complete, lost.loss]).toEqual([0, 1]);
    loss.buffer.write(Uint32Array.of(0));
    await fixture.run();
    const restored = await camera.read();
    expect([restored.complete, restored.loss]).toEqual([1, 0]);
    expect(restored.ranges[0]).toBe(0); // Physical allocation for the zero-row view was untouched.
  } finally {
    fixture.destroy();
  }
});

it('lowers the mixed-graph operation and writes all declared values', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const operation = new GPUSplatDepthCameraOperation({
    rayCount: 3,
    directions: 'directions',
    cameraForward: 'cameraForward',
    parameters: 'parameters',
    raycast: {
      hitDistances: 'cleanDistances',
      hitNormals: 'normals',
      rowStatus: 'rayStatus',
      status: {candidateOverflow: 'rayLoss'}
    },
    output: {
      range: 'measuredRange',
      axialDepth: 'axialDepth',
      incidenceAngle: 'angle',
      validity: 'validity',
      status: {candidateOverflow: 'cameraLoss', complete: 'complete'}
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      directions: {format: 'float32x3', values: Float32Array.of(3, 0, 4, 0, 0, 1, 0, 0, -1)},
      cameraForward: {format: 'float32x3', values: Float32Array.of(0, 0, 2)},
      parameters: {
        format: 'uint32',
        values: getGPUSplatDepthCameraParameterValues({rangeResolution: 0.5})
      },
      cleanDistances: {format: 'float32', values: Float32Array.of(5.25, 8, 2)},
      normals: {format: 'float32x3', values: Float32Array.of(0, 0, -1, 0, 0, -1, 0, 0, 1)},
      rayStatus: {
        format: 'uint32',
        values: Uint32Array.of(0, GPU_SPLAT_RAYCAST_STATUS.TRUNCATED, 0)
      },
      rayLoss: {format: 'uint32', values: Uint32Array.of(1)}
    },
    operations: [operation],
    outputs: ['measuredRange', 'axialDepth', 'angle', 'validity', 'cameraLoss', 'complete']
  });
  expect(Array.from(result['measuredRange'])).toEqual([5.5, NaN, 2]);
  expect(result['axialDepth'][0]).toBeCloseTo(4.4, 5);
  expect(result['axialDepth'][1]).toBeNaN();
  expect(result['axialDepth'][2]).toBeNaN();
  expectRaycastNumber(
    result['angle'][0],
    Math.atan(3 / 4),
    OBLIQUE_ANGLE_TOLERANCE,
    'mixed-graph angle'
  );
  expect(result['angle'][1]).toBeNaN();
  expect(Array.from(result['validity'])).toEqual([1, 0, 1]);
  expect(Array.from(result['cameraLoss'])).toEqual([1]);
  expect(Array.from(result['complete'])).toEqual([0]);
});
