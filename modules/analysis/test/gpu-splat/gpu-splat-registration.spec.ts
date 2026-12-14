// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUPointCloudICP,
  GPU_POINT_CLOUD_ICP_STATUS_CONVERGED,
  GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES,
  getGPUPointCloudICPParameterValues
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPU_SPLAT_CHANGE_CLASS_GAIN,
  GPU_SPLAT_CHANGE_CLASS_UNCHANGED,
  GPUSplatChangeDetection,
  GPUSplatToPointCloud,
  GPUSplatTransform,
  getGPUSplatChangeDetectionParameterValues,
  getGPUSplatTransformParameterValues,
  getSplatCovarianceValues,
  getSplatICPInitialTransform,
  getSplatSimilarityFromICPMatrix,
  type GPUSplatScene,
  type GPUSplatTransformSettings
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import oracle from './gpu-splat-registration-oracle.json';
import {packSplatTestScene, SPLAT_TEST_TERRAIN_SCENE} from './reference/splat-test-scenes';

const ANGLE = (4 * Math.PI) / 180;
const COSINE = Math.cos(ANGLE);
const SINE = Math.sin(ANGLE);
const CAPTURE: GPUSplatTransformSettings = {
  rotation: [Math.cos(ANGLE / 2), Math.sin(ANGLE / 2), 0, 0],
  scale: 1,
  translation: [1.5, -1.25, 0.8]
};
const JITTER_COMPONENT_LIMIT = 0.0005;
const JITTER_DISTANCE_LIMIT = Math.sqrt(3) * JITTER_COMPONENT_LIMIT;
const MAXIMUM_ITERATIONS = 8;
const MAXIMUM_DISTANCE = 0.4;

// With correct correspondences, the fit has RMS residual at most E (the jitter norm bound).
// The triangle inequality then bounds the RMS displacement of the ideal points by 2E. For any
// rotation axis there is a perpendicular horizontal direction. The 64 terrain centres have
// variance 5.25 along it, so the RMS spread of all 82 centres after centering is at least
// sqrt(64/82 * 5.25). Sample offsets of at most 0.08 reduce this by at most 0.08, leaving >1.9.
const GPU_ROUNDING_ALLOWANCE = 2e-5;
const ROTATION_TOLERANCE = (2 * JITTER_DISTANCE_LIMIT) / 1.9 + GPU_ROUNDING_ALLOWANCE;
// Least squares aligns the centroids. The moving centroid is <8 units from the origin and each
// ideal centre is <6 units from its centroid, also allowing for the sample offsets.
const TRANSLATION_TOLERANCE =
  JITTER_DISTANCE_LIMIT + 8 * ROTATION_TOLERANCE + GPU_ROUNDING_ALLOWANCE;
const CENTRE_TOLERANCE =
  2 * JITTER_DISTANCE_LIMIT + 6 * ROTATION_TOLERANCE + GPU_ROUNDING_ALLOWANCE;
// Each scene's maximum variance is 0.4², and ||R Σ R^T - Σ|| <= 2 ||Σ|| ||R - I||.
const COVARIANCE_TOLERANCE = 2 * 0.4 ** 2 * ROTATION_TOLERANCE + GPU_ROUNDING_ALLOWANCE;

type Fixture = ReturnType<typeof makeSpatialFixture>;

function expectNear(actual: number, expected: number, tolerance: number, label: string): void {
  expect(Number.isFinite(actual), `${label}: expected finite, got ${actual}`).toBe(true);
  expect(
    Math.abs(actual - expected),
    `${label}: got ${actual}, expected ${expected} ± ${tolerance}`
  ).toBeLessThanOrEqual(tolerance);
}

function expectComponents(
  actual: readonly number[],
  expected: readonly number[],
  tolerance: number,
  label: string
): void {
  expect(actual, label).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    expectNear(actual[index], value, tolerance, `${label}[${index}]`);
  }
}

function readVector(values: ArrayLike<number>, offset: number): [number, number, number] {
  return [values[offset], values[offset + 1], values[offset + 2]];
}

function readRotation(values: ArrayLike<number>, offset: number): [number, number, number, number] {
  return [values[offset], values[offset + 1], values[offset + 2], values[offset + 3]];
}

function makeRotationView(fixture: Fixture, data: Float32Array) {
  const {buffer, view} = fixture.view('float32', data);
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {format: 'float32x4', length: data.length / 4})
  };
}

function borrowView<Format extends 'float32' | 'float32x3' | 'float32x4'>(
  fixture: Fixture,
  id: string,
  buffer: Buffer,
  format: Format,
  length: number
) {
  const handle = fixture.graph.importBuffer(
    {id, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  return fixture.graph.createDataView(handle, {format, length});
}

function addTransform(fixture: Fixture, scene: GPUSplatScene, settings: GPUSplatTransformSettings) {
  const rowCount = scene.positions.length;
  const positions = fixture.view('float32x3', new Float32Array(3 * rowCount).fill(NaN));
  const scales = fixture.view('float32x3', new Float32Array(3 * rowCount).fill(NaN));
  const rotations = makeRotationView(fixture, new Float32Array(4 * rowCount).fill(NaN));
  const invalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const parameters = fixture.view('float32', getGPUSplatTransformParameterValues(settings));
  fixture.graph.add(
    new GPUSplatTransform({
      scene,
      parameters: parameters.view,
      output: {
        positions: positions.view,
        scales: scales.view,
        rotations: rotations.view,
        status: {invalidCount: invalidCount.view}
      }
    })
  );
  return {positions, scales, rotations, invalidCount};
}

function addSamples(
  fixture: Fixture,
  scene: GPUSplatScene,
  id: string,
  samplesPerSplat: number,
  maximumSigma: number,
  compact = true
) {
  const capacity = scene.positions.length * samplesPerSplat;
  const positions = fixture.view('float32x3', new Float32Array(3 * capacity).fill(NaN));
  const sourceRows = fixture.view('uint32', new Uint32Array(capacity).fill(0xffffffff));
  const validity = fixture.view('uint32', new Uint32Array(capacity));
  const makeCounter = () => fixture.view('uint32', new Uint32Array([0xffffffff]));
  const status = {
    count: makeCounter(),
    requiredCount: makeCounter(),
    overflow: makeCounter(),
    invalidCount: makeCounter(),
    approximation: makeCounter(),
    complete: makeCounter()
  };
  fixture.graph.add(
    new GPUSplatToPointCloud({
      id,
      scene,
      compact,
      samplesPerSplat,
      seed: 0x5a172027,
      maximumSigma,
      output: {
        positions: positions.view,
        sourceRows: sourceRows.view,
        validity: validity.view,
        status: {
          count: status.count.view,
          requiredCount: status.requiredCount.view,
          overflow: status.overflow.view,
          invalidCount: status.invalidCount.view,
          approximation: status.approximation.view,
          complete: status.complete.view
        }
      }
    })
  );
  return {positions, sourceRows, validity, status, capacity};
}

async function borrowSamples(
  fixture: Fixture,
  id: string,
  samples: ReturnType<typeof addSamples>,
  expectedRows: number[]
) {
  const [[count], [requiredCount], [overflow], [invalidCount], [approximation], [complete]] =
    await Promise.all(Object.values(samples.status).map(({buffer}) => readIntegers(buffer)));
  expect({count, requiredCount, overflow, invalidCount, approximation, complete}, id).toEqual({
    count: expectedRows.length,
    requiredCount: expectedRows.length,
    overflow: 0,
    invalidCount: 0,
    approximation: 0,
    complete: 1
  });
  expect(
    (await readIntegers(samples.sourceRows.buffer)).slice(0, count),
    `${id} source rows`
  ).toEqual(expectedRows);
  expect(await readIntegers(samples.validity.buffer), `${id} validity`).toEqual(
    Array.from({length: samples.capacity}, (_, row) => Number(row < count))
  );
  return borrowView(fixture, id, samples.positions.buffer, 'float32x3', count);
}

function getTranslationMatrix(translation: readonly [number, number, number]): number[] {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...translation, 1];
}

function packICPParameters(
  maximumDistance: number,
  initialTransform?: readonly number[]
): Float32Array {
  return getGPUPointCloudICPParameterValues({
    maximumDistance,
    translationTolerance: 2e-5,
    rotationTolerance: 2e-5,
    initialTransform
  });
}

function addICP(
  fixture: Fixture,
  source: GraphDataView<'float32x3'>,
  target: GraphDataView<'float32x3'>,
  maximumDistance: number,
  initialTransform?: readonly number[]
) {
  const transform = fixture.view('float32', new Float32Array(16).fill(NaN));
  const history = fixture.view('float32x3', new Float32Array(3 * MAXIMUM_ITERATIONS).fill(NaN));
  const inlierMask = fixture.view('uint32', new Uint32Array(source.length).fill(0xffffffff));
  const status = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const parameters = fixture.view('float32', packICPParameters(maximumDistance, initialTransform));
  fixture.graph.add(
    new GPUPointCloudICP({
      source,
      target,
      maximumDistance,
      maximumIterations: MAXIMUM_ITERATIONS,
      parameters: parameters.view,
      output: {
        transform: transform.view,
        history: history.view,
        inlierMask: inlierMask.view,
        status: status.view
      }
    })
  );
  return {transform, history, inlierMask, status, parameters};
}

for (const mode of ['centres', 'Gaussian samples'] as const) {
  it(`registers the terrain splat capture using ${mode} and aligns its Gaussian covariances`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const solve = makeSpatialFixture(device);
    const capture = mode === 'centres' ? solve : makeSpatialFixture(device);
    const apply = makeSpatialFixture(device);
    try {
      const packed = packSplatTestScene(SPLAT_TEST_TERRAIN_SCENE);
      const rowCount = packed.opacities.length;
      // A quarter-turn about scene z does not commute with the capture's rotation about x.
      packed.rotations.set([Math.SQRT1_2, 0, 0, Math.SQRT1_2], 0);
      // Jitter in the original axes before the GPU capture transform. Rotation preserves its norm,
      // so the moving capture differs from the exact rigid copy by the same bounded perturbation.
      const jitteredPositions = packed.positions.map(
        (coordinate, word) => coordinate + (JITTER_COMPONENT_LIMIT * (((word * 7) % 13) - 6)) / 6
      );
      const opacities = capture.view('float32', packed.opacities);
      const originalScene: GPUSplatScene = {
        positions: capture.view('float32x3', packed.positions).view,
        scales: capture.view('float32x3', packed.scales).view,
        rotations: makeRotationView(capture, packed.rotations).view,
        opacities: opacities.view
      };
      const moving = addTransform(
        capture,
        {...originalScene, positions: capture.view('float32x3', jitteredPositions).view},
        CAPTURE
      );
      const movingScene: GPUSplatScene = {
        positions: moving.positions.view,
        scales: moving.scales.view,
        rotations: moving.rotations.view,
        opacities: opacities.view
      };
      // Same Philox seed and stable rows share local offsets, which rotate with the Gaussians.
      // The positive cutoff gives non-centre samples and at most 0.08 units of displacement.
      let source = movingScene.positions;
      let target = originalScene.positions;
      if (mode === 'Gaussian samples') {
        const referenceSamples = addSamples(capture, originalScene, 'reference-samples', 1, 0.2);
        const movingSamples = addSamples(capture, movingScene, 'moving-samples', 1, 0.2);
        await capture.run();
        const rows = Array.from({length: rowCount}, (_, index) => index);
        source = await borrowSamples(solve, 'moving-points', movingSamples, rows);
        target = await borrowSamples(solve, 'reference-points', referenceSamples, rows);
        const sampledPositions = await readFloats(referenceSamples.positions.buffer);
        const maximumOffset = Math.max(
          ...sampledPositions.map((value, word) => Math.abs(value - packed.positions[word]))
        );
        expect(maximumOffset, `largest sample coordinate offset: ${maximumOffset}`).toBeGreaterThan(
          1e-4
        );
        expect(
          maximumOffset,
          `largest sample coordinate offset: ${maximumOffset}`
        ).toBeLessThanOrEqual(0.08001);
      }
      const farPose = getTranslationMatrix([50, 0, 0]);
      const {status, transform, history, inlierMask, parameters} = addICP(
        solve,
        source,
        target,
        MAXIMUM_DISTANCE,
        farPose
      );

      await solve.run();
      expect(await readIntegers(status.buffer), `${mode}: wrong initial frame`).toEqual([
        GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
      ]);
      expect(
        await readIntegers(inlierMask.buffer),
        `${mode}: no matches outside the search radius`
      ).toEqual(new Array<number>(rowCount).fill(0));
      expect(
        await readFloats(history.buffer),
        `${mode}: zero matches in each failed round`
      ).toEqual(new Array<number>(3 * MAXIMUM_ITERATIONS).fill(0));
      expect(
        await readFloats(transform.buffer),
        `${mode}: failed solve retains its initial transform`
      ).toEqual(farPose);

      // Coarse translation leaves <0.28 units of centre error. The sample adds at most
      // 2 sin(ANGLE / 2) * 0.08 units. Distinct target points are at least 1 - 2 * 0.08 apart.
      // Reuse the compiled graph: write only the per-frame initial ICP transform.
      parameters.buffer.write(
        packICPParameters(
          MAXIMUM_DISTANCE,
          getSplatICPInitialTransform(getTranslationMatrix([-1.5, 1.4, -1.1]))
        )
      );
      await solve.run();
      const [solveStatus] = await readIntegers(status.buffer);
      const trace = await readFloats(history.buffer);
      expect(
        solveStatus,
        `${mode} ICP status ${solveStatus}; history=${JSON.stringify(trace)}`
      ).toBe(GPU_POINT_CLOUD_ICP_STATUS_CONVERGED);
      expect(await readIntegers(inlierMask.buffer), `${mode}: final inlier mask`).toEqual(
        new Array<number>(rowCount).fill(1)
      );
      expect(trace.at(-3), `${mode}: final inlier count`).toBe(rowCount);
      if (mode === 'centres') {
        // The independent float64 values rule out stale zero residuals from the failed solve.
        expectNear(trace[1], oracle.initialRmse, 3e-6, 'first replay RMSE');
        expectNear(trace.at(-2)!, oracle.fittedRmse, 3e-6, 'final replay RMSE');
      }
      expectNear(
        trace.at(-2)!,
        0,
        JITTER_DISTANCE_LIMIT + GPU_ROUNDING_ALLOWANCE,
        `${mode}: final RMSE`
      );
      expect(trace.every(Number.isFinite), `${mode}: nonfinite history ${trace}`).toBe(true);
      expect(await readIntegers(moving.invalidCount.buffer), 'capture invalid row count').toEqual([
        0
      ]);

      // The local quarter-turn precedes the capture rotation. Reversing the order moves the yz
      // term to xz, while rotating only positions leaves both cross-terms zero.
      const capturedRotation = readRotation(await readFloats(moving.rotations.buffer), 0);
      expectNear(Math.hypot(...capturedRotation), 1, 3e-6, 'first capture quaternion');
      const capturedScale = readVector(await readFloats(moving.scales.buffer), 0);
      const covariance = getSplatCovarianceValues(capturedScale, capturedRotation);
      expectNear(
        covariance[5],
        (packed.scales[0] ** 2 - packed.scales[2] ** 2) * SINE * COSINE,
        2e-6,
        'capture covariance yz'
      );
      expectNear(covariance[2], 0, 2e-6, 'capture covariance xz');

      // Public caller handoff: read the verified source-to-target matrix, upload eight transform
      // parameters, and borrow the GPU capture columns in the apply graph.
      const matrix = await readFloats(transform.buffer);
      const recovered = getSplatSimilarityFromICPMatrix(matrix);
      if (mode === 'centres') {
        expectComponents(matrix, oracle.centreTransform, 4e-5, 'NumPy Kabsch transform');
      }
      const expectedRotation = [Math.cos(ANGLE / 2), -Math.sin(ANGLE / 2), 0, 0];
      const [east, north, up] = CAPTURE.translation;
      // Hand inverse: R_x(-4°) and -R_x(-4°) * t. Transposing the readback or just negating t fails.
      const expectedTranslation = [-east, -COSINE * north - SINE * up, SINE * north - COSINE * up];
      const quaternionDistance = Math.min(
        Math.hypot(...recovered.rotation.map((value, index) => value - expectedRotation[index])),
        Math.hypot(...recovered.rotation.map((value, index) => value + expectedRotation[index]))
      );
      expectNear(2 * quaternionDistance, 0, ROTATION_TOLERANCE, 'inverse rotation chord bound');
      expectNear(
        Math.hypot(
          ...recovered.translation.map((value, index) => value - expectedTranslation[index])
        ),
        0,
        TRANSLATION_TOLERANCE,
        'inverse translation error'
      );
      expect(recovered.scale, 'rigid unit scale').toBe(1);

      const aligned = addTransform(
        apply,
        {
          positions: borrowView(
            apply,
            'capture-positions',
            moving.positions.buffer,
            'float32x3',
            rowCount
          ),
          scales: borrowView(apply, 'capture-scales', moving.scales.buffer, 'float32x3', rowCount),
          rotations: borrowView(
            apply,
            'capture-rotations',
            moving.rotations.buffer,
            'float32x4',
            rowCount
          ),
          opacities: borrowView(apply, 'capture-opacities', opacities.buffer, 'float32', rowCount)
        },
        recovered
      );
      await apply.run();
      expect(
        await readIntegers(aligned.invalidCount.buffer),
        'alignment invalid row count'
      ).toEqual([0]);

      const [positions, scales, rotations] = await Promise.all([
        readFloats(aligned.positions.buffer),
        readFloats(aligned.scales.buffer),
        readFloats(aligned.rotations.buffer)
      ]);
      for (let row = 0; row < rowCount; row++) {
        const position = readVector(positions, 3 * row);
        const originalPosition = readVector(packed.positions, 3 * row);
        expectNear(
          Math.hypot(...position.map((value, axis) => value - originalPosition[axis])),
          0,
          CENTRE_TOLERANCE,
          `aligned centre ${row}`
        );
        const originalScale = readVector(packed.scales, 3 * row);
        const originalRotation = readRotation(packed.rotations, 4 * row);
        const alignedScale = readVector(scales, 3 * row);
        const alignedRotation = readRotation(rotations, 4 * row);
        // The host covariance helper uses identity for a bad quaternion, so validate the
        // quaternion norm explicitly before checking the covariance.
        expectNear(Math.hypot(...alignedRotation), 1, 3e-6, `aligned quaternion ${row}`);
        expectComponents(alignedScale, originalScale, 3e-6, `aligned lengths ${row}`);
        expectComponents(
          getSplatCovarianceValues(alignedScale, alignedRotation),
          getSplatCovarianceValues(originalScale, originalRotation),
          COVARIANCE_TOLERANCE,
          `aligned covariance ${row}`
        );
      }
    } finally {
      apply.destroy();
      solve.destroy();
      if (capture !== solve) capture.destroy();
    }
  });
}

function makeScene(
  fixture: Fixture,
  positions: readonly number[],
  scales: readonly number[] = [0.4, 0.3, 0.2],
  mask?: readonly number[]
): GPUSplatScene {
  const rowCount = positions.length / 3;
  return {
    positions: fixture.view('float32x3', new Float32Array(positions)).view,
    scales: fixture.view(
      'float32x3',
      new Float32Array(Array.from({length: rowCount}, () => scales).flat())
    ).view,
    rotations: makeRotationView(
      fixture,
      new Float32Array(Array.from({length: rowCount}, () => [1, 0, 0, 0]).flat())
    ).view,
    opacities: fixture.view('float32', new Float32Array(rowCount).fill(1)).view,
    mask: mask && fixture.view('uint32', new Uint32Array(mask)).view
  };
}

it.each([
  {name: 'one stretched axis', diagonal: [1.00003, 1, 1]},
  {name: 'uniform drift', diagonal: [1.00004, 1.00004, 1.00004]}
])('hands off an ICP solution as rigid after $name in the initial pose', async ({diagonal}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const solve = makeSpatialFixture(device);
  const apply = makeSpatialFixture(device);
  try {
    const axes = [1000, 0, 0, -1000, 0, 0, 0, 1000, 0, 0, -1000, 0, 0, 0, 1000, 0, 0, -1000];
    const source = solve.view('float32x3', new Float32Array(axes)).view;
    const target = solve.view('float32x3', new Float32Array(axes)).view;
    const rounded = getTranslationMatrix([0, 0, 0]);
    [rounded[0], rounded[5], rounded[10]] = diagonal;
    const initial = getSplatICPInitialTransform(rounded);
    const {status, transform, history, inlierMask, parameters} = addICP(
      solve,
      source,
      target,
      MAXIMUM_DISTANCE,
      initial
    );

    await solve.run();
    expect(await readIntegers(status.buffer), 'repaired pose status').toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);
    expectNear((await readFloats(history.buffer))[1], 0, 1e-6, 'repaired pose first RMSE');

    // The solver accepts the rounded pose too. A legacy caller can pass that readback to the
    // rigid helper. Treating even uniform drift as scale would move the 1000-unit centres.
    parameters.buffer.write(packICPParameters(MAXIMUM_DISTANCE, rounded));
    await solve.run();
    expect(await readIntegers(status.buffer), 'rounded pose status').toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);
    expect(await readIntegers(inlierMask.buffer), 'rounded pose inliers').toEqual([
      1, 1, 1, 1, 1, 1
    ]);
    const recovered = getSplatSimilarityFromICPMatrix(await readFloats(transform.buffer));
    expect(recovered.scale, 'scale removed from rigid ICP matrix').toBe(1);
    const aligned = addTransform(apply, makeScene(apply, axes), recovered);
    await apply.run();
    expect(await readIntegers(aligned.invalidCount.buffer), 'aligned axes invalid count').toEqual([
      0
    ]);
    // Float32 spacing at 1000 is about 6.1e-5. The uncorrected poses move points by 0.03 or 0.04.
    expectComponents(
      await readFloats(aligned.positions.buffer),
      axes,
      1.3e-4,
      'aligned axis centres'
    );
  } finally {
    apply.destroy();
    solve.destroy();
  }
});

it('uses compact live sample counts and reports too few matches when a leading row is masked', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepare = makeSpatialFixture(device);
  const solve = makeSpatialFixture(device);
  try {
    const scene = makeScene(prepare, [9, 9, 9, 1, 0, 0, 0, 1, 0], undefined, [0, 1, 1]);
    const source = addSamples(prepare, scene, 'moving-samples', 1, 0);
    const target = addSamples(prepare, scene, 'reference-samples', 1, 0);
    await prepare.run();
    const sourceView = await borrowSamples(solve, 'source-points', source, [1, 2]);
    const targetView = await borrowSamples(solve, 'target-points', target, [1, 2]);
    const result = addICP(solve, sourceView, targetView, 0.01);
    await solve.run();
    expect(await readIntegers(result.status.buffer), 'two live samples').toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
    ]);
    expect(await readIntegers(result.inlierMask.buffer), 'two final inliers').toEqual([1, 1]);
    expect((await readFloats(result.history.buffer)).at(-3), 'history uses live count').toBe(2);
  } finally {
    solve.destroy();
    prepare.destroy();
  }
});

it.each([
  {layout: 'fixed', compact: false},
  {layout: 'compact', compact: true}
])('registers full $layout sample views across mask-only replay', async ({compact}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = [9, 9, 9, 0, 0, 1, 1, 0, 1, 0, 1, 1];
    const mask = fixture.view('uint32', new Uint32Array([0, 0, 1, 1]));
    const scales = fixture.view(
      'float32x3',
      new Float32Array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    );
    const scene = {...makeScene(fixture, positions), mask: mask.view, scales: scales.view};
    const transformed = addTransform(fixture, scene, {
      rotation: [1, 0, 0, 0],
      scale: 1,
      translation: [0, 0, -1]
    });
    const aligned = {
      ...scene,
      positions: transformed.positions.view,
      scales: transformed.scales.view,
      rotations: transformed.rotations.view
    };
    const source = addSamples(fixture, aligned, 'source-samples', 1, 0, compact);
    const target = addSamples(fixture, aligned, 'target-samples', 1, 0, compact);
    // Bind every slot of both real producer views for all three submissions.
    const result = addICP(fixture, source.positions.view, target.positions.view, 0.01);
    for (const revealOrigin of [false, true, false]) {
      const keepOrigin = Number(revealOrigin);
      mask.buffer.write(new Uint32Array([keepOrigin, keepOrigin, 1, 1]));
      await fixture.run();

      const liveRows = revealOrigin ? [1, 2, 3] : [2, 3];
      const inactive = 0xffffffff;
      const sampleRows = compact
        ? [...liveRows, ...Array<number>(4 - liveRows.length).fill(inactive)]
        : [inactive, revealOrigin ? 1 : inactive, 2, 3];
      const samplePositions = sampleRows.flatMap(row =>
        row === inactive ? [NaN, NaN, NaN] : [positions[3 * row], positions[3 * row + 1], 0]
      );
      const validity = sampleRows.map(row => Number(row !== inactive));
      expect(
        await readIntegers(transformed.invalidCount.buffer),
        'Transform unmasked invalid'
      ).toEqual([keepOrigin]);
      expect(
        (await readFloats(transformed.positions.buffer)).slice(0, 3),
        'invalid row pass-through'
      ).toEqual(positions.slice(0, 3));
      for (const [label, samples] of [
        ['source', source],
        ['target', target]
      ] as const) {
        expect(await readFloats(samples.positions.buffer), `${label} positions`).toEqual(
          samplePositions
        );
        expect(await readIntegers(samples.sourceRows.buffer), `${label} rows`).toEqual(sampleRows);
        expect(await readIntegers(samples.validity.buffer), `${label} validity`).toEqual(validity);
        expect(await readIntegers(samples.status.count.buffer), `${label} count`).toEqual([
          liveRows.length
        ]);
        expect(
          await readIntegers(samples.status.invalidCount.buffer),
          `${label} unmasked invalid`
        ).toEqual([keepOrigin]);
      }
      // Zero-filled holes would supply the third noncollinear match on the masked frames.
      expect(await readIntegers(result.status.buffer), 'ICP status').toEqual([
        revealOrigin
          ? GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
          : GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
      ]);
      expect(await readIntegers(result.inlierMask.buffer), 'ICP inliers').toEqual(validity);
      expect((await readFloats(result.history.buffer)).at(-3), 'ICP inlier count').toBe(
        liveRows.length
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('registers eight Gaussian samples where one centre cannot determine a rigid fit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepare = makeSpatialFixture(device);
  const solve = makeSpatialFixture(device);
  try {
    const scene = makeScene(prepare, [0, 0, 0], [0.4, 0.3, 0.2]);
    const moved = addTransform(prepare, scene, {
      rotation: [1, 0, 0, 0],
      scale: 1,
      translation: [1, 0, 0]
    });
    const moving = {
      ...scene,
      positions: moved.positions.view,
      scales: moved.scales.view,
      rotations: moved.rotations.view
    };
    const source = addSamples(prepare, moving, 'moving-samples', 8, 1);
    const target = addSamples(prepare, scene, 'reference-samples', 8, 1);
    await prepare.run();
    const expectedRows = Array<number>(8).fill(0);
    const sourceView = await borrowSamples(solve, 'source-points', source, expectedRows);
    const targetView = await borrowSamples(solve, 'target-points', target, expectedRows);
    const initial = getTranslationMatrix([-1, 0, 0]);
    const result = addICP(solve, sourceView, targetView, 0.01, initial);
    await solve.run();
    expect(await readIntegers(result.status.buffer), 'sampled rigid fit').toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);
    expect(await readIntegers(result.inlierMask.buffer), 'eight sample inliers').toEqual(
      Array<number>(8).fill(1)
    );
    expect((await readFloats(result.history.buffer)).at(-3), 'history sees eight samples').toBe(8);
    expectComponents(
      await readFloats(result.transform.buffer),
      initial,
      2e-5,
      'sampled translation fit'
    );
  } finally {
    solve.destroy();
    prepare.destroy();
  }
});

it('matches tetrahedron centres by distance despite a cyclic permutation of the reference rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const solve = makeSpatialFixture(device);
  try {
    const tetrahedron = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
    const source = solve.view('float32x3', new Float32Array(tetrahedron)).view;
    const target = solve.view(
      'float32x3',
      new Float32Array([...tetrahedron.slice(3), ...tetrahedron.slice(0, 3)])
    ).view;
    const result = addICP(solve, source, target, 0.01);
    await solve.run();
    // Index pairing would reject every pair at this cutoff.
    expect(await readIntegers(result.status.buffer), 'permuted tetrahedron status').toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);
    expect(await readIntegers(result.inlierMask.buffer), 'permuted tetrahedron inliers').toEqual([
      1, 1, 1, 1
    ]);
    expectComponents(
      await readFloats(result.transform.buffer),
      getTranslationMatrix([0, 0, 0]),
      2e-5,
      'tetrahedron fit'
    );
  } finally {
    solve.destroy();
  }
});

it('uses vertical alignment uncertainty in the level of detection after splat registration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const makeFloat = (value: number) => fixture.view('float32', new Float32Array([value]));
    const makeInteger = (value: number) => fixture.view('uint32', new Uint32Array([value]));
    const difference = makeFloat(NaN);
    const levelOfDetection = makeFloat(NaN);
    const changeClass = makeInteger(0xffffffff);
    const validity = makeInteger(0xffffffff);
    const gainCount = makeInteger(0xffffffff);
    const confidenceMultiplier = 1.96;
    const parameters = fixture.view(
      'float32',
      getGPUSplatChangeDetectionParameterValues({
        confidenceMultiplier,
        registrationError: 0.03
      })
    );
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 1,
        height: 1,
        surfaceKind: 'elevation',
        before: {surface: makeFloat(10).view, validity: makeInteger(1).view},
        after: {surface: makeFloat(10.02).view, validity: makeInteger(1).view},
        parameters: parameters.view,
        output: {
          difference: difference.view,
          levelOfDetection: levelOfDetection.view,
          significance: makeFloat(NaN).view,
          changeClass: changeClass.view,
          validity: validity.view,
          status: {
            gainCount: gainCount.view,
            changedCount: makeInteger(0xffffffff).view,
            lossCount: makeInteger(0xffffffff).view,
            nonfinitePixelCount: makeInteger(0xffffffff).view
          }
        }
      })
    );
    await fixture.run();
    // Both surface variances are zero, so the entire detection level is 1.96 × 0.03 m.
    expectComponents(await readFloats(difference.buffer), [0.02], 1e-6, 'elevation difference');
    expectComponents(await readFloats(levelOfDetection.buffer), [0.0588], 2e-7, 'registration LoD');
    expect(await readIntegers(validity.buffer), 'comparable pixel').toEqual([1]);
    expect(
      await readIntegers(changeClass.buffer),
      'uncertainty includes the observed difference'
    ).toEqual([GPU_SPLAT_CHANGE_CLASS_UNCHANGED]);
    expect(await readIntegers(gainCount.buffer), 'no gains with uncertainty').toEqual([0]);

    parameters.buffer.write(getGPUSplatChangeDetectionParameterValues({confidenceMultiplier}));
    await fixture.run();
    expectComponents(await readFloats(levelOfDetection.buffer), [0], 0, 'zero registration LoD');
    expect(await readIntegers(changeClass.buffer), 'classification without uncertainty').toEqual([
      GPU_SPLAT_CHANGE_CLASS_GAIN
    ]);
    expect(await readIntegers(gainCount.buffer), 'one gain with zero uncertainty').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
