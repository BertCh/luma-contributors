// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getGPUAdamStepParameterValues} from '../../../../src/analysis-core/kernels/adam-step-parameters';
import {getGPUSplatCameraParameterValues} from '../../../../src/splat-analysis/operations/splat-camera';
import {GPUSplatTrainingStep} from '../../../../src/splat-analysis/training/gpu-splat-training-step';
import {
  GPUSplatTrainingProjection,
  GPUSplatTrainingProjectionAdjoint
} from '../../../../src/splat-analysis/training/projection/index';
import {AdjointDotProductCheck} from '../../../../src/testing/inverse-problem/inverse-problem-checks/adjoint-dot-product-check';
import {requireTestDevice} from '../../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../../spatial-test-utils';
import {decodeReferenceSplats, renderTrainingReference} from '../splat-training-reference';
import {
  buildProjectionReferenceSplats,
  differenceProjectionAdjoint,
  differenceProjectionDirection,
  differenceProjectionObjective,
  evaluateProjectionReference,
  PROJECTION_REFERENCE_SCENE,
  type ProjectionReferenceScene
} from './splat-training-projection-reference';

const SPLAT_COUNT = 2;
const APPEARANCE = new Float32Array([0.7, 0.2, 0.1, 0.4, 0.1, 0.8, 0.4, -0.3]);
const PREFIX_SENTINEL = 0x7f123456;
const IDENTITY_VIEW = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

function makeProjectionFixture(
  device: Device,
  referenceScene: ProjectionReferenceScene = PROJECTION_REFERENCE_SCENE,
  material: Float32Array = APPEARANCE
) {
  const fixture = makeSpatialFixture(device);
  const {graph} = fixture;
  const rowCount = referenceScene.positions.length / 3;
  let nextOffset = 4;
  const prefixChecks: (() => Promise<void>)[] = [];
  function shiftedView<Format extends 'float32' | 'float32x3' | 'uint32'>(
    format: Format,
    data: Float32Array | Uint32Array
  ) {
    const offset = nextOffset;
    nextOffset += 4;
    const storage = fixture.view(format, data, offset);
    const prefix = new Uint32Array(offset / 4).fill(PREFIX_SENTINEL);
    storage.buffer.write(prefix, 0);
    prefixChecks.push(async () => {
      expect((await readIntegers(storage.buffer)).slice(0, prefix.length)).toEqual(
        Array.from(prefix)
      );
    });
    return {
      ...storage,
      offset,
      write: (values: Float32Array | Uint32Array) => storage.buffer.write(values, offset)
    };
  }
  function floats(data: number | Float32Array) {
    const storage = shiftedView(
      'float32',
      typeof data === 'number' ? new Float32Array(data).fill(-99) : data
    );
    return {...storage, read: () => readFloats(storage.buffer, storage.offset)};
  }
  function integers(...data: number[]) {
    const storage = shiftedView('uint32', Uint32Array.from(data));
    return {...storage, read: () => readIntegers(storage.buffer, storage.offset)};
  }
  function makeStatus() {
    const complete = integers(9);
    const invalidCount = integers(9);
    const approximation = integers(9);
    return {
      views: {
        complete: complete.view,
        invalidCount: invalidCount.view,
        approximation: approximation.view
      },
      read: async () =>
        (await Promise.all([complete.read(), invalidCount.read(), approximation.read()])).flat()
    };
  }
  const positions = shiftedView('float32x3', Float32Array.from(referenceScene.positions));
  const covariances = floats(Float32Array.from(referenceScene.covariances));
  const cameraValues = getGPUSplatCameraParameterValues(referenceScene.camera);
  const camera = floats(cameraValues);
  const appearance = floats(material);
  const appearanceView = graph.createDataView(appearance.view.buffer, {
    format: 'float32x4',
    length: rowCount,
    byteOffset: appearance.offset
  });
  const scene = {positions: positions.view, covariances: covariances.view, camera: camera.view};
  const depths = floats(rowCount);
  const weights = floats(rowCount * 9);
  const validity = integers(...Array<number>(rowCount).fill(9));
  const forwardStatus = makeStatus();
  graph.add(
    new GPUSplatTrainingProjection({
      ...scene,
      appearance: appearanceView,
      output: {
        depths: depths.view,
        weights: weights.view,
        validity: validity.view,
        status: forwardStatus.views
      }
    })
  );
  const checkPrefixes = () => Promise.all(prefixChecks.map(check => check()));
  return {
    ...fixture,
    floats,
    integers,
    shiftedView,
    checkPrefixes,
    makeStatus,
    scene,
    depths,
    weights,
    validity,
    forwardStatus,
    positions,
    covariances,
    appearance,
    camera,
    cameraValues
  };
}

function expectNear(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < actual.length; index++) {
    expect(
      Number.isFinite(actual[index]) && Number.isFinite(expected[index]),
      `entry ${index}`
    ).toBe(true);
    expect(Math.abs(actual[index] - expected[index]), `entry ${index}`).toBeLessThanOrEqual(
      tolerance * (1 + Math.abs(expected[index]))
    );
  }
}

it('projects two correlated splats and matches coordinate differences and the adjoint dot product', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeProjectionFixture(device);
  try {
    const observationProbe = new Float32Array([
      0.21, -0.31, 0.45, -0.22, 0.11, 0.73, -0.34, 0.12, -0.19, 0.31, 0.28, -0.47
    ]);
    const physicalCotangents = new Float32Array(SPLAT_COUNT * 9).fill(NaN);
    const depthCotangents = new Float32Array(SPLAT_COUNT);
    for (let row = 0; row < SPLAT_COUNT; row++) {
      physicalCotangents.set(observationProbe.subarray(6 * row, 6 * row + 5), 9 * row + 4);
      depthCotangents[row] = observationProbe[6 * row + 5];
    }
    const gradients = fixture.floats(18);
    const cameraGradients = fixture.floats(10);
    const reverseStatus = fixture.makeStatus();
    const physical = fixture.floats(physicalCotangents);
    const depth = fixture.floats(depthCotangents);
    fixture.graph.add(
      new GPUSplatTrainingProjectionAdjoint({
        ...fixture.scene,
        projectionValidity: fixture.validity.view,
        projectedGradients: physical.view,
        depthAdjoints: depth.view,
        output: {
          gradients: gradients.view,
          cameraGradients: cameraGradients.view,
          status: reverseStatus.views
        }
      })
    );

    await fixture.run();
    expect(await fixture.forwardStatus.read()).toEqual([1, 0, 1]);
    expect(await fixture.validity.read()).toEqual([1, 1]);
    expect(await reverseStatus.read()).toEqual([1, 0, 1]);
    const weights = await fixture.weights.read();
    expect([...weights.slice(0, 4), ...weights.slice(9, 13)]).toEqual(Array.from(APPEARANCE));
    const depths = await fixture.depths.read();
    const projected = decodeReferenceSplats(weights, depths);
    expectNear(
      projected.flatMap(splat => [...splat.mean, ...splat.covariance, splat.depth]),
      evaluateProjectionReference(PROJECTION_REFERENCE_SCENE),
      2e-6
    );
    const actualGradient = [...(await gradients.read()), ...(await cameraGradients.read())];
    expectNear(
      actualGradient,
      differenceProjectionAdjoint(PROJECTION_REFERENCE_SCENE, observationProbe),
      3e-5
    );
    const dotProduct = await new AdjointDotProductCheck({
      parameterProbe: Float64Array.from(
        actualGradient,
        (_, index) => (((index * 7) % 11) - 5) / 16
      ),
      observationProbe,
      applyJacobian: direction =>
        differenceProjectionDirection(PROJECTION_REFERENCE_SCENE, direction),
      applyAdjoint: () => actualGradient,
      absoluteTolerance: 3e-5,
      relativeTolerance: 3e-5
    }).run();
    expect(dotProduct.status).toEqual({complete: true, passed: true});

    // Corrupt only the first covariance, then exercise both strict clip endpoints on replay.
    const invalidCovariance = PROJECTION_REFERENCE_SCENE.covariances.slice();
    invalidCovariance[5] = -0.25;
    fixture.covariances.write(invalidCovariance);
    const replayProbe = observationProbe.slice();
    replayProbe[6] = 0.91;
    const replayCotangents = physicalCotangents.slice();
    replayCotangents[13] = replayProbe[6];
    physical.write(replayCotangents);
    await fixture.run();
    expect(await fixture.validity.read()).toEqual([0, 1]);
    expect(await fixture.forwardStatus.read()).toEqual([0, 1, 1]);
    expect(await reverseStatus.read()).toEqual([0, 1, 1]);
    expect((await fixture.weights.read()).slice(0, 9).every(Number.isNaN)).toBe(true);
    expect((await fixture.depths.read())[0]).toBeNaN();
    const rejectedGradients = await gradients.read();
    expect(rejectedGradients.slice(0, 9).every(Number.isNaN)).toBe(true);
    const replayGradient = differenceProjectionAdjoint(PROJECTION_REFERENCE_SCENE, replayProbe);
    expectNear(rejectedGradients.slice(9), replayGradient.slice(9, 18), 3e-5);
    expect((await cameraGradients.read()).every(Number.isNaN)).toBe(true);

    const clipCamera = getGPUSplatCameraParameterValues({
      ...PROJECTION_REFERENCE_SCENE.camera,
      viewMatrix: IDENTITY_VIEW
    });
    fixture.covariances.write(PROJECTION_REFERENCE_SCENE.covariances);
    fixture.camera.write(clipCamera);
    fixture.positions.write(new Float32Array([0, 0, 0.5, 0, 0, 8]));
    await fixture.run();
    expect(await fixture.validity.read()).toEqual([0, 0]);
    expect(await fixture.forwardStatus.read()).toEqual([0, 2, 1]);
    expect(await reverseStatus.read()).toEqual([0, 2, 1]);

    fixture.camera.write(fixture.cameraValues);
    fixture.positions.write(PROJECTION_REFERENCE_SCENE.positions);
    physical.write(physicalCotangents);
    await fixture.run();
    expect(await fixture.forwardStatus.read()).toEqual([1, 0, 1]);
    expect(await reverseStatus.read()).toEqual([1, 0, 1]);
    expect(await fixture.validity.read()).toEqual([1, 1]);
    expectNear(await fixture.weights.read(), weights, 0);
    expectNear(await fixture.depths.read(), depths, 0);
    expectNear([...(await gradients.read()), ...(await cameraGradients.read())], actualGradient, 0);
    await fixture.checkPrefixes();
  } finally {
    fixture.destroy();
  }
});

it('certifies the packed covariance, contracts sensitive axes and propagates forward rejections', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const camera = {
    ...PROJECTION_REFERENCE_SCENE.camera,
    viewMatrix: IDENTITY_VIEW,
    focalLength: [1, 1] as const
  };
  const fixture = makeProjectionFixture(
    device,
    {
      camera,
      positions: [0, 0, 1],
      covariances: [2, 0, 2, 1, 0, 2]
    },
    APPEARANCE.slice(0, 4)
  );
  try {
    const physical = fixture.floats(new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 0]));
    const gradients = fixture.floats(9);
    const cameraGradients = fixture.floats(10);
    const status = fixture.makeStatus();
    fixture.graph.add(
      new GPUSplatTrainingProjectionAdjoint({
        ...fixture.scene,
        projectionValidity: fixture.validity.view,
        projectedGradients: physical.view,
        output: {
          gradients: gradients.view,
          cameraGradients: cameraGradients.view,
          status: status.views
        }
      })
    );
    // A supplied validity word does not exempt the adjoint's primal covariance check.
    const geometryGradients = fixture.floats(9);
    const geometryCamera = fixture.floats(10);
    const geometryStatus = fixture.makeStatus();
    fixture.graph.add(
      new GPUSplatTrainingProjectionAdjoint({
        ...fixture.scene,
        id: 'geometry-adjoint',
        projectionValidity: fixture.integers(1).view,
        projectedGradients: physical.view,
        output: {
          gradients: geometryGradients.view,
          cameraGradients: geometryCamera.view,
          status: geometryStatus.views
        }
      })
    );

    await fixture.run();
    expect(await fixture.validity.read()).toEqual([0]);
    expect(await fixture.forwardStatus.read()).toEqual([0, 1, 1]);
    expect(await status.read()).toEqual([0, 1, 1]);
    expect(await geometryStatus.read()).toEqual([0, 1, 1]);
    expect((await fixture.weights.read()).every(Number.isNaN)).toBe(true);
    expect((await fixture.depths.read()).every(Number.isNaN)).toBe(true);
    expect((await geometryGradients.read()).every(Number.isNaN)).toBe(true);

    fixture.camera.write(getGPUSplatCameraParameterValues({...camera, focalLength: [256, 1]}));
    fixture.positions.write(new Float32Array([1, 0, 1]));
    fixture.covariances.write(new Float32Array([2, 0, 2, 1, 0, 2 + 2 ** -22]));
    physical.write(new Float32Array([0, 0, 0, 0, 0, 0, 1, 0, 0]));
    await fixture.run();
    expect(await fixture.forwardStatus.read()).toEqual([1, 0, 1]);
    expect(await status.read()).toEqual([1, 0, 1]);
    const [splat] = decodeReferenceSplats(
      await fixture.weights.read(),
      await fixture.depths.read()
    );
    // The X variance is 256² times the exact low bit in Czz. The focal derivative is 2 Cxx_screen / fx.
    expectNear(splat.covariance, [1 / 64, 0, 1], 2e-7);
    expectNear([(await cameraGradients.read())[6]], [2 ** -13], 1e-8);

    fixture.camera.write(fixture.cameraValues);
    fixture.positions.write(new Float32Array([0, 0, 1]));
    fixture.covariances.write(new Float32Array([1, 0, 0, 1, 0, 1]));
    fixture.appearance.write(new Float32Array([0.7, 0.2, 0.1, 33]));
    physical.write(new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 0]));
    await fixture.run();
    expect(await fixture.validity.read()).toEqual([0]);
    expect(await fixture.forwardStatus.read()).toEqual([0, 1, 1]);
    expect(await status.read()).toEqual([0, 1, 1]);
    expect((await gradients.read()).every(Number.isNaN)).toBe(true);
    expect((await cameraGradients.read()).every(Number.isNaN)).toBe(true);
    expect((await fixture.weights.read()).every(Number.isNaN)).toBe(true);
    expect((await fixture.depths.read()).every(Number.isNaN)).toBe(true);

    const covarianceScale = 2 ** 18;
    fixture.camera.write(
      getGPUSplatCameraParameterValues({...camera, focalLength: [4, 4], far: 4096})
    );
    fixture.positions.write(new Float32Array([0, 0, 2048]));
    fixture.covariances.write(
      new Float32Array([covarianceScale, 0, 0, covarianceScale, 0, covarianceScale])
    );
    fixture.appearance.write(APPEARANCE.slice(0, 4));
    physical.write(new Float32Array([0, 0, 0, 0, 0, 0, 2 ** 118, 0, 0]));
    await fixture.run();
    // The preflight magnitude envelope rejects the pullback before the overflowing multiplication.
    expect(await fixture.forwardStatus.read()).toEqual([1, 0, 1]);
    expect(await status.read()).toEqual([0, 1, 1]);
    expect((await gradients.read()).every(Number.isNaN)).toBe(true);
    expect((await cameraGradients.read()).every(Number.isNaN)).toBe(true);

    // The intermediate bound adds 35 to the cotangent exponent. 2^91 fails the
    // documented conservative envelope even though its old arithmetic would stay finite.
    physical.write(new Float32Array([0, 0, 0, 0, 0, 0, 2 ** 91, 0, 0]));
    await fixture.run();
    expect(await status.read()).toEqual([0, 1, 1]);
    physical.write(new Float32Array([0, 0, 0, 0, 0, 0, 2 ** 90, 0, 0]));
    await fixture.run();
    expect(await status.read()).toEqual([1, 0, 1]);
    const boundedCamera = await cameraGradients.read();
    expectNear([boundedCamera[5], boundedCamera[6]], [-(2 ** 80), 2 ** 89], 1e-6);
    expectNear([(await gradients.read())[3]], [2 ** 72], 1e-6);
    await fixture.checkPrefixes();
  } finally {
    fixture.destroy();
  }
});

it('preserves a unit camera gradient between cancelling large terms in either row order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeProjectionFixture(
    device,
    {
      camera: {
        ...PROJECTION_REFERENCE_SCENE.camera,
        viewMatrix: IDENTITY_VIEW,
        focalLength: [1, 1]
      },
      positions: [0, 0, 1, 0, 0, 1, 0, 0, 1],
      covariances: [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1]
    },
    new Float32Array(12)
  );
  try {
    const physical = fixture.floats(27);
    const cameraGradients = fixture.floats(10);
    const status = fixture.makeStatus();
    fixture.graph.add(
      new GPUSplatTrainingProjectionAdjoint({
        ...fixture.scene,
        projectionValidity: fixture.validity.view,
        projectedGradients: physical.view,
        output: {
          gradients: fixture.floats(27).view,
          cameraGradients: cameraGradients.view,
          status: status.views
        }
      })
    );
    const large = 2 ** 24;
    for (const cotangents of [
      [large, 1, -large],
      [large, -large, 1]
    ]) {
      const words = new Float32Array(27);
      cotangents.forEach((value, row) => {
        words[row * 9 + 4] = value;
      });
      physical.write(words);
      await fixture.run();
      expect(await status.read()).toEqual([1, 0, 1]);
      expect(await cameraGradients.read()).toEqual([0, 1, 0, 1, 0, 0, 0, 0, 1, 0]);
    }
    await fixture.checkPrefixes();
  } finally {
    fixture.destroy();
  }
});

it('composes with the existing 2D trainer and propagates its image loss through the camera', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Reverse source order so sorted ranks cannot stand in for source rows in the reverse pass.
  const referenceScene = {
    ...PROJECTION_REFERENCE_SCENE,
    positions: [
      ...PROJECTION_REFERENCE_SCENE.positions.slice(3),
      ...PROJECTION_REFERENCE_SCENE.positions.slice(0, 3)
    ],
    covariances: [
      ...PROJECTION_REFERENCE_SCENE.covariances.slice(6),
      ...PROJECTION_REFERENCE_SCENE.covariances.slice(0, 6)
    ]
  };
  const appearance = new Float32Array([...APPEARANCE.slice(4), ...APPEARANCE.slice(0, 4)]);
  const fixture = makeProjectionFixture(device, referenceScene, appearance);
  try {
    const width = 4;
    const height = 3;
    const targetColors = new Float32Array(3 * width * height);
    const supervision = fixture.shiftedView('float32x3', targetColors);
    const rendered = fixture.shiftedView(
      'float32x3',
      new Float32Array(targetColors.length).fill(-99)
    );
    const loss = fixture.floats(1);
    const physicalGradients = fixture.floats(18);
    const trainingStatus = fixture.makeStatus();
    const candidateOverflow = fixture.integers(9);
    fixture.graph.add(
      new GPUSplatTrainingStep({
        search: 'exhaustive',
        width,
        height,
        depths: fixture.depths.view,
        targetColors: supervision.view,
        maximumIterations: 1,
        optimizerParameters: fixture.floats(getGPUAdamStepParameterValues({learningRate: 0.01}))
          .view,
        output: {
          renderedColors: rendered.view,
          loss: loss.view,
          gradients: physicalGradients.view,
          optimizerGradients: fixture.floats(18).view,
          status: {...trainingStatus.views, candidateOverflow: candidateOverflow.view},
          optimizer: {
            weights: fixture.weights.view,
            firstMoment: fixture.floats(new Float32Array(18)).view,
            secondMoment: fixture.floats(new Float32Array(18)).view,
            lossHistory: fixture.floats(2).view,
            status: {
              iterationCount: fixture.integers(0).view,
              converged: fixture.integers(0).view,
              iterationLimitReached: fixture.integers(0).view,
              invalidCount: fixture.integers(0).view
            }
          }
        }
      })
    );
    const sceneGradients = fixture.floats(18);
    const cameraGradients = fixture.floats(10);
    const reverseStatus = fixture.makeStatus();
    fixture.graph.add(
      new GPUSplatTrainingProjectionAdjoint({
        ...fixture.scene,
        projectionValidity: fixture.validity.view,
        projectedGradients: physicalGradients.view,
        output: {
          gradients: sceneGradients.view,
          cameraGradients: cameraGradients.view,
          status: reverseStatus.views
        }
      })
    );

    const image = {width, height, targetColors};
    const renderReference = (observations: ArrayLike<number>) =>
      renderTrainingReference(image, buildProjectionReferenceSplats(observations, appearance));
    const expected = renderReference(evaluateProjectionReference(referenceScene));
    const expectedGradient = differenceProjectionObjective(
      referenceScene,
      observations => renderReference(observations).loss
    );

    await fixture.run();
    expect(await trainingStatus.read()).toEqual([1, 0, 1]);
    expect(await candidateOverflow.read()).toEqual([0]);
    expect(await reverseStatus.read()).toEqual([1, 0, 1]);
    const projectedDepths = await fixture.depths.read();
    expect(projectedDepths[0]).toBeGreaterThan(projectedDepths[1]);
    expectNear(await readFloats(rendered.buffer, rendered.offset), expected.colors, 3e-6);
    expectNear(await loss.read(), [expected.loss], 2e-6);
    expectNear(
      [...(await sceneGradients.read()), ...(await cameraGradients.read())],
      expectedGradient,
      2e-5
    );

    // An incomplete image step advertises loss via NaN physical gradients. Reuse the same graph.
    supervision.write(new Float32Array([-1]));
    await fixture.run();
    expect(await fixture.forwardStatus.read()).toEqual([1, 0, 1]);
    expect(await trainingStatus.read()).toEqual([0, 1, 1]);
    expect(await reverseStatus.read()).toEqual([0, 2, 1]);
    expect((await sceneGradients.read()).every(Number.isNaN)).toBe(true);
    expect((await cameraGradients.read()).every(Number.isNaN)).toBe(true);
    await fixture.checkPrefixes();
  } finally {
    fixture.destroy();
  }
});
