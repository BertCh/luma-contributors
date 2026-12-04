// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  computePoseLeastSquaresOnCPU,
  CPUPoseLeastSquaresOperation,
  type CPUPoseLeastSquaresInput
} from '../../../src/analysis-core/kernels/pose-least-squares/cpu-pose-least-squares-operation';
import {GPUPoseLeastSquares} from '../../../src/analysis-core/kernels/pose-least-squares/gpu-pose-least-squares';
import {GPUPoseLeastSquaresOperation} from '../../../src/analysis-core/kernels/pose-least-squares/gpu-pose-least-squares-operation';
import {
  getGPUPoseLeastSquaresParameterValues,
  POSE_LEAST_SQUARES_FLAGS,
  type PoseLeastSquaresShape
} from '../../../src/analysis-core/kernels/pose-least-squares/pose-least-squares-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createCoupledPoseScene,
  createPoseBatchFixture,
  createRankThresholdScene,
  createSingleCrossingScene,
  createSmallImprovementScene,
  getDensePoseReference,
  getReprojectionObjective,
  projectPose
} from './pose-least-squares-oracle';

function expectCloseRows(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance: number
) {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < actual.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index], `word ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `word ${index}`).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), `word ${index}`).toBeLessThanOrEqual(
        tolerance * Math.max(1, Math.abs(expected[index]))
      );
    }
  }
}

function runPoseOperations(
  device: Device,
  input: CPUPoseLeastSquaresInput,
  shape: PoseLeastSquaresShape
) {
  const ports = {
    ...shape,
    cameraPositions: 'camera',
    observations: 'images',
    mask: 'keep',
    damping: 'lambda',
    parameters: 'parameters'
  };
  return runOperationGraph(device, {
    inputs: {
      camera: {format: 'float32x3', values: input.cameraPositions},
      images: {format: 'float32x2', values: input.observations},
      keep: {format: 'uint32', values: input.mask},
      lambda: {format: 'float32', values: input.damping},
      parameters: {format: 'float32', values: input.parameters}
    },
    operations: [
      new GPUPoseLeastSquaresOperation({
        ...ports,
        id: 'pose-gpu',
        output: {step: 'gpuStep', diagnostics: 'gpuDiagnostics', flags: 'gpuFlags'}
      }),
      new CPUPoseLeastSquaresOperation({
        ...ports,
        id: 'pose-cpu',
        output: {step: 'cpuStep', diagnostics: 'cpuDiagnostics', flags: 'cpuFlags'}
      })
    ],
    outputs: ['gpuStep', 'gpuDiagnostics', 'gpuFlags', 'cpuStep', 'cpuDiagnostics', 'cpuFlags']
  });
}

it('matches an independent float64 QR step from central differences on a coupled robust pose fit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createCoupledPoseScene();
  const mask = new Uint32Array(8).fill(1);
  const parameters = getGPUPoseLeastSquaresParameterValues({huberScale: 0.06});
  const damping = Float32Array.of(0.01);
  const result = await runPoseOperations(
    device,
    {...scene, mask, parameters, damping},
    {
      batchCount: 1,
      observationCount: 8
    }
  );
  const expected = getDensePoseReference(
    scene.cameraPositions,
    scene.observations,
    parameters[0],
    damping[0]
  );
  expect(expected).toBeDefined();
  expectCloseRows(result['gpuStep'], expected!, 6e-5);
  expectCloseRows(result['cpuStep'], expected!, 2e-6);
  const before = getReprojectionObjective(
    projectPose(scene.cameraPositions, new Float64Array(6)),
    scene.observations,
    parameters[0]
  );
  const after = getReprojectionObjective(
    projectPose(scene.cameraPositions, expected!),
    scene.observations,
    parameters[0]
  );
  expect(after).toBeLessThan(before);
  expectCloseRows(result['gpuDiagnostics'], [before, after, after, damping[0] / 2], 3e-6);
  expectCloseRows(result['gpuDiagnostics'], result['cpuDiagnostics'], 3e-6);
  const flags = POSE_LEAST_SQUARES_FLAGS.VALID | POSE_LEAST_SQUARES_FLAGS.ACCEPTED_STEP;
  expect(result['gpuFlags']).toEqual(Uint32Array.of(flags));
  expect(result['cpuFlags']).toEqual(Uint32Array.of(flags));
});

it('keeps small improvements with either ordering, including when the published totals tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const changes = [2 ** -12, 2 ** -12, 2 ** -15, 2 ** -15];
  const scenes = changes.map((change, index) =>
    createSmallImprovementScene(change, index % 2 === 0)
  );
  const result = await runPoseOperations(
    device,
    {
      cameraPositions: Float32Array.from(
        scenes.flatMap(scene => Array.from(scene.cameraPositions))
      ),
      observations: Float32Array.from(scenes.flatMap(scene => Array.from(scene.observations))),
      mask: new Uint32Array(4 * 58).fill(1),
      damping: new Float32Array(4),
      parameters: getGPUPoseLeastSquaresParameterValues()
    },
    {batchCount: 4, observationCount: 58}
  );
  const {VALID, ACCEPTED_STEP} = POSE_LEAST_SQUARES_FLAGS;
  for (const [steps, diagnostics, flags] of [
    [result['gpuStep'], result['gpuDiagnostics'], result['gpuFlags']],
    [result['cpuStep'], result['cpuDiagnostics'], result['cpuFlags']]
  ]) {
    expect(flags).toEqual(new Uint32Array(4).fill(VALID | ACCEPTED_STEP));
    for (const [batch, change] of changes.entries()) {
      const offset = batch * 4;
      // The two on-axis points contribute cost 1 and zero net gradient. The other
      // projected squared radii sum to 7 * 5, giving cost 1 + 35 * change² / 2.
      expect(diagnostics[offset]).toBe(Math.fround(1 + 17.5 * change ** 2));
      expect(diagnostics[offset + 1]).toBe(1);
      expect(diagnostics[offset + 2]).toBe(1);
      expect(diagnostics[offset + 3]).toBe(0);
      expect(Math.abs(steps[batch * 6 + 5] + 2 * change)).toBeLessThan(2e-7);
    }
  }
});

it('reports the same rank classifications with wide and normalized camera units', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenes = [
    createRankThresholdScene(768, 1),
    createRankThresholdScene(768, 8192),
    createRankThresholdScene(512, 1),
    createRankThresholdScene(512, 8192)
  ];
  const result = await runPoseOperations(
    device,
    {
      cameraPositions: Float32Array.from(
        scenes.flatMap(scene => Array.from(scene.cameraPositions))
      ),
      observations: Float32Array.from(scenes.flatMap(scene => Array.from(scene.observations))),
      mask: new Uint32Array(16).fill(1),
      damping: new Float32Array(4).fill(0.25),
      parameters: getGPUPoseLeastSquaresParameterValues()
    },
    {batchCount: 4, observationCount: 4}
  );
  const {VALID, STATIONARY, RANK_DEFICIENT} = POSE_LEAST_SQUARES_FLAGS;
  const expectedFlags = Uint32Array.of(
    VALID | STATIONARY,
    VALID | STATIONARY,
    RANK_DEFICIENT,
    RANK_DEFICIENT
  );
  expect(result['gpuFlags']).toEqual(expectedFlags);
  expect(result['cpuFlags']).toEqual(expectedFlags);
  expect(result['gpuStep']).toEqual(new Float32Array(24));
  expect(result['cpuStep']).toEqual(new Float32Array(24));
});

it('rejects the whole trial when only the ninth correspondence crosses the camera plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createSingleCrossingScene();
  // The shallow on-axis point has zero residual and zero axial derivative, so the
  // proposal remains -0.2 in depth, improving all eight other correspondences.
  const reference = getDensePoseReference(scene.cameraPositions, scene.observations, 0, 0.25);
  expect(reference![5]).toBeCloseTo(-0.2, 7);
  const projected = projectPose(scene.cameraPositions, reference!);
  expect(projected[16]).toBeNaN();
  expect(projected[17]).toBeNaN();
  expect(
    getReprojectionObjective(projected.subarray(0, 16), scene.observations.subarray(0, 16), 0)
  ).toBeLessThan(5 / 128);
  const result = await runPoseOperations(
    device,
    {
      ...scene,
      mask: new Uint32Array(9).fill(1),
      damping: Float32Array.of(0.25),
      parameters: getGPUPoseLeastSquaresParameterValues()
    },
    {batchCount: 1, observationCount: 9}
  );
  const {VALID, TRIAL_INVALID} = POSE_LEAST_SQUARES_FLAGS;
  for (const [steps, diagnostics, flags] of [
    [result['gpuStep'], result['gpuDiagnostics'], result['gpuFlags']],
    [result['cpuStep'], result['cpuDiagnostics'], result['cpuFlags']]
  ]) {
    expect(flags).toEqual(Uint32Array.of(VALID | TRIAL_INVALID));
    expect(steps).toEqual(new Float32Array(6));
    expectCloseRows(diagnostics, [5 / 128, NaN, 5 / 128, 1], 1e-6);
  }
});

it('isolates batch rows and overwrites stale results on replay with nonzero view offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createPoseBatchFixture();
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const guard = 777;
  const bind = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32'>(
    values: Float32Array | Uint32Array,
    format: Format,
    components: number
  ) => {
    const buffer = createOutputBuffer(device, values.length + 2);
    buffers.push(buffer);
    const guardedValues =
      format === 'uint32'
        ? new Uint32Array(values.length + 2)
        : new Float32Array(values.length + 2);
    guardedValues.fill(guard);
    guardedValues.set(values, 1);
    buffer.write(guardedValues);
    const handle = graph.importBuffer(
      {id: `pose-buffer-${buffers.length}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {
      format,
      length: values.length / components,
      byteOffset: 4
    });
    return {buffer, view};
  };
  try {
    const camera = bind(input.cameraPositions, 'float32x3', 3);
    const observations = bind(input.observations, 'float32x2', 2);
    const mask = bind(input.mask, 'uint32', 1);
    const damping = bind(input.damping, 'float32', 1);
    const parameters = bind(input.parameters, 'float32', 1);
    const steps = bind(new Float32Array(input.batchCount * 6).fill(guard), 'float32', 1);
    const diagnostics = bind(new Float32Array(input.batchCount * 4).fill(guard), 'float32x4', 4);
    const flags = bind(new Uint32Array(input.batchCount).fill(guard), 'uint32', 1);
    graph.add(
      new GPUPoseLeastSquares({
        batchCount: input.batchCount,
        observationCount: input.observationCount,
        cameraPositions: camera.view,
        observations: observations.view,
        mask: mask.view,
        damping: damping.view,
        parameters: parameters.view,
        output: {step: steps.view, diagnostics: diagnostics.view, flags: flags.view}
      })
    );
    const compiled = graph.compile();
    try {
      // Replay checks a changed floor, an invalid range and a raw subnormal Huber word.
      const subnormalHuber = Float32Array.of(2 ** -140, 1e-6, 0, 0.5);
      for (const current of [
        input.parameters,
        Float32Array.of(0, 1e-6, 0.3125, 0.5),
        Float32Array.of(0, 1e-6, 0.5, 0.25),
        subnormalHuber,
        input.parameters
      ]) {
        parameters.buffer.write(current, 4);
        submitGraph(device, compiled, undefined);
        const expected = computePoseLeastSquaresOnCPU({...input, parameters: current}, input);
        const [actualSteps, actualDiagnostics, actualFlags] = await Promise.all([
          readFloat32(steps.buffer),
          readFloat32(diagnostics.buffer),
          readUint32(flags.buffer)
        ]);
        expectCloseRows(actualSteps, [guard, ...expected.step, guard], 6e-5);
        expectCloseRows(actualDiagnostics, [guard, ...expected.diagnostics, guard], 3e-5);
        expect(actualFlags).toEqual([guard, ...expected.flags, guard]);
        if (current === subnormalHuber) {
          expect(actualFlags.slice(1, -1)).toEqual(
            Array(input.batchCount).fill(POSE_LEAST_SQUARES_FLAGS.INVALID_INPUT)
          );
        }
        if (current === input.parameters) {
          const {
            VALID,
            ACCEPTED_STEP,
            TRIAL_INVALID,
            DAMPING_LIMIT_REACHED,
            RANK_DEFICIENT,
            NUMERICAL_FAILURE
          } = POSE_LEAST_SQUARES_FLAGS;
          expect(actualFlags.slice(1, 5)).toEqual([
            VALID | ACCEPTED_STEP,
            VALID,
            VALID | TRIAL_INVALID | DAMPING_LIMIT_REACHED,
            RANK_DEFICIENT
          ]);
          expect(actualSteps[6]).toBeCloseTo(-0.2, 5);
          expect(actualDiagnostics[1]).toBeCloseTo(5 / 128, 6);
          expect(actualDiagnostics[6]).toBeCloseTo(405 / 32, 3);
          expect(actualDiagnostics[8]).toBe(Math.fround(1e-6));
          expect(actualFlags[9]).toBe(VALID);
          expect(actualDiagnostics[36]).toBe(0.25);
          expect(actualFlags[7]).toBe(NUMERICAL_FAILURE);
          expect(actualFlags[10]).toBe(NUMERICAL_FAILURE);
          expect(actualDiagnostics[25]).toBeNaN();
          expect(actualDiagnostics[37]).toBeNaN();
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
