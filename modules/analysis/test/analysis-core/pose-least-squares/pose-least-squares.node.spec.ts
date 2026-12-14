// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {Buffer} from '@luma.gl/core';
import type {GPUCPUVector, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  computePoseLeastSquaresOnCPU,
  CPUPoseLeastSquaresOperation,
  linearizePoseObservation
} from '../../../src/analysis-core/kernels/pose-least-squares/cpu-pose-least-squares-operation';
import {
  GPUPoseLeastSquares,
  type GPUPoseLeastSquaresProps
} from '../../../src/analysis-core/kernels/pose-least-squares/gpu-pose-least-squares';
import {
  GPUPoseLeastSquaresOperation,
  type PoseLeastSquaresOperationProps
} from '../../../src/analysis-core/kernels/pose-least-squares/gpu-pose-least-squares-operation';
import {
  getGPUPoseLeastSquaresParameterValues,
  POSE_LEAST_SQUARES_FLAGS
} from '../../../src/analysis-core/kernels/pose-least-squares/pose-least-squares-parameters';
import {
  FiniteDifferenceGradientCheck,
  TwinExperiment
} from '../../../src/testing/inverse-problem/index';
import {createKernelAuditContext} from '../kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {createPoseLeastSquaresAuditProps} from './pose-least-squares-kernel-audit';
import {
  createCoupledPoseScene,
  createPoseBatchFixture,
  createRadialPoseScene,
  createRankThresholdScene,
  createSmallImprovementScene,
  getDensePoseReference,
  getReprojectionObjective,
  projectPose
} from './pose-least-squares-oracle';

function createOperationProps(
  batchCount: number,
  observationCount: number
): PoseLeastSquaresOperationProps {
  return {
    batchCount,
    observationCount,
    cameraPositions: 'camera',
    observations: 'image',
    mask: 'mask',
    damping: 'damping',
    parameters: 'parameters',
    output: {step: 'step', diagnostics: 'diagnostics', flags: 'flags'}
  };
}

it('requires every output name on both operations, including omitted keys', () => {
  const props = createOperationProps(1, 8);
  for (const Operation of [GPUPoseLeastSquaresOperation, CPUPoseLeastSquaresOperation]) {
    for (const name of ['step', 'diagnostics', 'flags'] as const) {
      const output: Partial<typeof props.output> = {...props.output};
      delete output[name];
      const assertRefused = () =>
        expect(() => new Operation({...props, output: output as typeof props.output})).toThrow(
          `pose-least-squares outputs.${name}.value must be a non-empty graph value name`
        );
      assertRefused();
      Object.defineProperty(output, name, {value: undefined, enumerable: true});
      assertRefused();
    }
  }
});

it.each([
  [1, 65],
  [4097, 1]
])('runs the CPU function and operation for %s poses with %s slots', async (batchCount, observationCount) => {
  const props = createOperationProps(batchCount, observationCount);
  const shapeLimit = batchCount > 4096 ? 'batchCount' : 'observationCount';
  expect(() => new GPUPoseLeastSquaresOperation(props)).toThrow(`pose-least-squares ${shapeLimit}`);
  const cpu = new CPUPoseLeastSquaresOperation(props);
  const rowCount = batchCount * observationCount;
  const input = {
    cameraPositions: new Float32Array(rowCount * 3).fill(NaN),
    observations: new Float32Array(rowCount * 2).fill(NaN),
    mask: new Uint32Array(rowCount),
    damping: new Float32Array(batchCount),
    parameters: getGPUPoseLeastSquaresParameterValues()
  };
  if (observationCount > 64) {
    const scene = createRadialPoseScene(9 / 8);
    const firstKept = observationCount - 8;
    input.cameraPositions.set(scene.cameraPositions, firstKept * 3);
    input.observations.set(scene.observations, firstKept * 2);
    input.mask.fill(1, firstKept);
  } else {
    const lastRow = rowCount - 1;
    input.cameraPositions.set([1, 0, 2], lastRow * 3);
    input.observations.set([0, 0], lastRow * 2);
    input.mask[lastRow] = 1;
    input.damping[batchCount - 1] = 0.25;
  }
  const vector = (
    format: GPUCPUVector['format'],
    values: Float32Array | Uint32Array,
    length: number
  ): GPUCPUVector => ({format, length, chunks: [{values, length}], pack: () => values});
  const result = computePoseLeastSquaresOnCPU(input, props);
  const operated = await cpu.execute({
    inputs: {
      cameraPositions: vector('float32x3', input.cameraPositions, rowCount),
      observations: vector('float32x2', input.observations, rowCount),
      mask: vector('uint32', input.mask, rowCount),
      damping: vector('float32', input.damping, batchCount),
      parameters: vector('float32', input.parameters, 4)
    }
  });
  expect(result.step.length).toBe(batchCount * 6);
  expect(result.diagnostics.length).toBe(batchCount * 4);
  const {VALID, ACCEPTED_STEP, RANK_DEFICIENT} = POSE_LEAST_SQUARES_FLAGS;
  if (observationCount > 64) {
    expect(result.flags).toEqual(Uint32Array.of(VALID | ACCEPTED_STEP));
    expect(result.diagnostics[0]).toBe(5 / 128);
    expect(result.step[5]).toBeCloseTo(-0.25, 7);
  } else {
    expect(result.flags).toEqual(new Uint32Array(batchCount).fill(RANK_DEFICIENT));
    expect(result.diagnostics.subarray(-4)).toEqual(Float32Array.of(0.125, NaN, 0.125, 0.25));
  }
  expect(operated).toEqual(result);
  expect(() =>
    computePoseLeastSquaresOnCPU({...input, mask: input.mask.subarray(1)}, props)
  ).toThrow(`pose-least-squares mask must have ${rowCount} rows`);
});

it('rejects an unsafe CPU packed length in both entry points', () => {
  const shape = createOperationProps(2 ** 30, 2 ** 30);
  const empty = new Float32Array();
  expect(() => new CPUPoseLeastSquaresOperation(shape)).toThrow(
    'pose-least-squares batchCount * observationCount'
  );
  expect(() =>
    computePoseLeastSquaresOnCPU(
      {
        cameraPositions: empty,
        observations: empty,
        mask: new Uint32Array(),
        parameters: empty,
        damping: empty
      },
      shape
    )
  ).toThrow('pose-least-squares batchCount * observationCount');
});

it('refuses invalid shape, layout, context and aliases with named limits', () => {
  const context = createKernelAuditContext('pose-least-squares-validation');
  try {
    const props = createPoseLeastSquaresAuditProps(context, 1, 8);
    const {output} = props;
    const descriptor = {byteLength: 24, usage: Buffer.STORAGE};
    const nativeHandle = {};
    const importAlias = (id: string) => {
      const wrapper = context.device.createBuffer(descriptor);
      Object.defineProperty(wrapper, 'handle', {value: nativeHandle});
      return context.graph.importBuffer({id, ...descriptor}, wrapper);
    };
    const step = context.graph.createDataView(importAlias('step'), {format: 'float32', length: 6});
    const flags = context.graph.createDataView(importAlias('flags'), {format: 'uint32', length: 1});
    const cases: [Partial<GPUPoseLeastSquaresProps>, string][] = [
      [{batchCount: 0}, 'batchCount must be an integer in [1, 4096]'],
      [{batchCount: 4097}, 'batchCount must be an integer in [1, 4096]'],
      [{observationCount: 65}, 'observationCount must be an integer in [1, 64]'],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        'does not support longitude-latitude coordinates'
      ],
      [{output: null as never}, 'output must supply step, diagnostics and flags views'],
      [{output: {...output, flags: undefined as never}}, 'output.flags must be one packed view'],
      [
        {cameraPositions: context.view('float32x4', 8) as unknown as GraphDataView<'float32x3'>},
        'cameraPositions must be packed, uint32-aligned float32x3 GPU data'
      ],
      [{cameraPositions: context.view('float32x3', 7)}, 'cameraPositions must have 8 rows'],
      [{observations: context.view('float32x2', 7)}, 'observations must have 8 rows'],
      [{mask: context.view('uint32', 7)}, 'mask must have 8 rows'],
      [{damping: context.view('float32', 2)}, 'damping must have 1 rows'],
      [{parameters: context.view('float32', 3)}, 'parameters must have 4 rows'],
      [{output: {...output, step: context.view('float32', 5)}}, 'output.step must have 6 rows'],
      [
        {output: {...output, diagnostics: context.view('float32x4', 2)}},
        'output.diagnostics must have 1 rows'
      ],
      [{output: {...output, flags: context.view('uint32', 2)}}, 'output.flags must have 1 rows'],
      [
        {output: {...output, step, flags}},
        'output.step, output.diagnostics and output.flags must use distinct buffers'
      ],
      [
        {damping: context.graph.createDataView(output.step.buffer, {format: 'float32', length: 1})},
        'outputs must not share buffers with inputs: output.step conflicts with damping'
      ],
      [
        {
          output: {
            ...output,
            flags: context.graph.createDataView(output.step.buffer, {format: 'uint32', length: 1})
          }
        },
        'output.step, output.diagnostics and output.flags must use distinct buffers'
      ]
    ];
    for (const [overrides, message] of cases) {
      expect(() => new GPUPoseLeastSquares({...props, ...overrides})).toThrow(
        `pose-least-squares ${message}`
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('validates raw settings at pack time and preserves encoded word order', () => {
  expect(
    getGPUPoseLeastSquaresParameterValues({
      huberScale: 0.125,
      minimumDepth: 0.25,
      minimumDamping: 0.5,
      maximumDamping: 1
    })
  ).toEqual(Float32Array.of(0.125, 0.25, 0.5, 1));
  expect(() => getGPUPoseLeastSquaresParameterValues({huberScale: Infinity})).toThrow(
    'pose-least-squares huberScale must be a finite number in [0, Infinity]'
  );
  expect(() => getGPUPoseLeastSquaresParameterValues({huberScale: 2 ** -140})).toThrow(
    'pose-least-squares huberScale must encode zero or a positive normal float32 value'
  );
  expect(() => getGPUPoseLeastSquaresParameterValues({minimumDepth: 0})).toThrow(
    'pose-least-squares minimumDepth must be a finite number in'
  );
  expect(() => getGPUPoseLeastSquaresParameterValues({minimumDamping: -1})).toThrow(
    'pose-least-squares minimumDamping must be a finite number in [0, 1000000]'
  );
  expect(() => getGPUPoseLeastSquaresParameterValues({maximumDamping: 1000001})).toThrow(
    'pose-least-squares maximumDamping must be a finite number in [0, 1000000]'
  );
  expect(() =>
    getGPUPoseLeastSquaresParameterValues({minimumDamping: 1, maximumDamping: 0})
  ).toThrow('pose-least-squares minimumDamping must be at most maximumDamping in float32');
});

it('emits one bounded kernel and captures the original view, context and observation stride', () => {
  const context = createKernelAuditContext('pose-least-squares-kernel');
  try {
    const props = createPoseLeastSquaresAuditProps(context, 1, 8);
    const originalStep = props.output.step;
    const spatialContext = {coordinateSpace: 'planar', metric: 'native', units: 'meters'} as const;
    props.spatialContext = {...spatialContext};
    const contributor = new GPUPoseLeastSquares(props);
    props.observationCount = 65;
    props.output.step = context.view('float32', 12);
    props.spatialContext.units = 'kilometers';
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(contributor.props.output.step).toBe(originalStep);
    expect(contributor.props.spatialContext?.units).toBe('meters');
    const [kernel] = getGPUCommandNodeKernelSources(nodes);
    expect(kernel.constants['OBSERVATION_COUNT']).toBe(8);
    expect(kernel.source.match(/@binding\(/g)).toHaveLength(8);
    expect(kernel.source).toContain('factorDenseCholesky_6(&factor, 6u, true, 0.00001)');
    expect(kernel.source).toContain('if (trial.y < 0.0)');
    expect(kernel.source).toContain('var<storage, read> parameters: array<u32>');
    expect(kernel.source).toContain('let huberMagnitude = huberBits & 0x7fffffffu;');
    const lossGuard = kernel.source.indexOf('second > MAXIMUM_OBSERVATION_LOSS / (0.5 * first)');
    expect(lossGuard).toBeGreaterThanOrEqual(0);
    expect(lossGuard).toBeLessThan(kernel.source.indexOf('let loss = first * second;'));
    expect(kernel.source.match(/let loss = getPoseLoss\(radius, huberScale\);/g)).toHaveLength(2);
  } finally {
    context.device.destroy();
  }
});

it('checks the analytic robust gradient with central differences and the CPU step with dense QR', async () => {
  const scene = createCoupledPoseScene();
  const parameters = getGPUPoseLeastSquaresParameterValues({huberScale: 0.06});
  const huberScale = parameters[0];
  const analytic = new Float64Array(6);
  for (let row = 0; row < 8; row++) {
    const {residual, jacobian} = linearizePoseObservation(
      scene.cameraPositions.subarray(row * 3, row * 3 + 3),
      scene.observations.subarray(row * 2, row * 2 + 2)
    );
    const radius = Math.hypot(...residual);
    const weight = radius > huberScale ? huberScale / radius : 1;
    for (let column = 0; column < 6; column++) {
      analytic[column] +=
        weight * (jacobian[0][column] * residual[0] + jacobian[1][column] * residual[1]);
    }
  }
  const check = await new FiniteDifferenceGradientCheck({
    parameters: new Float64Array(6),
    objective: step =>
      getReprojectionObjective(
        projectPose(scene.cameraPositions, step),
        scene.observations,
        huberScale
      ),
    gradient: () => analytic,
    absoluteTolerance: 1e-8,
    relativeTolerance: 1e-6,
    maximumStepSize: 1e-3,
    minimumStepSize: 1e-5,
    stepSizeCount: 5
  }).run();
  expect(check.status.passed).toBe(true);
  const damping = Float32Array.of(0.01);
  const dense = getDensePoseReference(
    scene.cameraPositions,
    scene.observations,
    huberScale,
    damping[0]
  );
  const plain = getDensePoseReference(scene.cameraPositions, scene.observations, 0, damping[0]);
  expect(dense).toBeDefined();
  expect(plain).toBeDefined();
  const result = computePoseLeastSquaresOnCPU(
    {...scene, damping, mask: new Uint32Array(8).fill(1), parameters},
    {batchCount: 1, observationCount: 8}
  );
  expect(result.flags[0]).toBe(
    POSE_LEAST_SQUARES_FLAGS.VALID | POSE_LEAST_SQUARES_FLAGS.ACCEPTED_STEP
  );
  expect(Math.hypot(...result.step.map((value, index) => value - dense![index]))).toBeLessThan(
    2e-6
  );
  expect(Math.hypot(...result.step.map((value, index) => value - plain![index]))).toBeGreaterThan(
    1e-3
  );
});

it('distinguishes accepted, rejected, singular, stationary, invalid and empty batch rows', () => {
  const input = createPoseBatchFixture();
  const result = computePoseLeastSquaresOnCPU(input, input);
  const {
    VALID,
    ACCEPTED_STEP,
    DAMPING_LIMIT_REACHED,
    TRIAL_INVALID,
    RANK_DEFICIENT,
    STATIONARY,
    INVALID_INPUT,
    NUMERICAL_FAILURE
  } = POSE_LEAST_SQUARES_FLAGS;
  expect(Array.from(result.flags)).toEqual([
    VALID | ACCEPTED_STEP,
    VALID,
    VALID | TRIAL_INVALID | DAMPING_LIMIT_REACHED,
    RANK_DEFICIENT,
    VALID | STATIONARY,
    INVALID_INPUT,
    NUMERICAL_FAILURE,
    RANK_DEFICIENT,
    VALID,
    NUMERICAL_FAILURE
  ]);
  expect(result.step[5]).toBeCloseTo(-0.2, 7);
  expect(result.step.subarray(6)).toEqual(new Float32Array(result.step.length - 6));
  expect(result.diagnostics[0]).toBe(5 / 128);
  expect(result.diagnostics[1]).toBeCloseTo(5 / 10368, 9);
  expect(result.diagnostics[2]).toBe(result.diagnostics[1]);
  expect(result.diagnostics[3]).toBe(0.125);
  expect(Array.from(result.diagnostics.subarray(4, 8))).toEqual([
    45 / 32,
    405 / 32,
    45 / 32,
    Math.fround(1e-6)
  ]);
  expect(result.diagnostics[9]).toBeNaN();
  expect(result.diagnostics[11]).toBe(0.5);
  expect(result.diagnostics[13]).toBeNaN();
  expect(result.diagnostics[15]).toBe(0.5);
  expect(result.diagnostics[16]).toBe(0);
  expect(result.diagnostics[20]).toBeNaN();
  expect(result.diagnostics[24]).toBeNaN();
  expect(result.diagnostics[28]).toBe(0);
  expect(result.diagnostics[35]).toBe(0.25);
  expect(result.diagnostics[36]).toBeNaN();
  expect(
    getDensePoseReference(
      input.cameraPositions.subarray(81, 105),
      input.observations.subarray(54, 70),
      0,
      0.5
    )
  ).toBeUndefined();
});

it('uses the QR relative squared pivot on both sides of the rank threshold in either camera unit', () => {
  for (const radius of [768, 512]) {
    for (const unitScale of [1, 8192]) {
      const scene = createRankThresholdScene(radius, unitScale);
      const oracle = getDensePoseReference(scene.cameraPositions, scene.observations, 0, 0.25);
      const result = computePoseLeastSquaresOnCPU(
        {
          ...scene,
          mask: Uint32Array.of(1, 1, 1, 1),
          damping: Float32Array.of(0.25),
          parameters: getGPUPoseLeastSquaresParameterValues()
        },
        {batchCount: 1, observationCount: 4}
      );
      const {VALID, STATIONARY, RANK_DEFICIENT} = POSE_LEAST_SQUARES_FLAGS;
      if (radius === 768) {
        expect(oracle).toBeDefined();
        expect(result.flags[0]).toBe(VALID | STATIONARY);
      } else {
        expect(oracle).toBeUndefined();
        expect(result.flags[0]).toBe(RANK_DEFICIENT);
      }
      expect(result.step).toEqual(new Float32Array(6));
    }
  }
});

it('accepts the axial improvement when the published totals round to the same float32 word', () => {
  for (const largeLossFirst of [true, false]) {
    const change = 2 ** -15;
    const scene = createSmallImprovementScene(change, largeLossFirst);
    const result = computePoseLeastSquaresOnCPU(
      {
        ...scene,
        mask: new Uint32Array(58).fill(1),
        damping: Float32Array.of(0),
        parameters: getGPUPoseLeastSquaresParameterValues()
      },
      {batchCount: 1, observationCount: scene.observationCount}
    );
    expect(result.step[5]).toBeCloseTo(-2 * change, 9);
    expect(result.diagnostics).toEqual(Float32Array.of(1, 1, 1, 0));
    const {VALID, ACCEPTED_STEP} = POSE_LEAST_SQUARES_FLAGS;
    expect(result.flags[0]).toBe(VALID | ACCEPTED_STEP);
  }
});

it('recovers a known camera depth translation when the caller relinearizes accepted steps', async () => {
  const {cameraPositions} = createRadialPoseScene(1);
  const experiment = await new TwinExperiment({
    trueParameters: [0.25],
    forward: ([depth]) => projectPose(cameraPositions, [0, 0, 0, 0, 0, depth]),
    invert(observations) {
      const positions = cameraPositions.slice();
      const parameters = getGPUPoseLeastSquaresParameterValues({minimumDamping: 0.01});
      const damping = Float32Array.of(0.1);
      const input = {
        cameraPositions: positions,
        observations: Float32Array.from(observations),
        mask: new Uint32Array(8).fill(1),
        parameters,
        damping
      };
      // Every increment is purely axial by reflection symmetry.
      for (let iteration = 0; iteration < 8; iteration++) {
        const result = computePoseLeastSquaresOnCPU(input, {batchCount: 1, observationCount: 8});
        for (let row = 0; row < 8; row++) positions[3 * row + 2] += result.step[5];
        damping[0] = result.diagnostics[3];
      }
      return [positions[2] - cameraPositions[2]];
    },
    recoveryTolerance: 2e-6,
    parameterRelativeTolerance: 8e-6
  }).run();
  expect(experiment.status.passed).toBe(true);
});
