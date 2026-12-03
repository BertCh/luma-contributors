// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  computeSpatialBalancedSampleOnCPU,
  CPUSpatialBalancedSampleOperation
} from '../../../src/gpu-spatial-analysis/point-process/cpu-spatial-balanced-sample-operation';
import {
  GPUSpatialBalancedSampleOperation,
  type SpatialBalancedSampleOperationProps
} from '../../../src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample-operation';
import {
  CPUSpatialSampleLocalVarianceOperation,
  GPUSpatialSampleLocalVarianceOperation
} from '../../../src/gpu-spatial-analysis/point-process/survey-sample/index';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {expectClose} from '../outline-geometry/geometry-fixture';
import {estimateSurveyVarianceOnCPU} from './survey-sample-reference';

it.each([
  'full',
  'replaced',
  'none'
] as const)('mixed sampling keeps every replacement port on %s response', async response => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = new Float32Array(16).fill(0.25);
  const frameIds = Uint32Array.of(11, 12, 13, 14, 15, 16, 17, 18);
  const mask = new Uint32Array(8).fill(response === 'none' ? 0 : 1);
  const props = {
    rowCount: 8,
    positions: 'positions',
    frameIds: 'frameIds',
    parameters: 'replay',
    seed: 79,
    bounds: [0, 0, 1, 1],
    allocations: [{stratumId: 0, sampleCount: 4}],
    replacement: {oversampleCounts: [4], mask: 'response'},
    output: {
      frameIds: 'selected',
      sourceRows: 'sourceRows',
      oversampleFrameIds: 'reserves',
      inclusionProbabilities: 'baseProbability',
      designWeights: 'baseWeight',
      poolInclusionProbabilities: 'poolProbability',
      poolDesignWeights: 'poolWeight',
      status: 'status'
    }
  } satisfies SpatialBalancedSampleOperationProps;
  if (response === 'replaced') {
    const plan = computeSpatialBalancedSampleOnCPU({positions, frameIds}, props);
    mask[plan.sourceRows![0]] = 0;
  }
  const inputs = {
    positions: {format: 'float32x2' as const, values: positions},
    frameIds: {format: 'uint32' as const, values: frameIds},
    replay: {format: 'uint32' as const, values: Uint32Array.of(79, 0)},
    response: {format: 'uint32' as const, values: mask}
  };
  const outputs = Object.values(props.output);
  const gpuOperation = new GPUSpatialBalancedSampleOperation(props);
  const cpuOperation = new CPUSpatialBalancedSampleOperation(props);
  props.replacement.oversampleCounts[0] = 0;
  props.output.oversampleFrameIds = 'mutated';
  const gpu = await runOperationGraph(device, {inputs, outputs, operations: [gpuOperation]});
  const cpu = await runOperationGraph(device, {inputs, outputs, operations: [cpuOperation]});
  for (const output of outputs) expect([...gpu[output]]).toEqual([...cpu[output]]);
  expect([...gpu['status']]).toEqual(response === 'none' ? [0, 3] : [4, 0]);
  expect([...gpu['baseProbability']]).toEqual(new Array(4).fill(response === 'full' ? 0.5 : NaN));
  expect([...gpu['baseWeight']]).toEqual(new Array(4).fill(response === 'full' ? 2 : NaN));
  expect([...gpu['poolProbability']]).toEqual(new Array(4).fill(response === 'none' ? NaN : 1));
  expect([...gpu['poolWeight']]).toEqual(new Array(4).fill(response === 'none' ? NaN : 1));
});

const LINE = Float32Array.of(0, 0, 1, 0, 3, 0, 7, 0);
const UNEQUAL = Float32Array.of(0.75, 0.375, 0.75, 0.375);
const UNEQUAL_EXPECTED = estimateSurveyVarianceOnCPU(LINE, Float32Array.of(0, 0, 0, 0.5), UNEQUAL);

it.each([
  {
    name: 'ordinary planar distance tie at float32 precision',
    positions: Float32Array.of(0, 0, 4096, 1, 4096, 0, 0, 1),
    values: Float32Array.of(0, 1, 0, 0),
    probabilities: new Float32Array(4).fill(0.5),
    variance: 2.8,
    invalidCount: 0
  },
  {
    name: 'impulse baseline for equal probabilities',
    positions: LINE,
    values: Float32Array.of(0, 0, 0, 1),
    probabilities: new Float32Array(4).fill(0.75),
    variance: 2.73 * (2 / 3) ** 2,
    invalidCount: 0
  },
  {
    name: 'large common offset at equal probabilities',
    positions: LINE,
    values: Float32Array.of(12582913, 12582913, 12582913, 12582914),
    probabilities: new Float32Array(4).fill(0.75),
    variance: 2.73 * (2 / 3) ** 2,
    invalidCount: 0
  },
  {
    name: 'large common weighted offset at unequal probabilities',
    positions: LINE,
    values: Float32Array.of(12582913, 6291456.5, 12582913, 6291457),
    probabilities: UNEQUAL,
    variance: UNEQUAL_EXPECTED,
    invalidCount: 0
  },
  {
    name: 'negative signed neighborhood estimate with valid rows',
    positions: Float32Array.of(0, 0, -20, 0, -22, 0, -24, 0, 23, 0, 43, 0, 45, 0, 47, 0),
    values: Float32Array.of(1 / 32, 0.5, 0.5, 0.5, 0, 0, 0, 0),
    probabilities: Float32Array.of(1 / 32, 0.5, 0.5, 0.5, 1 / 32, 0.5, 0.5, 0.5),
    variance: NaN,
    invalidCount: 0
  },
  {
    name: 'weighted-response overflow before any variance arithmetic',
    positions: LINE,
    values: Float32Array.of(2 ** 127, 0, 0, 0),
    probabilities: new Float32Array(4).fill(0.25),
    variance: NaN,
    invalidCount: 1
  }
])('mixed variance compares every port for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = {
    rowCount: fixture.values.length,
    positions: 'positions',
    values: 'response',
    inclusionProbabilities: 'probabilities',
    output: {variance: 'variance', validity: 'validity', status: {invalidCount: 'invalidCount'}}
  };
  const inputs = {
    positions: {format: 'float32x2' as const, values: fixture.positions},
    response: {format: 'float32' as const, values: fixture.values},
    probabilities: {format: 'float32' as const, values: fixture.probabilities}
  };
  const outputs = ['variance', 'validity', 'invalidCount'];
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUSpatialSampleLocalVarianceOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUSpatialSampleLocalVarianceOperation(props)]
  });
  expect([...gpu['validity']]).toEqual([...cpu['validity']]);
  expect([...gpu['validity']]).toEqual([Number.isFinite(fixture.variance) ? 1 : 0]);
  expect([...gpu['invalidCount']]).toEqual([...cpu['invalidCount']]);
  expect([...gpu['invalidCount']]).toEqual([fixture.invalidCount]);
  expectClose(cpu['variance'][0], fixture.variance, 1e-6, 1e-7);
  expectClose(gpu['variance'][0], cpu['variance'][0], 3e-5, 2e-6);
});
